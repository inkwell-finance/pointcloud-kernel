//! Standalone pck-gpu example: probe GPU points against the CPU reference, then render a frame.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::{GpuAtom, GpuFragment, GpuGlobals, GpuObject, GpuPrim, NONE, OBJ_UNLIT};
use pck_core::atlas::Atlas;
use pck_core::glam::{Mat4, Vec3};
use pck_core::math::{oct_encode, pack_rgba8, Aabb};
use pck_core::reference::{eval_address, RefObject};
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::probe::Probe;
use pck_gpu::records::GpuProbeQuery;
use pck_gpu::{ContextOptions, GpuContext, SceneBuffers, ShaderComposer};

/// Right triangle (0,0,0), (1,0,0), (0,1,0) split into two leaves at `s = 0.5`, plus a root and
/// one proxy surfel per node: the `2*M - 1 = 3` atoms of `M = 2`.
fn hand_atlas() -> Atlas {
    let n = oct_encode([0.0, 0.0, 1.0]);
    let col = [
        pack_rgba8([255, 0, 0, 255]),
        pack_rgba8([0, 255, 0, 255]),
        pack_rgba8([0, 0, 255, 255]),
    ];
    let tri = GpuPrim {
        p0: [0.0; 3],
        c0: col[0],
        e1: [1.0, 0.0, 0.0],
        c1: col[1],
        e2: [0.0, 1.0, 0.0],
        c2: col[2],
        n0: n,
        n1: n,
        n2: n,
        flags: 0,
    };
    // One sphere bounds the whole triangle; every node uses it, so containment is exact.
    let (center, radius) = ([0.5f32, 0.5, 0.0], 0.75f32);
    let mut prims = vec![tri];
    let mut atoms = Vec::new();
    for (i, (frag_start, frag_count)) in [(0u32, 1u32), (1, 1), (0, 2)].into_iter().enumerate() {
        atoms.push(GpuAtom {
            center,
            radius,
            frag_start,
            frag_count,
            proxy_prim: 1 + i as u32,
            cone: NONE,
        });
        prims.push(GpuPrim {
            p0: center,
            c0: pack_rgba8([128, 128, 128, 255]),
            e1: [radius, 0.0, 0.0],
            c1: 0,
            e2: [0.0, radius, 0.0],
            c2: 0,
            n0: n,
            n1: 0,
            n2: 0,
            flags: 0,
        });
    }
    let fragment = |s0, s1| GpuFragment {
        prim: 0,
        s0,
        s1,
        cdf_end: 1.0,
    };
    let bounds = Aabb::from_points([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    Atlas {
        prims,
        fragments: vec![fragment(0.0, 0.5), fragment(0.5, 1.0)],
        atoms,
        atoms_log2: 1,
        bounds,
        total_area: 0.5,
        content_hash: 0,
    }
}

fn globals(w: u32, h: u32) -> GpuGlobals {
    let view = glam_look_at();
    let proj = pck_core::glam::camera::rh::proj::directx::perspective(
        45f32.to_radians(),
        w as f32 / h as f32,
        0.1,
        100.0,
    );
    GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        cam_pos: [0.0, 0.0, 3.0, 0.0],
        viewport: [w as f32, h as f32, proj.y_axis.y * h as f32 * 0.5, 0.1],
        light: [0.0, 0.0, 1.0, 0.2],
        density: [32.0, 0.0, 0.01, 1.0],
        counts: [1, 0, 0, 0],
        caps: [0, 0, 0, 0],
        ..GpuGlobals::default()
    }
}

fn glam_look_at() -> Mat4 {
    pck_core::glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y)
}

fn main() {
    let ctx = match GpuContext::new_blocking(&ContextOptions::default()) {
        Ok(ctx) => ctx,
        Err(e) => {
            eprintln!("gpu_probe needs a hardware GPU adapter, none could be opened: {e}");
            std::process::exit(1);
        }
    };
    println!(
        "adapter: {} ({}, {})",
        ctx.caps.adapter_name, ctx.caps.backend, ctx.caps.device_type
    );

    let atlas = hand_atlas();
    atlas.validate().expect("hand-built atlas must validate");
    let mut scene = SceneBuffers::new(&ctx).expect("scene buffers");
    let handle = scene.add_atlas(&ctx, &atlas).expect("upload atlas");
    // One heap word keeps the heap non-empty; both objects below run an empty program.
    let base = scene.add_words(&ctx, &[0]).expect("add words");
    let mut heap = vec![0u32; base as usize];
    heap.push(0);

    // Probe: 1024 addresses on the GPU against the CPU reference.
    let q = 12u32;
    let probe_object = GpuObject {
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [0, 0, 1, q],
        ids: [NONE, 0xC0FFEE, 0, 0],
        ..GpuObject::default()
    };
    scene
        .set_objects(&ctx, &[probe_object])
        .expect("set probe object");
    scene.set_globals(&ctx, &GpuGlobals::default());
    let queries: Vec<GpuProbeQuery> = (0..1024u32)
        .map(|i| GpuProbeQuery {
            object: 0,
            a: i % 2,
            b: i.wrapping_mul(2_654_435_761) >> 20,
            flags: 0,
        })
        .collect();
    let probe = Probe::new(&ctx, &scene, &ShaderComposer::new()).expect("probe pipeline");
    let gpu = probe.run(&ctx, &scene, &queries).expect("probe run");
    assert_eq!(gpu.len(), queries.len());
    let reference = RefObject {
        object: &probe_object,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &heap,
    };
    let mut max_diff = 0.0f32;
    for (g, qu) in gpu.iter().zip(&queries) {
        let c = eval_address(&reference, qu.a, qu.b, None).expect("cpu reference");
        for (a, b) in g.pos.iter().zip(&c.pos) {
            max_diff = max_diff.max((a - b).abs());
        }
    }
    println!(
        "probe: {} points, max GPU-vs-CPU position difference {max_diff:e}",
        gpu.len()
    );
    assert!(
        max_diff < 1e-5,
        "GPU and CPU positions differ by {max_diff}"
    );

    // Workload R point program on the GPU VM and the JIT against the CPU reference, with
    // B = A translated by (2, 0, 0) and t = .5: pos = mix(A, B, e) + .1 seed.xyz sin(pi e).
    let op = |n: &str| pck_core::isa::op_by_name(n).expect("op exists");
    let c1 = |v: f32| [v.to_bits()];
    let mut prog = Vec::new();
    let mut emit = |n: &str, d: u8, r: &[u8], imm: &[u32]| {
        pck_core::isa::encode(op(n), d, r, imm, &mut prog);
    };
    emit("swizzle", 12, &[7], &[0]);
    emit("swizzle", 13, &[6], &[0xFF]);
    emit("const1", 20, &[], &c1(1.55));
    emit("mul", 20, &[20, 12], &[]);
    emit("const1", 21, &[], &c1(0.55));
    emit("mul", 21, &[21, 13], &[]);
    emit("sub", 20, &[20, 21], &[]);
    emit("const1", 21, &[], &c1(0.0));
    emit("const1", 22, &[], &c1(1.0));
    emit("clamp", 20, &[20, 21, 22], &[]);
    emit("const1", 23, &[], &c1(6.0));
    emit("mul", 23, &[23, 20], &[]);
    emit("const1", 24, &[], &c1(15.0));
    emit("sub", 23, &[23, 24], &[]);
    emit("mul", 23, &[23, 20], &[]);
    emit("const1", 24, &[], &c1(10.0));
    emit("add", 23, &[23, 24], &[]);
    emit("mul", 24, &[20, 20], &[]);
    emit("mul", 24, &[24, 20], &[]);
    emit("mul", 23, &[24, 23], &[]);
    emit("mix", 27, &[0, 3, 23], &[]);
    emit("const1", 25, &[], &c1(std::f32::consts::PI));
    emit("mul", 25, &[25, 23], &[]);
    emit("sin", 25, &[25], &[]);
    emit("mul", 26, &[6, 25], &[]);
    emit("const1", 28, &[], &c1(0.1));
    emit("mul", 26, &[26, 28], &[]);
    emit("add", 0, &[27, 26], &[]);
    let pbase = scene.add_words(&ctx, &prog).expect("add program");
    heap.resize(pbase as usize, 0);
    heap.extend_from_slice(&prog);
    let r_object = GpuObject {
        model_b: Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0)).to_cols_array_2d(),
        ids: [NONE, 0xBEEF, pbase, prog.len() as u32],
        mode: [0, 0, pck_core::abi::OBJ_MORPHING, NONE],
        ext: [NONE, 0, 0, 0],
        anim: [0.5, 0.0, 0.0, 0.0],
        ..probe_object
    };
    scene.set_objects(&ctx, &[r_object]).expect("set R object");
    let body = pck_core::isa::wgsl_jit(&prog).expect("jit body");
    let jit = Probe::with_program(&ctx, &scene, &ShaderComposer::new(), &body).expect("jit probe");
    let r_ref = RefObject {
        object: &r_object,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &heap,
    };
    for (name, p) in [("VM", &probe), ("JIT", &jit)] {
        let out = p.run(&ctx, &scene, &queries).expect("R probe run");
        let mut diff = 0.0f32;
        for (g, qu) in out.iter().zip(&queries) {
            let c = eval_address(&r_ref, qu.a, qu.b, None).expect("cpu R");
            for (a, b) in g.pos.iter().zip(&c.pos) {
                diff = diff.max((a - b).abs());
            }
        }
        println!("R program on GPU {name}: max difference to CPU {diff:e}");
        assert!(diff < 1e-5, "R {name} differs by {diff}");
    }

    // FAST frame at 128 x 128.
    let (w, h) = (128u32, 128u32);
    let frame_object = GpuObject {
        model_a: Mat4::from_translation(Vec3::new(-0.5, -0.5, 0.0)).to_cols_array_2d(),
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [0, 0, 2, 14],
        ids: [NONE, 1, base, 0],
        mode: [0, 0, OBJ_UNLIT, NONE],
        ext: [NONE, 0, 0, 0],
        shade: [0.25, 0.25, 1.0, 1.0],
        bound: [0.0, 0.0, 0.0, 0.75],
        ..GpuObject::default()
    };
    scene
        .set_objects(&ctx, &[frame_object])
        .expect("set frame object");
    let cfg = KernelConfig {
        width: w,
        height: h,
        work_item_capacity: 1 << 14,
        instance_capacity: 1 << 12,
        capture_capacity: 1 << 18,
        ..KernelConfig::default()
    };
    let mut kernel = Kernel::new(&ctx, &scene, cfg).expect("kernel");
    let groups = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Vm,
    }];
    let params = FrameParams {
        globals: globals(w, h),
        mode: RasterMode::Fast,
        groups: &groups,
        instance_count: 2,
        progressive: false,
        reset_accumulation: false,
    };
    kernel.render(&ctx, &scene, &params).expect("render frame");
    let depth = kernel.read_depth(&ctx).expect("read depth");
    let covered = depth.iter().filter(|d| **d > 0.0).count();
    println!(
        "frame {w}x{h}: {covered} of {} pixels have depth",
        depth.len()
    );
    assert!(covered >= 500, "only {covered} pixels have depth");
    assert!(ctx.take_device_error().is_none(), "device error during run");

    println!("gpu_probe: all checks passed");
}
