//! Regression tests for M4b Features #35 (`Kernel::resize()` pipeline reuse &
//! `set_math_profile` pending re-queue) and #38 (`QuerySet` profiler ring isolation).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use pck_core::abi::{GpuGlobals, GpuObject, NONE, OBJ_UNLIT};
use pck_core::glam::{Mat4, Vec3};
use pck_core::isa;
use pck_core::testing::grid_atlas;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::profiler::Profiler;
use pck_gpu::{ContextOptions, GpuContext, MathProfile, SceneBuffers};

static CTX: OnceLock<GpuContext> = OnceLock::new();

fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("M4b tests need a hardware GPU adapter: {e}"))
    })
}

fn op(name: &str) -> &'static isa::OpInfo {
    isa::op_by_name(name).unwrap_or_else(|| panic!("missing op {name}"))
}

fn globals(w: u32, h: u32, objects: u32, spp: f32) -> GpuGlobals {
    let view = pck_core::glam::camera::rh::view::look_at_mat4(
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::ZERO,
        Vec3::Y,
    );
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
        density: [spp, 0.0, 0.01, 1.0],
        counts: [objects, 0, 0, 0],
        ..GpuGlobals::default()
    }
}

fn const_program(color: [f32; 4]) -> Vec<u32> {
    let mut p = Vec::new();
    isa::encode(op("const4"), 2, &[], &color.map(f32::to_bits), &mut p);
    p
}

fn rotate_r3_a_01_program() -> Vec<u32> {
    let mut p = Vec::new();
    isa::encode(
        op("const4"),
        16,
        &[],
        &[1.0e6f32, 1.0e6, 0.0, 1.0].map(f32::to_bits),
        &mut p,
    );
    isa::encode(
        op("const4"),
        17,
        &[],
        &[0.0f32, 0.0, 1.0, 0.0].map(f32::to_bits),
        &mut p,
    );
    isa::encode(
        op("const4"),
        18,
        &[],
        &[std::f32::consts::FRAC_PI_4; 4].map(f32::to_bits),
        &mut p,
    );
    isa::encode(op("rotate"), 19, &[16, 17, 18], &[], &mut p);
    isa::encode(op("abs"), 20, &[19], &[], &mut p);
    isa::encode(
        op("const4"),
        21,
        &[],
        &[10.0f32, 0.0, 0.0, 1.0].map(f32::to_bits),
        &mut p,
    );
    isa::encode(op("mul"), 2, &[20, 21], &[], &mut p);
    p
}

fn setup_kernel(
    ctx: &GpuContext,
    w: u32,
    h: u32,
    prog: &[u32],
    profile: MathProfile,
) -> (SceneBuffers, Kernel, u64, String) {
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let handle = scene.add_atlas(ctx, &grid_atlas(6, 2)).unwrap();
    let base = scene.add_words(ctx, prog).unwrap();
    let model = Mat4::from_translation(Vec3::new(-0.5, -0.5, 0.0));
    let obj = GpuObject {
        model_a: model.to_cols_array_2d(),
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [0, 0, 64, 12],
        ids: [NONE, 1, base, prog.len() as u32],
        mode: [0, 0, OBJ_UNLIT, NONE],
        shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
        bound: [0.0, 0.0, 0.0, 0.8],
        ..GpuObject::default()
    };
    scene.set_objects(ctx, &[obj]).unwrap();
    let cfg = KernelConfig {
        width: w,
        height: h,
        work_item_capacity: 1 << 14,
        instance_capacity: 1 << 12,
        capture_capacity: 1 << 14,
        math_profile: profile,
    };
    let mut kernel = Kernel::new(ctx, &scene, cfg).unwrap();
    let post = kernel.post_chain_mut();
    assert!(post.set_enabled("edl", false));
    assert!(post.set_enabled("hole_fill", false));
    post.typed_mut::<TonemapPass>("tonemap")
        .unwrap()
        .set_mode(TonemapMode::Identity);
    let hash = isa::shape_hash(prog);
    let body = isa::wgsl_jit(prog).unwrap();
    (scene, kernel, hash, body)
}

fn poll_until_ready(kernel: &mut Kernel, hash: u64) {
    let start = Instant::now();
    while !kernel.has_program(hash) {
        let results = kernel.poll_programs();
        for (h, res) in results {
            res.unwrap_or_else(|e| panic!("JIT compile failed for {h:#x}: {e}"));
        }
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "timed out waiting for JIT program {hash:#x}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn kernel_resize_preserves_jit_programs_within_5ms() {
    let c = ctx();
    let prog = const_program([0.25, 0.5, 0.75, 1.0]);
    let (scene, mut kernel, hash, body) = setup_kernel(c, 256, 256, &prog, MathProfile::FastGpu);
    kernel.add_program_blocking(hash, &body).unwrap();
    assert!(kernel.has_program(hash));

    // Warm up driver allocator before timing steady resize calls.
    kernel.resize(c, &scene, 320, 240).unwrap();

    for (w, h) in [(640, 360), (1920, 1080), (1, 1), (128, 64)] {
        let t0 = Instant::now();
        kernel.resize(c, &scene, w, h).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(
            ms <= 5.0,
            "Kernel::resize({w}x{h}) took {ms:.2} ms (> 5.0 ms)"
        );
        assert!(kernel.has_program(hash));
    }

    let render_bytes = |k: &mut Kernel, program: Program| {
        let fp = FrameParams {
            globals: globals(128, 64, 1, 32.0),
            mode: RasterMode::Fast,
            groups: &[GroupDesc {
                blend: Blend::Opaque,
                program,
            }],
            instance_count: 64,
            progressive: false,
            reset_accumulation: false,
        };
        k.render(c, &scene, &fp).unwrap();
        k.read_pixels(c).unwrap()
    };
    let vm = render_bytes(&mut kernel, Program::Vm);
    let jit = render_bytes(&mut kernel, Program::Jit(hash));
    assert_eq!(jit, vm);
    assert!(c.take_device_error().is_none());
}

#[test]
fn kernel_resize_preserves_pending_background_jit_compile() {
    let c = ctx();
    let prog = const_program([0.6, 0.3, 0.9, 1.0]);
    let (scene, mut kernel, hash, body) = setup_kernel(c, 128, 128, &prog, MathProfile::FastGpu);
    kernel.request_program(hash, body);
    kernel.resize(c, &scene, 96, 96).unwrap();
    poll_until_ready(&mut kernel, hash);
    assert!(kernel.has_program(hash));

    let render_bytes = |k: &mut Kernel, program: Program| {
        let fp = FrameParams {
            globals: globals(96, 96, 1, 32.0),
            mode: RasterMode::Fast,
            groups: &[GroupDesc {
                blend: Blend::Opaque,
                program,
            }],
            instance_count: 64,
            progressive: false,
            reset_accumulation: false,
        };
        k.render(c, &scene, &fp).unwrap();
        k.read_pixels(c).unwrap()
    };
    assert_eq!(
        render_bytes(&mut kernel, Program::Jit(hash)),
        render_bytes(&mut kernel, Program::Vm)
    );
    assert!(c.take_device_error().is_none());
}

#[test]
fn kernel_set_math_profile_recompiles_pending_programs_under_new_profile() {
    let c = ctx();
    let prog = rotate_r3_a_01_program();

    // Direction 1: FastGpu -> StrictDeterministic while JIT compile is pending.
    let (scene, mut kernel, hash, body) = setup_kernel(c, 64, 64, &prog, MathProfile::FastGpu);
    kernel.request_program(hash, body.clone());
    kernel
        .set_math_profile(c, &scene, MathProfile::StrictDeterministic)
        .unwrap();
    poll_until_ready(&mut kernel, hash);

    let render_center_red = |k: &mut Kernel, program: Program| {
        let fp = FrameParams {
            globals: globals(64, 64, 1, 32.0),
            mode: RasterMode::Fast,
            groups: &[GroupDesc {
                blend: Blend::Opaque,
                program,
            }],
            instance_count: 64,
            progressive: false,
            reset_accumulation: false,
        };
        k.render(c, &scene, &fp).unwrap();
        let lin = k.read_linear(c).unwrap();
        lin[32 * 64 + 32][0]
    };

    let vm_strict = render_center_red(&mut kernel, Program::Vm);
    let jit_strict = render_center_red(&mut kernel, Program::Jit(hash));
    assert!(
        (vm_strict - 0.309).abs() < 0.02,
        "StrictDeterministic VM red={vm_strict}"
    );
    assert!(
        (jit_strict - vm_strict).abs() < 1e-3,
        "pending JIT did not recompile under StrictDeterministic: jit={jit_strict}, vm={vm_strict}"
    );

    // Direction 2: StrictDeterministic -> FastGpu while JIT compile is pending.
    let (scene2, mut kernel2, hash2, body2) =
        setup_kernel(c, 64, 64, &prog, MathProfile::StrictDeterministic);
    kernel2.request_program(hash2, body2);
    kernel2
        .set_math_profile(c, &scene2, MathProfile::FastGpu)
        .unwrap();
    poll_until_ready(&mut kernel2, hash2);

    let fp_jit = FrameParams {
        globals: globals(64, 64, 1, 32.0),
        mode: RasterMode::Fast,
        groups: &[GroupDesc {
            blend: Blend::Opaque,
            program: Program::Jit(hash2),
        }],
        instance_count: 64,
        progressive: false,
        reset_accumulation: false,
    };
    kernel2.render(c, &scene2, &fp_jit).unwrap();
    let jit_fast = kernel2.read_linear(c).unwrap()[32 * 64 + 32][0];
    assert!(
        jit_fast.abs() < 1e-3 && (jit_fast - vm_strict).abs() > 0.1,
        "pending JIT did not recompile under FastGpu: jit={jit_fast}, strict_ref={vm_strict}"
    );
    assert!(c.take_device_error().is_none());
}

#[test]
fn profiler_8_concurrent_inflight_frames_are_isolated_across_ring_wrap() {
    let c = ctx();
    let prog = const_program([0.2, 0.5, 0.8, 1.0]);
    let (scene, mut kernel, _, _) = setup_kernel(c, 128, 128, &prog, MathProfile::FastGpu);
    if !kernel.profiler().enabled() {
        return;
    }
    kernel.set_profiler_ring(c, 8);
    kernel.profiler().set_active(true);

    let fp = FrameParams {
        globals: globals(128, 128, 1, 32.0),
        mode: RasterMode::Fast,
        groups: &[GroupDesc {
            blend: Blend::Opaque,
            program: Program::Vm,
        }],
        instance_count: 64,
        progressive: false,
        reset_accumulation: false,
    };

    let mut all_timings = Vec::new();
    for batch in 0..3 {
        let mut batch_timings = Vec::new();
        for _ in 0..8 {
            kernel.render(c, &scene, &fp).unwrap();
        }
        batch_timings.extend(kernel.profiler().drain(c));
        assert_eq!(
            batch_timings.len(),
            8,
            "batch {batch}: expected 8 timings, got {}, dropped={}",
            batch_timings.len(),
            kernel.profiler().dropped()
        );
        all_timings.extend(batch_timings);
    }

    assert_eq!(kernel.profiler().dropped(), 0);
    assert_eq!(all_timings.len(), 24);
    assert!(all_timings.windows(2).all(|w| w[0].frame < w[1].frame));
    for t in &all_timings {
        assert!(t.gpu_ms.is_finite() && t.gpu_ms > 0.0, "{t:?}");
        assert!(
            t.raster_ms.is_finite() && t.raster_ms > 0.0 && t.raster_ms <= t.gpu_ms + 1e-6,
            "{t:?}"
        );
        let span_sum: f64 = t.spans.iter().map(|(_, v)| *v).sum();
        assert!((span_sum - t.gpu_ms).abs() <= 1e-3, "{t:?}");
        assert!(t.spans.iter().all(|(_, v)| v.is_finite() && *v >= 0.0));
        for label in ["budget", "raster", "resolve", "post"] {
            assert!(t.spans.iter().any(|(l, _)| l == label), "missing {label}");
        }
    }
    assert!(c.take_device_error().is_none());
}

#[test]
fn profiler_caps_marks_per_slot_and_rejects_oversized_query_set_gracefully() {
    let c = ctx();
    let oversized = Profiler::new(c, 32, 256);
    assert!(!oversized.enabled());
    assert!(c.take_device_error().is_none());

    let mut p = Profiler::new(c, 4, 4);
    if !p.enabled() {
        return;
    }
    p.set_active(true);
    let mut enc = c
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    p.begin_frame(1);
    for label in ["a", "b", "c", "d", "e", "f"] {
        p.mark(&mut enc, label);
    }
    p.end_frame(&mut enc, &pck_gpu::kernel::cost::Cost::new());
    c.queue.submit(Some(enc.finish()));
    p.after_submit();
    let timings = p.drain(c);
    assert_eq!(timings.len(), 1);
    assert_eq!(timings[0].spans.len(), 3);
    assert!(c.take_device_error().is_none());
}

#[test]
fn profiler_zero_ring_disables_gracefully_without_device_error() {
    let c = ctx();
    let p = Profiler::new(c, 32, 0);
    assert!(!p.enabled());
    assert!(c.take_device_error().is_none());

    let prog = const_program([0.1, 0.2, 0.3, 1.0]);
    let (_scene, mut kernel, _, _) = setup_kernel(c, 64, 64, &prog, MathProfile::FastGpu);
    kernel.set_profiler_ring(c, 0);
    assert!(!kernel.profiler().enabled());
    assert!(c.take_device_error().is_none());
}
