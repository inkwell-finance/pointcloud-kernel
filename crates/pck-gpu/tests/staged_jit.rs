//! Real-GPU tests of 3-stage hoisted staged JIT (`wgsl_jit_staged`) across `ObjectFrame`, `Leaf`,
//! and `Sample` stages, `JIT_SKIP_B`, tiled/hashed/ordinal modes, `Probe`, and `MathProfile`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::OnceLock;

use glam::{Mat4, Vec3};
use pck_core::abi::{
    GpuGlobals, GpuObject, GLOBAL_HASHED_SAMPLER, GLOBAL_ORDINAL_ITEMS, NONE, OBJ_MORPHING,
    OBJ_UNLIT,
};
use pck_core::isa::{self, OpInfo};
use pck_core::reference::{eval_address, eval_ordinal, RefObject};
use pck_core::testing::grid_atlas;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::probe::Probe;
use pck_gpu::records::{GpuProbeQuery, PROBE_ORDINAL};
use pck_gpu::{ContextOptions, GpuContext, MathProfile, SceneBuffers, ShaderComposer};

const W: u32 = 128;
const H: u32 = 128;

fn ctx() -> &'static GpuContext {
    static CTX: OnceLock<GpuContext> = OnceLock::new();
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("staged_jit tests need a hardware GPU adapter: {e}"))
    })
}

fn op(name: &str) -> &'static OpInfo {
    isa::op_by_name(name).unwrap_or_else(|| panic!("missing op {name}"))
}

fn globals(w: u32, h: u32, flags: u32) -> GpuGlobals {
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(45f32.to_radians(), 1.0, 0.1, 100.0);
    GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        cam_pos: [0.0, 0.0, 3.0, 0.0],
        viewport: [w as f32, h as f32, proj.y_axis.y * h as f32 * 0.5, 0.1],
        light: [0.0, 0.0, 1.0, 0.25],
        density: [16.0, 0.0, 0.01, 1.0],
        counts: [1, 0, 0, flags],
        ..GpuGlobals::default()
    }
}

/// Program exercising all 3 stages:
/// - ObjectFrame: `r16 = sin(params[0] + const4)` + `anim.xy`
/// - Leaf: `r18 = sin(ident_u * 6.2831853 + r16.x)`
/// - Sample: perturbs `a.pos` and builds color from `r16`, `r18`, `seed`, `u` (`skip_b = true`).
fn prog_all_three_stages() -> Vec<u32> {
    let mut p = Vec::new();
    let k = [0.25f32, 0.5, 0.75, 1.0].map(f32::to_bits);
    isa::encode(op("const4"), 16, &[], &k, &mut p);
    // ObjectFrame: r17 = sin(params[0] + k) * 0.25 + anim_xy
    isa::encode(op("add"), 17, &[8, 16], &[], &mut p);
    isa::encode(op("sin"), 17, &[17], &[], &mut p);
    isa::encode(op("const1"), 18, &[], &[0.25f32.to_bits()], &mut p);
    isa::encode(op("mul"), 17, &[17, 18], &[], &mut p);
    // r19 = splat(r7.x) (morph_t in ObjectFrame)
    isa::encode(op("swizzle"), 19, &[7], &[0x00], &mut p);
    isa::encode(op("add"), 17, &[17, 19], &[], &mut p);
    // Leaf: r20 = sin(r7.z * 6.2831853 + r17.x) * 0.15
    isa::encode(op("swizzle"), 20, &[7], &[0xAA], &mut p); // zzzz = ident_u
    isa::encode(
        op("const1"),
        21,
        &[],
        &[std::f32::consts::TAU.to_bits()],
        &mut p,
    );
    isa::encode(op("mul"), 20, &[20, 21], &[], &mut p);
    isa::encode(op("swizzle"), 22, &[17], &[0x00], &mut p);
    isa::encode(op("add"), 20, &[20, 22], &[], &mut p);
    isa::encode(op("sin"), 20, &[20], &[], &mut p);
    isa::encode(op("const1"), 23, &[], &[0.15f32.to_bits()], &mut p);
    isa::encode(op("mul"), 20, &[20, 23], &[], &mut p);
    // Sample: pos += (0, 0, r20.x * 0.2 + r7.w * 0.05), color = clamp(abs(r17) + abs(r20) + r6*0.1, 0, 1)
    isa::encode(op("swizzle"), 24, &[7], &[0xFF], &mut p); // wwww = u
    isa::encode(op("const1"), 25, &[], &[0.05f32.to_bits()], &mut p);
    isa::encode(op("mul"), 24, &[24, 25], &[], &mut p);
    isa::encode(op("add"), 24, &[20, 24], &[], &mut p);
    isa::encode(op("const4"), 26, &[], &[0, 0, 0.2f32.to_bits(), 0], &mut p);
    isa::encode(op("mul"), 24, &[24, 26], &[], &mut p);
    isa::encode(op("add"), 0, &[0, 24], &[], &mut p);
    isa::encode(op("abs"), 27, &[17], &[], &mut p);
    isa::encode(op("abs"), 28, &[20], &[], &mut p);
    isa::encode(op("add"), 27, &[27, 28], &[], &mut p);
    isa::encode(op("const1"), 29, &[], &[0.1f32.to_bits()], &mut p);
    isa::encode(op("mul"), 30, &[6, 29], &[], &mut p);
    isa::encode(op("abs"), 30, &[30], &[], &mut p);
    isa::encode(op("add"), 2, &[27, 30], &[], &mut p);
    p
}

/// Morphing program reading `b.pos` and `b.color` (`has_obj = true, has_leaf = false, skip_b = false`).
fn prog_morph_reads_b() -> Vec<u32> {
    let mut p = Vec::new();
    // ObjectFrame: t = clamp(sin(params[0].x) * 0.5 + 0.5, 0, 1)
    isa::encode(op("swizzle"), 16, &[8], &[0x00], &mut p);
    isa::encode(op("sin"), 16, &[16], &[], &mut p);
    isa::encode(op("const1"), 17, &[], &[0.5f32.to_bits()], &mut p);
    isa::encode(op("mul"), 16, &[16, 17], &[], &mut p);
    isa::encode(op("add"), 16, &[16, 17], &[], &mut p);
    // Sample: r0 = mix(a.pos, b.pos, t), r2 = mix(a.color, b.color, t)
    isa::encode(op("mix"), 18, &[0, 3, 16], &[], &mut p);
    isa::encode(op("xyz_w"), 0, &[18, 0], &[], &mut p);
    isa::encode(op("mix"), 2, &[2, 5, 16], &[], &mut p);
    p
}

/// Leaf-only hoist program (`has_obj = false, has_leaf = true, skip_b = true`).
fn prog_leaf_only() -> Vec<u32> {
    let mut p = Vec::new();
    isa::encode(op("swizzle"), 16, &[7], &[0xAA], &mut p); // ident_u
    isa::encode(op("const1"), 17, &[], &[6.0f32.to_bits()], &mut p);
    isa::encode(op("mul"), 16, &[16, 17], &[], &mut p);
    isa::encode(op("sin"), 18, &[16], &[], &mut p);
    isa::encode(op("cos"), 19, &[16], &[], &mut p);
    isa::encode(op("abs"), 18, &[18], &[], &mut p);
    isa::encode(op("abs"), 19, &[19], &[], &mut p);
    isa::encode(op("combine"), 2, &[18, 19, 18, 19], &[], &mut p);
    p
}

/// Sample-only program (`has_obj = false, has_leaf = false, skip_b = true`).
fn prog_sample_only() -> Vec<u32> {
    let mut p = Vec::new();
    isa::encode(op("abs"), 16, &[0], &[], &mut p);
    isa::encode(op("const1"), 17, &[], &[0.25f32.to_bits()], &mut p);
    isa::encode(op("mul"), 18, &[6, 17], &[], &mut p);
    isa::encode(op("abs"), 18, &[18], &[], &mut p);
    isa::encode(op("add"), 2, &[16, 18], &[], &mut p);
    p
}

/// High-magnitude `rotate` in ObjectFrame stage so FastGpu vs StrictDeterministic diverge visibly.
fn prog_staged_strict_rotate() -> Vec<u32> {
    let mut p = Vec::new();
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
    // params[0] = [1e6, 1e6, 0, 1] -> ObjectFrame hoisted rotate!
    isa::encode(op("rotate"), 19, &[8, 17, 18], &[], &mut p);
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

fn setup_scene(
    c: &GpuContext,
    prog: &[u32],
    morphing: bool,
    param0: [f32; 4],
) -> (
    SceneBuffers,
    Vec<u32>,
    GpuObject,
    u64,
    String,
    pck_core::atlas::Atlas,
) {
    let atlas = grid_atlas(6, 2);
    let mut scene = SceneBuffers::new(c).unwrap();
    let handle = scene.add_atlas(c, &atlas).unwrap();
    let (shape, pool) = isa::split_constants(prog).unwrap();
    let hash = isa::shape_hash(prog);
    let staged_body = isa::wgsl_jit_staged(&shape).unwrap();
    let words: Vec<u32> = shape.iter().chain(&pool).copied().collect();
    let base = scene.add_words(c, &words).unwrap();
    let mut heap = vec![0u32; base as usize];
    heap.extend_from_slice(&words);
    let model_a = Mat4::from_translation(Vec3::new(-0.5, -0.5, 0.0));
    let model_b = Mat4::from_translation(Vec3::new(-0.3, -0.4, 0.4));
    let mut obj = GpuObject {
        model_a: model_a.to_cols_array_2d(),
        model_b: model_b.to_cols_array_2d(),
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [0, 0, 64, 12],
        ids: [NONE, 7, base, shape.len() as u32],
        mode: [
            0,
            0,
            OBJ_UNLIT | if morphing { OBJ_MORPHING } else { 0 },
            NONE,
        ],
        ext: [base + shape.len() as u32, 0, 0, 0],
        anim: [0.35, 0.65, 1.0, 0.0],
        shade: [1.0 / 64.0, 1.0 / 64.0, 1.5, 1.0],
        bound: [0.0, 0.0, 0.0, 1.2],
        ..GpuObject::default()
    };
    obj.params[0] = param0;
    scene.set_objects(c, &[obj]).unwrap();
    scene.set_globals(c, &globals(W, H, 0));
    (scene, heap, obj, hash, staged_body, atlas)
}

#[test]
fn staged_jit_probe_matches_vm_and_cpu_reference() {
    let c = ctx();
    let cases = [
        (
            "all_three",
            prog_all_three_stages(),
            true,
            (true, true, true),
        ),
        ("morph_b", prog_morph_reads_b(), true, (true, false, false)),
        ("leaf_only", prog_leaf_only(), false, (false, true, true)),
        (
            "sample_only",
            prog_sample_only(),
            false,
            (false, false, true),
        ),
    ];
    for (name, prog, morphing, want_flags) in cases {
        let (scene, heap, obj, _hash, staged_body, atlas) =
            setup_scene(c, &prog, morphing, [0.4, 0.7, 0.2, 0.9]);
        let parsed = isa::parse_wgsl_staged(&staged_body)
            .unwrap_or_else(|| panic!("{name}: missing staged header"));
        assert_eq!(
            (parsed.has_obj, parsed.has_leaf, parsed.skip_b),
            want_flags,
            "{name}: unexpected staged flags"
        );
        let composer = ShaderComposer::with_profile(MathProfile::StrictDeterministic);
        let probe_vm = Probe::new(c, &scene, &composer).unwrap();
        let probe_jit = Probe::with_program(c, &scene, &composer, &staged_body).unwrap();
        let mut queries = Vec::new();
        for leaf in [0u32, 7, 19, 63] {
            for j in [0u32, 3, 17, 1023] {
                queries.push(GpuProbeQuery {
                    object: 0,
                    a: leaf,
                    b: j,
                    flags: 0,
                });
            }
        }
        for node in [0u32, 5, 31] {
            for k in [0u32, 1, 9] {
                queries.push(GpuProbeQuery {
                    object: 0,
                    a: node,
                    b: k,
                    flags: PROBE_ORDINAL,
                });
            }
        }
        let vm_out = probe_vm.run(c, &scene, &queries).unwrap();
        let jit_out = probe_jit.run(c, &scene, &queries).unwrap();
        assert_eq!(vm_out.len(), jit_out.len());
        let ro = RefObject {
            object: &obj,
            atlas_a: &atlas,
            atlas_b: &atlas,
            words: &heap,
        };
        for (i, ((q, vm), jit)) in queries.iter().zip(&vm_out).zip(&jit_out).enumerate() {
            assert_eq!(jit.valid, vm.valid, "{name} q{i} valid");
            for ch in 0..3 {
                assert!(
                    jit.pos[ch].to_bits().abs_diff(vm.pos[ch].to_bits()) <= 2,
                    "{name} q{i} pos[{ch}] jit={} vm={}",
                    jit.pos[ch],
                    vm.pos[ch]
                );
                assert!(
                    (jit.normal[ch] - vm.normal[ch]).abs() <= 1e-5,
                    "{name} q{i} normal[{ch}] jit={} vm={}",
                    jit.normal[ch],
                    vm.normal[ch]
                );
            }
            for ch in 0..4 {
                assert!(
                    (jit.color[ch] - vm.color[ch]).abs() <= 1e-5,
                    "{name} q{i} color[{ch}] jit={} vm={}",
                    jit.color[ch],
                    vm.color[ch]
                );
            }
            let cpu = if (q.flags & PROBE_ORDINAL) != 0 {
                eval_ordinal(&ro, q.a, q.b, 0, false).unwrap()
            } else {
                eval_address(&ro, q.a, q.b, None).unwrap()
            };
            for ch in 0..3 {
                assert!(
                    (jit.pos[ch] - cpu.pos[ch]).abs() < 1e-4,
                    "{name} q{i} pos[{ch}] gpu={} cpu={}",
                    jit.pos[ch],
                    cpu.pos[ch]
                );
                assert!(
                    (jit.color[ch] - cpu.color[ch]).abs() < 1e-4,
                    "{name} q{i} color[{ch}] gpu={} cpu={}",
                    jit.color[ch],
                    cpu.color[ch]
                );
            }
        }
    }
    assert!(c.take_device_error().is_none());
}

#[test]
fn staged_jit_raster_matches_vm_across_tiled_hashed_ordinal_and_morph_skip_b() {
    let c = ctx();
    let cfg = KernelConfig {
        width: W,
        height: H,
        work_item_capacity: 1 << 14,
        instance_capacity: 1 << 10,
        capture_capacity: 1 << 14,
        math_profile: MathProfile::StrictDeterministic,
    };
    for (name, prog, morphing) in [
        ("all_three_skip_b", prog_all_three_stages(), true),
        ("morph_reads_b", prog_morph_reads_b(), true),
        ("leaf_only", prog_leaf_only(), false),
        ("sample_only", prog_sample_only(), false),
    ] {
        let (scene, _heap, _obj, hash, staged_body, _atlas) =
            setup_scene(c, &prog, morphing, [0.3, 0.6, 0.9, 0.2]);
        let mut kernel = Kernel::new(c, &scene, cfg.clone()).unwrap();
        let post = kernel.post_chain_mut();
        assert!(post.set_enabled("edl", false));
        assert!(post.set_enabled("hole_fill", false));
        post.typed_mut::<TonemapPass>("tonemap")
            .unwrap()
            .set_mode(TonemapMode::Identity);
        kernel.add_program_blocking(hash, &staged_body).unwrap();

        let vm_group = [GroupDesc {
            blend: Blend::Opaque,
            program: Program::Vm,
        }];
        let jit_group = [GroupDesc {
            blend: Blend::Opaque,
            program: Program::Jit(hash),
        }];
        for flags in [0u32, GLOBAL_HASHED_SAMPLER, GLOBAL_ORDINAL_ITEMS] {
            for mode in [RasterMode::Fast, RasterMode::Hq] {
                let g = globals(W, H, flags);
                let fp_vm = FrameParams {
                    globals: g,
                    mode,
                    groups: &vm_group,
                    instance_count: 64,
                    progressive: false,
                    reset_accumulation: false,
                };
                let fp_jit = FrameParams {
                    groups: &jit_group,
                    ..fp_vm
                };
                kernel.render(c, &scene, &fp_vm).unwrap();
                let vm_px = kernel.read_pixels(c).unwrap();
                let vm_depth = kernel.read_resolved_depth(c).unwrap();
                assert!(
                    vm_depth.iter().any(|&d| d > 0.0),
                    "{name} flags={flags} {mode:?}: empty frame"
                );
                kernel.render(c, &scene, &fp_jit).unwrap();
                let jit_px = kernel.read_pixels(c).unwrap();
                let jit_depth = kernel.read_resolved_depth(c).unwrap();
                for (idx, (a, b)) in jit_px.iter().zip(&vm_px).enumerate() {
                    assert!(
                        a.abs_diff(*b) <= 1,
                        "{name} flags={flags} {mode:?} byte {idx}: jit={a} vm={b}"
                    );
                }
                for (idx, (a, b)) in jit_depth.iter().zip(&vm_depth).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-4,
                        "{name} flags={flags} {mode:?} depth {idx}: jit={a} vm={b}"
                    );
                }
            }
        }
    }
    assert!(c.take_device_error().is_none());
}

#[test]
fn staged_jit_math_profile_switch_fast_and_strict() {
    let c = ctx();
    let prog = prog_staged_strict_rotate();
    let (scene, _heap, _obj, hash, staged_body, _atlas) =
        setup_scene(c, &prog, false, [1.0e6, 1.0e6, 0.0, 1.0]);
    let parsed = isa::parse_wgsl_staged(&staged_body).unwrap();
    assert!(parsed.has_obj, "rotate(params[0]) must hoist to ObjHoist");

    let cfg = KernelConfig {
        width: 64,
        height: 64,
        work_item_capacity: 1 << 13,
        instance_capacity: 1 << 10,
        capture_capacity: 1 << 13,
        math_profile: MathProfile::FastGpu,
    };
    let mut kernel = Kernel::new(c, &scene, cfg).unwrap();
    let post = kernel.post_chain_mut();
    assert!(post.set_enabled("edl", false));
    assert!(post.set_enabled("hole_fill", false));
    post.typed_mut::<TonemapPass>("tonemap")
        .unwrap()
        .set_mode(TonemapMode::Identity);
    kernel.add_program_blocking(hash, &staged_body).unwrap();

    let center_red = |k: &mut Kernel, program: Program| {
        let fp = FrameParams {
            globals: globals(64, 64, 0),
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
        k.read_linear(c).unwrap()[32 * 64 + 32][0]
    };

    let fast_vm = center_red(&mut kernel, Program::Vm);
    let fast_jit = center_red(&mut kernel, Program::Jit(hash));
    assert!(
        (fast_jit - fast_vm).abs() < 1e-3,
        "FastGpu: jit={fast_jit} vm={fast_vm}"
    );

    kernel
        .set_math_profile(c, &scene, MathProfile::StrictDeterministic)
        .unwrap();
    let strict_vm = center_red(&mut kernel, Program::Vm);
    let strict_jit = center_red(&mut kernel, Program::Jit(hash));
    assert!(
        (strict_vm - 0.309).abs() < 0.02
            && (strict_jit - strict_vm).abs() < 1e-3
            && (fast_jit - strict_jit).abs() > 0.05,
        "StrictDeterministic: jit={strict_jit} vm={strict_vm} fast={fast_jit}"
    );

    kernel
        .set_math_profile(c, &scene, MathProfile::FastGpu)
        .unwrap();
    let back_fast = center_red(&mut kernel, Program::Jit(hash));
    assert!(
        (back_fast - fast_vm).abs() < 1e-3 && (back_fast - strict_vm).abs() > 0.05,
        "back to FastGpu: got={back_fast} fast_vm={fast_vm} strict={strict_vm}"
    );
    assert!(c.take_device_error().is_none());
}
