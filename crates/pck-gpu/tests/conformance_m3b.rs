//! Real-GPU conformance tests for M3b (#26 normal matrix, #27 ISA/oct parity, #28 MathProfile).

use std::sync::OnceLock;

use pck_core::abi::{GpuAtom, GpuFragment, GpuGlobals, GpuObject, GpuPrim, NONE, OBJ_MORPHING};
use pck_core::atlas::Atlas;
use pck_core::glam::{Mat3, Mat4, Vec3};
use pck_core::isa::{self, noise, trig, OpInfo};
use pck_core::math::{normal_matrix_3x4, oct_encode, pack_rgba8, Aabb};
use pck_core::reference::{eval_address, RefObject};
use pck_core::testing::triangle_atlas;
use pck_gpu::probe::Probe;
use pck_gpu::records::{GpuPointEval, GpuProbeQuery};
use pck_gpu::{
    ContextOptions, GpuContext, KernelConfig, MathProfile, SceneBuffers, ShaderComposer,
};

static CTX: OnceLock<GpuContext> = OnceLock::new();

fn ctx() -> &'static GpuContext {
    CTX.get_or_init(
        || match GpuContext::new_blocking(&ContextOptions::default()) {
            Ok(c) => c,
            Err(_) => unreachable!("GPU conformance tests require a hardware GPU adapter"),
        },
    )
}

fn tilted_atlas(n: [f32; 3]) -> Atlas {
    let ne = oct_encode(n);
    let col = pack_rgba8([200, 150, 100, 255]);
    let tri = GpuPrim {
        p0: [0.0, 0.0, 0.0],
        c0: col,
        e1: [1.0, 0.0, 0.0],
        c1: col,
        e2: [0.0, 1.0, 0.0],
        c2: col,
        n0: ne,
        n1: ne,
        n2: ne,
        flags: 0,
    };
    let proxy = GpuPrim {
        p0: [0.25, 0.25, 0.0],
        c0: col,
        e1: [0.5, 0.0, 0.0],
        c1: col,
        e2: [0.0, 0.5, 0.0],
        c2: col,
        n0: ne,
        n1: 0,
        n2: 0,
        flags: 0,
    };
    Atlas {
        prims: vec![tri, proxy],
        fragments: vec![GpuFragment {
            prim: 0,
            s0: 0.0,
            s1: 1.0,
            cdf_end: 1.0,
        }],
        atoms: vec![GpuAtom {
            center: [0.33, 0.33, 0.0],
            radius: 1.0,
            frag_start: 0,
            frag_count: 1,
            proxy_prim: 1,
            cone: NONE,
        }],
        atoms_log2: 0,
        bounds: Aabb::from_points([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        total_area: 0.5,
        content_hash: 0,
    }
}

fn op(name: &str) -> &'static OpInfo {
    match isa::op_by_name(name) {
        Some(o) => o,
        None => unreachable!("missing op"),
    }
}

fn run_op_probe(
    profile: MathProfile,
    prog: &[u32],
    sets: &[[[f32; 4]; 4]],
) -> (Vec<GpuPointEval>, Vec<GpuPointEval>) {
    let c = ctx();
    let tri = triangle_atlas();
    let mut scene = match SceneBuffers::new(c) {
        Ok(s) => s,
        Err(e) => unreachable!("scene: {e}"),
    };
    let h = match scene.add_atlas(c, &tri) {
        Ok(h) => h,
        Err(e) => unreachable!("atlas: {e}"),
    };
    let base = match scene.add_words(c, prog) {
        Ok(b) => b,
        Err(e) => unreachable!("words: {e}"),
    };
    let objs: Vec<GpuObject> = sets
        .iter()
        .map(|s| {
            let mut params = [[0.0f32; 4]; 8];
            params[..4].copy_from_slice(s);
            GpuObject {
                atlas_a: h.as_abi(),
                atlas_b: h.as_abi(),
                lod: [0, 0, 1, 2],
                ids: [NONE, 1, base, prog.len() as u32],
                params,
                ..GpuObject::default()
            }
        })
        .collect();
    let _ = scene.set_objects(c, &objs);
    scene.set_globals(c, &GpuGlobals::default());
    let qs: Vec<GpuProbeQuery> = (0..sets.len() as u32)
        .map(|i| GpuProbeQuery {
            object: i,
            a: 0,
            b: 0,
            flags: 0,
        })
        .collect();
    let composer = ShaderComposer::with_profile(profile);
    let vm_probe = match Probe::new(c, &scene, &composer) {
        Ok(p) => p,
        Err(e) => unreachable!("vm probe: {e}"),
    };
    let body = match isa::wgsl_jit(prog) {
        Ok(b) => b,
        Err(e) => unreachable!("jit body: {e}"),
    };
    let jit_probe = match Probe::with_program(c, &scene, &composer, &body) {
        Ok(p) => p,
        Err(e) => unreachable!("jit probe: {e}"),
    };
    let vm = match vm_probe.run(c, &scene, &qs) {
        Ok(v) => v,
        Err(e) => unreachable!("vm run: {e}"),
    };
    let jit = match jit_probe.run(c, &scene, &qs) {
        Ok(v) => v,
        Err(e) => unreachable!("jit run: {e}"),
    };
    (vm, jit)
}

#[test]
fn gpu_normal_matrix_non_uniform_reflection_and_singular() {
    let c = ctx();
    let local_n = Vec3::new(0.5, -0.4, 0.768_114_6).normalize();
    let atlas = tilted_atlas(local_n.to_array());
    let mut scene = match SceneBuffers::new(c) {
        Ok(s) => s,
        Err(e) => unreachable!("scene: {e}"),
    };
    let h = match scene.add_atlas(c, &atlas) {
        Ok(h) => h,
        Err(e) => unreachable!("atlas: {e}"),
    };

    let m_non_unif = Mat4::from_rotation_y(0.5) * Mat4::from_scale(Vec3::new(1.0, 10.0, 0.2));
    let m_refl = Mat4::from_rotation_z(-0.3) * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    let m_sing = Mat4::from_scale(Vec3::new(0.0, 1.0, 1.0));

    let mk = |m: Mat4| GpuObject {
        model_a: m.to_cols_array_2d(),
        model_b: m.to_cols_array_2d(),
        norm_a: normal_matrix_3x4(&m),
        norm_b: normal_matrix_3x4(&m),
        atlas_a: h.as_abi(),
        atlas_b: h.as_abi(),
        lod: [0, 0, 1, 2],
        ids: [NONE, 11, 0, 0],
        ..GpuObject::default()
    };

    let objs = [mk(m_non_unif), mk(m_refl), mk(m_sing)];
    let _ = scene.set_objects(c, &objs);
    scene.set_globals(c, &GpuGlobals::default());

    let probe = match Probe::new(c, &scene, &ShaderComposer::new()) {
        Ok(p) => p,
        Err(e) => unreachable!("probe: {e}"),
    };
    let qs = [
        GpuProbeQuery {
            object: 0,
            a: 0,
            b: 1,
            flags: 0,
        },
        GpuProbeQuery {
            object: 1,
            a: 0,
            b: 1,
            flags: 0,
        },
        GpuProbeQuery {
            object: 2,
            a: 0,
            b: 1,
            flags: 0,
        },
    ];
    let gpu = match probe.run(c, &scene, &qs) {
        Ok(v) => v,
        Err(e) => unreachable!("run: {e}"),
    };

    for (idx, g) in gpu.iter().enumerate() {
        assert_eq!(g.valid, 1);
        let ro = RefObject {
            object: &objs[idx],
            atlas_a: &atlas,
            atlas_b: &atlas,
            words: &[],
        };
        let Ok(cpu) = eval_address(&ro, 0, 1, None) else {
            unreachable!("cpu eval")
        };
        for k in 0..3 {
            assert!((g.normal[k] - cpu.normal[k]).abs() < 1e-5);
        }
    }

    let nm0 = Mat3::from_cols(
        Vec3::from_slice(&objs[0].norm_a[0][..3]),
        Vec3::from_slice(&objs[0].norm_a[1][..3]),
        Vec3::from_slice(&objs[0].norm_a[2][..3]),
    );
    let want0 = (nm0 * local_n).normalize();
    for k in 0..3 {
        assert!((gpu[0].normal[k] - want0[k]).abs() < 1e-4);
    }

    let nm1 = Mat3::from_cols(
        Vec3::from_slice(&objs[1].norm_a[0][..3]),
        Vec3::from_slice(&objs[1].norm_a[1][..3]),
        Vec3::from_slice(&objs[1].norm_a[2][..3]),
    );
    let want1 = (nm1 * local_n).normalize();
    for k in 0..3 {
        assert!((gpu[1].normal[k] - want1[k]).abs() < 1e-4);
    }

    // Morph B side uses norm_b too.
    let mut morph_obj = mk(m_non_unif);
    morph_obj.model_b = m_refl.to_cols_array_2d();
    morph_obj.norm_b = normal_matrix_3x4(&m_refl);
    morph_obj.mode[2] = OBJ_MORPHING;
    let _ = scene.set_objects(c, &[morph_obj]);
    let ro_m = RefObject {
        object: &morph_obj,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &[],
    };
    let Ok(cpu_m) = eval_address(&ro_m, 0, 1, None) else {
        unreachable!("cpu morph")
    };
    let gpu_m = match probe.run(
        c,
        &scene,
        &[GpuProbeQuery {
            object: 0,
            a: 0,
            b: 1,
            flags: 0,
        }],
    ) {
        Ok(v) => v,
        Err(e) => unreachable!("run morph: {e}"),
    };
    assert_eq!(gpu_m[0].valid, 1);
    for k in 0..3 {
        assert!((gpu_m[0].normal[k] - cpu_m.normal[k]).abs() < 1e-5);
    }
}

#[test]
fn gpu_fmod_noise_atan2_tanh_and_oct_parity_in_both_profiles() {
    let mut mod_prog = Vec::new();
    isa::encode(op("mod"), 0, &[8, 9], &[], &mut mod_prog);
    let mod_sets = [
        [[1.0e8; 4], [0.3; 4], [0.0; 4], [0.0; 4]],
        [[1.0; 4], [-1.0e-21; 4], [0.0; 4], [0.0; 4]],
        [[-1.0e8; 4], [0.3; 4], [0.0; 4], [0.0; 4]],
        [[1.0; 4], [-0.3; 4], [0.0; 4], [0.0; 4]],
    ];

    let mut noise_prog = Vec::new();
    isa::encode(op("noise3"), 0, &[8], &[], &mut noise_prog);
    let noise_sets = [
        [
            [2_147_483_648.25, -3.0e9, 2.0f32.powi(40), 0.0],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
        ],
        [[2.0e9, 0.0, 0.0, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]],
    ];

    let mut atan_prog = Vec::new();
    isa::encode(op("atan2"), 0, &[8, 9], &[], &mut atan_prog);
    let atan_sets = [[[0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]]];

    let mut tanh_prog = Vec::new();
    isa::encode(op("tanh"), 0, &[8], &[], &mut tanh_prog);
    let tanh_sets = [
        [[100.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]],
        [[-100.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]],
    ];

    for profile in [MathProfile::FastGpu, MathProfile::StrictDeterministic] {
        let (vm, jit) = run_op_probe(profile, &mod_prog, &mod_sets);
        for (i, s) in mod_sets.iter().enumerate() {
            let want = trig::fmod(s[0][0], s[1][0]);
            assert!((vm[i].pos[0] - want).abs() < 1e-6, "{profile:?} vm {i}");
            assert!((jit[i].pos[0] - want).abs() < 1e-6, "{profile:?} jit {i}");
        }

        let (nvm, njit) = run_op_probe(profile, &noise_prog, &noise_sets);
        for (i, s) in noise_sets.iter().enumerate() {
            let want = noise::value_noise([s[0][0], s[0][1], s[0][2]]);
            assert!((nvm[i].pos[0] - want).abs() < 1e-6);
            assert!((njit[i].pos[0] - want).abs() < 1e-6);
        }

        let (avm, ajit) = run_op_probe(profile, &atan_prog, &atan_sets);
        assert_eq!(avm[0].pos[0], 0.0);
        assert_eq!(ajit[0].pos[0], 0.0);

        let (tvm, tjit) = run_op_probe(profile, &tanh_prog, &tanh_sets);
        assert_eq!(tvm[0].pos[0], 1.0);
        assert_eq!(tjit[0].pos[0], 1.0);
        assert_eq!(tvm[1].pos[0], -1.0);
        assert_eq!(tjit[1].pos[0], -1.0);
    }

    // Cardinal oct_encode/oct_decode zero-bias on GPU Probe.
    let c = ctx();
    for axis in [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ] {
        let atlas = tilted_atlas(axis);
        let mut scene = match SceneBuffers::new(c) {
            Ok(s) => s,
            Err(e) => unreachable!("scene: {e}"),
        };
        let h = match scene.add_atlas(c, &atlas) {
            Ok(h) => h,
            Err(e) => unreachable!("atlas: {e}"),
        };
        let obj = GpuObject {
            atlas_a: h.as_abi(),
            atlas_b: h.as_abi(),
            lod: [0, 0, 1, 2],
            ids: [NONE, 1, 0, 0],
            ..GpuObject::default()
        };
        let _ = scene.set_objects(c, &[obj]);
        scene.set_globals(c, &GpuGlobals::default());
        let probe = match Probe::new(c, &scene, &ShaderComposer::new()) {
            Ok(p) => p,
            Err(e) => unreachable!("probe: {e}"),
        };
        let gpu = match probe.run(
            c,
            &scene,
            &[GpuProbeQuery {
                object: 0,
                a: 0,
                b: 0,
                flags: 0,
            }],
        ) {
            Ok(v) => v,
            Err(e) => unreachable!("run: {e}"),
        };
        assert_eq!(gpu[0].normal, axis);
    }
}

#[test]
fn gpu_rotate_unit_axis_edge_cases_and_strict_r3_a_01() {
    let mut rot_prog = Vec::new();
    isa::encode(op("rotate"), 0, &[8, 9, 10], &[], &mut rot_prog);
    let ang = std::f32::consts::FRAC_PI_4;
    let sets = [
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 5.0e-20, 0.0],
            [ang; 4],
            [0.0; 4],
        ],
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0e20, 0.0],
            [ang; 4],
            [0.0; 4],
        ],
        [
            [1.0e6, 1.0e6, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [ang; 4],
            [0.0; 4],
        ],
        [
            [1.0, 0.0, 0.0, 0.0],
            [f32::NAN, 0.0, 0.0, 0.0],
            [ang; 4],
            [0.0; 4],
        ],
    ];

    for profile in [MathProfile::FastGpu, MathProfile::StrictDeterministic] {
        let (vm, jit) = run_op_probe(profile, &rot_prog, &sets);
        for res in [&vm, &jit] {
            assert_eq!(res[0].valid, 1);
            assert!((res[0].pos[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
            assert!((res[0].pos[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
            assert_eq!(res[1].valid, 1);
            assert!((res[1].pos[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
            assert!((res[1].pos[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5);
            assert_eq!(res[3].valid, 0, "NaN axis must produce invalid point");
        }
        if profile == MathProfile::StrictDeterministic {
            for res in [&vm, &jit] {
                assert_eq!(res[2].valid, 1);
                assert!(
                    (res[2].pos[0] + 0.030_908_62).abs() < 1e-5,
                    "R3-A-01 failed: {:?}",
                    res[2].pos
                );
            }
        }
    }
}

#[test]
fn math_profile_defaults_and_composer_sync() {
    assert_eq!(MathProfile::default(), MathProfile::FastGpu);
    assert_eq!(KernelConfig::default().math_profile, MathProfile::FastGpu);
    let mut composer = ShaderComposer::new();
    assert_eq!(composer.math_profile(), MathProfile::FastGpu);
    composer.define("STRICT_MATH");
    assert_eq!(composer.math_profile(), MathProfile::StrictDeterministic);
    composer.undefine("STRICT_MATH");
    assert_eq!(composer.math_profile(), MathProfile::FastGpu);
}
