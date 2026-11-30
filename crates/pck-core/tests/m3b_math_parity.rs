//! Unit/integration tests for M3b (#26 normal matrix, #27 ISA/oct parity, #28 MathProfile).

use pck_core::abi::GpuAtom;
use pck_core::abi::GpuFragment;
use pck_core::abi::{GpuObject, GpuPrim, NONE};
use pck_core::atlas::Atlas;
use pck_core::glam::{Mat3, Mat4, Vec3};
use pck_core::isa::{self, ds, noise, trig, wgsl_helpers, MathProfile};
use pck_core::math::{normal_matrix_3x4, oct_decode, oct_encode, pack_rgba8, Aabb};
use pck_core::reference::{eval_address, RefObject};

fn tilted_triangle_atlas(n: [f32; 3]) -> Atlas {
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

fn mat3_from_3x4(nm: &[[f32; 4]; 3]) -> Mat3 {
    Mat3::from_cols(
        Vec3::new(nm[0][0], nm[0][1], nm[0][2]),
        Vec3::new(nm[1][0], nm[1][1], nm[1][2]),
        Vec3::new(nm[2][0], nm[2][1], nm[2][2]),
    )
}

#[test]
fn normal_matrix_non_uniform_reflection_and_singular_fallback() {
    let m = Mat4::from_translation(Vec3::new(2.0, -3.0, 1.5))
        * Mat4::from_rotation_y(0.6)
        * Mat4::from_rotation_x(-0.4)
        * Mat4::from_scale(Vec3::new(1.0, 10.0, 0.2));
    let nm = normal_matrix_3x4(&m);
    let m3 = Mat3::from_mat4(m);
    let n3 = mat3_from_3x4(&nm);
    let prod = m3.transpose() * n3;
    for col in 0..3 {
        for row in 0..3 {
            let want = if row == col { 1.0 } else { 0.0 };
            assert!((prod.col(col)[row] - want).abs() < 1e-5);
        }
    }

    // Reflection scale [-1, 1, 1] must invert the X component of the normal (not keep +X).
    let refl = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    let rnm = normal_matrix_3x4(&refl);
    assert_eq!(rnm[0], [-1.0, 0.0, 0.0, 0.0]);
    assert_eq!(rnm[1], [0.0, 1.0, 0.0, 0.0]);
    assert_eq!(rnm[2], [0.0, 0.0, 1.0, 0.0]);

    // Singular matrix falls back cleanly to identity.
    let sing = Mat4::from_scale(Vec3::new(1.0, 0.0, 2.0));
    assert_eq!(
        normal_matrix_3x4(&sing),
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0]
        ]
    );
    let nan_m = Mat4::from_scale(Vec3::new(f32::NAN, 1.0, 1.0));
    assert_eq!(
        normal_matrix_3x4(&nan_m),
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0]
        ]
    );
}

#[test]
fn reference_to_world_uses_normal_matrix_for_non_uniform_and_reflection() {
    let local_n = Vec3::new(0.6, 0.4, 0.692_820_3).normalize();
    let atlas = tilted_triangle_atlas(local_n.to_array());

    let m = Mat4::from_rotation_z(0.5) * Mat4::from_scale(Vec3::new(1.0, 10.0, 0.2));
    let mut obj = GpuObject {
        model_a: m.to_cols_array_2d(),
        norm_a: normal_matrix_3x4(&m),
        lod: [0, 0, 1, 2],
        ids: [NONE, 7, 0, 0],
        ..GpuObject::default()
    };

    let ro = RefObject {
        object: &obj,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &[],
    };
    let Ok(ev) = eval_address(&ro, 0, 1, None) else {
        unreachable!("valid address")
    };
    let want = (mat3_from_3x4(&obj.norm_a) * local_n).normalize();
    for k in 0..3 {
        assert!(
            (ev.normal[k] - want[k]).abs() < 1e-4,
            "{:?} vs {want:?}",
            ev.normal
        );
    }

    // Verify normal remains perpendicular to transformed tangents under reflection too.
    let refl = Mat4::from_rotation_x(0.3) * Mat4::from_scale(Vec3::new(-1.0, 2.0, 0.5));
    obj.model_a = refl.to_cols_array_2d();
    obj.norm_a = normal_matrix_3x4(&refl);
    let ro_r = RefObject {
        object: &obj,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &[],
    };
    let Ok(ev_r) = eval_address(&ro_r, 0, 1, None) else {
        unreachable!("valid address")
    };
    let want_r = (mat3_from_3x4(&obj.norm_a) * local_n).normalize();
    for k in 0..3 {
        assert!((ev_r.normal[k] - want_r[k]).abs() < 1e-4);
    }
}

#[test]
fn fmod_handles_large_quotients_and_negative_tiny_divisors() {
    let r = trig::fmod(1.0e8, 0.3);
    let d64 = f64::from(0.3f32);
    let want = (1.0e8f64 - d64 * (1.0e8f64 / d64).floor()) as f32;
    assert!((r - want).abs() < 1e-6, "got {r}, want {want}");
    assert!((0.0..0.3f32).contains(&r));

    let rn = trig::fmod(-1.0e8, 0.3);
    let want_n = (-1.0e8f64 - d64 * (-1.0e8f64 / d64).floor()) as f32;
    assert!((rn - want_n).abs() < 1e-6, "got {rn}, want {want_n}");
    assert!((0.0..0.3f32).contains(&rn));

    let r_neg_tiny = trig::fmod(1.0, -1.0e-21);
    assert!(
        (-1.0e-20..=0.0).contains(&r_neg_tiny),
        "got {r_neg_tiny} out of [-1e-20, 0]"
    );

    let r_neg = trig::fmod(1.0, -0.3);
    assert!(r_neg > -0.3 && r_neg <= 0.0, "got {r_neg}");
    assert_eq!(trig::fmod(0.0, -0.3), 0.0);
    assert!(trig::fmod(f32::NAN, 1.0).is_nan());
    assert!(trig::fmod(1.0, f32::INFINITY).is_nan());
}

#[test]
fn unit_axis_handles_ftz_overflow_and_nan() {
    let tiny = ds::unit_axis([5.0e-20, 0.0, 0.0]);
    assert!((tiny[0].0 - 1.0).abs() < 1e-6);
    assert_eq!(tiny[1].0, 0.0);

    let tiny_diag = ds::unit_axis([3.0e-20, 4.0e-20, 0.0]);
    assert!((tiny_diag[0].0 - 0.6).abs() < 1e-6);
    assert!((tiny_diag[1].0 - 0.8).abs() < 1e-6);

    let huge = ds::unit_axis([1.0e20, 0.0, 0.0]);
    assert!((huge[0].0 - 1.0).abs() < 1e-6);
    assert_eq!(huge[1].0, 0.0);

    let huge_diag = ds::unit_axis([3.0e19, 4.0e19, 0.0]);
    assert!((huge_diag[0].0 - 0.6).abs() < 1e-6);
    assert!((huge_diag[1].0 - 0.8).abs() < 1e-6);

    let nan_axis = ds::unit_axis([f32::NAN, 0.0, 0.0]);
    assert!(nan_axis[0].0.is_nan() && nan_axis[1].0.is_nan() && nan_axis[2].0.is_nan());

    let inf_axis = ds::unit_axis([f32::INFINITY, 1.0, 0.0]);
    assert!(inf_axis[0].0.is_nan());

    let zero_axis = ds::unit_axis([0.0, 0.0, 0.0]);
    assert_eq!(zero_axis, [(0.0, 0.0); 3]);

    // R3-A-01 check on rotate_ds
    let r = ds::rotate_ds(
        [1.0e6, 1.0e6, 0.0],
        [0.0, 0.0, 1.0],
        std::f32::consts::FRAC_PI_4,
    );
    assert!((r[0] + 0.030_908_62).abs() < 1e-5, "{r:?}");
}

#[test]
fn noise_lattice_coord_atan2_tanh_and_oct_zero_bias() {
    assert_eq!(noise::lattice_coord(0.0), 0);
    assert_eq!(noise::lattice_coord(-3.0), (-3i32) as u32);
    assert_eq!(noise::lattice_coord(2_147_483_648.0), 0x8000_0000);
    assert_eq!(noise::lattice_coord(-2_147_483_648.0), 0x8000_0000);
    assert_eq!(noise::lattice_coord(2.0f32.powi(55)), 0);
    assert_eq!(noise::lattice_coord(f32::NAN), 0);
    assert_eq!(noise::lattice_coord(f32::INFINITY), 0);

    let v = noise::value_noise([2_147_483_648.25, -3.0e9, 2.0f32.powi(40)]);
    assert!(v.is_finite() && (-1.0..=1.0).contains(&v));
    let g = noise::noise_grad([2_147_483_648.25, -3.0e9, 1.5]);
    assert!(g.iter().all(|x| x.is_finite()));

    let atan2_op = isa::op_by_name("atan2");
    assert!(atan2_op.is_some());
    if let Some(op) = atan2_op {
        assert_eq!((op.cpu)(&[[0.0; 4]; 4], &[]), [0.0; 4]);
    }
    let tanh_op = isa::op_by_name("tanh");
    assert!(tanh_op.is_some());
    if let Some(op) = tanh_op {
        assert_eq!(
            (op.cpu)(&[[100.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]], &[]),
            [1.0; 4]
        );
        assert_eq!(
            (op.cpu)(&[[-100.0; 4], [0.0; 4], [0.0; 4], [0.0; 4]], &[]),
            [-1.0; 4]
        );
    }

    for n in [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ] {
        assert_eq!(oct_decode(oct_encode(n)), n);
    }
}

#[test]
fn math_profile_defaults_and_helper_variants() {
    assert_eq!(MathProfile::default(), MathProfile::FastGpu);
    let fast = wgsl_helpers(MathProfile::FastGpu);
    let strict = wgsl_helpers(MathProfile::StrictDeterministic);
    assert!(fast.contains("return sin(v);"));
    assert!(!fast.contains("pck_fp_zero"));
    assert!(strict.contains("pck_fp_zero"));
    assert!(strict.contains("pck_sincos_ds"));
    assert!(!strict.contains("pck_ds_inv"));
}
