//! Engine-level integration tests for M3b (#26 objects/build normal matrix, #28 MathProfile).

use pck_core::glam::{Mat3, Mat4, Vec3};
use pck_core::math::normal_matrix_3x4;
use pck_core::MathProfile;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{MathProfileDesc, RenderDesc, SceneDesc};
use pck_gpu::records::GpuProbeQuery;
use pck_gpu::{ContextOptions, GpuContext};

fn ctx() -> GpuContext {
    match GpuContext::new_blocking(&ContextOptions::default()) {
        Ok(c) => c,
        Err(_) => unreachable!("GPU conformance tests require a hardware GPU adapter"),
    }
}

#[test]
fn engine_math_profile_toml_override_and_set_render() {
    assert_eq!(RenderDesc::default().math_profile, MathProfileDesc::FastGpu);
    let toml_default = r#"
version = 1
[assets.octa]
proc = "octahedron"
[[object]]
name = "o"
source = "octa"
script = "point { pos = rotate(vec3(1000000.0, 1000000.0, 0.0), vec3(0.0, 0.0, 1.0), 0.7853981852531433); }"
[render]
width = 64
height = 64
atoms_log2 = 4
"#;
    let Ok(scene_def) = SceneDesc::from_toml_str(toml_default) else {
        unreachable!("valid default scene")
    };
    assert_eq!(scene_def.render.math_profile, MathProfileDesc::FastGpu);

    let Ok(mut eng_def) = Engine::new(ctx(), scene_def.clone(), EngineOptions::default()) else {
        unreachable!("engine default")
    };
    assert_eq!(eng_def.math_profile(), MathProfile::FastGpu);
    assert_eq!(eng_def.kernel().config().math_profile, MathProfile::FastGpu);

    // TOML opt-in to strict_deterministic.
    let toml_strict = format!("{toml_default}math_profile = \"strict_deterministic\"\n");
    let Ok(scene_strict) = SceneDesc::from_toml_str(&toml_strict) else {
        unreachable!("valid strict scene")
    };
    assert_eq!(
        scene_strict.render.math_profile,
        MathProfileDesc::StrictDeterministic
    );
    let Ok(mut eng_strict) = Engine::new(ctx(), scene_strict, EngineOptions::default()) else {
        unreachable!("engine strict")
    };
    assert_eq!(eng_strict.math_profile(), MathProfile::StrictDeterministic);
    let Ok(true) = eng_strict.settle(20_000) else {
        unreachable!("settle")
    };
    let Ok(res) = eng_strict.probe(&[GpuProbeQuery {
        object: 0,
        a: 0,
        b: 0,
        flags: 0,
    }]) else {
        unreachable!("probe")
    };
    assert_eq!(res[0].valid, 1);
    assert!(
        (res[0].pos[0] + 0.030_908_62).abs() < 1e-5,
        "R3-A-01 via TOML strict_deterministic: {:?}",
        res[0].pos
    );

    // EngineOptions::math_profile overrides default TOML.
    let opts = EngineOptions {
        math_profile: Some(MathProfile::StrictDeterministic),
        ..EngineOptions::default()
    };
    let Ok(mut eng_opt) = Engine::new(ctx(), scene_def, opts) else {
        unreachable!("engine opt")
    };
    assert_eq!(eng_opt.math_profile(), MathProfile::StrictDeterministic);
    let Ok(true) = eng_opt.settle(20_000) else {
        unreachable!("settle")
    };
    let Ok(res_opt) = eng_opt.probe(&[GpuProbeQuery {
        object: 0,
        a: 0,
        b: 0,
        flags: 0,
    }]) else {
        unreachable!("probe")
    };
    assert!((res_opt[0].pos[0] + 0.030_908_62).abs() < 1e-5);

    // Engine::set_render switches math_profile when EngineOptions did not override it.
    let mut new_render = eng_def.scene().render.clone();
    new_render.math_profile = MathProfileDesc::StrictDeterministic;
    assert!(eng_def.set_render(new_render).is_ok());
    assert_eq!(eng_def.math_profile(), MathProfile::StrictDeterministic);
    assert_eq!(
        eng_def.kernel().config().math_profile,
        MathProfile::StrictDeterministic
    );
    let Ok(true) = eng_def.settle(20_000) else {
        unreachable!("settle")
    };
    let Ok(res_sw) = eng_def.probe(&[GpuProbeQuery {
        object: 0,
        a: 0,
        b: 0,
        flags: 0,
    }]) else {
        unreachable!("probe")
    };
    assert!((res_sw[0].pos[0] + 0.030_908_62).abs() < 1e-5);
}

#[test]
fn engine_objects_build_populates_normal_matrix_under_non_uniform_and_reflection() {
    let toml = r#"
version = 1
[assets.octa]
proc = "octahedron"
[[object]]
name = "scaled"
source = "octa"
rotation = [25.0, -35.0, 15.0]
scale = [1.0, 10.0, 0.2]
[[object]]
name = "mirrored"
source = "octa"
rotation = [10.0, 20.0, -30.0]
scale = [-1.0, 1.0, 1.0]
[render]
width = 64
height = 64
atoms_log2 = 4
"#;
    let Ok(scene) = SceneDesc::from_toml_str(toml) else {
        unreachable!("valid scene")
    };
    let Ok(mut engine) = Engine::new(ctx(), scene, EngineOptions::default()) else {
        unreachable!("engine")
    };
    let Ok(true) = engine.settle(20_000) else {
        unreachable!("settle")
    };
    let Ok(pts) = engine.probe(&[
        GpuProbeQuery {
            object: 0,
            a: 0,
            b: 0,
            flags: 0,
        },
        GpuProbeQuery {
            object: 1,
            a: 0,
            b: 0,
            flags: 0,
        },
    ]) else {
        unreachable!("probe")
    };
    let objs = engine.gpu_objects();
    for (idx, p) in pts.iter().enumerate() {
        assert_eq!(p.valid, 1);
        let m = Mat4::from_cols_array_2d(&objs[idx].model_a);
        assert_eq!(objs[idx].norm_a, normal_matrix_3x4(&m));
        let m3 = Mat3::from_mat4(m);
        let n3 = Mat3::from_cols(
            Vec3::from_slice(&objs[idx].norm_a[0][..3]),
            Vec3::from_slice(&objs[idx].norm_a[1][..3]),
            Vec3::from_slice(&objs[idx].norm_a[2][..3]),
        );
        let prod = m3.transpose() * n3;
        for c in 0..3 {
            for r in 0..3 {
                let want = if r == c { 1.0 } else { 0.0 };
                assert!((prod.col(c)[r] - want).abs() < 1e-5);
            }
        }
    }
}
