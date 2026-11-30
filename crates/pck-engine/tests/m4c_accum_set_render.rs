//! Regression tests for M4c: #36 progressive accumulation stability across unpaused static
//! vs dynamic scripts, and M3 Advisory #2 (`Engine::set_render` resize + `MathProfile` switch).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::MathProfile;
use pck_engine::camera::Camera;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{
    AssetDesc, CameraDesc, ExecDesc, MathProfileDesc, ModeDesc, ObjectDesc, PostPassDesc,
    RenderDesc, SceneDesc, TonemapDesc,
};
use pck_engine::EngineError;
use pck_gpu::records::GpuProbeQuery;
use pck_gpu::{ContextOptions, GpuContext, GpuError};

const R3_A01_SCRIPT: &str =
    "point { pos = rotate(vec3(1000000.0, 1000000.0, 0.0), vec3(0.0, 0.0, 1.0), 0.7853981852531433); }";

fn new_ctx() -> GpuContext {
    GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("m4c tests require a hardware GPU adapter: {e}"))
}

fn render_desc(mode: ModeDesc) -> RenderDesc {
    RenderDesc {
        width: 96,
        height: 96,
        mode,
        atoms_log2: 4,
        progressive: true,
        tonemap: TonemapDesc::Identity,
        edl: false,
        sample_budget: Some(1024),
        ..RenderDesc::default()
    }
}

fn base_scene(render: RenderDesc, script: Option<&str>) -> SceneDesc {
    let assets = [
        (
            "a".to_string(),
            AssetDesc {
                proc: Some("sphere?segments=20&rings=10".to_string()),
                ..AssetDesc::default()
            },
        ),
        (
            "b".to_string(),
            AssetDesc {
                proc: Some("torus".to_string()),
                ..AssetDesc::default()
            },
        ),
    ]
    .into_iter()
    .collect();
    SceneDesc {
        assets,
        objects: vec![ObjectDesc {
            name: "o".to_string(),
            source: "a".to_string(),
            q: Some(12),
            fit: Some(1.0),
            script: script.map(str::to_string),
            ..ObjectDesc::default()
        }],
        render,
        ..SceneDesc::default()
    }
}

fn settled(scene: SceneDesc) -> Engine {
    let mut eng = Engine::new(new_ctx(), scene, EngineOptions::default()).unwrap();
    assert!(eng.settle(20_000).unwrap(), "engine failed to settle");
    eng
}

fn mean_l1_delta(a: &[[f32; 4]], b: &[[f32; 4]]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            f64::from((x[0] - y[0]).abs())
                + f64::from((x[1] - y[1]).abs())
                + f64::from((x[2] - y[2]).abs())
        })
        .sum();
    sum / (a.len().max(1) as f64)
}

#[test]
fn static_unpaused_progressive_increments_accum_frame_and_converges_hq_and_fast() {
    for mode in [ModeDesc::Hq, ModeDesc::Fast] {
        for (label, script) in [
            ("empty", None),
            (
                "await_never",
                Some("timeline { loop { await \"never\"; } }"),
            ),
            (
                "shadowed_let_time",
                Some("point { let time = 0.5; color = vec3(time, 0.4, 0.2); }"),
            ),
        ] {
            let mut eng = settled(base_scene(render_desc(mode), script));
            let id = eng.object_id("o").unwrap();
            let mut frames = Vec::new();
            for step_num in 1..=10u32 {
                eng.step(1.0 / 60.0).unwrap();
                eng.render().unwrap();
                assert_eq!(
                    eng.accum_frame(),
                    step_num,
                    "mode={mode:?} script={label}: accum_frame did not increment monotonically"
                );
                let st = eng.runtime().state(id).unwrap();
                assert!(
                    st.time > 0.0,
                    "mode={mode:?} script={label}: object clock should advance while unpaused"
                );
                if step_num <= 2 || step_num >= 9 {
                    frames.push((step_num, eng.read_linear().unwrap()));
                }
            }
            let early = mean_l1_delta(&frames[0].1, &frames[1].1);
            let late = mean_l1_delta(&frames[2].1, &frames[3].1);
            assert!(
                late < early,
                "mode={mode:?} script={label}: read_linear did not converge (early={early:.6}, late={late:.6})"
            );
        }
    }
}

#[test]
fn time_reading_pause_replace_morph_camera_and_move_control_accum_frame() {
    // 1. reads_time == true resets on every unpaused step, increments when paused.
    let dyn_script = "point { pos = a.pos + vec3(0.0, sin(time) * 0.1, 0.0); }";
    let mut eng = settled(base_scene(render_desc(ModeDesc::Hq), Some(dyn_script)));
    for _ in 0..4 {
        eng.step(1.0 / 60.0).unwrap();
        eng.render().unwrap();
        assert_eq!(eng.accum_frame(), 1, "unpaused time reader must reset");
    }
    eng.set_paused("o", true).unwrap();
    for expected in 2..=4u32 {
        eng.step(1.0 / 60.0).unwrap();
        eng.render().unwrap();
        assert_eq!(
            eng.accum_frame(),
            expected,
            "paused time reader accumulates"
        );
    }
    eng.set_paused("o", false).unwrap();
    eng.step(1.0 / 60.0).unwrap();
    eng.render().unwrap();
    assert_eq!(eng.accum_frame(), 1, "unpausing resumes reset");

    // 2. replace_script switching !reads_time -> reads_time -> !reads_time.
    let mut eng = settled(base_scene(render_desc(ModeDesc::Hq), None));
    for expected in 1..=3u32 {
        eng.step(1.0 / 60.0).unwrap();
        eng.render().unwrap();
        assert_eq!(eng.accum_frame(), expected);
    }
    eng.replace_script("o", dyn_script).unwrap();
    assert!(eng.settle(20_000).unwrap());
    for _ in 0..3 {
        eng.step(1.0 / 60.0).unwrap();
        eng.render().unwrap();
        assert_eq!(eng.accum_frame(), 1);
    }
    eng.replace_script("o", "").unwrap();
    assert!(eng.settle(20_000).unwrap());
    for expected in 1..=3u32 {
        eng.step(1.0 / 60.0).unwrap();
        eng.render().unwrap();
        assert_eq!(eng.accum_frame(), expected);
    }

    // 3. set_camera, move_object, and set_morph reset accum_frame on static progressive scene.
    eng.set_camera(Camera::from_desc(&CameraDesc {
        eye: [0.0, 0.2, 3.0],
        ..CameraDesc::default()
    }));
    eng.render().unwrap();
    assert_eq!(eng.accum_frame(), 1, "set_camera resets accum_frame");

    eng.step(1.0 / 60.0).unwrap();
    eng.render().unwrap();
    assert_eq!(eng.accum_frame(), 2);
    let id = eng.object_id("o").unwrap();
    assert!(eng.move_object(id, [0.1, 0.0, 0.0]));
    eng.step(1.0 / 60.0).unwrap();
    eng.render().unwrap();
    assert_eq!(eng.accum_frame(), 1, "move_object resets accum_frame");

    eng.step(1.0 / 60.0).unwrap();
    eng.render().unwrap();
    assert_eq!(eng.accum_frame(), 2);
    eng.set_morph("o", Some("b"), 0.5).unwrap();
    eng.step(1.0 / 60.0).unwrap();
    eng.render().unwrap();
    assert_eq!(eng.accum_frame(), 1, "set_morph resets accum_frame");
}

#[test]
fn set_render_resize_and_math_profile_switch_preserves_installed_and_pending_jit() {
    let mut render = RenderDesc {
        width: 64,
        height: 64,
        atoms_log2: 4,
        exec: ExecDesc::Auto,
        progressive: true,
        math_profile: MathProfileDesc::FastGpu,
        ..RenderDesc::default()
    };
    let mut eng = settled(base_scene(
        render.clone(),
        Some("point { color = vec3(0.2, 0.6, 0.9); }"),
    ));
    assert_eq!(eng.math_profile(), MathProfile::FastGpu);
    eng.step(1.0 / 60.0).unwrap();
    eng.render().unwrap();
    eng.step(1.0 / 60.0).unwrap();
    eng.render().unwrap();
    assert_eq!(eng.accum_frame(), 2);

    // Add a second object whose JIT compile is requested on the next step (pending/in-flight)
    // and immediately resize + switch MathProfile before waiting for it to settle.
    eng.add_object(ObjectDesc {
        name: "rot".to_string(),
        source: "a".to_string(),
        q: Some(8),
        fit: Some(1.0),
        script: Some(R3_A01_SCRIPT.to_string()),
        ..ObjectDesc::default()
    })
    .unwrap();
    eng.step(0.0).unwrap();

    render.width = 128;
    render.height = 96;
    render.math_profile = MathProfileDesc::StrictDeterministic;
    eng.set_render(render.clone()).unwrap();
    assert_eq!(eng.math_profile(), MathProfile::StrictDeterministic);
    assert_eq!(
        eng.kernel().config().math_profile,
        MathProfile::StrictDeterministic
    );
    assert!(eng.settle(20_000).unwrap());

    let pts = eng
        .probe(&[GpuProbeQuery {
            object: 1,
            a: 0,
            b: 0,
            flags: 0,
        }])
        .unwrap();
    assert_eq!(pts[0].valid, 1);
    assert!(
        (pts[0].pos[0] + 0.030_908_62).abs() < 1e-5,
        "pending JIT program did not compile under StrictDeterministic: {:?}",
        pts[0].pos
    );

    eng.render().unwrap();
    assert_eq!(eng.accum_frame(), 1);
    assert_eq!(eng.read_pixels().unwrap().len(), 128 * 96 * 4);

    // Invalid user post-pass WGSL with resize must roll back cleanly without resizing kernel.
    let mut bad_render = render.clone();
    bad_render.width = 160;
    bad_render.height = 120;
    bad_render.post_passes.push(PostPassDesc {
        name: "broken".to_string(),
        after: "tonemap".to_string(),
        enabled: true,
        wgsl_file: None,
        wgsl: Some("fn post_pixel(c: vec4<f32>) { nonsense }".to_string()),
    });
    let err = eng.set_render(bad_render).unwrap_err();
    assert!(matches!(err, EngineError::Gpu(GpuError::Shader { .. })));
    assert_eq!(eng.kernel().config().width, 128);
    assert_eq!(eng.kernel().config().height, 96);
    assert_eq!(eng.scene().render.width, 128);

    // Switch back StrictDeterministic -> FastGpu + resize.
    render.width = 80;
    render.height = 80;
    render.math_profile = MathProfileDesc::FastGpu;
    eng.set_render(render).unwrap();
    assert_eq!(eng.math_profile(), MathProfile::FastGpu);
    assert!(eng.settle(20_000).unwrap());
    eng.render().unwrap();
    assert_eq!(eng.accum_frame(), 1);
    assert_eq!(eng.read_pixels().unwrap().len(), 80 * 80 * 4);
}

#[test]
fn set_render_budget_oom_during_resize_rolls_back_math_profile_and_preserves_render() {
    let mut base = RenderDesc {
        width: 64,
        height: 64,
        atoms_log2: 4,
        exec: ExecDesc::Auto,
        progressive: false,
        math_profile: MathProfileDesc::FastGpu,
        ..RenderDesc::default()
    };

    // Measure steady live/peak GPU bytes for this 64x64 scene first.
    let probe_ctx = new_ctx();
    let ledger = probe_ctx.ledger.clone();
    let mut probe_eng = Engine::new(
        probe_ctx,
        base_scene(base.clone(), None),
        EngineOptions::default(),
    )
    .unwrap();
    assert!(probe_eng.settle(20_000).unwrap());
    probe_eng.render().unwrap();
    let budget = ledger.peak_bytes() + 512 * 1024;
    drop(probe_eng);

    let budgeted_ctx = GpuContext::new_blocking(&ContextOptions {
        memory_budget_bytes: Some(budget),
        ..ContextOptions::default()
    })
    .unwrap_or_else(|e| panic!("m4c tests require a hardware GPU adapter: {e}"));
    let mut eng = Engine::new(
        budgeted_ctx,
        base_scene(base.clone(), None),
        EngineOptions::default(),
    )
    .unwrap();
    assert!(eng.settle(20_000).unwrap());
    eng.render().unwrap();
    assert_eq!(eng.math_profile(), MathProfile::FastGpu);

    // Attempt to switch math_profile AND resize to 4096x4096 so resize hits Budget OOM.
    base.width = 4096;
    base.height = 4096;
    base.math_profile = MathProfileDesc::StrictDeterministic;
    let err = eng.set_render(base).unwrap_err();
    assert!(
        matches!(err, EngineError::Gpu(GpuError::Budget { .. })),
        "expected Budget error, got {err:?}"
    );
    assert_eq!(eng.math_profile(), MathProfile::FastGpu);
    assert_eq!(eng.kernel().config().math_profile, MathProfile::FastGpu);
    assert_eq!(eng.kernel().config().width, 64);
    assert_eq!(eng.kernel().config().height, 64);
    assert_eq!(eng.scene().render.width, 64);
    assert_eq!(eng.scene().render.height, 64);

    // Subsequent render() must still succeed cleanly without viewport/profile mismatch.
    eng.render().unwrap();
    assert_eq!(eng.read_pixels().unwrap().len(), 64 * 64 * 4);
}
