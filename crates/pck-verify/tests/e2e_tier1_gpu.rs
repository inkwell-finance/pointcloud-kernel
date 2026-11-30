//! Tier 1 E2E GPU tests: happy-path coverage for F1–F8 across Engine, Kernel, Probe, Profiler.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod e2e;

#[path = "e2e/tier1_gpu_f5_f8.rs"]
mod tier1_gpu_f5_f8;

use std::collections::BTreeMap;

use e2e::fixtures::encode_png_rgba;
use e2e::{
    file_asset, gpu_ctx, non_black_pixel_count, proc_asset, settle_engine, simple_object,
    single_asset_scene, test_render, unit_cube_mesh, workspace_root, TempDir,
};
use pck_core::asset::SceneAsset;
use pck_engine::engine::EngineOptions;
use pck_engine::pace::FramePacer;
use pck_engine::scene::{
    AdditiveDesc, BlendDesc, CameraDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc,
};
use pck_gpu::records::{GpuProbeQuery, PROBE_ORDINAL};
use pck_gpu::ContextOptions;
use pck_io::Registry;
use pck_verify::suite::{v, Compare, SuiteOptions};

#[test]
fn t1_f1_03_shipped_scenes_render_non_empty_frames() {
    let root = workspace_root();
    for rel in ["scenes/interactive.toml", "scenes/showcase.toml"] {
        let mut scene = SceneDesc::load(&root.join(rel)).unwrap();
        scene.render.width = 320;
        scene.render.height = 180;
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            scene,
            EngineOptions::default(),
        );
        eng.step(1.0 / 60.0).unwrap();
        eng.render().unwrap();
        let px = eng.read_pixels().unwrap();
        assert!(non_black_pixel_count(&px, 10) > 100, "{rel} rendered blank");
    }
}

#[test]
fn t1_f1_06_occluder_suite_passes_with_positive_eligible_pixels() {
    let tmp = TempDir::new("t1_f1_06");
    let opts = SuiteOptions {
        width: 1920,
        height: 1080,
        quick: true,
        write_images: false,
        ..SuiteOptions::new(tmp.path().to_path_buf())
    };
    let report = v::run(&opts).unwrap();
    assert!(
        report.passed(),
        "suite V quick failed:\n{}",
        report.to_text()
    );
    let has_occ = report
        .rows
        .iter()
        .any(|r| r.case.contains("occluder") && r.compare != Compare::Info);
    assert!(has_occ, "expected occluder rows in V report");
}

#[test]
fn t1_f2_01_textured_obj_mtl_renders_non_black() {
    let tmp = TempDir::new("t1_f2_01_gpu");
    let tex = encode_png_rgba(4, 4, &[240; 4 * 4 * 4]);
    tmp.write_bytes("tex.png", &tex);
    tmp.write_text("mat.mtl", "newmtl m0\nKd 1.0 1.0 1.0\nmap_Kd tex.png\n");
    let obj_path = tmp.write_text(
        "quad.obj",
        "mtllib mat.mtl\nusemtl m0\n\
         v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\n\
         vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n\
         f 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n",
    );
    let scene = single_asset_scene(
        file_asset(&obj_path),
        ObjectDesc {
            unlit: true,
            ..simple_object("q", "a", 10)
        },
        CameraDesc::default(),
        test_render(128, 128, ModeDesc::Hq),
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    assert!(non_black_pixel_count(&eng.read_pixels().unwrap(), 100) > 1000);
}

#[test]
fn t1_f3_01_script_point_eval_matches_gpu_probe() {
    let scene = single_asset_scene(
        proc_asset("sphere?segments=16&rings=8"),
        ObjectDesc {
            script: Some("fn boost(x) = x * 1.25;\npoint { pos = boost(a.pos); }".into()),
            ..simple_object("s", "a", 8)
        },
        CameraDesc::default(),
        test_render(128, 128, ModeDesc::Hq),
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let res = eng
        .probe(&[GpuProbeQuery {
            object: 0,
            a: 0,
            b: 0,
            flags: PROBE_ORDINAL,
        }])
        .unwrap();
    assert_eq!(res[0].valid, 1);
    let r = (res[0].pos[0].powi(2) + res[0].pos[1].powi(2) + res[0].pos[2].powi(2)).sqrt();
    assert!((r - 1.25).abs() < 0.05, "scaled radius={r}");
}

#[test]
fn t1_f3_04_independent_alpha_morph_renders_cleanly() {
    let tmp = TempDir::new("t1_f3_04");
    let a = SceneAsset::single_mesh(unit_cube_mesh([255, 255, 255, 255]));
    let b = SceneAsset::single_mesh(unit_cube_mesh([255, 255, 255, 64]));
    let pa = tmp.join("a.ply");
    let pb = tmp.join("b.ply");
    Registry::with_defaults().export(&a, &pa).unwrap();
    Registry::with_defaults().export(&b, &pb).unwrap();
    let mut assets = BTreeMap::new();
    assets.insert("a".to_string(), file_asset(&pa));
    assets.insert("b".to_string(), file_asset(&pb));
    let scene = SceneDesc {
        assets,
        objects: vec![ObjectDesc {
            blend: BlendDesc::Additive,
            script: Some(
                "point { pos = mix(a.pos, b.pos, t); alpha = mix(a.alpha, b.alpha, t); }".into(),
            ),
            ..simple_object("m", "a", 10)
        }],
        render: RenderDesc {
            tonemap: TonemapDesc::Identity,
            ..test_render(128, 128, ModeDesc::Hq)
        },
        ..SceneDesc::default()
    };
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    eng.set_morph("m", Some("b"), 0.0).unwrap();
    eng.render().unwrap();
    let l0: f32 = eng.read_linear().unwrap().iter().map(|p| p[0]).sum();
    eng.set_morph("m", Some("b"), 1.0).unwrap();
    eng.render().unwrap();
    let l1: f32 = eng.read_linear().unwrap().iter().map(|p| p[0]).sum();
    assert!(
        l0 > l1 * 1.5,
        "alpha morph should dim additive energy: l0={l0}, l1={l1}"
    );
}

#[test]
fn t1_f3_05_vector_math_builtins_gpu_vs_cpu_parity() {
    let script_src = "point {\n\
        let v = vec3(1.0, 2.0, 3.0);\n\
        let n = normalize(v);\n\
        let r = rotate(n, vec3(0.0, 1.0, 0.0), 0.5);\n\
        pos = r * length(v) * 0.1;\n\
        color = vec3(dot(n, r), 0.5, 0.5);\n\
    }";
    let scene = single_asset_scene(
        proc_asset("octahedron"),
        ObjectDesc {
            script: Some(script_src.into()),
            ..simple_object("v", "a", 6)
        },
        CameraDesc::default(),
        test_render(64, 64, ModeDesc::Hq),
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    let evals = eng
        .probe(&[GpuProbeQuery {
            object: 0,
            a: 0,
            b: 0,
            flags: PROBE_ORDINAL,
        }])
        .unwrap();
    assert_eq!(evals[0].valid, 1);
    let v = glam::Vec3::new(1.0, 2.0, 3.0);
    let n = v.normalize();
    let r_cpu = pck_core::isa::noise::rotate(n.to_array(), [0.0, 1.0, 0.0], 0.5);
    let want_pos = glam::Vec3::from(r_cpu) * v.length() * 0.1;
    let want_dot = n.dot(glam::Vec3::from(r_cpu));
    for i in 0..3 {
        assert!(
            (evals[0].pos[i] - want_pos[i]).abs() <= 1e-4,
            "pos[{i}]={} vs cpu={}",
            evals[0].pos[i],
            want_pos[i]
        );
    }
    assert!(
        (evals[0].color[0] - want_dot).abs() <= 1e-4,
        "dot(n,r)={}",
        evals[0].color[0]
    );
    assert!((evals[0].color[1] - 0.5).abs() <= 1e-4);
    assert!((evals[0].color[2] - 0.5).abs() <= 1e-4);
}

#[test]
fn t1_f4_01_levels_and_depth_bounds_accurate() {
    for level in [0u32, 4, 10] {
        let mut obj = simple_object("c", "a", 8);
        obj.level = Some(level);
        let scene = single_asset_scene(
            proc_asset("sphere?segments=16&rings=8"),
            obj,
            CameraDesc::default(),
            test_render(128, 128, ModeDesc::Hq),
        );
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            scene,
            EngineOptions::default(),
        );
        eng.render().unwrap();
        let depth = eng.read_resolved_depth().unwrap();
        let fg: Vec<f32> = depth.into_iter().filter(|&d| d > 0.0).collect();
        assert!(!fg.is_empty(), "level {level} empty");
        assert!(fg.iter().all(|d| (0.1..=100.0).contains(d)));
    }
}

#[test]
fn t1_f4_02_fast_and_hq_render_cleanly_without_device_errors() {
    for mode in [ModeDesc::Fast, ModeDesc::Hq] {
        let scene = single_asset_scene(
            proc_asset("torus"),
            simple_object("t", "a", 10),
            CameraDesc::default(),
            test_render(160, 120, mode),
        );
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            scene,
            EngineOptions::default(),
        );
        eng.render().unwrap();
        assert!(eng.ctx().take_device_error().is_none());
        assert!(non_black_pixel_count(&eng.read_pixels().unwrap(), 10) > 500);
    }
}

#[test]
fn t1_f4_03_no_int64_fast_color_deterministic() {
    let scene = single_asset_scene(
        proc_asset("sphere?segments=24&rings=12"),
        simple_object("s", "a", 12),
        CameraDesc::default(),
        test_render(128, 128, ModeDesc::Fast),
    );
    let ctx = gpu_ctx(ContextOptions {
        force_no_int64: true,
        ..ContextOptions::default()
    });
    let mut eng = settle_engine(ctx, scene, EngineOptions::default());
    eng.render().unwrap();
    let first = eng.read_pixels().unwrap();
    eng.render().unwrap();
    let second = eng.read_pixels().unwrap();
    assert_eq!(
        first, second,
        "force_no_int64 Fast mode must be deterministic"
    );
}

#[test]
fn t1_f4_04_additive_linear_and_canvas_accumulate_positive_energy() {
    for add in [AdditiveDesc::Linear, AdditiveDesc::Canvas] {
        let mut obj = simple_object("s", "a", 10);
        obj.blend = BlendDesc::Additive;
        obj.energy = 2.0;
        let render = RenderDesc {
            additive: add,
            ..test_render(96, 96, ModeDesc::Hq)
        };
        let scene = single_asset_scene(proc_asset("sphere"), obj, CameraDesc::default(), render);
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            scene,
            EngineOptions::default(),
        );
        eng.render().unwrap();
        let lin = eng.read_linear().unwrap();
        let max_lum = lin
            .iter()
            .map(|p| p[0] + p[1] + p[2])
            .fold(0.0f32, f32::max);
        assert!(max_lum > 0.5, "additive {add:?} max_lum={max_lum}");
    }
}

#[test]
fn t1_f4_05_memory_ledger_accounts_and_releases_readbacks() {
    let scene = single_asset_scene(
        proc_asset("octahedron"),
        simple_object("o", "a", 8),
        CameraDesc::default(),
        test_render(256, 256, ModeDesc::Fast),
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let before = eng.ctx().ledger.live_bytes();
    eng.ctx().ledger.reset_peak();
    let _px = eng.read_pixels().unwrap();
    let peak = eng.ctx().ledger.peak_bytes();
    assert!(
        peak > before,
        "staging readback must appear in MemoryLedger peak_bytes: before={before}, peak={peak}"
    );
    let _depth = eng.read_depth().unwrap();
    let after = eng.ctx().ledger.live_bytes();
    assert_eq!(
        before, after,
        "transient staging readback leaked ledger bytes"
    );
}

#[test]
fn t1_f4_06_bounded_workers_and_frame_pacer_120_frames() {
    let scene = single_asset_scene(
        proc_asset("torus"),
        simple_object("t", "a", 8),
        CameraDesc::default(),
        test_render(128, 128, ModeDesc::Fast),
    );
    let opts = EngineOptions {
        workers: 4,
        ..EngineOptions::default()
    };
    let mut eng = settle_engine(gpu_ctx(ContextOptions::default()), scene, opts);
    let mut pacer = FramePacer::new(2);
    for f in 0..120u64 {
        pacer.wait_for_slot(eng.ctx()).unwrap();
        eng.render().unwrap();
        let sub = eng.last_submission().unwrap().clone();
        pacer.submitted(eng.ctx(), f, sub);
    }
    pacer.drain(eng.ctx()).unwrap();
    assert_eq!(pacer.completed().len(), 120);
}
