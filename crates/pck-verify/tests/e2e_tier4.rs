//! Tier 4 E2E tests: 6 real-world multi-feature application scenarios.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod e2e;

use std::time::Instant;

use e2e::fixtures::build_lzf_pcd_bytes;
use e2e::gpu_helpers::render_single_mesh_and_check_oracle;
use e2e::{
    fibonacci_sphere_points, file_asset, gpu_ctx, non_black_pixel_count, proc_asset, psnr_rgba,
    settle_engine, simple_object, single_asset_scene, test_render, workspace_root, TempDir,
};
use pck_bake::{bake_asset, BakeOptions};
use pck_core::asset::SceneAsset;
use pck_core::traits::ImportOptions;
use pck_engine::engine::EngineOptions;
use pck_engine::scene::{CameraDesc, ExecDesc, ModeDesc, RenderDesc, SceneDesc, TonemapDesc};
use pck_gpu::ContextOptions;
use pck_io::Registry;
use pck_script::compile;
use pck_verify::suite::{v, SuiteOptions};
use pck_verify::workloads::{workload_d, workload_r};

#[test]
fn t4_01_untrusted_asset_ingestion_rejection_plus_safe_fallback_render() {
    let tmp = TempDir::new("t4_01");
    let reg = Registry::with_defaults();
    tmp.write_text("secret.mtl", "newmtl x\nKd 1 0 0\n");
    let evil_obj = tmp.write_text(
        "sub/evil.obj",
        "mtllib ../secret.mtl\nusemtl x\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    );
    let evil_gltf = tmp.write_text(
        "sub/evil.gltf",
        r#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":12,"uri":"../secret.mtl"}]}"#,
    );
    let evil_pcd = tmp.write_bytes(
        "bomb.pcd",
        &build_lzf_pcd_bytes(10, 16, u32::MAX, &[0u8; 16]),
    );
    let evil_off = tmp.write_text("huge.off", "OFF\n18446744073709551615 1 0\n0 0 0\n");

    for path in [&evil_obj, &evil_gltf, &evil_pcd, &evil_off] {
        let t0 = Instant::now();
        assert!(reg.import(path, &ImportOptions::default()).is_err());
        assert!(t0.elapsed().as_millis() < 200);
    }
    let mut dag_bomb = String::from("fn f0(x) = x + x;\n");
    for i in 1..=26 {
        dag_bomb.push_str(&format!("fn f{i}(x) = f{}(f{}(x));\n", i - 1, i - 1));
    }
    dag_bomb.push_str("point { pos = f26(a.pos); }\n");
    assert!(matches!(
        compile(&dag_bomb),
        Err(pck_script::ScriptError::Limit(_))
    ));

    let fallback = single_asset_scene(
        proc_asset("torus"),
        simple_object("safe", "a", 10),
        CameraDesc::default(),
        test_render(160, 120, ModeDesc::Fast),
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        fallback,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let px = eng.read_pixels().unwrap();
    assert!(non_black_pixel_count(&px, 10) > (160 * 120) / 20);
}

#[test]
fn t4_02_point_cloud_outward_bottom_hemisphere_turntable_with_bloom() {
    let tmp = TempDir::new("t4_02");
    let cloud = SceneAsset::single_points(fibonacci_sphere_points(2048, 1.0, false));
    let atlas = bake_asset(
        &cloud,
        &BakeOptions {
            atoms_log2: 8,
            surfel_k: 12,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    assert!(atlas.total_area < 20.0);
    let ply = tmp.join("cloud.ply");
    Registry::with_defaults().export(&cloud, &ply).unwrap();

    let mut obj = simple_object("cloud", "a", 12);
    obj.scale = [1.5, 0.8, 1.2];
    let mut render = test_render(160, 160, ModeDesc::Hq);
    render.atoms_log2 = 8;
    render.bloom = true;
    render.light_dir = [0.0, -1.0, 0.5];
    render.ambient = 0.1;

    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            file_asset(&ply),
            obj,
            CameraDesc {
                eye: [0.0, -1.5, 3.5],
                ..CameraDesc::default()
            },
            render,
        ),
        EngineOptions::default(),
    );
    let mut frames = Vec::new();
    for step in 0..4u32 {
        let ang = (step as f32 * 30.0).to_radians();
        let mut cam = *eng.camera();
        cam.eye = glam::Vec3::new(3.5 * ang.sin(), -1.5, 3.5 * ang.cos());
        eng.set_camera(cam);
        eng.render().unwrap();
        frames.push(eng.read_pixels().unwrap());
    }
    assert!(frames.iter().all(|px| non_black_pixel_count(px, 25) > 500));
}

#[test]
fn t4_03_interactive_showcase_signals_resize_and_progressive_convergence() {
    let root = workspace_root();
    let mut scene = SceneDesc::load(&root.join("scenes/showcase.toml")).unwrap();
    scene.render.width = 320;
    scene.render.height = 180;
    scene.render.progressive = true;
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );

    for _ in 0..5 {
        eng.raise_signal("beat");
        eng.frame().unwrap();
    }
    let mut resized = eng.scene().render.clone();
    resized.width = 480;
    resized.height = 270;
    let t0 = Instant::now();
    eng.set_render(resized).unwrap();
    assert!(t0.elapsed().as_secs_f64() * 1000.0 <= 5.0);
    eng.frame().unwrap();
    assert!(non_black_pixel_count(&eng.read_pixels().unwrap(), 10) > 500);
    assert!(eng.ctx().take_device_error().is_none());

    let mut static_render = test_render(160, 120, ModeDesc::Hq);
    static_render.progressive = true;
    static_render.sample_budget = Some(8192);
    let mut static_obj = simple_object("s", "a", 12);
    static_obj.script = Some("timeline { loop { await \"never\"; } }".into());
    let mut static_eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("sphere"),
            static_obj,
            CameraDesc::default(),
            static_render,
        ),
        EngineOptions::default(),
    );
    let mut frames = Vec::with_capacity(16);
    for _ in 0..16 {
        static_eng.step(1.0 / 60.0).unwrap();
        static_eng.render().unwrap();
        frames.push(static_eng.read_linear().unwrap());
    }
    let early = psnr_rgba(&frames[0], &frames[1]);
    let late = psnr_rgba(&frames[14], &frames[15]);
    assert!(
        late > early && late > 30.0,
        "unpaused static progressive failed to converge: early={early:.2}, late={late:.2}"
    );
    assert!(static_eng.ctx().take_device_error().is_none());
}

#[test]
fn t4_04_non_uniform_cad_assembly_clipping_and_fast_vram_budget() {
    let oct = Registry::with_defaults()
        .import_uri("proc:octahedron?radius=1.0", &ImportOptions::default())
        .unwrap();
    let mut obj = simple_object("cad", "a", 14);
    obj.scale = [0.2, 3.0, 1.0];
    obj.rotation = [10.0, 20.0, 0.0];
    let cam = CameraDesc {
        eye: [0.0, 0.0, 8.0],
        near: 0.5,
        far: 25.0,
        ..CameraDesc::default()
    };
    render_single_mesh_and_check_oracle(
        oct,
        obj,
        cam.clone(),
        RenderDesc {
            atoms_log2: 10,
            tonemap: TonemapDesc::Identity,
            ..test_render(768, 768, ModeDesc::Hq)
        },
        false,
        35.0,
        0.92,
    );

    let mut far_obj = simple_object("far", "a", 10);
    far_obj.position = [0.0, 0.0, -40.0];
    far_obj.two_sided = true;
    let fast_render = RenderDesc {
        width: 1920,
        height: 1080,
        mode: ModeDesc::Fast,
        atoms_log2: 8,
        edl: false,
        bloom: false,
        hole_fill: false,
        progressive: false,
        ..RenderDesc::default()
    };
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions {
            memory_budget_bytes: Some(85 << 20),
            ..ContextOptions::default()
        }),
        single_asset_scene(proc_asset("sphere"), far_obj, cam, fast_render),
        EngineOptions::default(),
    );
    eng.render().unwrap();
    assert!(eng.ctx().ledger.peak_bytes() <= 85 << 20);
    assert_eq!(eng.stats().unwrap().samples_issued, 0);
}

#[test]
fn t4_05_production_workloads_r_d_and_verify_v_quick() {
    let tmp = TempDir::new("t4_05");
    let mut r_w = workload_r(tmp.path(), 320, 180, 22).unwrap();
    r_w.scene.render.exec = ExecDesc::Jit;
    let mut eng_r = settle_engine(
        gpu_ctx(ContextOptions::default()),
        r_w.scene,
        EngineOptions::default(),
    );
    eng_r.render().unwrap();
    assert!(eng_r.stats().unwrap().samples_issued > 10_000);

    let d_w = workload_d(tmp.path(), 128, 320, 180, 5).unwrap();
    let mut eng_d = settle_engine(
        gpu_ctx(ContextOptions::default()),
        d_w.scene,
        EngineOptions::default(),
    );
    eng_d.render().unwrap();
    assert_eq!(eng_d.stats().unwrap().visible_objects, 128);

    let report = v::run(&SuiteOptions {
        width: 1920,
        height: 1080,
        quick: true,
        write_images: false,
        ..SuiteOptions::new(tmp.join("v_out"))
    })
    .unwrap();
    assert!(
        report.passed(),
        "verify V quick failed:\n{}",
        report.to_text()
    );
}

#[test]
fn t4_06_asset_pipeline_roundtrip_bake_export_reimport_render_verify() {
    let tmp = TempDir::new("t4_06");
    let reg = Registry::with_defaults();
    let orig = reg
        .import_uri(
            "proc:sphere?segments=24&rings=12",
            &ImportOptions::default(),
        )
        .unwrap();
    for ext in ["ply", "obj", "glb"] {
        let p = tmp.join(&format!("sphere.{ext}"));
        reg.export(&orig, &p).unwrap();
        let re = reg.import(&p, &ImportOptions::default()).unwrap();
        let b0 = orig.bounds();
        let b1 = re.bounds();
        for k in 0..3 {
            assert!((b0.min[k] - b1.min[k]).abs() < 1e-3);
            assert!((b0.max[k] - b1.max[k]).abs() < 1e-3);
        }
    }
    let ply = tmp.join("sphere.ply");
    let mut obj = simple_object("s", "a", 12);
    obj.script = Some("point { pos = a.pos; }".into());
    let scene = single_asset_scene(
        file_asset(&ply),
        obj,
        CameraDesc::default(),
        RenderDesc {
            atoms_log2: 10,
            tonemap: TonemapDesc::Identity,
            ..test_render(768, 768, ModeDesc::Hq)
        },
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions {
            force_no_int64: true,
            ..ContextOptions::default()
        }),
        scene,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let m = e2e::eval_against_oracle(&orig, glam::Mat4::IDENTITY, &eng, false);
    assert!(
        m.iou >= 0.96 && m.psnr_db >= 30.0,
        "roundtrip oracle metrics: {m:?}"
    );
}
