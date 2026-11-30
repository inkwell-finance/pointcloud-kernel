//! Tier 2 E2E GPU tests (F6–F8): HDR/sRGB, cone/far-plane/budget culling, lazy VRAM, pacing.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;
use std::time::Instant;

use crate::e2e::gpu_helpers::{
    verify_profiler_and_bloom_border, verify_static_accum_resets_all_triggers,
};
use crate::e2e::{
    file_asset, gpu_ctx, non_black_pixel_count, proc_asset, settle_engine, simple_object,
    single_asset_scene, test_render, TempDir,
};
use pck_core::asset::{MeshData, SceneAsset};
use pck_engine::engine::EngineOptions;
use pck_engine::pace::Cadence;
use pck_engine::scene::{
    BlendDesc, CameraDesc, ExecDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc,
};
use pck_gpu::ContextOptions;
use pck_io::Registry;
use pck_verify::workloads::workload_r;

#[test]
fn t2_f6_05_hdr_and_edge_srgb_values_preserve_linear_precision() {
    let tmp = TempDir::new("t2_f6_05");
    let ply = tmp.join("edge_srgb.ply");
    let quad = SceneAsset::single_mesh(MeshData {
        positions: vec![
            [-1.2, 1.5, 0.0],
            [1.2, 1.5, 0.0],
            [-1.2, -1.5, 0.0],
            [1.2, -1.5, 0.0],
        ],
        indices: vec![0, 2, 1, 1, 2, 3],
        normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
        colors: Some(vec![
            [1, 1, 1, 255],
            [254, 254, 254, 255],
            [1, 1, 1, 255],
            [254, 254, 254, 255],
        ]),
        ..MeshData::default()
    });
    Registry::with_defaults().export(&quad, &ply).unwrap();
    let mut obj = simple_object("q", "a", 12);
    obj.unlit = true;
    let render = RenderDesc {
        width: 33,
        height: 33,
        mode: ModeDesc::Hq,
        atoms_log2: 4,
        edl: false,
        hole_fill: false,
        tonemap: TonemapDesc::Identity,
        ..RenderDesc::default()
    };
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(file_asset(&ply), obj, CameraDesc::default(), render.clone()),
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let lin = eng.read_linear().unwrap();
    assert!(lin[16 * 33 + 1][0] > 0.0 && lin[16 * 33 + 31][0] > 0.9);

    let mut hdr_obj = simple_object("h", "a", 12);
    hdr_obj.blend = BlendDesc::Additive;
    hdr_obj.unlit = true;
    hdr_obj.energy = 10.0;
    let mut eng_hdr = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("octahedron"),
            hdr_obj,
            CameraDesc::default(),
            render,
        ),
        EngineOptions::default(),
    );
    eng_hdr.render().unwrap();
    let hdr_lin = eng_hdr.read_linear().unwrap();
    assert!(
        hdr_lin
            .iter()
            .any(|p| p[0] > 1.0 || p[1] > 1.0 || p[2] > 1.0),
        "HDR additive energy=10.0 did not exceed 1.0 under Identity tonemap"
    );
}

#[test]
fn t2_f7_01_cone_culling_vs_two_sided_and_active_morph() {
    let measure = |two_sided: bool, morph: bool| {
        let mut assets = BTreeMap::new();
        assets.insert("a".to_string(), proc_asset("sphere"));
        assets.insert("b".to_string(), proc_asset("octahedron"));
        let mut obj = simple_object("q", "a", 10);
        obj.two_sided = two_sided;
        obj.rotation = [0.0, 180.0, 0.0];
        if morph {
            obj.script = Some("timeline { morph \"b\" over 10.0; }".into());
        }
        let render = RenderDesc {
            sample_budget: Some(500_000),
            ..test_render(96, 96, ModeDesc::Fast)
        };
        let scene = SceneDesc {
            assets,
            objects: vec![obj],
            render,
            ..SceneDesc::default()
        };
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            scene,
            EngineOptions::default(),
        );
        eng.step(0.01).unwrap();
        assert!(eng.settle(200_000).unwrap());
        eng.step(0.05).unwrap();
        eng.render().unwrap();
        eng.stats().unwrap().samples_issued
    };
    let s1 = measure(false, false);
    let s2 = measure(true, false);
    let s3 = measure(false, true);
    assert!(s1 > 0 && s1 < s2 && s1 < s3, "s1={s1}, s2={s2}, s3={s3}");
}

#[test]
fn t2_f7_02_far_plane_culling_in_budget_two_sided() {
    let mut obj = simple_object("s", "a", 10);
    obj.two_sided = true;
    obj.position = [0.0, 0.0, -120.0];
    let cam = CameraDesc {
        far: 50.0,
        ..CameraDesc::default()
    };
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("sphere"),
            obj,
            cam,
            test_render(64, 64, ModeDesc::Fast),
        ),
        EngineOptions::default(),
    );
    eng.render().unwrap();
    assert_eq!(eng.stats().unwrap().samples_issued, 0);
}

#[test]
fn t2_f7_03_k1000_unscripted_and_scripted_render_zero_missing() {
    for scripted in [false, true] {
        let mut assets = BTreeMap::new();
        assets.insert("a".to_string(), proc_asset("octahedron"));
        let objects: Vec<ObjectDesc> = (0..1000u32)
            .map(|i| {
                let x = (i % 40) as f32 * 0.12 - 2.34;
                let y = (i / 40) as f32 * 0.12 - 1.44;
                let mut o = simple_object(&format!("o{i}"), "a", 6);
                o.position = [x, y, 0.0];
                o.scale = [0.04; 3];
                if scripted {
                    o.script = Some("point { pos = a.pos; }".into());
                }
                o
            })
            .collect();
        let scene = SceneDesc {
            assets,
            objects,
            camera: CameraDesc {
                eye: [0.0, 0.0, 7.0],
                ..CameraDesc::default()
            },
            render: RenderDesc {
                atoms_log2: 4,
                ..test_render(320, 180, ModeDesc::Fast)
            },
            ..SceneDesc::default()
        };
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            scene,
            EngineOptions::default(),
        );
        eng.render().unwrap();
        assert_eq!(eng.stats().unwrap().visible_objects, 1000);
    }
}

#[test]
fn t2_f7_04_budget_overflow_guard_and_small_node_packing() {
    let mut render = test_render(128, 128, ModeDesc::Fast);
    render.atoms_log2 = 4;
    render.work_item_capacity = Some(8);
    render.sample_budget = Some(1_000_000);
    let mut obj = simple_object("s", "a", 12);
    obj.level = Some(0);
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("sphere?segments=32&rings=16"),
            obj,
            CameraDesc::default(),
            render,
        ),
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let st = eng.stats().unwrap();
    assert!(st.frame.overflow > 0, "expected forced overflow > 0");
    let guard = eng.kernel().work_guard_words(eng.ctx()).unwrap();
    assert!(guard.iter().all(|&w| w == guard[0]), "work guard corrupted");
}

#[test]
fn t2_f7_05_vm_exec_workload_r_passes_validity() {
    let tmp = TempDir::new("t2_f7_05");
    let mut w = workload_r(tmp.path(), 320, 180, 18).unwrap();
    w.scene.render.exec = ExecDesc::Vm;
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        w.scene,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    assert!(eng.stats().unwrap().samples_issued > 1000);
}

#[test]
fn t2_f8_01_lazy_vram_and_dynamic_enable_bloom_progressive() {
    let render = RenderDesc {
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
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("octahedron"),
            simple_object("o", "a", 8),
            CameraDesc::default(),
            render.clone(),
        ),
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let idle_peak = eng.ctx().ledger.peak_bytes();
    assert!(
        idle_peak <= 85 << 20,
        "idle 1080p peak={} > 85 MiB",
        idle_peak >> 20
    );
    let mut enabled = render;
    enabled.bloom = true;
    enabled.progressive = true;
    eng.set_render(enabled).unwrap();
    eng.render().unwrap();
    assert!(non_black_pixel_count(&eng.read_pixels().unwrap(), 10) > 100);
}

#[test]
fn t2_f8_02_repeated_rapid_resizes_1x1_and_4k_within_5ms() {
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("octahedron"),
            simple_object("o", "a", 8),
            CameraDesc::default(),
            test_render(640, 360, ModeDesc::Fast),
        ),
        EngineOptions::default(),
    );
    for (w, h) in [(1, 1), (3840, 2160), (64, 36), (640, 360)] {
        let mut r = eng.scene().render.clone();
        r.width = w;
        r.height = h;
        let t0 = Instant::now();
        eng.set_render(r).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(ms <= 5.0, "resize {w}x{h} took {ms:.2}ms > 5.0ms");
    }
    eng.render().unwrap();
    assert_eq!(eng.read_pixels().unwrap().len(), 640 * 360 * 4);
}

#[test]
fn t2_f8_03_static_accum_resets_on_camera_seed_and_time_reader() {
    verify_static_accum_resets_all_triggers();
}

#[test]
fn t2_f8_04_cadence_max_fps_0_vs_250_vs_60() {
    let mut fast = Cadence::new(0.0);
    let t0 = Instant::now();
    for _ in 0..10 {
        fast.wait();
    }
    assert!(t0.elapsed().as_millis() < 20, "max_fps=0 should not sleep");
    let mut c250 = Cadence::new(250.0);
    c250.wait();
    let t250 = Instant::now();
    for _ in 0..10 {
        c250.wait();
    }
    let avg250 = t250.elapsed().as_secs_f64() * 1000.0 / 10.0;
    assert!((2.5..=6.5).contains(&avg250), "250fps avg={avg250:.2}ms");
    let mut c60 = Cadence::new(60.0);
    c60.wait();
    let t1 = Instant::now();
    c60.wait();
    let dt = t1.elapsed().as_secs_f64() * 1000.0;
    assert!((12.0..=25.0).contains(&dt), "60fps interval={dt:.2}ms");
}

#[test]
fn t2_f8_05_profiler_ring_wrap_24_frames_and_white_bloom_border() {
    verify_profiler_and_bloom_border(3);
}
