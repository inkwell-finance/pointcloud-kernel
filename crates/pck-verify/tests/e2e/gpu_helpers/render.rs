//! GPU rendering, accumulation, bloom border, and profiler verification helpers.
#![allow(dead_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_engine::camera::Camera;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{AssetDesc, CameraDesc, ModeDesc, ObjectDesc, RenderDesc, TonemapDesc};
use pck_gpu::profiler::FrameTiming;
use pck_gpu::ContextOptions;
use pck_io::Registry;

use crate::e2e::{
    file_asset, gpu_ctx, overfill_quad_asset, proc_asset, psnr_rgba, settle_engine, simple_object,
    single_asset_scene, test_render, TempDir,
};

pub(crate) fn fresh_progressive_frame(
    script: &str,
    cam: CameraDesc,
    seed: u32,
    step_dt: Option<f32>,
) -> Vec<[f32; 4]> {
    let mut render = test_render(96, 96, ModeDesc::Hq);
    render.progressive = true;
    render.sample_budget = Some(1024);
    render.seed = seed;
    let mut obj = simple_object("s", "a", 12);
    obj.script = Some(script.to_string());
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(proc_asset("sphere"), obj, cam, render),
        EngineOptions::default(),
    );
    if let Some(dt) = step_dt {
        eng.step(dt).unwrap();
    }
    eng.render().unwrap();
    eng.read_linear().unwrap()
}

pub(crate) fn verify_hq_high_overlap_green_no_wrap() {
    let tmp = TempDir::new("t2_f4_04");
    let ply = tmp.join("green.ply");
    Registry::with_defaults()
        .export(
            &overfill_quad_asset([0, 255, 0, 255], [0, 255, 0, 255]),
            &ply,
        )
        .unwrap();
    let mut hq_obj = simple_object("s", "a", 18);
    hq_obj.scale = [0.01, 0.01, 0.01];
    hq_obj.density = 10.0;
    hq_obj.unlit = true;
    let hq_render = RenderDesc {
        atoms_log2: 4,
        target_spp: Some(1_000_000.0),
        sample_budget: Some(100_000),
        hole_fill: false,
        coverage_aa: false,
        tonemap: TonemapDesc::Identity,
        ..test_render(17, 17, ModeDesc::Hq)
    };
    let mut eng_hq = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(file_asset(&ply), hq_obj, CameraDesc::default(), hq_render),
        EngineOptions::default(),
    );
    eng_hq.render().unwrap();
    let st = eng_hq.stats().unwrap();
    assert!(
        st.samples_issued > 65_537 && st.samples_issued < 131_072,
        "issued={}",
        st.samples_issued
    );
    let center = eng_hq.read_linear().unwrap()[8 * 17 + 8];
    assert!(
        center[1] > 0.7 && center[0] < 0.1 && center[2] < 0.1,
        "HQ >65535 overlap wrapped/corrupted: {center:?}"
    );
}

pub(crate) fn verify_static_accum_resets_all_triggers() {
    let dyn_script = "point { pos = a.pos + vec3(0.0, sin(time) * 0.2, 0.0); }";
    let mut render = test_render(96, 96, ModeDesc::Hq);
    render.progressive = true;
    render.sample_budget = Some(1024);
    let mut dyn_obj = simple_object("s", "a", 12);
    dyn_obj.script = Some(dyn_script.into());
    let mut eng_dyn = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("sphere"),
            dyn_obj,
            CameraDesc::default(),
            render.clone(),
        ),
        EngineOptions::default(),
    );
    eng_dyn.step(0.25).unwrap();
    eng_dyn.render().unwrap();
    let f0 = eng_dyn.read_linear().unwrap();
    eng_dyn.step(0.25).unwrap();
    eng_dyn.render().unwrap();
    let f1 = eng_dyn.read_linear().unwrap();
    assert!(psnr_rgba(&f0, &f1) < 60.0);
    let fresh_t =
        fresh_progressive_frame(dyn_script, CameraDesc::default(), render.seed, Some(0.5));
    assert!(
        psnr_rgba(&f1, &fresh_t) >= 48.0,
        "time-reading script failed to reset accum_frame"
    );

    let static_script = "timeline { loop { await \"never\"; } }";
    let mut st_obj = simple_object("s", "a", 12);
    st_obj.script = Some(static_script.into());
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("sphere"),
            st_obj,
            CameraDesc::default(),
            render.clone(),
        ),
        EngineOptions::default(),
    );
    for _ in 0..4 {
        eng.render().unwrap();
    }
    let new_cam = CameraDesc {
        eye: [0.5, 0.2, 3.2],
        ..CameraDesc::default()
    };
    eng.set_camera(Camera::from_desc(&new_cam));
    eng.render().unwrap();
    let post_cam = eng.read_linear().unwrap();
    let fresh_cam = fresh_progressive_frame(static_script, new_cam.clone(), render.seed, None);
    assert!(
        psnr_rgba(&post_cam, &fresh_cam) >= 48.0,
        "set_camera did not reset accum_frame"
    );

    for _ in 0..4 {
        eng.render().unwrap();
    }
    eng.set_render(RenderDesc { seed: 99, ..render }).unwrap();
    eng.render().unwrap();
    let post_seed = eng.read_linear().unwrap();
    let fresh_seed = fresh_progressive_frame(static_script, new_cam, 99, None);
    assert!(
        psnr_rgba(&post_seed, &fresh_seed) >= 48.0,
        "set_render(seed) did not reset accum_frame"
    );
}

pub(crate) fn render_srgb_pair_center_code(left: u8, right: u8) -> u8 {
    let asset = overfill_quad_asset([left, left, left, 255], [right, right, right, 255]);
    let tmp = TempDir::new("patch");
    let ply = tmp.join("patch.ply");
    Registry::with_defaults().export(&asset, &ply).unwrap();
    let mut obj = simple_object("patch", "a", 12);
    obj.unlit = true;
    let render = RenderDesc {
        width: 33,
        height: 33,
        mode: ModeDesc::Hq,
        atoms_log2: 4,
        edl: false,
        bloom: false,
        hole_fill: false,
        coverage_aa: false,
        tonemap: TonemapDesc::Identity,
        ..RenderDesc::default()
    };
    let scene = single_asset_scene(
        AssetDesc {
            path: Some(ply.to_string_lossy().into_owned()),
            ..AssetDesc::default()
        },
        obj,
        CameraDesc::default(),
        render,
    );
    let mut engine = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    engine.render().unwrap();
    let px = engine.read_pixels().unwrap();
    let mid = (16 * 33 + 16) * 4;
    px[mid]
}

pub(crate) fn assert_profiler_timings(
    timings: &[FrameTiming],
    expected_min_frames: usize,
    dropped: u64,
) {
    assert_eq!(dropped, 0, "profiler dropped {dropped} frames");
    assert!(
        timings.len() >= expected_min_frames,
        "expected >= {expected_min_frames} profiler frames, got {}",
        timings.len()
    );
    for w in timings.windows(2) {
        assert!(
            w[0].frame < w[1].frame,
            "non-monotonic profiler frame IDs: {} then {}",
            w[0].frame,
            w[1].frame
        );
    }
    for t in timings {
        assert!(t.gpu_ms.is_finite() && t.gpu_ms > 0.0, "bad gpu_ms: {t:?}");
        assert!(
            t.raster_ms.is_finite() && t.raster_ms > 0.0,
            "bad raster_ms: {t:?}"
        );
        assert!(!t.spans.is_empty(), "empty spans on frame {}", t.frame);
    }
}

pub(crate) fn verify_midgray_bloom_border(eng: &Engine, w: usize, h: usize) {
    let lin = eng.read_linear().unwrap();
    let corner_lin = lin[0][0];
    let center_lin = lin[(h / 2) * w + (w / 2)][0];
    assert!(
        center_lin > 0.1 && center_lin < 0.9,
        "mid-gray bloom must remain unclamped: center_lin={center_lin}"
    );
    assert!(
        (corner_lin - center_lin).abs() <= 0.02,
        "bloom border darkened in linear: corner={corner_lin}, center={center_lin}"
    );
    let px = eng.read_pixels().unwrap();
    let corner_srgb = px[0];
    let center_srgb = px[((h / 2) * w + (w / 2)) * 4];
    assert!(
        corner_srgb.abs_diff(center_srgb) <= 3,
        "bloom border darkened in sRGB: corner={corner_srgb}, center={center_srgb}"
    );
}

pub(crate) fn verify_profiler_and_bloom_border(batches: usize) {
    let tmp = TempDir::new("prof_bloom");
    let ply = tmp.join("quad.ply");
    Registry::with_defaults()
        .export(
            &overfill_quad_asset([128, 128, 128, 255], [128, 128, 128, 255]),
            &ply,
        )
        .unwrap();
    let mut r_heavy = test_render(64, 64, ModeDesc::Hq);
    r_heavy.atoms_log2 = 4;
    r_heavy.bloom = true;
    r_heavy.bloom_threshold = 0.0;
    r_heavy.bloom_strength = 0.5;
    r_heavy.edl = false;
    r_heavy.tonemap = TonemapDesc::Identity;
    r_heavy.sample_budget = Some(262_144);
    let mut r_light = r_heavy.clone();
    r_light.bloom = false;
    r_light.sample_budget = Some(4_096);
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            AssetDesc {
                path: Some(ply.to_string_lossy().into_owned()),
                ..AssetDesc::default()
            },
            ObjectDesc {
                unlit: true,
                ..simple_object("q", "a", 14)
            },
            CameraDesc::default(),
            r_heavy.clone(),
        ),
        EngineOptions::default(),
    );
    let (k, ctx) = eng.kernel_and_ctx();
    k.set_profiler_ring(ctx, 8);
    k.profiler().set_active(true);
    let mut timings = Vec::new();
    for _ in 0..batches {
        for i in 0..8 {
            let next = if i % 2 == 1 {
                r_heavy.clone()
            } else {
                r_light.clone()
            };
            eng.set_render(next).unwrap();
            eng.render().unwrap();
        }
        let (k, ctx) = eng.kernel_and_ctx();
        timings.extend(k.profiler().drain(ctx));
    }
    verify_midgray_bloom_border(&eng, 64, 64);
    let (k, ctx) = eng.kernel_and_ctx();
    if ctx.caps.timestamp_query {
        assert!(
            k.profiler().enabled(),
            "profiler must be enabled when adapter supports timestamp_query"
        );
        assert_profiler_timings(&timings, batches * 8, k.profiler().dropped());
    }
}
