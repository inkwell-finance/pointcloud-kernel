//! Tier 2 E2E GPU tests: boundary, corner, and negative cases for F3–F8.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod e2e;

#[path = "e2e/tier2_gpu_f6_f8.rs"]
mod tier2_gpu_f6_f8;

use std::collections::BTreeMap;
use std::sync::Arc;

use e2e::fixtures::{dense_multi_frag_atlas, synthetic_atlas_with_empty_leaf};
use e2e::gpu_helpers::{
    probe_script_with_cpu_parity, render_single_mesh_and_check_oracle,
    verify_hq_high_overlap_green_no_wrap, verify_synthetic_oob_lod_clamped,
};
use e2e::{
    file_asset, gpu_ctx, non_black_pixel_count, proc_asset, psnr_rgba, settle_engine,
    simple_object, single_asset_scene, test_render, unit_cube_mesh, TempDir,
};
use pck_core::asset::SceneAsset;
use pck_core::sample::sample_leaf;
use pck_core::traits::ImportOptions;
use pck_engine::assets::{AssetSource, AssetSpec};
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::pace::FramePacer;
use pck_engine::scene::{BlendDesc, CameraDesc, ModeDesc, RenderDesc, SceneDesc, TonemapDesc};
use pck_engine::EngineError;
use pck_gpu::records::{GpuProbeQuery, PROBE_ORDINAL};
use pck_gpu::{ContextOptions, GpuError};
use pck_io::Registry;

#[test]
fn t2_f3_06_empty_point_and_size_only_morph_interpolates_at_half() {
    let tmp = TempDir::new("t2_f3_06");
    let pa = tmp.join("a.ply");
    let pb = tmp.join("b.ply");
    Registry::with_defaults()
        .export(
            &SceneAsset::single_mesh(unit_cube_mesh([255, 0, 0, 255])),
            &pa,
        )
        .unwrap();
    Registry::with_defaults()
        .export(
            &SceneAsset::single_mesh(unit_cube_mesh([0, 0, 255, 255])),
            &pb,
        )
        .unwrap();
    for script in ["", "point {}", "point { size = 2.0; }"] {
        let mut assets = BTreeMap::new();
        assets.insert("a".to_string(), file_asset(&pa));
        assets.insert("b".to_string(), file_asset(&pb));
        let mut obj = simple_object("m", "a", 10);
        obj.script = (!script.is_empty()).then(|| script.to_string());
        let scene = SceneDesc {
            assets,
            objects: vec![obj],
            render: test_render(64, 64, ModeDesc::Hq),
            ..SceneDesc::default()
        };
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            scene,
            EngineOptions::default(),
        );
        eng.set_morph("m", Some("b"), 0.0).unwrap();
        eng.render().unwrap();
        let l0 = eng.read_linear().unwrap();
        eng.set_morph("m", Some("b"), 0.5).unwrap();
        eng.render().unwrap();
        let l_mid = eng.read_linear().unwrap();
        eng.set_morph("m", Some("b"), 1.0).unwrap();
        eng.render().unwrap();
        let l1 = eng.read_linear().unwrap();
        assert!(psnr_rgba(&l0, &l_mid) < 40.0 && psnr_rgba(&l1, &l_mid) < 40.0);
    }
}

#[test]
fn t2_f4_01_oob_atoms_lod_y_ge_32_rejected_and_clamped() {
    let mut bad_obj = simple_object("o", "a", 8);
    bad_obj.level = Some(32);
    let bad_scene = single_asset_scene(
        proc_asset("octahedron"),
        bad_obj,
        CameraDesc::default(),
        test_render(64, 64, ModeDesc::Fast),
    );
    assert!(
        bad_scene.validate().is_err(),
        "level=32 must fail scene validation"
    );
    verify_synthetic_oob_lod_clamped();
}

#[test]
fn t2_f4_02_empty_leaf_fragments_guard_safe_on_cpu_and_gpu() {
    let atlas = Arc::new(synthetic_atlas_with_empty_leaf());
    assert!(sample_leaf(&atlas, 3, 0.5, 0.5).is_none());
    let mut eng = Engine::new(
        gpu_ctx(ContextOptions::default()),
        SceneDesc {
            render: RenderDesc {
                atoms_log2: 2,
                ..test_render(64, 64, ModeDesc::Hq)
            },
            ..SceneDesc::default()
        },
        EngineOptions::default(),
    )
    .unwrap();
    eng.add_asset(
        "empty_leaf",
        AssetSpec {
            source: AssetSource::Baked(atlas),
            import: Default::default(),
            bake: Default::default(),
        },
    )
    .unwrap();
    eng.add_object(simple_object("o", "empty_leaf", 8)).unwrap();
    assert!(eng.settle(20_000).unwrap());
    eng.render().unwrap();
    assert!(non_black_pixel_count(&eng.read_pixels().unwrap(), 10) > 100);
    let probed = eng
        .probe(&[
            GpuProbeQuery {
                object: 0,
                a: 3,
                b: 0,
                flags: 0,
            },
            GpuProbeQuery {
                object: 0,
                a: 0,
                b: 0,
                flags: 0,
            },
        ])
        .unwrap();
    assert_eq!(probed[0].valid, 0, "empty leaf 3 must return valid=0");
    assert_eq!(probed[1].valid, 1, "non-empty leaf 0 must return valid=1");
    assert!(eng.ctx().take_device_error().is_none());
}

#[test]
fn t2_f4_03_clip_z_behind_near_and_beyond_far_clipped() {
    let cam = CameraDesc {
        eye: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        near: 1.0,
        far: 5.0,
        ..CameraDesc::default()
    };
    for z_pos in [2.6f32, 4.0f32, -3.5f32] {
        let mut obj = simple_object("q", "a", 10);
        obj.position = [0.0, 0.0, z_pos];
        obj.scale = [0.2, 0.2, 0.2];
        obj.two_sided = true;
        let scene = single_asset_scene(
            proc_asset("octahedron"),
            obj,
            cam.clone(),
            test_render(64, 64, ModeDesc::Fast),
        );
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            scene,
            EngineOptions::default(),
        );
        eng.render().unwrap();
        let depth = eng.read_resolved_depth().unwrap();
        assert!(
            depth.iter().all(|&d| d == 0.0),
            "z={z_pos} leaked past near/far clip"
        );
    }
}

#[test]
fn t2_f4_04_high_overlap_hq_no_wrap_and_negative_alpha() {
    let mut add_obj = simple_object("neg", "a", 10);
    add_obj.blend = BlendDesc::Additive;
    add_obj.unlit = true;
    add_obj.script = Some("point { alpha = -1.0; color = vec3(1.0, 1.0, 1.0); }".into());
    let add_render = RenderDesc {
        edl: false,
        hole_fill: false,
        tonemap: TonemapDesc::Identity,
        ..test_render(32, 32, ModeDesc::Fast)
    };
    let mut eng_add = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("octahedron"),
            add_obj,
            CameraDesc::default(),
            add_render,
        ),
        EngineOptions::default(),
    );
    eng_add.render().unwrap();
    let lin_add = eng_add.read_linear().unwrap();
    assert!(
        lin_add
            .iter()
            .all(|p| p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0),
        "energy_add failed to clamp negative alpha"
    );
    verify_hq_high_overlap_green_no_wrap();
}

#[test]
fn t2_f4_05_staging_memory_ledger_budget_enforced() {
    let ctx = gpu_ctx(ContextOptions {
        memory_budget_bytes: Some(300 << 10),
        ..ContextOptions::default()
    });
    let big = ctx.create_buffer("too_big", 512 << 10, wgpu::BufferUsages::COPY_SRC);
    assert!(matches!(big, Err(GpuError::Budget { .. })));
    let src = ctx
        .create_buffer("src", 256 << 10, wgpu::BufferUsages::COPY_SRC)
        .unwrap();
    let rb = ctx.read_buffer(&src, 0, 256 << 10);
    assert!(matches!(rb, Err(GpuError::Budget { .. })));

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
        gpu_ctx(ContextOptions {
            memory_budget_bytes: Some(85 << 20),
            ..ContextOptions::default()
        }),
        single_asset_scene(
            proc_asset("octahedron"),
            simple_object("o", "a", 8),
            CameraDesc::default(),
            render,
        ),
        EngineOptions::default(),
    );
    eng.render().unwrap();
    match eng.read_pixels() {
        Ok(px) => assert_eq!(px.len(), 1920 * 1080 * 4),
        Err(EngineError::Gpu(GpuError::Budget { .. })) => {}
        Err(e) => panic!("unexpected read_pixels error under tight budget: {e:?}"),
    }
    assert!(eng.ctx().ledger.peak_bytes() <= 85 << 20);
}

#[test]
fn t2_f4_06_frame_pacer_wait_oldest_and_drain_race_safe() {
    let scene = single_asset_scene(
        proc_asset("octahedron"),
        simple_object("o", "a", 8),
        CameraDesc::default(),
        test_render(64, 64, ModeDesc::Fast),
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    let mut pacer = FramePacer::new(1);
    pacer.drain(eng.ctx()).unwrap();
    for f in 0..8u64 {
        pacer.wait_for_slot(eng.ctx()).unwrap();
        eng.render().unwrap();
        let sub = eng.last_submission().unwrap().clone();
        pacer.submitted(eng.ctx(), f, sub);
        pacer.drain(eng.ctx()).unwrap();
    }
    assert_eq!(pacer.completed().len(), 8);
}

#[test]
fn t2_f5_02_gpu_probe_q31_and_dense_4000_frag_leaf() {
    let mut obj = simple_object("s", "a", 31);
    obj.level = Some(6);
    let render = RenderDesc {
        atoms_log2: 10,
        ..test_render(64, 64, ModeDesc::Fast)
    };
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("sphere?segments=16&rings=8"),
            obj,
            CameraDesc::default(),
            render,
        ),
        EngineOptions::default(),
    );
    let evals = eng
        .probe(&[
            GpuProbeQuery {
                object: 0,
                a: 0,
                b: 0x4000_0000,
                flags: PROBE_ORDINAL,
            },
            GpuProbeQuery {
                object: 0,
                a: 0,
                b: 0x4000_0001,
                flags: PROBE_ORDINAL,
            },
            GpuProbeQuery {
                object: 0,
                a: 0,
                b: (1 << 31) - 1,
                flags: PROBE_ORDINAL,
            },
        ])
        .unwrap();
    assert!(evals.iter().all(|e| e.valid == 1));
    let dist = ((evals[0].pos[0] - evals[1].pos[0]).powi(2)
        + (evals[0].pos[1] - evals[1].pos[1]).powi(2)
        + (evals[0].pos[2] - evals[1].pos[2]).powi(2))
    .sqrt();
    assert!(
        dist > 1e-6,
        "q=31 adjacent ordinals collapsed on GPU: dist={dist}"
    );

    let atlas = Arc::new(dense_multi_frag_atlas(4000));
    let mut eng2 = Engine::new(
        gpu_ctx(ContextOptions::default()),
        SceneDesc {
            render: RenderDesc {
                atoms_log2: 1,
                ..test_render(64, 64, ModeDesc::Hq)
            },
            ..SceneDesc::default()
        },
        EngineOptions::default(),
    )
    .unwrap();
    eng2.add_asset(
        "dense",
        AssetSpec {
            source: AssetSource::Baked(atlas),
            import: Default::default(),
            bake: Default::default(),
        },
    )
    .unwrap();
    eng2.add_object(simple_object("d", "dense", 12)).unwrap();
    assert!(eng2.settle(20_000).unwrap());
    eng2.render().unwrap();
    assert!(non_black_pixel_count(&eng2.read_pixels().unwrap(), 10) > 100);
}

#[test]
fn t2_f5_04_extreme_non_uniform_and_mirrored_scale_normals() {
    let reg = Registry::with_defaults();
    let oct_half = reg
        .import_uri("proc:octahedron?radius=0.5", &ImportOptions::default())
        .unwrap();
    let oct_one = reg
        .import_uri("proc:octahedron?radius=1.0", &ImportOptions::default())
        .unwrap();
    let cases = [
        (&oct_half, [0.05, 1.0, 20.0], false, [22.0, 5.0, 12.0], 768),
        (&oct_one, [-1.0, 1.0, 1.0], true, [0.0, 0.0, 5.0], 768),
        (&oct_one, [-2.0, 0.5, 1.0], true, [0.0, 0.0, 5.0], 768),
    ];
    for (asset, scale, two_sided, eye, res) in cases {
        let mut obj = simple_object("c", "a", 14);
        obj.scale = scale;
        obj.rotation = [10.0, 20.0, 0.0];
        obj.two_sided = two_sided;
        let mut render = RenderDesc {
            atoms_log2: 10,
            tonemap: TonemapDesc::Identity,
            ..test_render(res, res, ModeDesc::Hq)
        };
        if two_sided {
            render.light_dir = [0.2, 0.2, 1.5];
        }
        render_single_mesh_and_check_oracle(
            asset.clone(),
            obj,
            CameraDesc {
                eye,
                far: 100.0,
                ..CameraDesc::default()
            },
            render,
            false,
            35.0,
            0.90,
        );
    }
}

#[test]
fn t2_f5_06_isa_undefined_corners_finite_on_gpu() {
    let src = "point {\n\
        let n = noise(vec3(2000000000.0, 0.0, 0.0));\n\
        let a = atan2(0.0, 0.0);\n\
        let t1 = tanh(100.0);\n\
        let pw = pow(-2.0, 3.0);\n\
        pos = vec3(n, a, t1) * 0.1;\n\
        color = vec3(pw, t1, a);\n\
    }";
    let evals = probe_script_with_cpu_parity(src, 4, 1e-4);
    assert!(evals[0].pos.iter().all(|v| v.is_finite()));
    assert!(
        (evals[0].pos[2] - 0.1).abs() <= 1e-4,
        "tanh(100)*0.1={}",
        evals[0].pos[2]
    );
    assert!(
        (evals[0].color[0] - 8.0).abs() <= 1e-4,
        "pow(-2,3)={}",
        evals[0].color[0]
    );
    assert!(
        (evals[0].color[1] - 1.0).abs() <= 1e-4,
        "tanh(100)={}",
        evals[0].color[1]
    );
    assert!(evals[0].color[2].is_finite());
}
