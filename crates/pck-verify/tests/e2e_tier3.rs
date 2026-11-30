//! Tier 3 E2E tests: 12 cross-feature pairwise interaction tests across F1–F8.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod e2e;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use e2e::fixtures::{encode_png_rgba, synthetic_atlas_with_empty_leaf};
use e2e::gpu_helpers::{assert_profiler_timings, render_single_mesh_and_check_oracle};
use e2e::{
    eval_against_oracle, fibonacci_sphere_points, file_asset, gpu_ctx, non_black_pixel_count,
    proc_asset, psnr_rgba, settle_engine, simple_object, single_asset_scene, test_render,
    workspace_root, TempDir,
};
use pck_core::asset::{Geometry, MeshData, Node, SceneAsset};
use pck_core::traits::ImportOptions;
use pck_engine::assets::{AssetSource, AssetSpec};
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{CameraDesc, ExecDesc, ModeDesc, RenderDesc, SceneDesc, TonemapDesc};
use pck_gpu::records::{GpuProbeQuery, PROBE_ORDINAL};
use pck_gpu::{ContextOptions, GpuError};
use pck_io::Registry;
use pck_verify::verify::srgb_patch_code;
use pck_verify::workloads::{workload_d, workload_v, VCase};

#[test]
fn t3_01_textured_gltf_and_obj_bake_render_oracle_parity() {
    let tmp = TempDir::new("t3_01");
    let reg = Registry::with_defaults();

    // Part A: Textured GLB (embedded PNG + UVs + material) via workload_v
    let w = workload_v(tmp.path(), VCase::TexturedCube, 17.0, 512, 512).unwrap();
    let re_glb = reg.import(&w.files[0], &ImportOptions::default()).unwrap();
    assert!(!re_glb.textures.is_empty(), "GLB lost embedded texture");
    let mut eng_glb = settle_engine(
        gpu_ctx(ContextOptions::default()),
        w.scene,
        EngineOptions::default(),
    );
    eng_glb.render().unwrap();
    let m_glb = eval_against_oracle(&re_glb, glam::Mat4::IDENTITY, &eng_glb, false);
    assert!(
        m_glb.g_pixels > 100 && m_glb.iou >= 0.95 && m_glb.psnr_db >= 28.0,
        "textured GLB oracle parity failed: g={}, iou={}, psnr={}",
        m_glb.g_pixels,
        m_glb.iou,
        m_glb.psnr_db
    );

    // Part B: Textured OBJ + MTL + PNG
    let tex = encode_png_rgba(
        2,
        2,
        &[
            40, 200, 80, 255, 220, 90, 40, 255, 220, 90, 40, 255, 40, 200, 80, 255,
        ],
    );
    tmp.write_bytes("albedo.png", &tex);
    tmp.write_text("mat.mtl", "newmtl m0\nKd 1.0 1.0 1.0\nmap_Kd albedo.png\n");
    let obj_path = tmp.write_text(
        "quad.obj",
        "mtllib mat.mtl\nusemtl m0\n\
         v -0.8 -0.8 0\nv 0.8 -0.8 0\nv 0.8 0.8 0\nv -0.8 0.8 0\n\
         vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n\
         f 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n",
    );
    let re_obj = reg.import(&obj_path, &ImportOptions::default()).unwrap();
    assert!(!re_obj.textures.is_empty(), "OBJ lost map_Kd texture");
    let obj_render = RenderDesc {
        atoms_log2: 10,
        tonemap: TonemapDesc::Identity,
        ..test_render(512, 512, ModeDesc::Hq)
    };
    let mut eng_obj = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            file_asset(&obj_path),
            simple_object("q", "a", 13),
            CameraDesc::default(),
            obj_render,
        ),
        EngineOptions::default(),
    );
    eng_obj.render().unwrap();
    let m_obj = eval_against_oracle(&re_obj, glam::Mat4::IDENTITY, &eng_obj, false);
    assert!(
        m_obj.g_pixels > 100 && m_obj.iou >= 0.95 && m_obj.psnr_db >= 28.0,
        "textured OBJ oracle parity failed: g={}, iou={}, psnr={}",
        m_obj.g_pixels,
        m_obj.iou,
        m_obj.psnr_db
    );
}

#[test]
fn t3_02_ply_mirrored_roundtrip_plus_non_uniform_scale_normals() {
    let tmp = TempDir::new("t3_02");
    let ply = tmp.join("oct.ply");
    let reg = Registry::with_defaults();
    let mut oct = reg
        .import_uri("proc:octahedron?radius=1.0", &ImportOptions::default())
        .unwrap();
    oct.nodes = vec![Node {
        name: "mirrored".into(),
        local: glam::Mat4::from_scale(glam::Vec3::new(-1.0, 1.0, 1.0)),
        geometry: vec![Geometry::Mesh(0)],
        ..Node::default()
    }];
    reg.export(&oct, &ply).unwrap();
    let re = reg.import(&ply, &ImportOptions::default()).unwrap();
    let mut obj = simple_object("c", "a", 14);
    obj.scale = [-2.0, 0.5, 1.0];
    obj.two_sided = true;
    render_single_mesh_and_check_oracle(
        re,
        obj,
        CameraDesc {
            eye: [0.0, 0.0, 5.0],
            ..CameraDesc::default()
        },
        RenderDesc {
            atoms_log2: 10,
            light_dir: [0.2, 0.2, 1.5],
            tonemap: TonemapDesc::Identity,
            ..test_render(768, 768, ModeDesc::Hq)
        },
        false,
        35.0,
        0.94,
    );
}

#[test]
fn t3_03_scripted_rotate_and_fmod_vm_vs_jit_parity() {
    let src = "point {\n\
        let r = rotate(vec3(1000000.0, 1000000.0, 0.0), vec3(0.0, 0.0, 1.0), 0.7853982);\n\
        let m = mod(100000000.0, 0.3);\n\
        pos = vec3(r.x, m, a.pos.z) * 0.25;\n\
    }";
    let run = |exec: ExecDesc| {
        let mut obj = simple_object("p", "a", 8);
        obj.script = Some(src.into());
        let mut render = test_render(64, 64, ModeDesc::Hq);
        render.exec = exec;
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            single_asset_scene(proc_asset("octahedron"), obj, CameraDesc::default(), render),
            EngineOptions::default(),
        );
        eng.probe(&[GpuProbeQuery {
            object: 0,
            a: 0,
            b: 0,
            flags: PROBE_ORDINAL,
        }])
        .unwrap()[0]
    };
    let vm = run(ExecDesc::Vm);
    let jit = run(ExecDesc::Jit);
    assert_eq!(vm.valid, 1);
    assert_eq!(jit.valid, 1);
    for i in 0..3 {
        assert!((vm.pos[i] - jit.pos[i]).abs() <= 1e-4, "vm vs jit pos[{i}]");
    }
}

#[test]
fn t3_04_scripted_load_and_morph_mesh_to_outward_point_cloud() {
    let tmp = TempDir::new("t3_04");
    let pa = tmp.join("sphere.ply");
    let pb = tmp.join("cloud.ply");
    let reg = Registry::with_defaults();
    let mesh = reg
        .import_uri("proc:sphere?segments=16&rings=8", &ImportOptions::default())
        .unwrap();
    reg.export(&mesh, &pa).unwrap();
    reg.export(
        &SceneAsset::single_points(fibonacci_sphere_points(512, 1.0, false)),
        &pb,
    )
    .unwrap();
    let mut assets = BTreeMap::new();
    assets.insert("a".to_string(), file_asset(&pa));
    assets.insert("b".to_string(), file_asset(&pb));
    let mut obj = simple_object("m", "a", 10);
    obj.script = Some("timeline { await \"go\"; load \"b\"; morph \"b\" over 0.2; }".into());
    let scene = SceneDesc {
        assets,
        objects: vec![obj],
        render: RenderDesc {
            atoms_log2: 8,
            ..test_render(128, 128, ModeDesc::Hq)
        },
        ..SceneDesc::default()
    };
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    eng.raise_signal("go");
    for _ in 0..60 {
        eng.step(1.0 / 60.0).unwrap();
    }
    assert!(eng.settle(50_000).unwrap());
    eng.render().unwrap();
    assert!(non_black_pixel_count(&eng.read_pixels().unwrap(), 10) > 500);
}

#[test]
fn t3_05_time_free_vs_time_reading_script_under_progressive() {
    let run = |script: &str| {
        let mut obj = simple_object("s", "a", 12);
        obj.script = Some(script.into());
        let mut render = test_render(96, 96, ModeDesc::Hq);
        render.progressive = true;
        render.sample_budget = Some(4096);
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            single_asset_scene(proc_asset("sphere"), obj, CameraDesc::default(), render),
            EngineOptions::default(),
        );
        for _ in 0..15 {
            eng.step(0.05).unwrap();
            eng.render().unwrap();
        }
        let f15 = eng.read_linear().unwrap();
        eng.step(0.05).unwrap();
        eng.render().unwrap();
        let f16 = eng.read_linear().unwrap();
        psnr_rgba(&f15, &f16)
    };
    let p_static = run("timeline { loop { await \"never\"; } }");
    let p_dyn = run("point { pos = a.pos + vec3(0.0, sin(time) * 0.2, 0.0); }");
    assert!(
        p_static.is_finite() && p_dyn.is_finite() && p_static > p_dyn + 3.0,
        "expected static accum ({p_static:.2}) > dynamic ({p_dyn:.2}) + 3.0"
    );
}

#[test]
fn t3_06_owen_q31_no_int64_fast_color_with_empty_leaf_guard() {
    let atlas = Arc::new(synthetic_atlas_with_empty_leaf());
    let mut eng = Engine::new(
        gpu_ctx(ContextOptions {
            force_no_int64: true,
            ..ContextOptions::default()
        }),
        SceneDesc {
            render: RenderDesc {
                atoms_log2: 2,
                ..test_render(96, 96, ModeDesc::Fast)
            },
            ..SceneDesc::default()
        },
        EngineOptions::default(),
    )
    .unwrap();
    eng.add_asset(
        "e",
        AssetSpec {
            source: AssetSource::Baked(atlas),
            import: Default::default(),
            bake: Default::default(),
        },
    )
    .unwrap();
    eng.add_object(simple_object("o", "e", 31)).unwrap();
    assert!(eng.settle(20_000).unwrap());
    eng.render().unwrap();
    let first = eng.read_pixels().unwrap();
    eng.render().unwrap();
    let second = eng.read_pixels().unwrap();
    assert_eq!(first, second);
    assert!(non_black_pixel_count(&first, 10) > 100);
}

#[test]
fn t3_07_near_far_clipping_plus_cone_culling_multi_object() {
    let mut assets = BTreeMap::new();
    assets.insert("s".to_string(), proc_asset("sphere"));
    let mut objects = Vec::new();
    for i in 0..16u32 {
        let mut o = simple_object(&format!("o{i}"), "s", 8);
        o.position = [
            (i % 4) as f32 - 1.5,
            (i / 4) as f32 - 1.5,
            if i < 8 { 0.0 } else { -80.0 },
        ];
        o.scale = [0.35; 3];
        o.two_sided = i % 2 == 0;
        objects.push(o);
    }
    let mut render = test_render(160, 120, ModeDesc::Fast);
    render.sample_budget = Some(500_000);
    let scene = SceneDesc {
        assets,
        objects,
        camera: CameraDesc {
            eye: [0.0, 0.0, 5.0],
            far: 30.0,
            ..CameraDesc::default()
        },
        render,
        ..SceneDesc::default()
    };
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let cap = eng.capture().unwrap();
    assert!(
        cap.iter().all(|r| r.object < 8),
        "beyond-far objects leaked into capture"
    );
    let hit_objs: BTreeSet<u32> = cap.iter().map(|r| r.object).collect();
    assert_eq!(hit_objs.len(), 8, "all 8 in-frustum objects should hit");
    let single_hits = cap.iter().filter(|r| r.object % 2 == 1).count();
    let two_hits = cap.iter().filter(|r| r.object % 2 == 0).count();
    assert!(
        single_hits > 0 && single_hits < two_hits,
        "expected cone culling single_hits={single_hits} < two_hits={two_hits}"
    );
    let depth = eng.read_depth().unwrap();
    assert!(depth.iter().filter(|&&d| d > 0.0).all(|&d| d <= 30.0));
}

#[test]
fn t3_08_high_q_sweep_10_to_31_fast_early_z_consistency() {
    let mut vis = Vec::new();
    let mut ref_q22 = None;
    for q in [22u32, 10, 15, 25, 28, 31] {
        let mut obj = simple_object("s", "a", q);
        obj.level = Some(6);
        let render = RenderDesc {
            atoms_log2: 10,
            ..test_render(128, 128, ModeDesc::Fast)
        };
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            single_asset_scene(proc_asset("sphere"), obj, CameraDesc::default(), render),
            EngineOptions::default(),
        );
        eng.render().unwrap();
        vis.push(eng.stats().unwrap().frame.visible);
        let lin = eng.read_linear().unwrap();
        if q == 22 {
            ref_q22 = Some(lin);
        } else if q >= 25 {
            let p = psnr_rgba(ref_q22.as_ref().unwrap(), &lin);
            assert!(p >= 25.0, "q={q} diverged from q=22: psnr={p:.2} dB");
        }
    }
    assert!(vis.iter().all(|&v| v > 100));
}

#[test]
fn t3_09_linear_rgb9e5_plus_unscripted_fast_path_srgb_accuracy() {
    let tmp = TempDir::new("t3_09");
    let mid_code = srgb_patch_code(0.5);
    let make_quad = |half: f32, left: [u8; 4], right: [u8; 4]| {
        SceneAsset::single_mesh(MeshData {
            positions: vec![
                [-half, half, 0.0],
                [half, half, 0.0],
                [-half, -half, 0.0],
                [half, -half, 0.0],
            ],
            indices: vec![0, 2, 1, 1, 2, 3],
            normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
            colors: Some(vec![left, right, left, right]),
            ..MeshData::default()
        })
    };
    let fast_ply = tmp.join("fast_mid.ply");
    let c_mid = [mid_code, mid_code, mid_code, 255];
    Registry::with_defaults()
        .export(&make_quad(1.2, c_mid, c_mid), &fast_ply)
        .unwrap();
    let mut obj = simple_object("q", "a", 12);
    obj.unlit = true;
    let fast_render = RenderDesc {
        width: 33,
        height: 33,
        mode: ModeDesc::Fast,
        atoms_log2: 4,
        edl: false,
        hole_fill: false,
        sample_budget: Some(32_768),
        tonemap: TonemapDesc::Identity,
        ..RenderDesc::default()
    };
    let mut eng_fast = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            file_asset(&fast_ply),
            obj.clone(),
            CameraDesc::default(),
            fast_render,
        ),
        EngineOptions::default(),
    );
    eng_fast.render().unwrap();
    let px_fast = eng_fast.read_pixels().unwrap();
    let mid = (16 * 33 + 16) * 4;
    assert!(px_fast[mid].abs_diff(mid_code) <= 2);

    let hq_ply = tmp.join("hq_mix.ply");
    Registry::with_defaults()
        .export(
            &make_quad(1.5, [0, 0, 0, 255], [255, 255, 255, 255]),
            &hq_ply,
        )
        .unwrap();
    let hq_render = RenderDesc {
        width: 33,
        height: 33,
        mode: ModeDesc::Hq,
        atoms_log2: 4,
        edl: false,
        hole_fill: false,
        coverage_aa: false,
        sample_budget: Some(32_768),
        tonemap: TonemapDesc::Identity,
        ..RenderDesc::default()
    };
    let mut eng_hq = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(file_asset(&hq_ply), obj, CameraDesc::default(), hq_render),
        EngineOptions::default(),
    );
    eng_hq.render().unwrap();
    let px_hq = eng_hq.read_pixels().unwrap();
    assert!(px_hq[mid].abs_diff(mid_code) <= 2);
}

#[test]
fn t3_10_tight_budget_plus_lazy_targets_and_readback() {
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
            memory_budget_bytes: Some(128 << 20),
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
    let px = eng.read_pixels().unwrap();
    assert_eq!(px.len(), 1920 * 1080 * 4);
    let tight = gpu_ctx(ContextOptions {
        memory_budget_bytes: Some(1 << 20),
        ..ContextOptions::default()
    });
    assert!(matches!(
        Engine::new(tight, SceneDesc::default(), EngineOptions::default()),
        Err(pck_engine::EngineError::Gpu(GpuError::Budget { .. }))
    ));
}

#[test]
fn t3_11_resize_while_streaming_k1000_scripted_objects_and_profiler() {
    let tmp = TempDir::new("t3_11");
    let w = workload_d(tmp.path(), 64, 320, 180, 5).unwrap();
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        w.scene,
        EngineOptions::default(),
    );
    let (k, ctx) = eng.kernel_and_ctx();
    k.set_profiler_ring(ctx, 8);
    k.profiler().set_active(true);
    let base = eng.scene().render.clone();
    for i in 0..5 {
        let mut r_i = base.clone();
        r_i.bloom = i % 2 == 0;
        r_i.sample_budget = if i % 2 == 0 {
            base.sample_budget
        } else {
            Some(4_096)
        };
        eng.set_render(r_i).unwrap();
        eng.frame().unwrap();
    }
    let (k, ctx) = eng.kernel_and_ctx();
    let mut timings = k.profiler().drain(ctx);
    let mut r = base.clone();
    r.width = 640;
    r.height = 360;
    let t0 = Instant::now();
    eng.set_render(r.clone()).unwrap();
    assert!(t0.elapsed().as_secs_f64() * 1000.0 <= 5.0);
    for i in 0..5 {
        let mut r_i = r.clone();
        r_i.bloom = i % 2 == 0;
        r_i.sample_budget = if i % 2 == 0 {
            r.sample_budget
        } else {
            Some(4_096)
        };
        eng.set_render(r_i).unwrap();
        eng.frame().unwrap();
    }
    let hit: BTreeSet<u32> = eng.capture().unwrap().iter().map(|c| c.object).collect();
    assert_eq!(hit.len(), 64);
    let (k, ctx) = eng.kernel_and_ctx();
    timings.extend(k.profiler().drain(ctx));
    let (enabled, dropped, has_ts) = {
        let (k, ctx) = eng.kernel_and_ctx();
        (
            k.profiler().enabled(),
            k.profiler().dropped(),
            ctx.caps.timestamp_query,
        )
    };
    if has_ts {
        assert!(enabled, "profiler must be enabled on timestamp-capable GPU");
        assert_profiler_timings(&timings, 10, dropped);
    }
}

#[test]
fn t3_12_export_roundtrip_then_deterministic_morph_sequence() {
    let tmp = TempDir::new("t3_12");
    let reg = Registry::with_defaults();
    let root = workspace_root();
    let cube = reg
        .import(
            &root.join("assets/fixtures/cube.obj"),
            &ImportOptions::default(),
        )
        .unwrap();
    let ply_a = tmp.join("a.ply");
    let ply_b = tmp.join("b.ply");
    reg.export(&cube, &ply_a).unwrap();
    let sphere = reg
        .import_uri("proc:sphere?segments=16&rings=8", &ImportOptions::default())
        .unwrap();
    reg.export(&sphere, &ply_b).unwrap();

    let run_seq = || {
        let mut assets = BTreeMap::new();
        assets.insert("a".to_string(), file_asset(&ply_a));
        assets.insert("b".to_string(), file_asset(&ply_b));
        let mut obj = simple_object("m", "a", 8);
        obj.script = Some("timeline { morph \"b\" over 0.2; }".into());
        let scene = SceneDesc {
            assets,
            objects: vec![obj],
            render: RenderDesc {
                atoms_log2: 8,
                ..test_render(96, 96, ModeDesc::Hq)
            },
            ..SceneDesc::default()
        };
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            scene,
            EngineOptions::default(),
        );
        let mut out = Vec::new();
        for _ in 0..4 {
            eng.frame().unwrap();
            out.push(eng.read_pixels().unwrap());
        }
        out
    };
    assert_eq!(run_seq(), run_seq());
}
