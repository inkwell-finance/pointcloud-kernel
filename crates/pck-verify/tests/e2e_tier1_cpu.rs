//! Tier 1 E2E CPU tests: happy-path coverage for F1, F2, F3, F6, and F8 pacing.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod e2e;

use std::process::Command;
use std::time::Instant;

use e2e::fixtures::{encode_png_rgba, lzf_compress_literals, TestHost};
use e2e::{fibonacci_sphere_points, unit_cube_mesh, workspace_root, TempDir};
use glam::{Mat4, Vec3};
use pck_bake::types::{PointMass, TransportMode};
use pck_bake::{bake_asset, compute_transport, exact, BakeOptions, TransportOptions};
use pck_core::abi::GpuPrim;
use pck_core::asset::{PointData, SceneAsset, Texture};
use pck_core::isa::{op_by_code, op_by_name, validate_program, OPS};
use pck_core::math::{pack_rgba8, srgb_to_linear};
use pck_core::sample::sample_prim;
use pck_core::traits::ImportOptions;
use pck_engine::camera::{fit_camera, Camera};
use pck_engine::os::{set_process_priority, ProcessPriority};
use pck_engine::pace::Cadence;
use pck_engine::scene::SceneDesc;
use pck_io::Registry;
use pck_script::runtime::{Event, Runtime, SpawnOptions};
use pck_script::{compile, Ease};
use pck_verify::dag::{check_dag, ALLOWED_EDGES};

// ---- F1: Workspace Hygiene, Scene Validation & Opcode/OS Safety ----

#[test]
fn t1_f1_01_workspace_dag_and_fit_camera() {
    let root = workspace_root();
    let out = Command::new(env!("CARGO"))
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .current_dir(&root)
        .output()
        .unwrap();
    assert!(out.status.success(), "cargo metadata failed");
    let json = String::from_utf8(out.stdout).unwrap();
    let violations = check_dag(&json).unwrap();
    assert!(violations.is_empty(), "DAG violations: {violations:?}");
    let engine_edges = ALLOWED_EDGES
        .iter()
        .find(|(k, _)| *k == "pck-engine")
        .unwrap()
        .1;
    assert!(!engine_edges.contains(&"pck-verify"));
    assert!(!engine_edges.contains(&"pck-bench"));

    let cam_desc = fit_camera([-0.5; 3], [0.5; 3], 17.0, 19.0, 45.0, 0.8);
    let cam = Camera::from_desc(&cam_desc);
    let vp = cam.view_proj(16.0 / 9.0);
    let mut ys = Vec::new();
    for k in 0..8 {
        let p = Vec3::new(
            if k & 1 == 0 { -0.5 } else { 0.5 },
            if k & 2 == 0 { -0.5 } else { 0.5 },
            if k & 4 == 0 { -0.5 } else { 0.5 },
        );
        let c = vp * p.extend(1.0);
        ys.push((0.5 - c.y / c.w * 0.5) * 360.0);
    }
    let span = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - ys.iter().copied().fold(f32::INFINITY, f32::min);
    assert!((span - 0.8 * 360.0).abs() < 1.0, "fit height span {span}");
}

#[test]
fn t1_f1_02_supported_procedural_generators_import_cleanly() {
    let reg = Registry::with_defaults();
    let opts = ImportOptions::default();
    for spec in [
        "proc:octahedron",
        "proc:sphere?segments=16&rings=8",
        "proc:torus?major=1.5&minor=0.4",
    ] {
        let a = reg.import_uri(spec, &opts).unwrap();
        let b = reg.import_uri(spec, &opts).unwrap();
        assert!(!a.meshes.is_empty());
        assert_eq!(a.meshes[0].positions.len(), b.meshes[0].positions.len());
        assert_eq!(a.meshes[0].indices.len(), b.meshes[0].indices.len());
        assert!(!a.bounds().is_empty());
    }
}

#[test]
fn t1_f1_03_shipped_scenes_load_and_validate() {
    let root = workspace_root();
    for rel in ["scenes/interactive.toml", "scenes/showcase.toml"] {
        let scene = SceneDesc::load(&root.join(rel)).unwrap();
        assert!(scene.validate().is_ok());
        assert!(!scene.objects.is_empty());
    }
}

#[test]
fn t1_f1_04_opcode_table_dense_and_extending_docs_updated() {
    assert_eq!(OPS.len(), 49);
    for (idx, op) in OPS.iter().enumerate() {
        assert_eq!(usize::from(op.code), idx);
        assert_eq!(op_by_code(op.code).unwrap().name, op.name);
    }
    assert_eq!(op_by_name("xyz_w").unwrap().code, 43);
    assert_eq!(op_by_name("clampk").unwrap().code, 48);
    let doc = std::fs::read_to_string(workspace_root().join("docs/EXTENDING.md")).unwrap();
    assert!(doc.contains("49"), "EXTENDING.md must document opcode 49");
}

#[test]
fn t1_f1_05_native_os_priority_succeeds_in_process() {
    assert!(set_process_priority(ProcessPriority::Normal).is_ok());
    let _ = set_process_priority(ProcessPriority::High);
    assert!(set_process_priority(ProcessPriority::Normal).is_ok());
}

// ---- F2: Asset I/O Happy Path & Format Fixes ----

#[test]
fn t1_f2_01_valid_obj_with_mtl_and_inline_comments() {
    let tmp = TempDir::new("t1_f2_01");
    let tex = encode_png_rgba(
        2,
        2,
        &[
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ],
    );
    tmp.write_bytes("albedo.png", &tex);
    tmp.write_text(
        "mat.mtl",
        "newmtl m0 # comment\nKd 1.0 1.0 1.0\nmap_Kd albedo.png\n",
    );
    let obj_path = tmp.write_text(
        "quad.obj",
        "mtllib mat.mtl # inline comment\n\
         usemtl m0\n\
         v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\n\
         vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n\
         vn 0 0 1\n\
         f 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n",
    );
    let asset = Registry::with_defaults()
        .import(&obj_path, &ImportOptions::default())
        .unwrap();
    assert_eq!(asset.meshes.len(), 1);
    assert_eq!(asset.meshes[0].indices.len(), 6);
    assert!(
        !asset.textures.is_empty(),
        "expected map_Kd texture to load"
    );
}

#[test]
fn t1_f2_02_gltf_and_glb_fixtures_import_accurately() {
    let root = workspace_root();
    let reg = Registry::with_defaults();
    let gltf = reg
        .import(
            &root.join("assets/fixtures/cube.gltf"),
            &ImportOptions::default(),
        )
        .unwrap();
    assert!(gltf.validate().is_ok());
    assert!(!gltf.meshes.is_empty());

    let glb = reg
        .import(
            &root.join("assets/fixtures/scene.glb"),
            &ImportOptions::default(),
        )
        .unwrap();
    assert!(glb.validate().is_ok());
    assert!(!glb.meshes.is_empty() && !glb.points.is_empty());
    assert!(!glb.textures.is_empty());
}

#[test]
fn t1_f2_03_pcd_ascii_binary_and_lzf_import() {
    let root = workspace_root();
    let reg = Registry::with_defaults();
    for rel in [
        "assets/fixtures/cloud_ascii.pcd",
        "assets/fixtures/cloud_binary.pcd",
    ] {
        let a = reg
            .import(&root.join(rel), &ImportOptions::default())
            .unwrap();
        assert!(!a.points.is_empty());
        assert!(!a.points[0].positions.is_empty());
    }
    let tmp = TempDir::new("t1_f2_03");
    let mut raw = Vec::new();
    for v in [0.0f32, 1.0, 0.0, 2.0, 0.0, 3.0] {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let comp = lzf_compress_literals(&raw);
    let pcd = e2e::fixtures::build_lzf_pcd_bytes(2, comp.len() as u32, raw.len() as u32, &comp);
    let path = tmp.write_bytes("lzf.pcd", &pcd);
    let asset = reg.import(&path, &ImportOptions::default()).unwrap();
    assert_eq!(asset.points[0].positions.len(), 2);
}

#[test]
fn t1_f2_04_valid_texture_and_procedural_params_bake() {
    let reg = Registry::with_defaults();
    let sphere = reg
        .import_uri(
            "proc:sphere?segments=32&rings=16",
            &ImportOptions::default(),
        )
        .unwrap();
    assert!(sphere.validate().is_ok());
    let mut asset = sphere;
    asset.textures.push(Texture {
        width: 4,
        height: 4,
        rgba8: vec![200; 4 * 4 * 4],
    });
    assert!(asset.validate().is_ok());
    let atlas = bake_asset(
        &asset,
        &BakeOptions {
            atoms_log2: 8,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    assert!(atlas.validate().is_ok());
}

#[test]
fn t1_f2_05_format_roundtrip_parity_ply_obj_las_xyz_glb() {
    let tmp = TempDir::new("t1_f2_05");
    let reg = Registry::with_defaults();
    let cube = SceneAsset::single_mesh(unit_cube_mesh([180, 120, 60, 255]));
    for ext in ["ply", "obj", "glb"] {
        let p = tmp.join(&format!("cube.{ext}"));
        reg.export(&cube, &p).unwrap();
        let re = reg.import(&p, &ImportOptions::default()).unwrap();
        let b0 = cube.bounds();
        let b1 = re.bounds();
        for k in 0..3 {
            assert!((b0.min[k] - b1.min[k]).abs() < 1e-3);
            assert!((b0.max[k] - b1.max[k]).abs() < 1e-3);
        }
    }
    let pts = SceneAsset::single_points(PointData {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.5, 0.5, 2.0]],
        normals: Some(vec![[0.0, 1.0, 0.0]; 3]),
        colors: Some(vec![[255, 128, 64, 255]; 3]),
        ..PointData::default()
    });
    for ext in ["ply", "las", "xyz"] {
        let p = tmp.join(&format!("pts.{ext}"));
        reg.export(&pts, &p).unwrap();
        let re = reg.import(&p, &ImportOptions::default()).unwrap();
        assert_eq!(re.points[0].positions.len(), 3);
        if ext != "xyz" {
            assert!(re.points[0].colors.is_some(), "{ext} dropped vertex colors");
        }
        if let Some(cols) = &re.points[0].colors {
            assert!(cols[0][0] > 200, "{ext} lost red channel: {:?}", cols[0]);
        }
    }
}

#[test]
fn t1_f2_06_concave_polygon_triangulates_with_exact_signed_area() {
    let tmp = TempDir::new("t1_f2_06");
    // L-shaped concave polygon in XY plane: 2x2 square missing [1,2]x[1,2] -> area = 3.0.
    let off = "OFF\n6 1 0\n\
               0 0 0\n2 0 0\n2 1 0\n1 1 0\n1 2 0\n0 2 0\n\
               6 0 1 2 3 4 5\n";
    let p = tmp.write_text("l_shape.off", off);
    let asset = Registry::with_defaults()
        .import(&p, &ImportOptions::default())
        .unwrap();
    let m = &asset.meshes[0];
    assert_eq!(
        m.indices.len(),
        12,
        "6-gon must triangulate into 4 triangles"
    );
    let mut area = 0.0f64;
    for tri in m.indices.chunks_exact(3) {
        let a = Vec3::from(m.positions[tri[0] as usize]);
        let b = Vec3::from(m.positions[tri[1] as usize]);
        let c = Vec3::from(m.positions[tri[2] as usize]);
        area += 0.5 * f64::from((b - a).cross(c - a).z);
    }
    assert!(
        (area.abs() - 3.0).abs() < 1e-4,
        "concave L area={area}, want 3.0"
    );
}

// ---- F3: Scripting Compiler & Runtime (CPU) ----

#[test]
fn t1_f3_01_valid_helper_and_parallel_script_compiles() {
    let src = r#"
        fn pulse(t) = 0.5 + 0.5 * sin(t);
        timeline {
            par {
                { tween position to vec3(1.0, 2.0, 0.0) over 0.5 ease smooth; }
                { wait 0.5; }
            }
        }
        point {
            let s = pulse(time);
            pos = a.pos * (0.5 + s);
        }
    "#;
    let compiled = compile(src).unwrap();
    assert!(validate_program(&compiled.point.code).is_ok());
}

#[test]
fn t1_f3_02_edge_triggered_await_executes_once_per_signal() {
    let src = r#"
        timeline {
            loop {
                await "beat";
                signal "ack";
            }
        }
    "#;
    let script = compile(src).unwrap();
    let mut rt = Runtime::new();
    let mut host = TestHost::ready_all();
    rt.spawn("obj", "a", &script, SpawnOptions::default());
    rt.step(0.016, &mut host);
    assert!(rt.drain_events().is_empty());

    rt.raise_signal("beat");
    rt.step(0.016, &mut host);
    let evs = rt.drain_events();
    let acks = evs
        .iter()
        .filter(|e| matches!(e, Event::Signal { name, .. } if name.as_ref() == "ack"))
        .count();
    assert_eq!(acks, 1, "expected 1 ack per beat signal, got {acks}");
}

#[test]
fn t1_f3_03_ease_back_tween_completes_smoothly() {
    assert!((Ease::Back.apply(0.0)).abs() < 1e-6);
    assert!((Ease::Back.apply(1.0) - 1.0).abs() < 1e-6);
    let src = r#"
        timeline {
            tween position to vec3(2.0, 0.0, 0.0) over 1.0 ease back;
            tween position to vec3(4.0, 0.0, 0.0) over 1.0 ease linear;
        }
    "#;
    let script = compile(src).unwrap();
    let mut rt = Runtime::new();
    let mut host = TestHost::ready_all();
    let id = rt.spawn("obj", "a", &script, SpawnOptions::default());
    for _ in 0..100 {
        rt.step(0.01, &mut host);
    }
    let mid = rt.state(id).unwrap().position[0];
    assert!((mid - 2.0).abs() < 0.05, "after 1.0s pos.x={mid}");
    for _ in 0..100 {
        rt.step(0.01, &mut host);
    }
    let end = rt.state(id).unwrap().position[0];
    assert!((end - 4.0).abs() < 0.05, "after 2.0s pos.x={end}");
}

#[test]
fn t1_f3_06_256_concurrent_scripted_objects_deterministic() {
    let src = r#"
        timeline {
            spawn { signal "boot"; }
            wait 0.05;
            tween scale to vec3(1.5, 1.5, 1.5) over 0.2;
        }
    "#;
    let script = compile(src).unwrap();
    let run_once = || {
        let mut rt = Runtime::new();
        let mut host = TestHost::ready_all();
        for i in 0..256 {
            rt.spawn(&format!("o{i}"), "a", &script, SpawnOptions::default());
        }
        for _ in 0..30 {
            rt.step(0.01, &mut host);
        }
        rt.snapshot()
    };
    assert_eq!(run_once(), run_once());
}

// ---- F6: Baking, Surfel Normals, Transport & Legacy Fallback ----

#[test]
fn t1_f6_01_surfel_bake_outward_bottom_hemisphere_and_area() {
    let cloud = SceneAsset::single_points(fibonacci_sphere_points(2048, 1.0, false));
    let atlas = bake_asset(
        &cloud,
        &BakeOptions {
            atoms_log2: 9,
            surfel_k: 12,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    let mut bottom_checked = 0usize;
    let mut outward = 0usize;
    for leaf in 0..atlas.leaf_count() {
        for r in [0.1f32, 0.5, 0.9] {
            if let Some(sp) = pck_core::sample::sample_leaf(&atlas, leaf, r, 0.25) {
                if sp.pos[1] < -0.1 {
                    bottom_checked += 1;
                    let dot = sp.pos[0] * sp.normal[0]
                        + sp.pos[1] * sp.normal[1]
                        + sp.pos[2] * sp.normal[2];
                    if dot > 0.0 {
                        outward += 1;
                    }
                }
            }
        }
    }
    assert!(bottom_checked > 50, "expected bottom hemisphere samples");
    assert!(
        outward * 100 >= bottom_checked * 95,
        "bottom hemisphere outward: {outward}/{bottom_checked}"
    );
    let sphere_area = 4.0 * std::f64::consts::PI;
    assert!(
        (atlas.total_area - sphere_area).abs() / sphere_area < 0.25,
        "total_area={} vs 4pi={sphere_area}",
        atlas.total_area
    );
}

#[test]
fn t1_f6_03_compute_transport_optimal_and_exact_assignment() {
    let a = bake_asset(
        &SceneAsset::single_mesh(unit_cube_mesh([255, 255, 255, 255])),
        &BakeOptions {
            atoms_log2: 6,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    let b = bake_asset(
        &Registry::with_defaults()
            .import_uri(
                "proc:sphere?segments=24&rings=12",
                &ImportOptions::default(),
            )
            .unwrap(),
        &BakeOptions {
            atoms_log2: 6,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    let tr = compute_transport(
        &a,
        Mat4::IDENTITY,
        &b,
        Mat4::from_translation(Vec3::new(0.4, -0.2, 0.1)),
        &TransportOptions {
            mode: TransportMode::Optimal,
            ..TransportOptions::default()
        },
    )
    .unwrap();
    assert!(tr.validate().is_ok());
    assert!(tr.mean_sq_cost <= tr.identity_mean_sq_cost + 1e-9);
    let perm = exact::solve_assignment(&[10.0, 1.0, 2.0, 10.0], 2).unwrap();
    assert_eq!(perm, vec![1, 0]);
}

#[test]
fn t1_f6_04_legacy_gpu_prim_flags_zero_srgb_decodes_cleanly() {
    let prim = GpuPrim {
        p0: [0.0, 0.0, 0.0],
        c0: pack_rgba8([128, 64, 200, 255]),
        e1: [1.0, 0.0, 0.0],
        c1: pack_rgba8([128, 64, 200, 255]),
        e2: [0.0, 1.0, 0.0],
        c2: pack_rgba8([128, 64, 200, 255]),
        n0: 0x8000_8000,
        n1: 0x8000_8000,
        n2: 0x8000_8000,
        flags: 0,
    };
    let sp = sample_prim(&prim, false, 0.25, 0.5);
    assert!((sp.color[0] - srgb_to_linear(128.0 / 255.0)).abs() < 1e-5);
    assert!((sp.color[1] - srgb_to_linear(64.0 / 255.0)).abs() < 1e-5);
}

#[test]
fn t1_f6_05_point_mass_area_and_equal_retain_prims() {
    let asset = SceneAsset::single_mesh(unit_cube_mesh([255, 255, 255, 255]));
    for pm in [PointMass::Area, PointMass::Equal] {
        let atlas = bake_asset(
            &asset,
            &BakeOptions {
                atoms_log2: 6,
                point_mass: pm,
                ..BakeOptions::default()
            },
        )
        .unwrap();
        assert!(atlas.validate().is_ok());
        assert!(atlas.prims.len() >= 12);
        assert!(atlas.total_area > 20.0);
    }
}

// ---- F8: High-Res Pacing (CPU) ----

#[test]
fn t1_f8_04_cadence_250fps_grid_timing_and_jitter() {
    let mut cad = Cadence::new(250.0);
    cad.wait();
    let mut intervals = Vec::with_capacity(40);
    let mut prev = Instant::now();
    for _ in 0..40 {
        cad.wait();
        let now = Instant::now();
        intervals.push(now.duration_since(prev).as_secs_f64() * 1000.0);
        prev = now;
    }
    intervals.sort_by(f64::total_cmp);
    let p50 = intervals[intervals.len() / 2];
    let p99 = intervals[(intervals.len() * 99) / 100];
    assert!(
        (3.5..=5.5).contains(&p50),
        "250fps grid p50={p50:.3}ms (expected ~4.0ms without 15.6ms sleep quanta)"
    );
    assert!(
        p99 / p50.max(1e-6) <= 2.2,
        "jitter J = p99/p50 = {:.2} (p50={p50:.3}ms, p99={p99:.3}ms)",
        p99 / p50
    );
}
