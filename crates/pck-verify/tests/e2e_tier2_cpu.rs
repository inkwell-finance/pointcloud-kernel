//! Tier 2 E2E CPU tests: boundary, security, and negative cases for F1, F2, F3, F5, and F6.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod e2e;

use std::collections::BTreeSet;
use std::time::Instant;

use e2e::fixtures::{
    build_lzf_pcd_bytes, dense_multi_frag_atlas, mixed_extreme_area_asset, TestHost,
};
use e2e::{fibonacci_sphere_points, unit_cube_mesh, workspace_root, TempDir};
use glam::{Mat4, Vec3};
use pck_bake::{bake_asset, exact, BakeError, BakeOptions};
use pck_core::asset::{Geometry, MeshData, Node, PointData, SceneAsset, Texture};
use pck_core::hash::PointSeed;
use pck_core::isa::{encode, exec, op_by_name, validate_program};
use pck_core::sample::{leaf_uv, sample_leaf, select_logical};
use pck_core::traits::ImportOptions;
use pck_core::CoreError;
use pck_engine::os::{set_process_priority, ProcessPriority};
use pck_engine::scene::SceneDesc;
use pck_io::Registry;
use pck_script::runtime::{Event, Runtime, SpawnOptions};
use pck_script::{compile, ScriptError};
use pck_verify::dag::check_dag;
use pck_verify::suite::Compare;
use pck_verify::verify::{depth_agreement, RefImage};

// ---- F1: Workspace DAG, Stripped Prior-Art, Opcode Bounds ----

#[test]
fn t2_f1_01_dag_rejects_forbidden_edge_and_cycle() {
    let bad = r#"{
        "packages": [
            {"name": "pck-core", "dependencies": []},
            {"name": "pck-engine", "dependencies": [{"name": "pck-bench", "kind": null}]},
            {"name": "pck-verify", "dependencies": [{"name": "pck-cli", "kind": "dev"}]},
            {"name": "pck-bench", "dependencies": [{"name": "pck-engine", "kind": null}]},
            {"name": "pck-cli", "dependencies": []}
        ]
    }"#;
    let v = check_dag(bad).unwrap();
    assert!(v
        .iter()
        .any(|d| d.from == "pck-engine" && d.to == "pck-bench"));
    assert!(v
        .iter()
        .any(|d| d.from == "pck-verify" && d.to == "pck-cli" && d.kind == "dev"));
    assert!(v.iter().any(|d| d.reason.contains("cycle")));
}

#[test]
fn t2_f1_02_prior_art_procedural_uris_rejected() {
    let reg = Registry::with_defaults();
    let opts = ImportOptions::default();
    for spec in [
        "proc:cube",
        "proc:diamond",
        "proc:crystal",
        "proc:shard",
        "proc:supershape",
        "proc:torus_knot",
    ] {
        assert!(
            reg.import_uri(spec, &opts).is_err(),
            "{spec} should be unsupported"
        );
    }
}

#[test]
fn t2_f1_03_deleted_prior_art_scenes_fail_to_load() {
    let root = workspace_root();
    for rel in [
        "scenes/pc_morph.toml",
        "scenes/cube_diamond.toml",
        "scenes/generative.toml",
    ] {
        assert!(
            SceneDesc::load(&root.join(rel)).is_err(),
            "{rel} must not exist"
        );
    }
}

#[test]
fn t2_f1_04_opcode_49_and_255_rejected_while_43_and_48_valid() {
    assert!(matches!(
        validate_program(&[49]),
        Err(CoreError::InvalidProgram(_))
    ));
    assert!(matches!(
        validate_program(&[255]),
        Err(CoreError::InvalidProgram(_))
    ));
    let xyz_w = op_by_name("xyz_w").unwrap();
    let clampk = op_by_name("clampk").unwrap();
    let mut words = Vec::new();
    encode(xyz_w, 0, &[1, 2], &[], &mut words);
    encode(clampk, 0, &[0], &[0, 1], &mut words);
    let mut regs = [[0.0f32; 4]; 32];
    regs[1] = [1.0, 2.0, 3.0, 9.0];
    regs[2] = [0.0, 0.0, 0.0, 5.0];
    let pool = [0.0f32.to_bits(), 0, 0, 0, 2.5f32.to_bits(), 0, 0, 0];
    exec(&words, &mut regs, &pool).unwrap();
    assert_eq!(regs[0], [1.0, 2.0, 2.5, 2.5]);
}

#[test]
fn t2_f1_05_empty_reference_depth_agreement_is_nan() {
    let empty = RefImage {
        width: 8,
        height: 8,
        color: vec![[0.0; 3]; 64],
        coverage: vec![0.0; 64],
        depth: vec![0.0; 64],
    };
    let da = depth_agreement(&empty, &empty.depth, 2);
    assert!(da.is_nan(), "empty reference depth agreement must be NaN");
    let row = pck_verify::suite::Row::new("empty", "da", da, 0.9, Compare::AtLeast);
    assert!(!row.passed());
}

#[test]
fn t2_f1_06_scene_unknown_field_and_os_priority_safe() {
    let bad = "version = 1\n[render]\nunknown_key = 1\n";
    assert!(SceneDesc::from_toml_str(bad).is_err());
    assert!(set_process_priority(ProcessPriority::Normal).is_ok());
    assert!(std::env::var_os("MIMALLOC_PURGE_DELAY").is_none());
}

// ---- F2: Security Bounds & Corner Format Fixes ----

#[test]
fn t2_f2_01_obj_mtllib_path_traversal_rejected() {
    let tmp = TempDir::new("t2_f2_01");
    tmp.write_text("outside.mtl", "newmtl secret\nKd 1 0 0\n");
    let obj = tmp.write_text(
        "sub/evil.obj",
        "mtllib ../outside.mtl\nusemtl secret\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    );
    let res = Registry::with_defaults().import(&obj, &ImportOptions::default());
    assert!(res.is_err(), "OBJ mtllib traversal must be rejected");
}

#[test]
fn t2_f2_02_gltf_external_uri_path_traversal_rejected() {
    let tmp = TempDir::new("t2_f2_02");
    tmp.write_bytes("secret.bin", &[0u8; 64]);
    let gltf = tmp.write_text(
        "sub/evil.gltf",
        r#"{
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 36, "uri": "../secret.bin"}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "nodes": [{"mesh": 0}],
            "scenes": [{"nodes": [0]}],
            "scene": 0
        }"#,
    );
    let res = Registry::with_defaults().import(&gltf, &ImportOptions::default());
    assert!(res.is_err(), "glTF ../ URI traversal must be rejected");
}

#[test]
fn t2_f2_03_pcd_lzf_4gib_bomb_rejected_fast() {
    let tmp = TempDir::new("t2_f2_03");
    let bomb = build_lzf_pcd_bytes(100, 32, u32::MAX, &[0u8; 32]);
    let p = tmp.write_bytes("bomb.pcd", &bomb);
    let t0 = Instant::now();
    let res = Registry::with_defaults().import(&p, &ImportOptions::default());
    assert!(res.is_err(), "4 GiB PCD LZF bomb must fail cleanly");
    assert!(t0.elapsed().as_millis() < 500);
}

#[test]
fn t2_f2_04_integer_overflow_texture_off_procedural_rejected() {
    let asset = SceneAsset {
        textures: vec![Texture {
            width: 1 << 31,
            height: 1 << 31,
            rgba8: vec![0; 4],
        }],
        ..SceneAsset::default()
    };
    assert!(asset.validate().is_err());

    let tmp = TempDir::new("t2_f2_04");
    let off = tmp.write_text("huge.off", "OFF\n18446744073709551615 1 0\n0 0 0\n");
    let reg = Registry::with_defaults();
    assert!(reg.import(&off, &ImportOptions::default()).is_err());
    assert!(reg
        .import_uri(
            "proc:sphere?segments=4096&rings=4096",
            &ImportOptions::default()
        )
        .is_err());
}

#[test]
fn t2_f2_05_ply_mirrored_winding_and_mixed_normals() {
    let tmp = TempDir::new("t2_f2_05");
    let reg = Registry::with_defaults();
    let cube = unit_cube_mesh([255, 255, 255, 255]);
    let m2 = MeshData {
        name: "no_normals".into(),
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        indices: vec![0, 1, 2],
        normals: None,
        colors: None,
        ..MeshData::default()
    };
    let mirror = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    let asset = SceneAsset {
        meshes: vec![cube, m2],
        nodes: vec![
            Node {
                name: "mirrored_cube".into(),
                local: mirror,
                geometry: vec![Geometry::Mesh(0)],
                ..Node::default()
            },
            Node {
                name: "mirrored_no_normals".into(),
                local: Mat4::from_translation(Vec3::new(5.0, 0.0, 0.0)) * mirror,
                geometry: vec![Geometry::Mesh(1)],
                ..Node::default()
            },
        ],
        ..SceneAsset::default()
    };
    let ply = tmp.join("mixed.ply");
    reg.export(&asset, &ply).unwrap();
    let re = reg.import(&ply, &ImportOptions::default()).unwrap();
    let mesh = &re.meshes[0];
    assert!(!mesh.positions.is_empty());
    let nrms = mesh
        .normals
        .as_ref()
        .expect("mixed mesh normals must not be silently dropped");
    assert_eq!(nrms.len(), mesh.positions.len());
    for tri in mesh.indices.chunks_exact(3) {
        let p0 = Vec3::from(mesh.positions[tri[0] as usize]);
        let p1 = Vec3::from(mesh.positions[tri[1] as usize]);
        let p2 = Vec3::from(mesh.positions[tri[2] as usize]);
        let face_n = (p1 - p0).cross(p2 - p0);
        assert!(face_n.length_squared() > 1e-12);
        for &vi in tri {
            let vn = Vec3::from(nrms[vi as usize]);
            assert!(
                face_n.dot(vn) > 0.0,
                "mirrored PLY winding/normal mismatch: face_n={face_n:?}, vn={vn:?}"
            );
        }
    }
}

#[test]
fn t2_f2_06_las_extreme_coords_and_8bit_in_16bit_rgb() {
    let tmp = TempDir::new("t2_f2_06");
    let reg = Registry::with_defaults();
    let expected = [
        [600_000.0_f64, 5_200_000.0, 100.0],
        [600_000.5_f64, 5_200_000.5, 100.25],
    ];
    let pts = SceneAsset::single_points(PointData {
        positions: expected
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .to_vec(),
        colors: Some(vec![[250, 100, 50, 255]; 2]),
        ..PointData::default()
    });
    let las = tmp.join("utm.las");
    reg.export(&pts, &las).unwrap();
    let re = reg.import(&las, &ImportOptions::default()).unwrap();
    assert_eq!(re.points[0].positions.len(), 2);
    for (i, want) in expected.iter().enumerate() {
        for (k, &w) in want.iter().enumerate() {
            let world = re.origin[k] + f64::from(re.points[0].positions[i][k]);
            assert!((world - w).abs() < 0.002, "pt {i}[{k}] {world} != {w}");
        }
    }
    assert_eq!(
        re.points[0].colors.as_ref().unwrap()[0],
        [250, 100, 50, 255]
    );
    let raw_opts = ImportOptions {
        recenter: false,
        ..ImportOptions::default()
    };
    let re_raw = reg.import(&las, &raw_opts).unwrap();
    assert_eq!(re_raw.origin, [0.0; 3]);
    assert!((re_raw.points[0].positions[0][0] - 600_000.0).abs() < 1.0);
    let mut bytes = std::fs::read(&las).unwrap();
    let off = u32::from_le_bytes(bytes[96..100].try_into().unwrap()) as usize;
    let rlen = usize::from(u16::from_le_bytes(bytes[105..107].try_into().unwrap()));
    for i in 0..2 {
        let base = off + i * rlen + rlen - 6;
        for (j, ch) in [250u16, 100, 50].into_iter().enumerate() {
            bytes[base + 2 * j..base + 2 * j + 2].copy_from_slice(&ch.to_le_bytes());
        }
    }
    let las8 = tmp.write_bytes("utm_8bit.las", &bytes);
    let re8 = reg.import(&las8, &ImportOptions::default()).unwrap();
    assert_eq!(
        re8.points[0].colors.as_ref().unwrap()[0],
        [250, 100, 50, 255]
    );
}

// ---- F3: Script Compiler & Runtime Corner Cases (CPU) ----

#[test]
fn t2_f3_01_exponential_dag_bomb_rejected_quickly() {
    let mut src = String::from("fn f0(x) = x + x;\n");
    for i in 1..=26 {
        src.push_str(&format!("fn f{i}(x) = f{}(f{}(x));\n", i - 1, i - 1));
    }
    src.push_str("point { pos = f26(a.pos); }\n");
    let t0 = Instant::now();
    let res = compile(&src);
    assert!(
        matches!(res, Err(ScriptError::Limit(_))),
        "exponential DAG bomb must fail with ScriptError::Limit, got {res:?}"
    );
    assert!(
        t0.elapsed().as_millis() < 200,
        "DAG bomb took {:?}",
        t0.elapsed()
    );
}

#[test]
fn t2_f3_02_parser_recursion_depth_cap_no_overflow() {
    let open = "(".repeat(220);
    let close = ")".repeat(220);
    let deep = format!("point {{ pos = {open}a.pos{close}; }}");
    assert!(
        compile(&deep).is_err(),
        "220 nested parens must fail cleanly"
    );
}

#[test]
fn t2_f3_03_single_trigger_await_does_not_spin_loop() {
    let src = "timeline { loop { await \"sig\"; signal \"step\"; } }";
    let script = compile(src).unwrap();
    let mut rt = Runtime::new();
    let mut host = TestHost::ready_all();
    rt.spawn("o", "a", &script, SpawnOptions::default());
    rt.raise_signal("sig");
    rt.step(0.016, &mut host);
    let count = rt
        .drain_events()
        .into_iter()
        .filter(|e| matches!(e, Event::Signal { name, .. } if name.as_ref() == "step"))
        .count();
    assert_eq!(
        count, 1,
        "await spin bug: emitted {count} signals in 1 step"
    );
}

#[test]
fn t2_f3_04_ease_back_rebase_during_overshoot_and_control_cancel() {
    let src = "timeline {\n\
                   tween position to vec3(5.0, 0.0, 0.0) over 1.0 ease back;\n\
                   morph \"b\" over 1.0;\n\
               }";
    let script = compile(src).unwrap();
    let mut rt = Runtime::new();
    let mut host = TestHost::with_assets(&["a", "b"]);
    let id = rt.spawn("o", "a", &script, SpawnOptions::default());
    for _ in 0..85 {
        rt.step(0.01, &mut host);
    }
    assert!(rt.set_position(id, [10.0, 0.0, 0.0]));
    rt.step(0.001, &mut host);
    let pos_after = rt.state(id).unwrap().position[0];
    assert!(
        (pos_after - 10.0).abs() < 0.2 && pos_after.is_finite(),
        "Ease::Back rebase teleported to {pos_after}"
    );
    assert!(rt.set_morph(id, Some("b"), 0.25));
    rt.step(0.01, &mut host);
    assert!((rt.state(id).unwrap().morph_t - 0.25).abs() < 1e-4);
}

#[test]
fn t2_f3_05_type_holes_and_non_finite_wait_phase() {
    assert!(compile("point { pos = vec3(dot(1.0, 2.0), 0.0, 0.0); }").is_err());
    assert!(compile("point { pos = vec3(length(5.0), 0.0, 0.0); }").is_err());
    let wait_inf = compile("timeline { wait 1.0 / 0.0; signal \"never\"; }");
    let script = match wait_inf {
        Ok(s) => s,
        Err(e) => {
            assert!(
                !matches!(e, ScriptError::Parse { .. }),
                "unexpected Parse error: {e:?}"
            );
            compile("timeline { wait 1.0; }").unwrap()
        }
    };
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut rt = Runtime::new();
        let mut host = TestHost::ready_all();
        let id = rt.spawn(
            "o",
            "a",
            &script,
            SpawnOptions {
                phase: f32::INFINITY,
                ..SpawnOptions::default()
            },
        );
        rt.step(0.016, &mut host);
        let _ = tx.send(rt.local_time(id));
    });
    let local_t = rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("spawn with phase=INFINITY hung (>1s)")
        .expect("object local_time missing");
    assert!(local_t.is_finite(), "non-finite local_time={local_t}");
}

// ---- F5: Math & Sampling Boundaries (CPU) ----

#[test]
fn t2_f5_01_owen_top_2_bits_non_cyclic_and_seed_decorrelated() {
    let mut perms = BTreeSet::new();
    for seed in 0..16u32 {
        let p = [0u32, 1, 2, 3].map(|k| select_logical(k, 2, 0, seed).0);
        let uniq: BTreeSet<u32> = p.into_iter().collect();
        assert_eq!(uniq.len(), 4, "seed {seed} not a bijection on 0..4: {p:?}");
        perms.insert(p);
    }
    assert!(
        perms.len() > 4,
        "scrambler collapsed to cyclic shifts only: {perms:?}"
    );
    let diffs = (0..255u32)
        .filter(|&k| select_logical(k, 8, 0, 1).0 != select_logical(k + 1, 8, 0, 0).0)
        .count();
    assert!(
        diffs > 128,
        "adjacent seed/index shift collapsed: diffs={diffs}"
    );
}

#[test]
fn t2_f5_02_leaf_uv_q31_and_dense_4000_frag_leaf_cpu() {
    let seed = PointSeed {
        dir: [0.0, 0.0, 1.0],
        w: 0.99,
        r2: 0.005,
        r3: 0.005,
    };
    let seed0 = PointSeed {
        r2: 0.0,
        r3: 0.0,
        ..seed
    };
    let (u_top, v_top) = leaf_uv((1u32 << 31) - 1, 31, &seed);
    assert!(u_top < 1.0 && v_top < 1.0);
    let (u_jit, _) = leaf_uv(0x4000_0000, 31, &seed);
    let (u_raw, _) = leaf_uv(0x4000_0000, 31, &seed0);
    assert_ne!(
        u_jit, u_raw,
        "non-dyadic r3=0.005 collapsed at a>=32768, q=31"
    );
    let (u0, v0) = leaf_uv(0x4000_0000, 31, &seed);
    let (u1, v1) = leaf_uv(0x4000_0001, 31, &seed);
    assert!(u0 != u1 || v0 != v1, "adjacent j at q=31 collapsed");
    let atlas = dense_multi_frag_atlas(4000);
    let sp = sample_leaf(&atlas, 0, 0.9999, 0.5).unwrap();
    assert!(
        sp.pos[0] > 0.45,
        "dense leaf tail sample failed: {:?}",
        sp.pos
    );
}

#[test]
fn t2_f5_05_cpu_isa_fmod_rotate_r3_a_01_and_unit_axis() {
    let r = pck_core::isa::noise::rotate(
        [1e6, 1e6, 0.0],
        [0.0, 0.0, 1.0],
        std::f32::consts::FRAC_PI_4,
    );
    assert!(
        (r[0] - (-0.030_908_6)).abs() < 1e-4,
        "R3-A-01 rotate x={}",
        r[0]
    );
    let fm = pck_core::isa::trig::fmod(1e8, 0.3);
    assert!((0.0..0.3).contains(&fm), "fmod(1e8, 0.3)={fm}");
    let neg_b = pck_core::isa::trig::fmod(1.0, -1e-25);
    assert!(neg_b.is_finite());
    let u = pck_core::isa::noise::rotate([1.0, 0.0, 0.0], [1e-20, 0.0, 0.0], 0.0);
    let ulen = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    assert!((ulen - 1.0).abs() < 1e-5);
}

// ---- F6: Baking Boundaries (CPU) ----

#[test]
fn t2_f6_01_bottom_hemisphere_surfel_normals_outward() {
    let cloud = SceneAsset::single_points(fibonacci_sphere_points(1024, 1.0, false));
    let atlas = bake_asset(
        &cloud,
        &BakeOptions {
            atoms_log2: 8,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    let mut bad = 0usize;
    let mut checked = 0usize;
    for leaf in 0..atlas.leaf_count() {
        if let Some(sp) = sample_leaf(&atlas, leaf, 0.5, 0.5) {
            if sp.pos[1] < -0.15 {
                checked += 1;
                if sp.pos[0] * sp.normal[0] + sp.pos[1] * sp.normal[1] + sp.pos[2] * sp.normal[2]
                    <= 0.0
                {
                    bad += 1;
                }
            }
        }
    }
    assert!(
        checked > 20 && bad == 0,
        "inverted bottom-hemisphere surfels: {bad}/{checked}"
    );
}

#[test]
fn t2_f6_02_surfel_radius_sqrt_k_and_outlier_grid() {
    let mut pts = fibonacci_sphere_points(2048, 1.0, false);
    pts.positions.push([1e4, 0.0, 0.0]);
    if let Some(ref mut colors) = pts.colors {
        colors.push([255, 255, 255, 255]);
    }
    let t0 = Instant::now();
    let atlas = bake_asset(
        &SceneAsset::single_points(pts),
        &BakeOptions {
            atoms_log2: 8,
            surfel_k: 12,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    assert!(t0.elapsed().as_secs_f32() < 3.0, "outlier kNN grid stalled");
    assert!(
        atlas.total_area < 20.0,
        "surfel area bloated: {}",
        atlas.total_area
    );
}

#[test]
fn t2_f6_03_no_min_share_silent_deletion_of_tiny_prim() {
    let asset = mixed_extreme_area_asset();
    let atlas = bake_asset(
        &asset,
        &BakeOptions {
            atoms_log2: 4,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    assert!(atlas.validate().is_ok());
    let has_tiny = atlas.fragments.iter().any(|f| {
        let idx = (f.prim & 0x7FFF_FFFF) as usize;
        atlas
            .prims
            .get(idx)
            .is_some_and(|p| (p.e1[0] - 0.001).abs() < 1e-4)
    });
    assert!(has_tiny, "tiny prim was silently deleted by MIN_SHARE");
}

#[test]
fn t2_f6_04_malformed_cost_matrix_returns_bake_error() {
    assert!(matches!(
        exact::solve_assignment(&[1.0], 2),
        Err(BakeError::Transport(_))
    ));
    assert_eq!(exact::solve_assignment(&[], 0).unwrap(), Vec::<u32>::new());
}
