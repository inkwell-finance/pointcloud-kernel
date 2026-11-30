//! The acceptance workload builders: recipe values, importability, framing and determinism.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use glam::{Mat4, Vec3};
use pck_core::asset::{Geometry, SceneAsset};
use pck_core::traits::ImportOptions;
use pck_engine::camera::{fit_camera, Camera};
use pck_engine::scene::ModeDesc;
use pck_engine::EngineError;
use pck_io::Registry;
use pck_script::{compile, Stmt};
use pck_verify::workloads::{
    r_grid, v_textured_cube_asset, workload_d, workload_l_mesh, workload_l_points, workload_m,
    workload_m_assets, workload_r, workload_v, VCase,
};

/// A fresh scratch directory unique to this test.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pck-workloads-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn import(path: &Path) -> SceneAsset {
    Registry::with_defaults()
        .import(path, &ImportOptions::default())
        .unwrap()
}

/// Pixel position of a world point under `cam` on a `w x h` image.
fn project(cam: &Camera, w: u32, h: u32, p: Vec3) -> (f32, f32) {
    let c = cam.view_proj(w as f32 / h as f32) * p.extend(1.0);
    (
        (c.x / c.w * 0.5 + 0.5) * w as f32,
        (0.5 - c.y / c.w * 0.5) * h as f32,
    )
}

fn corners(min: [f32; 3], max: [f32; 3]) -> Vec<Vec3> {
    (0..8)
        .map(|k| {
            Vec3::new(
                if k & 1 == 0 { min[0] } else { max[0] },
                if k & 2 == 0 { min[1] } else { max[1] },
                if k & 4 == 0 { min[2] } else { max[2] },
            )
        })
        .collect()
}

fn asset_path(scene: &pck_engine::scene::SceneDesc, id: &str) -> PathBuf {
    PathBuf::from(scene.assets[id].path.clone().unwrap())
}

fn has_bind_morph(src: &str) -> bool {
    compile(src)
        .unwrap()
        .timeline
        .iter()
        .any(|s| matches!(s, Stmt::BindMorph { target, .. } if target == "target"))
}

#[test]
fn r_grid_matches_the_recipe() {
    let (s, t) = r_grid(true);
    for m in [&s, &t] {
        assert_eq!(m.positions.len(), 257 * 145);
        assert_eq!(m.indices.len(), 3 * 2 * 256 * 144);
        for n in m.normals.as_ref().unwrap() {
            let len = Vec3::from(*n).length();
            assert!((len - 1.0).abs() < 1e-5, "normal length {len}");
            assert!(n[2] > 0.0, "normal {n:?} not toward +Z");
        }
    }
    let mid = s.positions[72 * 257 + 128];
    let z = 0.08 * (3.0 * PI).sin() * (2.0 * PI).cos();
    assert!(mid[0].abs() < 1e-6 && mid[1].abs() < 1e-6);
    assert!((f64::from(mid[2]) - z).abs() < 1e-6);
    // Target vertex (0.25, 0.5): x gets .05 sin(pi) = 0, y gets .04 sin(pi/2) = .04,
    // z gets .16 cos(2 pi) sin(3 pi) = 0.
    let q = t.positions[72 * 257 + 64];
    let sq = s.positions[72 * 257 + 64];
    assert!((q[1] - sq[1] - 0.04).abs() < 1e-6);

    let tris = s.indices.len() / 3;
    for k in 0..tris {
        assert_eq!(
            t.indices[3 * k..3 * k + 3],
            s.indices[3 * (tris - 1 - k)..3 * (tris - k)],
            "target triangle {k} is not the reversed source record"
        );
    }
    // Cell (0,0) cuts v00-v11, cell (1,0) cuts v10-v01.
    assert_eq!(s.indices[0..6], [0, 1, 258, 0, 258, 257]);
    assert_eq!(s.indices[6..12], [1, 2, 258, 2, 259, 258]);

    assert_eq!(s.colors.as_ref().unwrap()[256], [255, 0, 64, 255]);
    assert_eq!(t.colors.as_ref().unwrap()[256], [64, 0, 255, 255]);
}

#[test]
fn workload_r_scene_and_files() {
    let dir = scratch("r");
    let w = workload_r(&dir, 320, 180, 22).unwrap();
    w.scene.validate().unwrap();
    let r = &w.scene.render;
    assert_eq!(r.atoms_log2, 19);
    assert_eq!(r.sample_budget, Some(57_600));
    assert_eq!(r.mode, ModeDesc::Fast);
    assert_eq!(r.target_spp, Some(4.0));
    assert_eq!(r.proxy_px, 0.0);
    assert!(r.edl && !r.bloom && !r.progressive);
    assert_eq!(w.scene.camera.eye, [0.0, 0.0, 3.0]);
    assert_eq!(w.scene.objects.len(), 1);
    let o = &w.scene.objects[0];
    assert_eq!(o.q, Some(22));
    assert_eq!(o.level, Some(8));
    assert_eq!(o.seed, 17);
    assert!(has_bind_morph(o.script.as_ref().unwrap()));
    assert_eq!(w.files.len(), 2);
    for id in ["source", "target"] {
        let path = asset_path(&w.scene, id);
        assert!(path.is_absolute());
        assert_eq!(import(&path).meshes[0].indices.len() / 3, 2 * 256 * 144);
    }
}

#[test]
fn workload_d_layout_and_scripts() {
    let (k, width, height) = (64u32, 640u32, 360u32);
    let dir = scratch("d");
    let w = workload_d(&dir, k, width, height, 5).unwrap();
    w.scene.validate().unwrap();
    assert_eq!(w.scene.render.atoms_log2, 9);
    assert_eq!(w.scene.objects.len(), 64);
    for id in ["source", "target"] {
        assert_eq!(
            import(&asset_path(&w.scene, id)).meshes[0].indices.len() / 3,
            2 * 16 * 9
        );
    }
    // c = ceil(sqrt(64 * 640 / 360)) = 11 columns, r = ceil(64 / 11) = 6 rows.
    let (columns, rows) = (11u32, 6u32);
    let cam = Camera::from_desc(&w.scene.camera);
    let per_pixel = 2.0 * 3.0 * (22.5f32).to_radians().tan() / height as f32;
    let cell_w = width as f32 / columns as f32;
    let cell_h = height as f32 / rows as f32;
    let names: BTreeSet<&str> = w.scene.objects.iter().map(|o| o.name.as_str()).collect();
    assert_eq!(names.len(), 64);
    let mut hashes = BTreeSet::new();
    let mut texts = BTreeSet::new();
    for (i, o) in w.scene.objects.iter().enumerate() {
        let i = i as u32;
        assert_eq!(o.seed, 17 + i);
        assert!((o.speed - (1.0 + (i % 7) as f32 / 8.0)).abs() < 1e-6);
        assert!((o.phase - i as f32 / 64.0).abs() < 1e-6);
        assert_eq!((o.q, o.level), (Some(22), Some(5)));
        let src = o.script.as_ref().unwrap();
        texts.insert(src.clone());
        hashes.insert(compile(src).unwrap().point.shape_hash);
        assert!(src.contains(&format!("wait {} / 120;", 1 + i % 13)));
        assert!(src.contains("param mult = 0.75;"));
        assert!(src.contains("morph \"target\" over 1;"));

        // Displacement literal = (.04 + .02 (i+1)/K) x the smaller world side of the cell.
        let expected =
            (0.04 + 0.02 * f64::from(i + 1) / 64.0) as f32 * cell_w.min(cell_h) * per_pixel;
        let marker = "pos = mix(a.pos, b.pos, e) + ";
        let start = src.find(marker).unwrap() + marker.len();
        let literal: f32 = src[start..]
            .split(" * seed.xyz")
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!(
            (literal - expected).abs() <= 1e-6 * expected,
            "object {i}: displacement {literal} vs {expected}"
        );

        // The projected object fills 80% of its row-major cell, centred in it.
        let (col, row) = ((i % columns) as f32, (i / columns) as f32);
        let p = Vec3::from(o.position);
        let (cx, cy) = project(&cam, width, height, p);
        assert!(
            (cx - (col + 0.5) * cell_w).abs() < 0.01,
            "object {i} x {cx}"
        );
        assert!(
            (cy - (row + 0.5) * cell_h).abs() < 0.01,
            "object {i} y {cy}"
        );
        let half = Vec3::new(1.6 * o.scale[0], 0.9 * o.scale[1], 0.0);
        let (x0, y0) = project(&cam, width, height, p - half);
        let (x1, y1) = project(&cam, width, height, p + half);
        assert!(((x1 - x0).abs() - 0.8 * cell_w).abs() < 0.01);
        assert!(((y1 - y0).abs() - 0.8 * cell_h).abs() < 0.01);
    }
    assert_eq!(texts.len(), 64, "script texts must be distinct");
    assert_eq!(hashes.len(), 1, "all scripts must share one shape hash");
    assert!(matches!(
        workload_d(&dir, 4, 64, 64, 10),
        Err(EngineError::Scene(_))
    ));
}

#[test]
fn workload_v_cases() {
    let dir = scratch("v");
    let (width, height) = (320u32, 180u32);
    for case in [
        VCase::Cube,
        VCase::Sphere,
        VCase::Torus,
        VCase::Occluder,
        VCase::TexturedCube,
    ] {
        let w = workload_v(&dir, case, 17.0, width, height).unwrap();
        w.scene.validate().unwrap();
        assert_eq!(w.scene.render.atoms_log2, 14);
        assert_eq!(w.scene.objects[0].q, Some(27));
        assert!(!w.scene.render.edl && !w.scene.render.bloom && !w.scene.render.progressive);
        assert_eq!(w.scene.render.mode, ModeDesc::Hq);
        assert!(asset_path(&w.scene, "shape").is_absolute());
    }

    let cube = import(&dir.join("v_cube.ply"));
    let colours: BTreeSet<[u8; 4]> = cube.meshes[0]
        .colors
        .as_ref()
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(colours.len(), 6);
    assert!(colours.contains(&[208, 48, 48, 255]) && colours.contains(&[208, 208, 48, 255]));

    let sphere = import(&dir.join("v_sphere.ply"));
    let m = &sphere.meshes[0];
    assert_eq!(m.positions.len(), 129 * 65);
    for (p, c) in m.positions.iter().zip(m.colors.as_ref().unwrap()) {
        assert!((Vec3::from(*p).length() - 1.0).abs() < 1e-5);
        let expected = (127.5 * (f64::from(p[0]) + 1.0)).round() as u8;
        assert!(c[0].abs_diff(expected) <= 1, "red {} vs {expected}", c[0]);
        assert_eq!(c[2], 128);
    }

    let torus = import(&dir.join("v_torus.ply"));
    let m = &torus.meshes[0];
    let mut bands = BTreeSet::new();
    for (p, c) in m.positions.iter().zip(m.colors.as_ref().unwrap()) {
        let u = f64::from(p[2]).atan2(f64::from(p[0])).rem_euclid(2.0 * PI) / (2.0 * PI) * 8.0;
        if (u - u.round()).abs() < 1e-3 {
            continue;
        }
        let band = u.floor() as u32;
        let expected = if band.is_multiple_of(2) {
            [80, 160, 208, 255]
        } else {
            [208, 128, 64, 255]
        };
        assert_eq!(*c, expected, "band {band}");
        bands.insert(band);
    }
    assert_eq!(bands.len(), 8);

    let tex = import(&dir.join("v_textured_cube.glb"));
    assert_eq!(tex.textures.len(), 1);
    assert_eq!((tex.textures[0].width, tex.textures[0].height), (32, 32));
    assert_eq!(tex.materials[0].base_color_texture, Some(0));
    assert_eq!(tex.meshes[0].uvs.as_ref().unwrap().len(), 24);
    let (x, y) = (5.0f64, 7.0f64);
    let (u, v) = ((x + 0.5) / 32.0, (y + 0.5) / 32.0);
    let blue = 0.5 + 0.25 * (4.0 * PI * u).sin() * (4.0 * PI * v).cos();
    let texel = &tex.textures[0].rgba8[(7 * 32 + 5) * 4..(7 * 32 + 5) * 4 + 4];
    let round = |c: f64| (255.0 * c).round() as u8;
    assert_eq!(texel, [round(u), round(v), round(blue), 255]);
    assert_eq!(tex.meshes[0].colors.as_ref().unwrap()[0], [255; 4]);
    assert_eq!(
        v_textured_cube_asset().textures[0].rgba8,
        tex.textures[0].rgba8
    );
}

#[test]
fn fit_camera_fills_eighty_percent() {
    let (width, height) = (640u32, 360u32);
    for yaw in [17.0f32, 53.0] {
        let cam = Camera::from_desc(&fit_camera([-0.5; 3], [0.5; 3], yaw, 19.0, 45.0, 0.8));
        let ys: Vec<f32> = corners([-0.5; 3], [0.5; 3])
            .into_iter()
            .map(|p| project(&cam, width, height, p).1)
            .collect();
        let top = ys.iter().copied().fold(f32::INFINITY, f32::min);
        let bottom = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            ((bottom - top) - 0.8 * height as f32).abs() < 1.0,
            "yaw {yaw}: {top}..{bottom}"
        );
    }
}

#[test]
fn m_inputs_are_the_five_recipes() {
    let dir = scratch("m_assets");
    let assets = workload_m_assets(&dir).unwrap();
    let names: Vec<&str> = assets.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["cube", "torus", "cloud", "cloud2", "scene"]);

    let cloud = import(&assets[2].1);
    let points = &cloud.points[0];
    assert_eq!(points.positions.len(), 4096);
    for p in &points.positions {
        assert!((Vec3::from(*p).length() - 1.0).abs() < 1e-5);
    }
    // y = 1 - 2 (i + .5) / 4096 and longitude pi (3 - sqrt 5) i.
    let p0 = points.positions[0];
    assert!((f64::from(p0[1]) - (1.0 - 1.0 / 4096.0)).abs() < 1e-6);
    let p1 = points.positions[1];
    let lon = PI * (3.0 - 5f64.sqrt());
    assert!((f64::from(p1[0]) - (1.0 - f64::from(p1[1]).powi(2)).sqrt() * lon.cos()).abs() < 1e-5);

    let cloud2 = import(&assets[3].1);
    let (s, c) = ((-31f64).to_radians().sin(), (-31f64).to_radians().cos());
    let extent = |xs: Vec<f64>| {
        xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - xs.iter().copied().fold(f64::INFINITY, f64::min)
    };
    let original = extent(points.positions.iter().map(|p| f64::from(p[0])).collect());
    let unrotated = extent(
        cloud2.points[0]
            .positions
            .iter()
            .map(|p| f64::from(p[0]) * c - f64::from(p[1]) * s)
            .collect(),
    );
    assert!(
        (unrotated / original - 0.65).abs() < 1e-4,
        "{unrotated} / {original}"
    );

    let scene = import(&assets[4].1);
    assert!(scene.nodes.len() >= 3);
    assert_eq!((scene.meshes.len(), scene.points.len()), (1, 1));
    let instances = scene.instances();
    let cubes: Vec<Mat4> = instances
        .iter()
        .filter(|(g, _)| matches!(g, Geometry::Mesh(0)))
        .map(|(_, m)| *m)
        .collect();
    assert_eq!(cubes.len(), 2);
    assert_eq!(
        instances
            .iter()
            .filter(|(g, _)| matches!(g, Geometry::Points(0)))
            .count(),
        1
    );
    let (sin, cos) = (20f32.to_radians().sin(), 20f32.to_radians().cos());
    for (m, sign) in cubes.iter().zip([-1.0f32, 1.0]) {
        let t = m.transform_point3(Vec3::ZERO);
        let expected = Vec3::new(sign * 1.5 * cos, 0.0, -sign * 1.5 * sin);
        assert!(
            (t - expected).length() < 1e-5,
            "cube at {t:?}, expected {expected:?}"
        );
        let rotated = m.transform_vector3(Vec3::X);
        assert!((rotated - Vec3::new(cos, 0.0, -sin)).length() < 1e-5);
    }
}

#[test]
fn workload_m_scene() {
    let dir = scratch("m");
    let w = workload_m(&dir, "cube", "scene", 8, 4, 320, 180).unwrap();
    w.scene.validate().unwrap();
    assert_eq!(w.scene.render.atoms_log2, 8);
    assert_eq!(w.scene.objects.len(), 1);
    let o = &w.scene.objects[0];
    assert_eq!(
        (o.source.as_str(), o.q, o.fit),
        ("source", Some(4), Some(1.0))
    );
    assert!(has_bind_morph(o.script.as_ref().unwrap()));
    assert!(asset_path(&w.scene, "source").ends_with("m_cube.ply"));
    assert!(asset_path(&w.scene, "target").ends_with("m_scene.glb"));
    let identity = workload_m(&dir, "torus", "torus", 8, 4, 320, 180).unwrap();
    assert_eq!(
        identity.scene.assets["source"].path,
        identity.scene.assets["target"].path
    );
    assert!(matches!(
        workload_m(&dir, "cube", "sphere", 8, 4, 320, 180),
        Err(EngineError::UnknownAsset(_))
    ));
}

#[test]
fn workload_l_mesh_and_points_import_exactly() {
    let dir = scratch("l");
    let mesh = import(&workload_l_mesh(&dir, 1000).unwrap());
    let m = &mesh.meshes[0];
    assert_eq!(m.indices.len(), 3000);
    assert_eq!(m.positions.len(), 1002);
    assert_eq!(m.indices[0..6], [0, 1, 502, 0, 502, 501]);
    assert_eq!(m.indices[6..12], [1, 2, 502, 2, 503, 502]);
    let b = mesh.bounds();
    assert!((b.max[0] - 5.0).abs() < 1e-6 && b.min[0] == 0.0);
    assert!((b.max[1] - 0.01).abs() < 1e-6 && b.min[1] == 0.0);
    for p in &m.positions {
        let z = 0.1 * (0.1 * f64::from(p[0])).sin() * (0.1 * f64::from(p[1])).cos();
        assert!((f64::from(p[2]) - z).abs() < 1e-6);
    }

    // 5001 triangles: one full row, one cell, and half a cell in the incomplete third row.
    let partial = import(&workload_l_mesh(&dir, 5001).unwrap());
    let m = &partial.meshes[0];
    assert_eq!(m.indices.len(), 3 * 5001);
    assert_eq!(m.positions.len(), 5004);
    assert_eq!(m.indices[m.indices.len() - 3..], [2501, 2502, 5002]);

    let points = import(&workload_l_points(&dir, 1000).unwrap());
    let p = &points.points[0];
    assert_eq!(p.positions.len(), 1000);
    let b = points.bounds();
    assert!((b.min[0] - 0.005).abs() < 1e-6 && (b.max[0] - 9.995).abs() < 1e-5);
    assert!((b.min[1] - 0.005).abs() < 1e-6 && (b.max[1] - 0.005).abs() < 1e-6);
    let colors = p.colors.as_ref().unwrap();
    for (i, expected) in [
        (0usize, [0u8, 0]),
        (250, [250, 0]),
        (251, [0, 1]),
        (502, [0, 2]),
        (999, [246, 3]),
    ] {
        assert_eq!(colors[i][..3], [expected[0], expected[1], 127], "point {i}");
    }
    for n in p.normals.as_ref().unwrap() {
        assert_eq!(*n, [0.0, 0.0, 1.0]);
    }
}

#[test]
fn workload_l_files_are_deterministic() {
    let (a, b) = (scratch("l_det_a"), scratch("l_det_b"));
    let read = |p: PathBuf| std::fs::read(p).unwrap();
    assert_eq!(
        read(workload_l_mesh(&a, 777).unwrap()),
        read(workload_l_mesh(&b, 777).unwrap())
    );
    assert_eq!(
        read(workload_l_points(&a, 777).unwrap()),
        read(workload_l_points(&b, 777).unwrap())
    );
    let first = read(workload_l_points(&a, 777).unwrap());
    assert_eq!(first, read(workload_l_points(&a, 777).unwrap()));
}

#[test]
fn v_foreground_height_is_eighty_percent_for_every_shape() {
    let dir = scratch("v_height");
    let (width, height) = (640u32, 360u32);
    for case in [VCase::Cube, VCase::Sphere, VCase::Torus, VCase::Occluder] {
        for yaw in [17.0f32, 53.0] {
            let w = workload_v(&dir, case, yaw, width, height).unwrap();
            let asset = import(&asset_path(&w.scene, "shape"));
            let cam = Camera::from_desc(&w.scene.camera);
            let px: Vec<(f32, f32)> = asset
                .meshes
                .iter()
                .flat_map(|m| m.positions.iter())
                .map(|p| project(&cam, width, height, Vec3::from(*p)))
                .collect();
            let fold = |f: fn(f32, f32) -> f32, init: f32, pick: fn(&(f32, f32)) -> f32| {
                px.iter().map(pick).fold(init, f)
            };
            let left = fold(f32::min, f32::INFINITY, |p| p.0);
            let right = fold(f32::max, f32::NEG_INFINITY, |p| p.0);
            let top = fold(f32::min, f32::INFINITY, |p| p.1);
            let bottom = fold(f32::max, f32::NEG_INFINITY, |p| p.1);
            let h = height as f32;
            let tag = format!("{case:?} yaw {yaw}: x {left}..{right}, y {top}..{bottom}");
            assert!((top - 0.1 * h).abs() < 1.0, "top not at 10%: {tag}");
            assert!((bottom - 0.9 * h).abs() < 1.0, "bottom not at 90%: {tag}");
            assert!(
                ((left + right) * 0.5 - width as f32 * 0.5).abs() < 1.0,
                "not horizontally centred: {tag}"
            );
            // RUBRIC.md line 47 prescribes height (80% +/- 1 px) and centring only; a width
            // beyond 16:9 is allowed solely for the torus (2.57x wider than tall at pitch 19).
            let inside = left >= 0.0 && right <= width as f32;
            if case == VCase::Torus {
                assert!(
                    left < 0.0 && right > width as f32,
                    "expected torus overflow: {tag}"
                );
            } else {
                assert!(inside, "{case:?} must lie entirely inside the frame: {tag}");
            }
        }
    }
}
