//! Text and simple-binary importers (OBJ, STL, PLY, OFF, XYZ) checked against the independent
//! fixture generator's manifest, plus targeted tests for header ordering, truncation and
//! registry dispatch.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::asset::SceneAsset;
use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};
use pck_io::Registry;
use serde_json::Value;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/fixtures");

fn fixture(name: &str) -> PathBuf {
    Path::new(FIXTURES).join(name)
}

fn manifest() -> Vec<Value> {
    let text = std::fs::read_to_string(fixture("manifest.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v["files"].as_array().unwrap().clone()
}

fn import(name: &str) -> SceneAsset {
    Registry::with_defaults()
        .import(&fixture(name), &ImportOptions::default())
        .unwrap()
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("pck_io_text_{}_{name}", std::process::id()))
}

fn f3(v: &Value) -> [f64; 3] {
    let a = v.as_array().unwrap();
    [
        a[0].as_f64().unwrap(),
        a[1].as_f64().unwrap(),
        a[2].as_f64().unwrap(),
    ]
}

fn all_positions(a: &SceneAsset) -> Vec<[f32; 3]> {
    let mut v: Vec<[f32; 3]> = a.meshes.iter().flat_map(|m| m.positions.clone()).collect();
    v.extend(a.points.iter().flat_map(|p| p.positions.clone()));
    v
}

fn world(a: &SceneAsset, p: [f32; 3]) -> [f64; 3] {
    [
        a.origin[0] + f64::from(p[0]),
        a.origin[1] + f64::from(p[1]),
        a.origin[2] + f64::from(p[2]),
    ]
}

fn assert_close(got: [f64; 3], want: [f64; 3], tol: f64, what: &str) {
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "{what}: axis {k} got {g} want {w}");
    }
}

fn check_entry(e: &Value) {
    let name = e["name"].as_str().unwrap();
    let format = e["format"].as_str().unwrap();
    let a = import(name);
    assert_eq!(a.source_format, format, "{name}: source_format");

    let mesh_vertices: usize = a.meshes.iter().map(|m| m.positions.len()).sum();
    let triangles: usize = a.meshes.iter().map(|m| m.indices.len() / 3).sum();
    let points: usize = a.points.iter().map(|p| p.positions.len()).sum();
    let pos = all_positions(&a);

    // OBJ splits a vertex per distinct (v, vt, vn) triple, so compare distinct positions.
    let distinct: HashSet<[u32; 3]> = pos.iter().map(|p| p.map(f32::to_bits)).collect();
    let (counted, summed): (usize, Vec<[f32; 3]>) =
        if format == "obj" && mesh_vertices != e["vertex_count"].as_u64().unwrap() as usize {
            let mut seen = HashSet::new();
            let uniq = pos
                .iter()
                .copied()
                .filter(|p| seen.insert(p.map(f32::to_bits)))
                .collect::<Vec<_>>();
            (distinct.len(), uniq)
        } else {
            (mesh_vertices, pos.clone())
        };
    assert_eq!(
        counted,
        e["vertex_count"].as_u64().unwrap() as usize,
        "{name}: vertex count"
    );
    assert_eq!(
        triangles,
        e["triangle_count"].as_u64().unwrap() as usize,
        "{name}: triangles"
    );
    assert_eq!(
        points,
        e["point_count"].as_u64().unwrap() as usize,
        "{name}: points"
    );

    // World bounds.
    let b = a.bounds();
    assert_close(
        world(&a, b.min),
        f3(&e["bounds_min"]),
        1e-5,
        &format!("{name} bounds min"),
    );
    assert_close(
        world(&a, b.max),
        f3(&e["bounds_max"]),
        1e-5,
        &format!("{name} bounds max"),
    );

    // Attribute presence.
    let has_n = a.meshes.iter().all(|m| m.normals.is_some())
        && a.points.iter().all(|p| p.normals.is_some());
    let has_c =
        a.meshes.iter().all(|m| m.colors.is_some()) && a.points.iter().all(|p| p.colors.is_some());
    assert_eq!(
        has_n,
        e["has_normals"].as_bool().unwrap(),
        "{name}: has_normals"
    );
    assert_eq!(
        has_c,
        e["has_colors"].as_bool().unwrap(),
        "{name}: has_colors"
    );

    // First position (OBJ is emitted in first-use order, so check presence instead).
    let first = f3(&e["first_position"]);
    if format == "obj" && mesh_vertices != e["vertex_count"].as_u64().unwrap() as usize {
        assert!(
            pos.iter().any(|p| {
                let w = world(&a, *p);
                (0..3).all(|k| (w[k] - first[k]).abs() <= 1e-5)
            }),
            "{name}: first position present"
        );
    } else {
        let p0 = a
            .meshes
            .first()
            .map(|m| m.positions[0])
            .or_else(|| a.points.first().map(|p| p.positions[0]))
            .unwrap();
        assert_close(
            world(&a, p0),
            first,
            1e-5,
            &format!("{name} first position"),
        );
    }

    // First colour, exact.
    let c0 = a
        .meshes
        .first()
        .and_then(|m| m.colors.as_ref())
        .or_else(|| a.points.first().and_then(|p| p.colors.as_ref()))
        .map(|c| c[0]);
    match e["first_color"].as_array() {
        None => assert!(c0.is_none() || !has_c, "{name}: unexpected colour"),
        Some(c) => {
            let want: Vec<u8> = c.iter().map(|v| v.as_u64().unwrap() as u8).collect();
            assert_eq!(c0.unwrap().to_vec(), want, "{name}: first colour");
        }
    }

    // Position sum.
    let mut sum = [0.0f64; 3];
    for p in &summed {
        let w = world(&a, *p);
        for (s, c) in sum.iter_mut().zip(w) {
            *s += c;
        }
    }
    assert_close(
        sum,
        f3(&e["position_sum"]),
        1e-2,
        &format!("{name} position sum"),
    );
}

#[test]
fn manifest_text_fixtures_import_as_described() {
    let mut checked = 0;
    for e in manifest() {
        if matches!(
            e["format"].as_str().unwrap(),
            "obj" | "stl" | "ply" | "off" | "xyz"
        ) {
            check_entry(&e);
            checked += 1;
        }
    }
    assert!(checked >= 14, "only {checked} text fixtures found");
}

fn triangles_of(a: &SceneAsset) -> Vec<[[f32; 3]; 3]> {
    a.meshes
        .iter()
        .flat_map(|m| {
            m.indices.chunks(3).map(move |t| {
                [
                    m.positions[t[0] as usize],
                    m.positions[t[1] as usize],
                    m.positions[t[2] as usize],
                ]
            })
        })
        .collect()
}

#[test]
fn binary_stl_with_solid_header_is_binary() {
    let bytes = std::fs::read(fixture("cube_binary_solid.stl")).unwrap();
    assert!(bytes.starts_with(b"solid"));
    assert_eq!(bytes.len(), 84 + 50 * 12);
    let a = import("cube_binary_solid.stl");
    assert_eq!(a.meshes.len(), 1);
    assert_eq!(a.meshes[0].indices.len() / 3, 12);
    assert_eq!(a.meshes[0].positions.len(), 36);
    // Flat normals: every triangle's three vertices share one unit normal.
    let n = a.meshes[0].normals.as_ref().unwrap();
    for t in n.chunks(3) {
        assert_eq!(t[0], t[1]);
        assert_eq!(t[1], t[2]);
        let l = t[0].iter().map(|c| c * c).sum::<f32>().sqrt();
        assert!((l - 1.0).abs() < 1e-5);
    }
}

#[test]
fn ascii_and_binary_stl_agree() {
    let a = triangles_of(&import("cube_ascii.stl"));
    let b = triangles_of(&import("cube_binary.stl"));
    assert_eq!(a.len(), 12);
    assert_eq!(a, b);
}

#[test]
fn obj_negative_indices_equal_positive() {
    let pos = triangles_of(&import("cube.obj"));
    let neg = triangles_of(&import("cube_neg.obj"));
    assert_eq!(pos.len(), 12);
    assert_eq!(pos, neg);
    // cube.obj: v/vt/vn with differing indices -> split path, one vertex per distinct
    // (v, vt, vn) triple: 6 faces x 4 corners = 24.
    assert_eq!(import("cube.obj").meshes[0].positions.len(), 24);
    // cube_neg.obj: v//vn where the 6 face normals never equal the 8 position indices, so it
    // also splits: each face's 4 corners carry that face's normal, 6 x 4 = 24 distinct pairs.
    assert_eq!(import("cube_neg.obj").meshes[0].positions.len(), 24);
}

fn import_obj_text(name: &str, text: &str) -> SceneAsset {
    let p = temp_path(name);
    std::fs::write(&p, text).unwrap();
    let a = Registry::with_defaults()
        .import(&p, &ImportOptions::default())
        .unwrap();
    std::fs::remove_file(&p).unwrap();
    a
}

#[test]
fn obj_unified_indices_keep_file_order_and_attributes() {
    let a = import_obj_text(
        "unified.obj",
        "v 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 1 1 0 0 0 1\nv 0 1 0 1 1 1\n\
         vn 0 0 1\nvn 0 1 0\nvn 1 0 0\nvn 0 0 -1\n\
         f 1//1 2//2 3//3\nf 1//1 3//3 4//4\n",
    );
    assert_eq!(a.meshes.len(), 1);
    let m = &a.meshes[0];
    assert_eq!(
        m.positions,
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0]
        ]
    );
    assert_eq!(m.indices, vec![0, 1, 2, 0, 2, 3]);
    assert_eq!(
        m.normals.as_ref().unwrap(),
        &vec![
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0]
        ]
    );
    assert_eq!(
        m.colors.as_ref().unwrap(),
        &vec![
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 255, 255]
        ]
    );
}

#[test]
fn obj_p_lines_become_points() {
    let a = import_obj_text(
        "loose.obj",
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 5 5 5\nv 6 6 6\nf 1 2 3\np 4 5\n",
    );
    assert_eq!(a.meshes.len(), 1);
    assert_eq!(a.meshes[0].positions.len(), 3);
    assert_eq!(a.meshes[0].indices, vec![0, 1, 2]);
    assert_eq!(a.points.len(), 1);
    assert_eq!(
        a.points[0].positions,
        vec![[5.0, 5.0, 5.0], [6.0, 6.0, 6.0]]
    );
}

#[test]
fn obj_point_only_file_keeps_normals() {
    let a = import_obj_text(
        "points.obj",
        "v 1 2 3\nv 4 5 6\nv 7 8 9\nvn 0 0 1\nvn 0 1 0\nvn 1 0 0\n",
    );
    assert!(a.meshes.is_empty());
    let p = &a.points[0];
    assert_eq!(
        p.positions,
        vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    );
    assert_eq!(
        p.normals.as_ref().unwrap(),
        &vec![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    );
}

#[test]
fn obj_unreferenced_vertices_stay_in_single_mesh() {
    let a = import_obj_text("unref.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 9 9 9\nf 1 2 3\n");
    assert_eq!(a.meshes[0].positions.len(), 4);
    assert!(a.points.is_empty());
}

#[test]
fn obj_material_is_linear_from_srgb() {
    let a = import("cube.obj");
    let m = &a.materials[a.meshes[0].material.unwrap()];
    assert_eq!(m.name, "red");
    let lin = |c: f64| {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    for (got, srgb) in m.base_color.iter().zip([0.8, 0.2, 0.1]) {
        assert!(
            (f64::from(*got) - lin(srgb)).abs() < 1e-5,
            "{got} vs {}",
            lin(srgb)
        );
    }
    assert!((m.base_color[3] - 1.0).abs() < 1e-6);
}

#[test]
fn obj_missing_mtl_is_not_an_error() {
    let p = temp_path("nomtl.obj");
    std::fs::write(
        &p,
        "mtllib nothere.mtl\nusemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    )
    .unwrap();
    let a = Registry::with_defaults()
        .import(&p, &ImportOptions::default())
        .unwrap();
    std::fs::remove_file(&p).unwrap();
    assert_eq!(a.meshes[0].indices, vec![0, 1, 2]);
    assert!(a.meshes[0].material.is_some());
}

fn f32le(v: f32) -> [u8; 4] {
    v.to_le_bytes()
}

#[test]
fn ply_reordered_and_unknown_properties() {
    let mut d = Vec::new();
    d.extend_from_slice(
        b"ply\nformat binary_little_endian 1.0\ncomment shuffled\n\
          element extra 2\nproperty list uchar float vals\n\
          element vertex 2\nproperty uchar blue\nproperty float nx\nproperty float z\n\
          property float x\nproperty uchar green\nproperty float ny\nproperty float y\n\
          property uchar red\nproperty float nz\nproperty float confidence\n\
          property list uchar float junk\nend_header\n",
    );
    // Unknown element records come first: 2 values, then 0 values.
    d.push(2);
    d.extend_from_slice(&f32le(9.0));
    d.extend_from_slice(&f32le(8.0));
    d.push(0);
    // (x, y, z, r, g, b, n)
    let verts = [
        ([1.0f32, 2.0, 3.0], [10u8, 20, 30], [0.0f32, 0.0, 1.0]),
        ([-4.0, 5.5, 6.25], [200, 100, 50], [1.0, 0.0, 0.0]),
    ];
    for (p, c, n) in verts {
        d.push(c[2]);
        d.extend_from_slice(&f32le(n[0]));
        d.extend_from_slice(&f32le(p[2]));
        d.extend_from_slice(&f32le(p[0]));
        d.push(c[1]);
        d.extend_from_slice(&f32le(n[1]));
        d.extend_from_slice(&f32le(p[1]));
        d.push(c[0]);
        d.extend_from_slice(&f32le(n[2]));
        d.extend_from_slice(&f32le(0.5)); // confidence
        d.push(3); // junk list
        for _ in 0..3 {
            d.extend_from_slice(&f32le(7.0));
        }
    }
    let p = temp_path("shuffled.ply");
    std::fs::write(&p, &d).unwrap();
    let a = Registry::with_defaults()
        .import(&p, &ImportOptions::default())
        .unwrap();
    std::fs::remove_file(&p).unwrap();
    let pts = &a.points[0];
    assert_eq!(pts.positions, vec![[1.0, 2.0, 3.0], [-4.0, 5.5, 6.25]]);
    assert_eq!(
        pts.colors.as_ref().unwrap(),
        &vec![[10, 20, 30, 255], [200, 100, 50, 255]]
    );
    assert_eq!(
        pts.normals.as_ref().unwrap(),
        &vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    );
}

#[test]
fn ply_ascii_faces_are_fan_triangulated() {
    let a = import("cube_ascii.ply");
    assert_eq!(a.meshes[0].indices.len(), 36);
    assert_eq!(a.meshes[0].positions.len(), 8);
    assert!(a.points.is_empty());
}

#[test]
fn truncated_binary_fixtures_are_typed_parse_errors() {
    for name in ["cube_binary.stl", "sphere_le.ply", "cloud_be.ply"] {
        let bytes = std::fs::read(fixture(name)).unwrap();
        let cut = bytes.len() * 60 / 100;
        let p = temp_path(&format!("trunc_{name}"));
        std::fs::write(&p, &bytes[..cut]).unwrap();
        let r = Registry::with_defaults().import(&p, &ImportOptions::default());
        std::fs::remove_file(&p).unwrap();
        match r {
            Err(IoError::Parse { offset, .. }) => assert!(offset as usize <= cut, "{name}"),
            other => panic!("{name}: expected parse error, got {other:?}"),
        }
    }
}

#[test]
fn unknown_extension_and_content_is_unsupported() {
    let p = temp_path("mystery.zzz");
    std::fs::write(&p, b"\x01\x02 nothing recognisable here").unwrap();
    let r = Registry::with_defaults().import(&p, &ImportOptions::default());
    std::fs::remove_file(&p).unwrap();
    match r {
        Err(IoError::Unsupported(m)) => assert!(m.contains("mystery.zzz"), "{m}"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

struct MagicImporter;

impl Importer for MagicImporter {
    fn name(&self) -> &'static str {
        "magic"
    }
    fn extensions(&self) -> &'static [&'static str] {
        &["magic"]
    }
    fn sniff(&self, head: &[u8]) -> bool {
        head.starts_with(b"TEST")
    }
    fn import(&self, _path: &Path, _opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        Ok(SceneAsset {
            points: vec![pck_core::asset::PointData {
                positions: vec![[1.0, 2.0, 3.0]],
                ..Default::default()
            }],
            source_format: "magic".to_string(),
            ..SceneAsset::default()
        })
    }
}

#[test]
fn registered_sniffing_importer_beats_extension() {
    let mut reg = Registry::with_defaults();
    reg.register_importer(Box::new(MagicImporter));
    // The content says TEST, the extension says OBJ: content wins.
    let p = temp_path("magic_content.obj");
    std::fs::write(&p, b"TEST\nv 0 0 0\n").unwrap();
    let a = reg.import(&p, &ImportOptions::default()).unwrap();
    assert_eq!(a.source_format, "magic");
    assert_eq!(a.points[0].positions, vec![[1.0, 2.0, 3.0]]);
    assert_eq!(reg.importer_for(&p, b"TEST").unwrap().name(), "magic");
    // Without the magic the extension routes to OBJ.
    assert_eq!(reg.importer_for(&p, b"v 0").unwrap().name(), "obj");
    std::fs::remove_file(&p).unwrap();
    assert!(reg.import_extensions().contains(&"magic"));
}

#[test]
fn xyz_header_order_maps_columns() {
    let p = temp_path("reordered.xyz");
    std::fs::write(&p, "b g r z y x\n30 20 10 3 2 1\n60,50,40,6,5,4\n").unwrap();
    let a = Registry::with_defaults()
        .import(&p, &ImportOptions::default())
        .unwrap();
    std::fs::remove_file(&p).unwrap();
    let pts = &a.points[0];
    assert_eq!(pts.positions, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    assert_eq!(
        pts.colors.as_ref().unwrap(),
        &vec![[10, 20, 30, 255], [40, 50, 60, 255]]
    );
    assert!(pts.normals.is_none());
}

#[test]
fn large_coordinates_recenter_into_origin() {
    let p = temp_path("large.xyz");
    std::fs::write(&p, "2000000 3000000 -4000000\n2000010 3000020 -4000030\n").unwrap();
    let reg = Registry::with_defaults();
    let a = reg.import(&p, &ImportOptions::default()).unwrap();
    assert_eq!(a.origin, [2_000_005.0, 3_000_010.0, -4_000_015.0]);
    assert_eq!(a.points[0].positions[0], [-5.0, -10.0, 15.0]);
    assert_eq!(a.points[0].positions[1], [5.0, 10.0, -15.0]);
    let raw = ImportOptions {
        recenter: false,
        ..ImportOptions::default()
    };
    let b = reg.import(&p, &raw).unwrap();
    std::fs::remove_file(&p).unwrap();
    assert_eq!(b.origin, [0.0; 3]);
    assert_eq!(
        b.points[0].positions[1],
        [2_000_010.0, 3_000_020.0, -4_000_030.0]
    );
}

#[test]
fn max_points_keeps_deterministic_stride() {
    let p = temp_path("stride.xyz");
    let text: String = (0..100).map(|i| format!("{i} 0 0\n")).collect();
    std::fs::write(&p, text).unwrap();
    let opts = ImportOptions {
        max_points: Some(30),
        ..ImportOptions::default()
    };
    let a = Registry::with_defaults().import(&p, &opts).unwrap();
    std::fs::remove_file(&p).unwrap();
    // ceil(100 / 30) = 4 -> indices 0, 4, ..., 96.
    let xs: Vec<f32> = a.points[0].positions.iter().map(|q| q[0]).collect();
    assert_eq!(xs.len(), 25);
    assert_eq!(xs[1], 4.0);
    assert_eq!(xs[24], 96.0);
}

#[test]
fn off_comments_and_counts_on_header_line() {
    let p = temp_path("inline.off");
    std::fs::write(
        &p,
        "# made by hand\nOFF 4 1 0\n0 0 0\n1 0 0 # corner\n1 1 0\n0 1 0\n4 0 1 2 3 9 9 9\n",
    )
    .unwrap();
    let a = Registry::with_defaults()
        .import(&p, &ImportOptions::default())
        .unwrap();
    std::fs::remove_file(&p).unwrap();
    assert_eq!(a.meshes[0].indices, vec![0, 1, 2, 0, 2, 3]);
}
