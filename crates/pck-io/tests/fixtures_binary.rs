//! Binary-format importer tests (glTF/GLB, LAS/LAZ, PCD) driven by the fixture manifest.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use pck_core::asset::{Geometry, SceneAsset};
use pck_io::formats::gltf2::GltfImporter;
use pck_io::formats::las_io::LasImporter;
use pck_io::formats::pcd::PcdImporter;
use pck_io::{ImportOptions, Importer};
use serde_json::Value;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/fixtures");

fn manifest() -> Vec<Value> {
    let text = std::fs::read_to_string(format!("{FIXTURES}/manifest.json")).unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    v["files"].as_array().unwrap().clone()
}

fn entry(name: &str) -> Value {
    manifest()
        .into_iter()
        .find(|e| e["name"] == name)
        .unwrap_or_else(|| panic!("{name} missing from manifest"))
}

fn importer_for(format: &str) -> Option<Box<dyn Importer>> {
    match format {
        "gltf" => Some(Box::new(GltfImporter)),
        "las" => Some(Box::new(LasImporter)),
        "pcd" => Some(Box::new(PcdImporter)),
        _ => None,
    }
}

fn import_fixture(name: &str) -> SceneAsset {
    let format = entry(name)["format"].as_str().unwrap().to_string();
    let imp = importer_for(&format).unwrap();
    imp.import(
        &PathBuf::from(FIXTURES).join(name),
        &ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("pck_io_binary_{}_{name}", std::process::id()))
}

fn triple(v: &Value) -> [f64; 3] {
    let a = v.as_array().unwrap();
    [
        a[0].as_f64().unwrap(),
        a[1].as_f64().unwrap(),
        a[2].as_f64().unwrap(),
    ]
}

fn close3(what: &str, got: [f64; 3], want: [f64; 3], tol: f64) {
    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "{what}[{k}]: got {g} want {w} (tol {tol})"
        );
    }
}

/// Positions and colours of one instance of the first geometry, in world space.
fn first_instance(asset: &SceneAsset) -> ([f64; 3], Option<[u8; 4]>) {
    let (g, m) = asset.instances()[0];
    let (p, c) = match g {
        Geometry::Mesh(k) => (
            asset.meshes[k].positions[0],
            asset.meshes[k].colors.as_ref().map(|c| c[0]),
        ),
        Geometry::Points(k) => (
            asset.points[k].positions[0],
            asset.points[k].colors.as_ref().map(|c| c[0]),
        ),
    };
    let w = m.transform_point3(p.into());
    (
        [
            f64::from(w.x) + asset.origin[0],
            f64::from(w.y) + asset.origin[1],
            f64::from(w.z) + asset.origin[2],
        ],
        c,
    )
}

fn world_sum(asset: &SceneAsset) -> [f64; 3] {
    let mut s = [0.0f64; 3];
    for (g, m) in asset.instances() {
        let pos = match g {
            Geometry::Mesh(k) => &asset.meshes[k].positions,
            Geometry::Points(k) => &asset.points[k].positions,
        };
        for p in pos {
            let w = m.transform_point3((*p).into());
            s[0] += f64::from(w.x) + asset.origin[0];
            s[1] += f64::from(w.y) + asset.origin[1];
            s[2] += f64::from(w.z) + asset.origin[2];
        }
    }
    s
}

#[test]
fn manifest_entries_match_imports() {
    let mut checked = 0;
    for e in manifest() {
        let format = e["format"].as_str().unwrap();
        if importer_for(format).is_none() {
            continue;
        }
        let name = e["name"].as_str().unwrap();
        let asset = import_fixture(name);
        let is_las = format == "las";
        let vertices: usize = asset.meshes.iter().map(|m| m.positions.len()).sum();
        let triangles: usize = asset.meshes.iter().map(|m| m.indices.len() / 3).sum();
        let points: usize = asset.points.iter().map(|p| p.positions.len()).sum();
        assert_eq!(
            vertices as u64,
            e["vertex_count"].as_u64().unwrap(),
            "{name} vertices"
        );
        assert_eq!(
            triangles as u64,
            e["triangle_count"].as_u64().unwrap(),
            "{name} triangles"
        );
        assert_eq!(
            points as u64,
            e["point_count"].as_u64().unwrap(),
            "{name} points"
        );

        let b = asset.bounds();
        let tol = if is_las { 0.002 } else { 1e-5 };
        let lo = [
            f64::from(b.min[0]) + asset.origin[0],
            f64::from(b.min[1]) + asset.origin[1],
            f64::from(b.min[2]) + asset.origin[2],
        ];
        let hi = [
            f64::from(b.max[0]) + asset.origin[0],
            f64::from(b.max[1]) + asset.origin[1],
            f64::from(b.max[2]) + asset.origin[2],
        ];
        close3(
            &format!("{name} bounds_min"),
            lo,
            triple(&e["bounds_min"]),
            tol,
        );
        close3(
            &format!("{name} bounds_max"),
            hi,
            triple(&e["bounds_max"]),
            tol,
        );

        let has_normals = asset.meshes.iter().any(|m| m.normals.is_some())
            || asset.points.iter().any(|p| p.normals.is_some());
        let has_colors = asset.meshes.iter().any(|m| m.colors.is_some())
            || asset.points.iter().any(|p| p.colors.is_some());
        assert_eq!(
            has_normals,
            e["has_normals"].as_bool().unwrap(),
            "{name} has_normals"
        );
        assert_eq!(
            has_colors,
            e["has_colors"].as_bool().unwrap(),
            "{name} has_colors"
        );

        let (first, color) = first_instance(&asset);
        close3(
            &format!("{name} first_position"),
            first,
            triple(&e["first_position"]),
            tol,
        );
        match e["first_color"].as_array() {
            Some(want) => {
                let got = color.unwrap_or_else(|| panic!("{name}: first colour missing"));
                for (k, (g, w)) in got.iter().zip(want).enumerate() {
                    let w = w.as_i64().unwrap();
                    assert!(
                        (i64::from(*g) - w).abs() <= 1,
                        "{name} first_color[{k}]: got {g} want {w}"
                    );
                }
            }
            None => assert!(color.is_none(), "{name}: first colour should be absent"),
        }

        let sum_tol = if is_las { 1.0 } else { 0.01 };
        let want_sum = triple(&e["position_sum"]);
        let got_sum = world_sum(&asset);
        for (k, (g, w)) in got_sum.iter().zip(&want_sum).enumerate() {
            let slack = if is_las { 0.0 } else { 1e-5 * w.abs() };
            assert!(
                (g - w).abs() <= sum_tol + slack,
                "{name} position_sum[{k}]: got {g} want {w}"
            );
        }
        checked += 1;
    }
    assert!(
        checked >= 6,
        "expected at least 6 binary fixtures, saw {checked}"
    );
}

#[test]
fn cube_gltf_has_two_level_hierarchy() {
    let a = import_fixture("cube.gltf");
    assert_eq!(a.nodes.len(), 2);
    assert_eq!(a.nodes[0].parent, None);
    assert_eq!(a.nodes[1].parent, Some(0));
    let t = a.nodes[0].local.w_axis;
    assert_eq!([t.x, t.y, t.z], [10.0, 0.0, 0.0]);
    let l = a.nodes[1].local;
    assert_eq!([l.x_axis.x, l.y_axis.y, l.z_axis.z], [2.0, 2.0, 2.0]);
    assert!(a.nodes[0].geometry.is_empty());
    assert_eq!(a.nodes[1].geometry, vec![Geometry::Mesh(0)]);
    assert_eq!(a.meshes[0].indices.len(), 36);
    let b = a.bounds();
    assert!((b.min[0] - 9.0).abs() < 1e-5 && (b.max[0] - 11.0).abs() < 1e-5);
    assert_eq!(a.source_format, "gltf");
}

#[test]
fn scene_glb_has_materials_textures_and_points() {
    let e = entry("scene.glb");
    let a = import_fixture("scene.glb");
    assert_eq!(a.nodes.len() as u64, e["node_count"].as_u64().unwrap());
    assert_eq!(
        (a.meshes.len() + a.points.len()) as u64,
        e["mesh_count"].as_u64().unwrap()
    );
    assert_eq!(a.meshes.len(), 2);
    assert_eq!(a.points.len(), 1);
    assert_eq!(a.points[0].positions.len(), 100);
    let blue = a
        .materials
        .iter()
        .find(|m| {
            m.base_color
                .iter()
                .zip([0.2f32, 0.4, 0.8, 1.0])
                .all(|(g, w)| (g - w).abs() < 1e-6)
        })
        .expect("material with base_color (0.2, 0.4, 0.8, 1.0)");
    assert!(blue.base_color_texture.is_none());
    let size = e["texture_size"].as_u64().unwrap() as u32;
    assert_eq!(size, 4);
    let textured = a
        .materials
        .iter()
        .find_map(|m| m.base_color_texture)
        .expect("textured material");
    let tex = &a.textures[textured];
    assert_eq!((tex.width, tex.height), (4, 4));
    assert_eq!(tex.rgba8.len(), 4 * 4 * 4);
    assert!(a.meshes.iter().any(|m| m.uvs.is_some()));
    assert!(a.points[0].colors.is_some());
    assert!(a.meshes.iter().all(|m| m.weight == 1.0));
}

#[test]
fn las_versions_agree_point_for_point() {
    let a = import_fixture("cloud_12.las");
    let b = import_fixture("cloud_14.las");
    let (pa, pb) = (&a.points[0], &b.points[0]);
    assert_eq!(pa.positions.len(), 1000);
    assert_eq!(pa.positions.len(), pb.positions.len());
    for (p, q) in pa.positions.iter().zip(&pb.positions) {
        for (k, ((s, t), (oa, ob))) in p
            .iter()
            .zip(q)
            .zip(a.origin.iter().zip(&b.origin))
            .enumerate()
        {
            let wa = f64::from(*s) + oa;
            let wb = f64::from(*t) + ob;
            assert!((wa - wb).abs() <= 0.002, "axis {k}: {wa} vs {wb}");
        }
    }
    assert!((pa.positions[0][0] as f64 + a.origin[0] - 500_000.0).abs() < 5.0);
    assert!(pa.normals.is_none() && pa.colors.is_some());
    assert_eq!(pa.name, "cloud_12");
    assert_eq!(pa.colors.as_ref().unwrap()[0][3], 255);
}

#[test]
fn las_recenter_off_and_max_points() {
    let path = PathBuf::from(FIXTURES).join("cloud_12.las");
    let opts = ImportOptions {
        recenter: false,
        max_points: Some(300),
        ..ImportOptions::default()
    };
    let a = LasImporter.import(&path, &opts).unwrap();
    assert_eq!(a.origin, [0.0; 3]);
    // ceil(1000 / 300) = 4 -> keep every 4th point: 250.
    assert_eq!(a.points[0].positions.len(), 250);
    let full = import_fixture("cloud_12.las");
    let want = f64::from(full.points[0].positions[4][0]) + full.origin[0];
    assert!((f64::from(a.points[0].positions[1][0]) - want).abs() < 0.5);
}

fn write_pcd(name: &str, header: &str, body: &[u8]) -> PathBuf {
    let mut bytes = header.as_bytes().to_vec();
    bytes.extend_from_slice(body);
    let path = temp_path(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn pcd_reordered_fields_with_integer_rgb() {
    let header = "# .PCD v0.7\nVERSION 0.7\nFIELDS rgb z y x\nSIZE 4 4 4 4\nTYPE U F F F\nCOUNT 1 1 1 1\nWIDTH 4\nHEIGHT 1\nPOINTS 4\nDATA binary\n";
    let rows: [(u32, [f32; 3]); 4] = [
        (0x00FF_8040, [1.0, 2.0, 3.0]),
        (0x0000_00FF, [4.0, 5.0, 6.0]),
        (0x0010_2030, [f32::NAN, 0.0, 0.0]),
        (0x00AA_BBCC, [7.0, 8.0, 9.0]),
    ];
    let mut body = Vec::new();
    for (rgb, [x, y, z]) in rows {
        body.extend_from_slice(&rgb.to_le_bytes());
        body.extend_from_slice(&f32_bytes(&[z, y, x]));
    }
    let path = write_pcd("reordered.pcd", header, &body);
    let a = PcdImporter
        .import(&path, &ImportOptions::default())
        .unwrap();
    let _ = std::fs::remove_file(&path);
    let p = &a.points[0];
    assert_eq!(
        p.positions,
        vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    );
    assert_eq!(
        p.colors.as_ref().unwrap(),
        &vec![
            [0xFF, 0x80, 0x40, 255],
            [0, 0, 0xFF, 255],
            [0xAA, 0xBB, 0xCC, 255]
        ]
    );
    assert!(p.normals.is_none());
}

#[test]
fn pcd_ascii_float_and_integer_rgb_and_unknown_fields() {
    let header = "VERSION .7\nFIELDS x label rgb y z\nSIZE 4 4 4 4 4\nTYPE F U F F F\nCOUNT 1 2 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n";
    let float_rgb = f32::from_bits(0x0012_3456);
    let body = format!("1 9 9 {float_rgb:e} 2 3\n4 9 9 {} 5 6\n", 0x00AB_CDEFu32);
    let path = write_pcd("ascii_rgb.pcd", header, body.as_bytes());
    let a = PcdImporter
        .import(&path, &ImportOptions::default())
        .unwrap();
    let _ = std::fs::remove_file(&path);
    let p = &a.points[0];
    assert_eq!(p.positions, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    assert_eq!(
        p.colors.as_ref().unwrap(),
        &vec![[0x12, 0x34, 0x56, 255], [0xAB, 0xCD, 0xEF, 255]]
    );
}

fn pcd_compressed(
    tag: &str,
    points: usize,
    fields: &str,
    comp: &[u8],
    uncompressed: usize,
) -> PathBuf {
    let header = format!(
        "VERSION .7\nFIELDS {fields}\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH {points}\nHEIGHT 1\nPOINTS {points}\nDATA binary_compressed\n"
    );
    let mut body = (comp.len() as u32).to_le_bytes().to_vec();
    body.extend_from_slice(&(uncompressed as u32).to_le_bytes());
    body.extend_from_slice(comp);
    write_pcd(&format!("compressed_{tag}.pcd"), &header, &body)
}

#[test]
fn pcd_binary_compressed_literal_runs() {
    // Struct-of-arrays: x x x, y y y, z z z -> 36 bytes = literal run of 32 + literal run of 4.
    let raw = f32_bytes(&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0, -1.0, -2.0, -3.0]);
    let mut comp = vec![31u8];
    comp.extend_from_slice(&raw[..32]);
    comp.push(3);
    comp.extend_from_slice(&raw[32..]);
    let path = pcd_compressed("literal", 3, "x y z", &comp, raw.len());
    let a = PcdImporter
        .import(&path, &ImportOptions::default())
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        a.points[0].positions,
        vec![[1.0, 10.0, -1.0], [2.0, 20.0, -2.0], [3.0, 30.0, -3.0]]
    );
}

#[test]
fn pcd_binary_compressed_back_references() {
    let one = 1.0f32.to_le_bytes();
    let mut comp = vec![3u8];
    comp.extend_from_slice(&one);
    // x column: copy 12 bytes from 4 bytes back (overlapping): ctrl = 7 << 5, extra = 12 - 9, offset - 1 = 3.
    comp.extend_from_slice(&[0xE0, 3, 3]);
    // y column: literal of 16 bytes.
    comp.push(15);
    comp.extend_from_slice(&f32_bytes(&[0.0, 1.0, 2.0, 3.0]));
    // z column: literal 4 bytes (5.0), short back-reference len 4 from offset 4, literal 8 bytes.
    comp.push(3);
    comp.extend_from_slice(&5.0f32.to_le_bytes());
    comp.extend_from_slice(&[(2 << 5), 3]);
    comp.push(7);
    comp.extend_from_slice(&f32_bytes(&[6.0, 7.0]));
    let path = pcd_compressed("backref", 4, "x y z", &comp, 48);
    let a = PcdImporter
        .import(&path, &ImportOptions::default())
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        a.points[0].positions,
        vec![
            [1.0, 0.0, 5.0],
            [1.0, 1.0, 5.0],
            [1.0, 2.0, 6.0],
            [1.0, 3.0, 7.0]
        ]
    );
}

#[test]
fn pcd_corrupt_compressed_stream_is_an_error() {
    // Back-reference before any output.
    let path = pcd_compressed("corrupt", 1, "x y z", &[0x40, 0], 12);
    let r = PcdImporter.import(&path, &ImportOptions::default());
    let _ = std::fs::remove_file(&path);
    assert!(r.is_err());
}

fn truncated_import(name: &str, importer: &dyn Importer) {
    let bytes = std::fs::read(Path::new(FIXTURES).join(name)).unwrap();
    let cut = bytes.len() * 6 / 10;
    let path = temp_path(&format!("trunc_{name}"));
    std::fs::write(&path, &bytes[..cut]).unwrap();
    let r = importer.import(&path, &ImportOptions::default());
    let _ = std::fs::remove_file(&path);
    assert!(r.is_err(), "{name} truncated at 60% must fail");
}

#[test]
fn truncated_files_are_errors() {
    truncated_import("scene.glb", &GltfImporter);
    truncated_import("cloud_12.las", &LasImporter);
    truncated_import("cloud_binary.pcd", &PcdImporter);
}

#[test]
fn sniffing() {
    assert!(GltfImporter.sniff(b"glTF\x02\0\0\0"));
    assert!(GltfImporter.sniff(b"  \n{ \"asset\": {\"version\":\"2.0\"} }"));
    assert!(!GltfImporter.sniff(b"{ \"other\": 1 }"));
    assert!(LasImporter.sniff(b"LASF\0\0"));
    assert!(!LasImporter.sniff(b"LAZF"));
    assert!(PcdImporter.sniff(b"# .PCD v.7\n"));
    assert!(PcdImporter.sniff(b"VERSION .7\nFIELDS x y z\n"));
    assert!(!PcdImporter.sniff(b"ply\nformat ascii 1.0\n"));
    assert_eq!(GltfImporter.extensions(), &["gltf", "glb"]);
    assert_eq!(LasImporter.name(), "las");
    assert_eq!(PcdImporter.extensions(), &["pcd"]);
}

fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |a, (i, &b)| a | (u32::from(b) << (16 - 8 * i)));
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(char::from(T[((n >> (18 - 6 * k)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[test]
fn strip_and_fan_primitives_convert_to_triangle_lists() {
    let positions: Vec<f32> = (0..5u8)
        .flat_map(|i| [f32::from(i), f32::from(i % 2), 0.0])
        .collect();
    let uri = base64(&f32_bytes(&positions));
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0,1,2]}}],
"nodes":[{{"mesh":0}},{{"mesh":1}},{{"mesh":2}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"mode":5}}]}},
{{"primitives":[{{"attributes":{{"POSITION":0}},"mode":6}}]}},
{{"primitives":[{{"attributes":{{"POSITION":0}},"mode":1}}]}}],
"accessors":[{{"bufferView":0,"componentType":5126,"count":5,"type":"VEC3","min":[0,0,0],"max":[4,1,0]}}],
"bufferViews":[{{"buffer":0,"byteLength":60}}],
"buffers":[{{"byteLength":60,"uri":"data:application/octet-stream;base64,{uri}"}}]}}"#
    );
    let path = temp_path("modes.gltf");
    std::fs::write(&path, json).unwrap();
    let a = GltfImporter
        .import(&path, &ImportOptions::default())
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(a.meshes.len(), 2, "line primitives are skipped");
    assert_eq!(a.nodes.len(), 3);
    assert!(a.nodes[2].geometry.is_empty());
    assert_eq!(a.meshes[0].positions.len(), 5);
    assert_eq!(a.meshes[0].indices, vec![0, 1, 2, 2, 1, 3, 2, 3, 4]);
    assert_eq!(a.meshes[1].indices, vec![0, 1, 2, 0, 2, 3, 0, 3, 4]);
}

#[test]
fn missing_file_is_an_error() {
    let missing = temp_path("does_not_exist.glb");
    assert!(GltfImporter
        .import(&missing, &ImportOptions::default())
        .is_err());
    assert!(LasImporter
        .import(&missing, &ImportOptions::default())
        .is_err());
    assert!(PcdImporter
        .import(&missing, &ImportOptions::default())
        .is_err());
}
