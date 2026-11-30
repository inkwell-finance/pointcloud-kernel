//! Export-then-import round trips for every exporter plus independent byte-level decoding.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::needless_range_loop
)]

use glam::Vec3;
use pck_core::asset::{Geometry, PointData, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::{Exporter, ImportOptions};
use pck_io::export::glb::GlbExporter;
use pck_io::export::las_io::LasExporter;
use pck_io::export::obj::ObjExporter;
use pck_io::export::ply::PlyExporter;
use pck_io::export::xyz::XyzExporter;
use pck_io::Registry;
use std::path::PathBuf;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/fixtures");

#[derive(Clone, Debug)]
struct V {
    pos: [f64; 3],
    col: Option<[u8; 4]>,
    nrm: Option<[f32; 3]>,
}

struct Soup {
    verts: Vec<V>,
    tris: usize,
    has_colors: bool,
    has_normals: bool,
}

/// Independent re-implementation of the flattening rules: meshes first, then points.
fn soup(a: &SceneAsset) -> Soup {
    let inst = a.instances();
    let mut verts = Vec::new();
    let mut tris = 0;
    let mut any_col = false;
    let mut all_nrm = true;
    let mut push = |pos: &[[f32; 3]],
                    nrm: Option<&Vec<[f32; 3]>>,
                    col: Option<&Vec<[u8; 4]>>,
                    m: glam::Mat4| {
        if pos.is_empty() {
            return;
        }
        any_col |= col.is_some();
        all_nrm &= nrm.is_some();
        let nm = m.inverse().transpose();
        for (i, p) in pos.iter().enumerate() {
            let w = m.transform_point3(Vec3::from(*p));
            verts.push(V {
                pos: [
                    a.origin[0] + f64::from(w.x),
                    a.origin[1] + f64::from(w.y),
                    a.origin[2] + f64::from(w.z),
                ],
                col: col.map(|c| c[i]),
                nrm: nrm.map(|n| {
                    nm.transform_vector3(Vec3::from(n[i]))
                        .normalize_or_zero()
                        .to_array()
                }),
            });
        }
    };
    for (g, m) in &inst {
        if let Geometry::Mesh(k) = *g {
            let me = &a.meshes[k];
            tris += if me.positions.is_empty() {
                0
            } else {
                me.indices.len() / 3
            };
            push(&me.positions, me.normals.as_ref(), me.colors.as_ref(), *m);
        }
    }
    for (g, m) in &inst {
        if let Geometry::Points(k) = *g {
            let p = &a.points[k];
            push(&p.positions, p.normals.as_ref(), p.colors.as_ref(), *m);
        }
    }
    Soup {
        verts,
        tris,
        has_colors: any_col,
        has_normals: all_nrm,
    }
}

fn bounds(s: &Soup) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in &s.verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v.pos[k]);
            hi[k] = hi[k].max(v.pos[k]);
        }
    }
    (lo, hi)
}

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("pck-roundtrip-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn import(path: &std::path::Path) -> SceneAsset {
    Registry::with_defaults()
        .import(path, &ImportOptions::default())
        .unwrap_or_else(|e| panic!("import {}: {e}", path.display()))
}

fn exporters() -> Vec<(&'static str, Box<dyn Exporter>)> {
    vec![
        ("ply", Box::new(PlyExporter)),
        ("xyz", Box::new(XyzExporter)),
        ("csv", Box::new(XyzExporter)),
        ("las", Box::new(LasExporter)),
        ("obj", Box::new(ObjExporter)),
        ("glb", Box::new(GlbExporter)),
    ]
}

fn roundtrip_fixture(name: &str) {
    let src = import(&PathBuf::from(FIXTURES).join(name));
    let a = soup(&src);
    assert!(!a.verts.is_empty(), "{name}: fixture has no vertices");
    let stem = name.replace('.', "_");
    for (ext, ex) in exporters() {
        // Text point formats cannot tell a colour triple from a normal triple.
        if (ext == "xyz" || ext == "csv") && a.has_normals && !a.has_colors {
            continue;
        }
        let out = dir().join(format!("{stem}.{ext}"));
        ex.export(&src, &out).unwrap();
        let back = import(&out);
        let b = soup(&back);
        let what = format!("{name} -> {ext}");
        assert_eq!(b.verts.len(), a.verts.len(), "{what}: vertex count");
        if matches!(ext, "ply" | "obj" | "glb") {
            assert_eq!(b.tris, a.tris, "{what}: triangle count");
        }
        let tol = if ext == "las" { 0.002 } else { 1e-4 };
        let (alo, ahi) = bounds(&a);
        let (blo, bhi) = bounds(&b);
        for k in 0..3 {
            assert!(
                (alo[k] - blo[k]).abs() <= tol,
                "{what}: min[{k}] {} vs {}",
                alo[k],
                blo[k]
            );
            assert!(
                (ahi[k] - bhi[k]).abs() <= tol,
                "{what}: max[{k}] {} vs {}",
                ahi[k],
                bhi[k]
            );
        }
        for (i, (x, y)) in a.verts.iter().zip(&b.verts).enumerate() {
            for k in 0..3 {
                assert!(
                    (x.pos[k] - y.pos[k]).abs() <= tol,
                    "{what}: vertex {i} axis {k}"
                );
            }
            if a.has_colors {
                let xc = x.col.unwrap_or([255; 4]);
                let yc = y.col.unwrap_or([255; 4]);
                for k in 0..3 {
                    let ct = 1;
                    let d = (i32::from(xc[k]) - i32::from(yc[k])).abs();
                    assert!(
                        d <= ct,
                        "{what}: vertex {i} colour {k}: {} vs {}",
                        xc[k],
                        yc[k]
                    );
                }
            }
            let normals_carried = matches!(ext, "ply" | "obj" | "glb")
                || (matches!(ext, "xyz" | "csv") && a.has_colors);
            if a.has_normals && normals_carried {
                let xn = x
                    .nrm
                    .unwrap_or_else(|| panic!("{what}: source normal missing at vertex {i}"));
                let yn = y
                    .nrm
                    .unwrap_or_else(|| panic!("{what}: normals lost at vertex {i}"));
                for k in 0..3 {
                    assert!(
                        (xn[k] - yn[k]).abs() <= 1e-3,
                        "{what}: vertex {i} normal {k}"
                    );
                }
            }
        }
    }
}

#[test]
fn roundtrip_cube_ascii_ply() {
    roundtrip_fixture("cube_ascii.ply");
}

#[test]
fn roundtrip_sphere_le_ply() {
    roundtrip_fixture("sphere_le.ply");
}

#[test]
fn roundtrip_cloud_be_ply() {
    roundtrip_fixture("cloud_be.ply");
}

#[test]
fn roundtrip_scene_glb() {
    roundtrip_fixture("scene.glb");
}

fn parse_ply_first_vertex(bytes: &[u8]) -> ([f64; 3], usize) {
    let marker = b"end_header\n";
    let end = bytes
        .windows(marker.len())
        .position(|w| w == marker)
        .unwrap()
        + marker.len();
    let header = std::str::from_utf8(&bytes[..end]).unwrap();
    assert!(header.starts_with("ply\n"));
    assert!(header.contains("format binary_little_endian 1.0"));
    let mut count = 0usize;
    let mut props: Vec<(String, String)> = Vec::new();
    let mut in_vertex = false;
    for line in header.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.as_slice() {
            ["element", "vertex", n] => {
                count = n.parse().unwrap();
                in_vertex = true;
            }
            ["element", ..] => in_vertex = false,
            ["property", ty, name] if in_vertex => {
                props.push(((*ty).to_string(), (*name).to_string()))
            }
            _ => {}
        }
    }
    let mut off = end;
    let mut pos = [0.0f64; 3];
    for (ty, name) in &props {
        let size = match ty.as_str() {
            "float" => 4,
            "double" => 8,
            "uchar" => 1,
            other => panic!("unexpected type {other}"),
        };
        if let Some(k) = ["x", "y", "z"].iter().position(|a| a == name) {
            pos[k] = match ty.as_str() {
                "float" => f64::from(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())),
                _ => f64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()),
            };
        }
        off += size;
    }
    (pos, count)
}

#[test]
fn independent_ply_decode() {
    for name in [
        "cube_ascii.ply",
        "sphere_le.ply",
        "cloud_be.ply",
        "scene.glb",
    ] {
        let src = import(&PathBuf::from(FIXTURES).join(name));
        let s = soup(&src);
        let out = dir().join(format!("indep_{}.ply", name.replace('.', "_")));
        PlyExporter.export(&src, &out).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        let (pos, count) = parse_ply_first_vertex(&bytes);
        assert_eq!(count, s.verts.len(), "{name}");
        for k in 0..3 {
            assert!(
                (pos[k] - s.verts[0].pos[k]).abs() <= 1e-4,
                "{name} axis {k}"
            );
        }
    }
}

#[test]
fn independent_glb_decode() {
    for name in ["cube_ascii.ply", "cloud_be.ply", "scene.glb"] {
        let src = import(&PathBuf::from(FIXTURES).join(name));
        let out = dir().join(format!("indep_{}.glb", name.replace('.', "_")));
        GlbExporter.export(&src, &out).unwrap();
        let b = std::fs::read(&out).unwrap();
        assert_eq!(&b[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(b[4..8].try_into().unwrap()), 2);
        assert_eq!(
            u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize,
            b.len()
        );
        let jl = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
        assert_eq!(&b[16..20], b"JSON");
        assert_eq!(jl % 4, 0);
        let json = std::str::from_utf8(&b[20..20 + jl]).unwrap();
        assert!(json.contains("\"POSITION\""));
        let bl = u32::from_le_bytes(b[20 + jl..24 + jl].try_into().unwrap()) as usize;
        assert_eq!(&b[24 + jl..28 + jl], b"BIN\0");
        assert_eq!(bl % 4, 0);
        assert_eq!(28 + jl + bl, b.len());
    }
}

#[test]
fn independent_las_decode() {
    for name in [
        "cube_ascii.ply",
        "sphere_le.ply",
        "cloud_be.ply",
        "scene.glb",
    ] {
        let src = import(&PathBuf::from(FIXTURES).join(name));
        let s = soup(&src);
        let out = dir().join(format!("indep_{}.las", name.replace('.', "_")));
        LasExporter.export(&src, &out).unwrap();
        let b = std::fs::read(&out).unwrap();
        assert_eq!(&b[0..4], b"LASF");
        assert_eq!((b[24], b[25]), (1, 2));
        assert_eq!(
            b[104],
            if s.has_colors { 2 } else { 0 },
            "{name}: point format"
        );
        let n = u32::from_le_bytes(b[107..111].try_into().unwrap()) as usize;
        assert_eq!(n, s.verts.len(), "{name}");
    }
}

#[test]
fn large_coordinates_survive() {
    let pts = [
        [-1.5f32, 0.25, 2.0],
        [3.0, -4.0, 0.5],
        [0.125, 7.0, -2.25],
        [10.0, 1.0, 1.0],
    ];
    let mut asset = SceneAsset::single_points(PointData {
        positions: pts.to_vec(),
        ..PointData::default()
    });
    asset.origin = [600_000.0, 5_200_000.0, 100.0];
    for (ext, ex) in [
        ("las", Box::new(LasExporter) as Box<dyn Exporter>),
        ("ply", Box::new(PlyExporter)),
        ("xyz", Box::new(XyzExporter)),
    ] {
        let out = dir().join(format!("large.{ext}"));
        ex.export(&asset, &out).unwrap();
        let back = soup(&import(&out));
        assert_eq!(back.verts.len(), 4, "{ext}");
        // Points may be reordered by nothing: compare in order.
        for (v, p) in back.verts.iter().zip(&pts) {
            for k in 0..3 {
                let want = asset.origin[k] + f64::from(p[k]);
                assert!(
                    (v.pos[k] - want).abs() <= 0.002,
                    "{ext} axis {k}: {} vs {want}",
                    v.pos[k]
                );
            }
        }
    }
}

#[test]
fn empty_asset_is_an_error() {
    let empty = SceneAsset::default();
    for (ext, ex) in exporters() {
        let out = dir().join(format!("empty.{ext}"));
        let r = ex.export(&empty, &out);
        assert!(
            matches!(&r, Err(IoError::Unsupported(m)) if m == "nothing to export"),
            "{ext}"
        );
    }
}
