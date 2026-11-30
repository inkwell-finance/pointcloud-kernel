//! Export round trips: manifest truth -> exporter -> independent decoder -> truth.

use super::readers::{read_glb, read_las, read_obj, read_ply_le, read_xyz, Gv};
use super::{check_tris, entries, jgv, manifest, match_items, near3, packs, polys_of, Tri};
use pck_core::asset::{MeshData, PointData, SceneAsset};
use pck_io::Registry;
use serde_json::Value;
use std::path::{Path, PathBuf};

fn find_entry(pack: &Path, rel: &str) -> Value {
    entries(&manifest(pack))
        .into_iter()
        .find(|e| e["path"] == rel)
        .unwrap_or_else(|| panic!("{rel} missing from manifest"))
}

/// A node-less mesh asset built from manifest truth (world positions, per-vertex normals/colours).
fn truth_mesh(pack: &Path) -> (SceneAsset, Vec<Gv>, Vec<Vec<[f64; 3]>>) {
    let e = find_entry(pack, "gltf/tri_list.glb");
    let want: Vec<Gv> = e["vertices"].as_array().unwrap().iter().map(jgv).collect();
    let polys = polys_of(&e);
    let mut indices = Vec::new();
    for poly in &polys {
        let ids: Vec<u32> = poly
            .iter()
            .map(|p| want.iter().position(|w| near3(w.p, *p, 1e-9)).unwrap() as u32)
            .collect();
        for i in 1..ids.len() - 1 {
            indices.extend([ids[0], ids[i], ids[i + 1]]);
        }
    }
    let mesh = MeshData {
        name: "truth".into(),
        positions: want.iter().map(|w| w.p.map(|c| c as f32)).collect(),
        indices,
        normals: Some(
            want.iter()
                .map(|w| w.n.unwrap().map(|c| c as f32))
                .collect(),
        ),
        colors: Some(want.iter().map(|w| w.c.unwrap()).collect()),
        ..MeshData::default()
    };
    (SceneAsset::single_mesh(mesh), want, polys)
}

fn truth_points(pack: &Path) -> (SceneAsset, Vec<Gv>) {
    let e = find_entry(pack, "ply/points_le.ply");
    let want: Vec<Gv> = e["points"].as_array().unwrap().iter().map(jgv).collect();
    let pts = PointData {
        name: "truth".into(),
        positions: want.iter().map(|w| w.p.map(|c| c as f32)).collect(),
        normals: Some(
            want.iter()
                .map(|w| w.n.unwrap().map(|c| c as f32))
                .collect(),
        ),
        colors: Some(want.iter().map(|w| w.c.unwrap()).collect()),
        ..PointData::default()
    };
    (SceneAsset::single_points(pts), want)
}

fn export_to(asset: &SceneAsset, tag: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("pck_fpack_{}_{tag}", std::process::id()));
    Registry::with_defaults()
        .export(asset, &path)
        .unwrap_or_else(|e| panic!("{tag}: export failed: {e}"));
    path
}

/// Decoded vertices must equal the truth one to one, on the attributes the format can carry.
fn same_set(
    label: &str,
    got: &[Gv],
    want: &[Gv],
    tol: f64,
    colors: bool,
    normals: bool,
) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!(
            "{label}: {} items decoded, expected {}",
            got.len(),
            want.len()
        ));
    }
    let strip = |v: &[Gv]| -> Vec<Gv> {
        v.iter()
            .map(|g| Gv {
                c: if colors { g.c } else { None },
                n: if normals { g.n } else { None },
                uv: None,
                p: g.p,
            })
            .collect()
    };
    match_items(label, &strip(got), &strip(want), tol).map_err(|m| format!("{label}: {m}"))
}

fn tris_from(pos: &[[f64; 3]], idx: &[usize]) -> Vec<Tri> {
    idx.chunks_exact(3)
        .map(|t| [pos[t[0]], pos[t[1]], pos[t[2]]])
        .collect()
}

fn each_pack(f: impl Fn(&Path) -> Result<(), String>) {
    let errs: Vec<String> = packs()
        .iter()
        .filter_map(|p| f(p).err().map(|m| format!("[{}] {m}", p.display())))
        .collect();
    assert!(errs.is_empty(), "{}", errs.join("\n"));
}

#[test]
fn roundtrip_ply_mesh_and_points() {
    each_pack(|pack| {
        let (mesh, want, polys) = truth_mesh(pack);
        let path = export_to(&mesh, "mesh.ply");
        let ply = read_ply_le(&std::fs::read(&path).unwrap())?;
        let _ = std::fs::remove_file(&path);
        same_set("ply mesh", &ply.verts, &want, 1e-6, true, true)?;
        let pos: Vec<[f64; 3]> = ply.verts.iter().map(|v| v.p).collect();
        let idx: Vec<usize> = ply.faces.iter().flatten().copied().collect();
        check_tris(&polys, &tris_from(&pos, &idx)).map_err(|m| format!("ply mesh: {m}"))?;
        let (pts, wp) = truth_points(pack);
        let path = export_to(&pts, "points.ply");
        let ply = read_ply_le(&std::fs::read(&path).unwrap())?;
        let _ = std::fs::remove_file(&path);
        if !ply.faces.is_empty() {
            return Err("ply points: exporter wrote faces for a point cloud".into());
        }
        same_set("ply points", &ply.verts, &wp, 1e-6, true, true)
    });
}

#[test]
fn roundtrip_glb_mesh_and_points() {
    each_pack(|pack| {
        let (mesh, want, polys) = truth_mesh(pack);
        let path = export_to(&mesh, "mesh.glb");
        let glb = read_glb(&std::fs::read(&path).unwrap())?;
        let _ = std::fs::remove_file(&path);
        let p = glb
            .prims
            .iter()
            .find(|p| p.mode == 4)
            .ok_or("glb mesh: no TRIANGLES primitive")?;
        let t = glb.translation;
        let verts: Vec<Gv> = (0..p.pos.len())
            .map(|i| Gv {
                p: [p.pos[i][0] + t[0], p.pos[i][1] + t[1], p.pos[i][2] + t[2]],
                c: p.col.as_ref().map(|c| c[i]),
                n: p.nrm.as_ref().map(|n| n[i]),
                uv: None,
            })
            .collect();
        same_set("glb mesh", &verts, &want, 1e-6, true, true)?;
        let pos: Vec<[f64; 3]> = verts.iter().map(|v| v.p).collect();
        check_tris(&polys, &tris_from(&pos, &p.idx)).map_err(|m| format!("glb mesh: {m}"))?;
        let (pts, wp) = truth_points(pack);
        let path = export_to(&pts, "points.glb");
        let glb = read_glb(&std::fs::read(&path).unwrap())?;
        let _ = std::fs::remove_file(&path);
        let p = glb
            .prims
            .iter()
            .find(|p| p.mode == 0)
            .ok_or("glb points: no POINTS primitive")?;
        let verts: Vec<Gv> = (0..p.pos.len())
            .map(|i| Gv {
                p: p.pos[i],
                c: p.col.as_ref().map(|c| c[i]),
                n: p.nrm.as_ref().map(|n| n[i]),
                uv: None,
            })
            .collect();
        same_set("glb points", &verts, &wp, 1e-6, true, true)
    });
}

#[test]
fn roundtrip_las_mesh_vertices_and_points() {
    each_pack(|pack| {
        let (mesh, want, _) = truth_mesh(pack);
        let path = export_to(&mesh, "mesh.las");
        let got = read_las(&std::fs::read(&path).unwrap())?;
        let _ = std::fs::remove_file(&path);
        same_set("las mesh vertices", &got, &want, 1.1e-3, true, false)?;
        let (pts, wp) = truth_points(pack);
        let path = export_to(&pts, "points.las");
        let got = read_las(&std::fs::read(&path).unwrap())?;
        let _ = std::fs::remove_file(&path);
        same_set("las points", &got, &wp, 1.1e-3, true, false)
    });
}

#[test]
fn roundtrip_obj_mesh_and_points() {
    each_pack(|pack| {
        let (mesh, want, polys) = truth_mesh(pack);
        let path = export_to(&mesh, "mesh.obj");
        let obj = read_obj(&std::fs::read_to_string(&path).unwrap())?;
        let _ = std::fs::remove_file(&path);
        let verts: Vec<Gv> = obj
            .v
            .iter()
            .map(|v| Gv {
                n: None,
                ..v.clone()
            })
            .collect();
        same_set("obj mesh", &verts, &want, 1e-6, true, false)?;
        let pos: Vec<[f64; 3]> = obj.v.iter().map(|v| v.p).collect();
        let mut idx = Vec::new();
        for f in &obj.faces {
            for &(vi, ni) in f {
                idx.push(vi);
                let n = obj.vn[ni.ok_or("obj mesh: face corner without normal")?];
                let w = want[vi].n.unwrap();
                if !near3(n, w, 1e-3) {
                    return Err(format!(
                        "obj mesh: normal {n:?} of vertex {vi}, expected {w:?}"
                    ));
                }
            }
        }
        check_tris(&polys, &tris_from(&pos, &idx)).map_err(|m| format!("obj mesh: {m}"))?;
        let (pts, wp) = truth_points(pack);
        let path = export_to(&pts, "points.obj");
        let obj = read_obj(&std::fs::read_to_string(&path).unwrap())?;
        let _ = std::fs::remove_file(&path);
        if !obj.faces.is_empty() || obj.points.len() != wp.len() {
            return Err(format!(
                "obj points: {} faces and {} `p` lines, expected 0 and {}",
                obj.faces.len(),
                obj.points.len(),
                wp.len()
            ));
        }
        let verts: Vec<Gv> = obj.points.iter().map(|&i| obj.v[i].clone()).collect();
        same_set("obj points", &verts, &wp, 1e-6, true, false)
    });
}

#[test]
fn roundtrip_xyz_and_csv_points() {
    each_pack(|pack| {
        let (pts, wp) = truth_points(pack);
        for tag in ["points.xyz", "points.csv"] {
            let path = export_to(&pts, tag);
            let got = read_xyz(&std::fs::read_to_string(&path).unwrap())?;
            let _ = std::fs::remove_file(&path);
            same_set(tag, &got, &wp, 1e-6, true, true)?;
        }
        Ok(())
    });
}
