//! F pack: importers and exporters checked against `tools/gen_f_pack.py` truth (CPU only).
//!
//! Every file of the base pack (`assets/f_pack`) and of the seeded holdout pack
//! (`assets/f_pack_holdout_20261123`) is imported through `Registry::with_defaults()` and compared with the
//! manifest: oriented triangles modulo rotation and quad diagonal, positions, world bounds,
//! colours within 1 sRGB code, normals within 1e-3, node hierarchy, materials and textures.
//! Set `PCK_F_PACK=<dir>` to check one other pack directory instead.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::needless_range_loop,
    clippy::type_complexity
)]

#[path = "f_pack/readers.rs"]
mod readers;
#[path = "f_pack/roundtrip.rs"]
mod roundtrip;

use glam::{Mat4, Vec3};
use pck_core::asset::{Geometry, SceneAsset};
use pck_io::{ImportOptions, Registry};
use readers::{srgb8, Gv};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

type Tri = [[f64; 3]; 3];
type Key = [[i64; 3]; 3];

fn packs() -> Vec<PathBuf> {
    if let Ok(p) = std::env::var("PCK_F_PACK") {
        return vec![PathBuf::from(p)];
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    ["assets/f_pack", "assets/f_pack_holdout_20261123"]
        .iter()
        .map(|d| root.join(d))
        .collect()
}

fn manifest(pack: &Path) -> Value {
    let text = std::fs::read_to_string(pack.join("manifest.json"))
        .unwrap_or_else(|e| panic!("{}: manifest.json unreadable: {e}", pack.display()));
    serde_json::from_str(&text).unwrap()
}

fn entries(man: &Value) -> Vec<Value> {
    man["files"].as_array().unwrap().clone()
}

fn jf3(v: &Value) -> [f64; 3] {
    [0, 1, 2].map(|k| v[k].as_f64().unwrap())
}

fn jgv(v: &Value) -> Gv {
    Gv {
        p: jf3(&v["p"]),
        c: v["c"]
            .as_array()
            .map(|c| [0, 1, 2, 3].map(|k| c[k].as_u64().unwrap() as u8)),
        n: v["n"].as_array().map(|_| jf3(&v["n"])),
        uv: v["uv"]
            .as_array()
            .map(|u| [u[0].as_f64().unwrap(), u[1].as_f64().unwrap()]),
    }
}

fn polys_of(e: &Value) -> Vec<Vec<[f64; 3]>> {
    e["polygons"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_array().unwrap().iter().map(jf3).collect())
        .collect()
}

fn near3(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
    a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= tol)
}

fn near_color(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) <= 1)
}

// ------------------------------------------------------------------ triangles

fn fan(p: &[[f64; 3]]) -> Vec<Tri> {
    (1..p.len().saturating_sub(1))
        .map(|i| [p[0], p[i], p[i + 1]])
        .collect()
}

fn tri_key(t: &Tri) -> Key {
    let k = t.map(|p| p.map(|c| (c * 100.0).round() as i64));
    let i = (0..3).min_by_key(|&i| k[i]).unwrap();
    [k[i], k[(i + 1) % 3], k[(i + 2) % 3]]
}

/// Oriented triangle multiset comparison modulo rotation and (for quads) the fan diagonal.
fn check_tris(polys: &[Vec<[f64; 3]>], got: &[Tri]) -> Result<(), String> {
    let mut exp: BTreeMap<Key, i32> = BTreeMap::new();
    for p in polys {
        for t in fan(p) {
            *exp.entry(tri_key(&t)).or_insert(0) += 1;
        }
    }
    let mut gc: BTreeMap<Key, i32> = BTreeMap::new();
    for t in got {
        *gc.entry(tri_key(t)).or_insert(0) += 1;
    }
    for p in polys.iter().filter(|p| p.len() == 4) {
        let (a, b, c, d) = (p[0], p[1], p[2], p[3]);
        let has = |t: &Tri| gc.get(&tri_key(t)).copied().unwrap_or(0) > 0;
        let (t1, t2, u1, u2) = ([a, b, c], [a, c, d], [b, c, d], [b, d, a]);
        if has(&u1) && has(&u2) && !(has(&t1) && has(&t2)) {
            for k in [t1, t2] {
                *exp.entry(tri_key(&k)).or_insert(0) -= 1;
            }
            for k in [u1, u2] {
                *exp.entry(tri_key(&k)).or_insert(0) += 1;
            }
        }
    }
    exp.retain(|_, v| *v != 0);
    if let Some((k, v)) = exp.iter().find(|(k, v)| gc.get(*k) != Some(*v)) {
        return Err(format!(
            "triangle {k:?} (0.01 units) expected x{v}, imported x{:?} ({} imported triangles, {} expected)",
            gc.get(k),
            got.len(),
            exp.values().sum::<i32>()
        ));
    }
    if let Some((k, v)) = gc.iter().find(|(k, _)| !exp.contains_key(*k)) {
        return Err(format!("unexpected imported triangle {k:?} x{v}"));
    }
    Ok(())
}

// ------------------------------------------------------------------ imported scene -> world data

struct Got {
    verts: Vec<Gv>,
    tris: Vec<Tri>,
    points: Vec<Gv>,
}

fn world_normal(nm: Mat4, n: [f32; 3]) -> [f64; 3] {
    let w = nm.transform_vector3(Vec3::from(n)).normalize_or_zero();
    [f64::from(w.x), f64::from(w.y), f64::from(w.z)]
}

fn flatten(a: &SceneAsset) -> Got {
    let mut got = Got {
        verts: Vec::new(),
        tris: Vec::new(),
        points: Vec::new(),
    };
    let world = |m: Mat4, p: [f32; 3]| {
        let q = m.transform_point3(Vec3::from(p));
        [
            a.origin[0] + f64::from(q.x),
            a.origin[1] + f64::from(q.y),
            a.origin[2] + f64::from(q.z),
        ]
    };
    for (g, m) in a.instances() {
        let nm = m.inverse().transpose();
        match g {
            Geometry::Mesh(k) => {
                let mesh = &a.meshes[k];
                let w: Vec<[f64; 3]> = mesh.positions.iter().map(|p| world(m, *p)).collect();
                for (i, p) in w.iter().enumerate() {
                    got.verts.push(Gv {
                        p: *p,
                        c: mesh.colors.as_ref().map(|c| c[i]),
                        n: mesh.normals.as_ref().map(|n| world_normal(nm, n[i])),
                        uv: mesh
                            .uvs
                            .as_ref()
                            .map(|u| [f64::from(u[i][0]), f64::from(u[i][1])]),
                    });
                }
                for t in mesh.indices.chunks_exact(3) {
                    got.tris
                        .push([w[t[0] as usize], w[t[1] as usize], w[t[2] as usize]]);
                }
            }
            Geometry::Points(k) => {
                let pts = &a.points[k];
                for (i, p) in pts.positions.iter().enumerate() {
                    got.points.push(Gv {
                        p: world(m, *p),
                        c: pts.colors.as_ref().map(|c| c[i]),
                        n: pts.normals.as_ref().map(|n| world_normal(nm, n[i])),
                        uv: None,
                    });
                }
            }
        }
    }
    got
}

/// Every imported item must match an expected one by position and carry its attributes; every
/// expected item must appear at least once.
fn match_items(what: &str, got: &[Gv], want: &[Gv], tol: f64) -> Result<(), String> {
    for g in got {
        let w = want.iter().find(|w| near3(g.p, w.p, tol)).ok_or_else(|| {
            format!(
                "{what} at {:?} has no expected counterpart (tolerance {tol})",
                g.p
            )
        })?;
        if let Some(wc) = w.c {
            if !g.c.is_some_and(|gc| near_color(gc, wc)) {
                return Err(format!(
                    "{what} at {:?}: colour {:?}, expected {wc:?}",
                    g.p, g.c
                ));
            }
        }
        if let Some(wn) = w.n {
            if !g.n.is_some_and(|gn| near3(gn, wn, 1e-3)) {
                return Err(format!(
                    "{what} at {:?}: normal {:?}, expected {wn:?}",
                    g.p, g.n
                ));
            }
        }
        if let Some(wu) = w.uv {
            if !g
                .uv
                .is_some_and(|gu| (gu[0] - wu[0]).abs() < 1e-5 && (gu[1] - wu[1]).abs() < 1e-5)
            {
                return Err(format!(
                    "{what} at {:?}: uv {:?}, expected {wu:?}",
                    g.p, g.uv
                ));
            }
        }
    }
    for w in want {
        if !got.iter().any(|g| near3(g.p, w.p, tol)) {
            return Err(format!("expected {what} at {:?} was not imported", w.p));
        }
    }
    Ok(())
}

fn check_nodes(asset: &SceneAsset, nodes: &[Value]) -> Result<(), String> {
    if asset.nodes.len() != nodes.len() {
        return Err(format!(
            "{} nodes imported, expected {}",
            asset.nodes.len(),
            nodes.len()
        ));
    }
    let world = asset.world_transforms();
    for (i, n) in nodes.iter().enumerate() {
        let an = &asset.nodes[i];
        let parent = n["parent"].as_u64().map(|p| p as usize);
        if an.parent != parent {
            return Err(format!(
                "node {i}: parent {:?}, expected {parent:?}",
                an.parent
            ));
        }
        if an.geometry.is_empty() == n["has_mesh"].as_bool().unwrap() {
            return Err(format!("node {i}: geometry presence differs from has_mesh"));
        }
        let wm = world[i].to_cols_array();
        for (k, w) in n["world_matrix"].as_array().unwrap().iter().enumerate() {
            if (f64::from(wm[k]) - w.as_f64().unwrap()).abs() > 1e-5 {
                return Err(format!(
                    "node {i}: world matrix element {k} is {}, expected {w}",
                    wm[k]
                ));
            }
        }
        let l = an.local.to_cols_array();
        let scale = f64::from((l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt());
        if (scale - n["scale"].as_f64().unwrap()).abs() > 1e-5 {
            return Err(format!(
                "node {i}: local scale {scale}, expected {}",
                n["scale"]
            ));
        }
        let t = [f64::from(l[12]), f64::from(l[13]), f64::from(l[14])];
        if !near3(t, jf3(&n["translation"]), 1e-5) {
            return Err(format!(
                "node {i}: local translation {t:?}, expected {}",
                n["translation"]
            ));
        }
    }
    Ok(())
}

fn check_materials(asset: &SceneAsset, mats: &[Value]) -> Result<(), String> {
    for (i, m) in mats.iter().enumerate() {
        let am = asset
            .materials
            .get(i)
            .ok_or_else(|| format!("material {i} missing"))?;
        if let Some(kd) = m.get("kd_srgb8") {
            for k in 0..3 {
                let got = srgb8(f64::from(am.base_color[k]));
                if got.abs_diff(kd[k].as_u64().unwrap() as u8) > 1 {
                    return Err(format!(
                        "material {i}: Kd channel {k} is sRGB {got}, expected {}",
                        kd[k]
                    ));
                }
            }
        }
        if let Some(f) = m.get("base_color_linear") {
            for k in 0..4 {
                if (f64::from(am.base_color[k]) - f[k].as_f64().unwrap()).abs() > 1e-6 {
                    return Err(format!(
                        "material {i}: base colour {:?}, expected {f}",
                        am.base_color
                    ));
                }
            }
            match (m["texture"].is_null(), am.base_color_texture) {
                (true, None) => {}
                (false, Some(t)) => {
                    let tex = &asset.textures[t];
                    let want: Vec<u8> = m["texture"]["rgba8"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_u64().unwrap() as u8)
                        .collect();
                    let w = m["texture"]["width"].as_u64().unwrap() as u32;
                    if tex.width != w || tex.rgba8 != want {
                        return Err(format!(
                            "material {i}: texture {}x{} {:?}, expected width {w} {want:?}",
                            tex.width, tex.height, tex.rgba8
                        ));
                    }
                }
                (want_none, got) => {
                    return Err(format!(
                        "material {i}: texture presence {got:?}, expected none={want_none}"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_entry(reg: &Registry, pack: &Path, e: &Value) -> Result<(), String> {
    let rel = e["path"].as_str().unwrap();
    let ctx = |m: String| format!("{rel}: {m}");
    let asset = reg
        .import(&pack.join(rel), &ImportOptions::default())
        .map_err(|err| ctx(format!("import failed: {err}")))?;
    let got = flatten(&asset);
    let tol = e["position_tolerance"].as_f64().unwrap();
    check_tris(&polys_of(e), &got.tris).map_err(ctx)?;
    let want_tris = e["triangle_count"].as_u64().unwrap() as usize;
    if got.tris.len() != want_tris {
        return Err(ctx(format!(
            "{} triangles imported, expected {want_tris}",
            got.tris.len()
        )));
    }
    let want_pts = e["point_count"].as_u64().unwrap() as usize;
    if got.points.len() != want_pts {
        return Err(ctx(format!(
            "{} points imported, expected {want_pts}",
            got.points.len()
        )));
    }
    let wv: Vec<Gv> = e["vertices"].as_array().unwrap().iter().map(jgv).collect();
    let wp: Vec<Gv> = e["points"].as_array().unwrap().iter().map(jgv).collect();
    match_items("vertex", &got.verts, &wv, tol).map_err(ctx)?;
    match_items("point", &got.points, &wp, tol).map_err(ctx)?;
    let all: Vec<[f64; 3]> = got.verts.iter().chain(&got.points).map(|g| g.p).collect();
    for k in 0..3 {
        let lo = all.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min);
        let hi = all.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max);
        let (wlo, whi) = (
            e["world_bounds"]["min"][k].as_f64().unwrap(),
            e["world_bounds"]["max"][k].as_f64().unwrap(),
        );
        if (lo - wlo).abs() > tol || (hi - whi).abs() > tol {
            return Err(ctx(format!(
                "world bounds axis {k}: [{lo}, {hi}], expected [{wlo}, {whi}]"
            )));
        }
    }
    if let Some(tn) = e["triangle_normals"].as_array() {
        let want: BTreeMap<Key, [f64; 3]> = e["triangles"]
            .as_array()
            .unwrap()
            .iter()
            .zip(tn)
            .map(|(t, n)| (tri_key(&[0, 1, 2].map(|i| jf3(&t[i]))), jf3(n)))
            .collect();
        let mesh = &asset.meshes[0];
        let normals = mesh
            .normals
            .as_ref()
            .ok_or_else(|| ctx("mesh has no normals".into()))?;
        for (ti, t) in mesh.indices.chunks_exact(3).enumerate() {
            let w = want
                .get(&tri_key(&got.tris[ti]))
                .ok_or_else(|| ctx(format!("triangle {ti} not in manifest")))?;
            for &i in t {
                let n = normals[i as usize];
                if !near3(
                    [f64::from(n[0]), f64::from(n[1]), f64::from(n[2])],
                    *w,
                    1e-3,
                ) {
                    return Err(ctx(format!("triangle {ti}: normal {n:?}, expected {w:?}")));
                }
            }
        }
    }
    if let Some(nodes) = e["nodes"].as_array() {
        check_nodes(&asset, nodes).map_err(ctx)?;
    }
    if let Some(mats) = e["materials"].as_array() {
        check_materials(&asset, mats).map_err(ctx)?;
    }
    Ok(())
}

fn run_family(family: &str, minimum: usize) {
    let reg = Registry::with_defaults();
    let (mut checked, mut errs) = (0, Vec::new());
    for pack in packs() {
        for e in entries(&manifest(&pack))
            .iter()
            .filter(|e| e["family"] == family)
        {
            checked += 1;
            if let Err(m) = check_entry(&reg, &pack, e) {
                errs.push(format!("[{}] {m}", pack.display()));
            }
        }
    }
    assert!(
        checked >= minimum,
        "{family}: only {checked} manifest files checked, expected at least {minimum}"
    );
    assert!(
        errs.is_empty(),
        "{} of {checked} {family} files failed:\n{}",
        errs.len(),
        errs.join("\n")
    );
}

#[test]
fn gltf_and_glb_family() {
    run_family("gltf", 20);
}

#[test]
fn obj_family() {
    run_family("obj", 5);
}

#[test]
fn stl_family() {
    run_family("stl", 3);
}

#[test]
fn ply_family() {
    run_family("ply", 7);
}

#[test]
fn las_family() {
    run_family("las", 7);
}

#[test]
fn pcd_family() {
    run_family("pcd", 6);
}

#[test]
fn xyz_and_csv_family() {
    run_family("xyz", 5);
}

#[test]
fn off_family() {
    run_family("off", 3);
}

#[test]
fn manifest_lists_existing_files_and_a_truncation_for_every_binary_file() {
    for pack in packs() {
        let man = manifest(&pack);
        for e in entries(&man) {
            let rel = e["path"].as_str().unwrap();
            assert!(
                pack.join(rel).is_file(),
                "[{}] manifest names missing file {rel}",
                pack.display()
            );
            if let Some(at) = e["truncate_at"].as_u64() {
                let side = pack.join(e["truncate_file"].as_str().unwrap());
                let len = std::fs::metadata(&side).unwrap().len();
                assert!(
                    at > 0 && at < len,
                    "{rel}: truncate_at {at} not inside {} ({len} bytes)",
                    side.display()
                );
            }
        }
        assert!(
            man["truncated"].as_array().unwrap().len() >= 9,
            "[{}] too few truncated copies",
            pack.display()
        );
    }
}

// ------------------------------------------------------------------ truncation

#[test]
fn every_truncated_binary_file_is_a_typed_error() {
    let reg = Registry::with_defaults();
    let mut errs = Vec::new();
    let mut counter = 0u32;
    for pack in packs() {
        let man = manifest(&pack);
        for t in man["truncated"].as_array().unwrap() {
            let rel = t["path"].as_str().unwrap();
            if let Ok(a) = reg.import(&pack.join(rel), &ImportOptions::default()) {
                errs.push(format!(
                    "{rel}: committed copy cut at {} imported ({} meshes, {} points)",
                    t["cut_at"],
                    a.meshes.len(),
                    a.points.len()
                ));
            }
        }
        // Cut every binary file on the fly as well, inside its payload.
        for e in entries(&man).iter().filter(|e| e["truncate_at"].is_u64()) {
            let rel = e["path"].as_str().unwrap();
            let side = e["truncate_file"].as_str().unwrap();
            let at = e["truncate_at"].as_u64().unwrap() as usize;
            counter += 1;
            let dir = std::env::temp_dir()
                .join(format!("pck_fpack_cut_{}_{counter}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let main = dir.join(Path::new(rel).file_name().unwrap());
            std::fs::copy(pack.join(rel), &main).unwrap();
            if side != rel {
                let bytes = std::fs::read(pack.join(side)).unwrap();
                std::fs::write(dir.join(Path::new(side).file_name().unwrap()), &bytes[..at])
                    .unwrap();
            } else {
                let bytes = std::fs::read(&main).unwrap();
                std::fs::write(&main, &bytes[..at]).unwrap();
            }
            if let Ok(a) = reg.import(&main, &ImportOptions::default()) {
                errs.push(format!(
                    "{rel}: cut at {at} of {side} imported ({} meshes, {} points)",
                    a.meshes.len(),
                    a.points.len()
                ));
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
    assert!(
        errs.is_empty(),
        "truncated files must fail:\n{}",
        errs.join("\n")
    );
}

// ------------------------------------------------------------------ export round trips
