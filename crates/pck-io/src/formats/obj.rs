//! Wavefront OBJ importer with MTL diffuse colours.
//!
//! OBJ indexes positions, texture coordinates and normals separately; the importer emits one
//! output vertex per distinct `(v, vt, vn)` triple in first-use order, one mesh per material
//! group. Files with vertices but no faces become a point cloud.

use crate::formats::jail;
use crate::util::{self, earcut_triangulate, lines, localize, parse_error, unit_to_u8};
use image::Limits;
use pck_core::asset::{Material, MeshData, PointData, SceneAsset, Texture};
use pck_core::error::IoError;
use pck_core::math::srgb_to_linear;
use pck_core::traits::{ImportOptions, Importer};
use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

const FORMAT: &str = "obj";
const NONE: usize = usize::MAX;
const MAX_MTL_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TEX_FILE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TEX_DIM: u32 = 16_384;
const MAX_TEX_DECODED_BYTES: u64 = 256 * 1024 * 1024;

/// Wavefront OBJ reader (`.obj`).
pub struct ObjImporter;

impl Importer for ObjImporter {
    fn name(&self) -> &'static str {
        FORMAT
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["obj"]
    }

    fn sniff(&self, _head: &[u8]) -> bool {
        false
    }

    fn import(&self, path: &Path, opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        let data = util::read_file(path)?;
        parse(&data, path.parent(), opts)
    }
}

type Corner = (usize, usize, usize);

/// One material group's polygons, before vertex layout is decided.
struct Pending {
    material: Option<usize>,
    name: String,
    polys: Vec<Vec<Corner>>,
}

impl Pending {
    fn new(material: Option<usize>, name: String) -> Self {
        Self {
            material,
            name,
            polys: Vec::new(),
        }
    }
}

fn parse_f64(tok: Option<&str>, offset: u64, what: &str) -> Result<f64, IoError> {
    tok.and_then(|t| t.parse::<f64>().ok())
        .ok_or_else(|| parse_error(FORMAT, offset, format!("expected number for {what}")))
}

fn extract_map_kd_path(rest: &str, offset: u64) -> Result<&str, IoError> {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    let mut i = 0usize;
    while i < toks.len() {
        match toks[i] {
            "-blendu" | "-blendv" | "-bm" | "-boost" | "-cc" | "-clamp" | "-imfchan"
            | "-texres" => {
                i += 2;
            }
            "-mm" => {
                i += 3;
            }
            "-o" | "-s" | "-t" => {
                i += 1;
                let mut consumed = 0usize;
                while i < toks.len() && consumed < 3 && toks[i].parse::<f64>().is_ok() {
                    // Leave at least one trailing token for the filename if possible.
                    if i + 1 == toks.len() && consumed > 0 {
                        break;
                    }
                    i += 1;
                    consumed += 1;
                }
            }
            _ => {
                let off = (toks[i].as_ptr() as usize).saturating_sub(rest.as_ptr() as usize);
                let raw = rest[off..].trim();
                let raw = raw
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .unwrap_or(raw)
                    .trim();
                if raw.is_empty() {
                    return Err(parse_error(FORMAT, offset, "map_Kd missing texture path"));
                }
                return Ok(raw);
            }
        }
    }
    Err(parse_error(FORMAT, offset, "map_Kd missing texture path"))
}

fn load_texture(path: &Path, offset: u64) -> Result<Texture, IoError> {
    let bytes = jail::read_bounded(path, MAX_TEX_FILE_BYTES, FORMAT, offset)?;
    let mut reader = image::ImageReader::new(Cursor::new(&bytes))
        .with_guessed_format()
        .map_err(|e| parse_error(FORMAT, offset, format!("texture format error: {e}")))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_TEX_DIM);
    limits.max_image_height = Some(MAX_TEX_DIM);
    limits.max_alloc = Some(MAX_TEX_DECODED_BYTES);
    reader.limits(limits);
    let dyn_img = reader
        .decode()
        .map_err(|e| parse_error(FORMAT, offset, format!("texture decode error: {e}")))?;
    let rgba = dyn_img.into_rgba8();
    let (width, height) = rgba.dimensions();
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| parse_error(FORMAT, offset, "texture dimensions overflow"))?;
    let rgba8 = rgba.into_raw();
    if rgba8.len() != expected {
        return Err(parse_error(FORMAT, offset, "decoded texture size mismatch"));
    }
    Ok(Texture {
        width,
        height,
        rgba8,
    })
}

fn parse_mtl(
    text: &[u8],
    mtl_dir: Option<&Path>,
    materials: &mut Vec<Material>,
    has_kd: &mut Vec<bool>,
    by_name: &mut HashMap<String, usize>,
    textures: &mut Vec<Texture>,
    tex_cache: &mut HashMap<PathBuf, usize>,
) -> Result<(), IoError> {
    let mut cur: Option<usize> = None;
    for (off, raw_line) in lines(text) {
        let line = raw_line.trim_start_matches('\u{feff}');
        let line = line.split('#').next().unwrap_or("").trim();
        let mut t = line.split_whitespace();
        let Some(key) = t.next() else { continue };
        let vals: Vec<f32> = t.clone().filter_map(|s| s.parse().ok()).collect();
        match key {
            "newmtl" => {
                let name = line[key.len()..].trim().to_string();
                materials.push(default_material(&name));
                has_kd.push(false);
                let idx = materials.len() - 1;
                by_name.insert(name, idx);
                cur = Some(idx);
            }
            "Kd" if vals.len() >= 3 => {
                if let Some(idx) = cur {
                    if let Some(m) = materials.get_mut(idx) {
                        for (dst, v) in m.base_color.iter_mut().zip(&vals[..3]) {
                            *dst = srgb_to_linear(*v);
                        }
                        if let Some(flag) = has_kd.get_mut(idx) {
                            *flag = true;
                        }
                    }
                }
            }
            "Ke" if vals.len() >= 3 => {
                if let Some(m) = cur.and_then(|i| materials.get_mut(i)) {
                    for (dst, v) in m.emissive.iter_mut().zip(&vals[..3]) {
                        *dst = srgb_to_linear(*v);
                    }
                }
            }
            "d" if !vals.is_empty() => {
                if let Some(m) = cur.and_then(|i| materials.get_mut(i)) {
                    m.base_color[3] = vals[0].clamp(0.0, 1.0);
                }
            }
            "map_Kd" => {
                let rest = line[key.len()..].trim();
                let tex_rel = extract_map_kd_path(rest, off)?;
                let rel = jail::validate_rel_path(tex_rel, FORMAT, off)?;
                if let Some(dir) = mtl_dir {
                    if let Some(canon) = jail::resolve_in_dir(dir, rel, FORMAT, off)? {
                        let tex_idx = if let Some(&cached) = tex_cache.get(&canon) {
                            cached
                        } else {
                            let tex = load_texture(&canon, off)?;
                            let id = textures.len();
                            textures.push(tex);
                            tex_cache.insert(canon, id);
                            id
                        };
                        if let Some(idx) = cur {
                            if let Some(m) = materials.get_mut(idx) {
                                m.base_color_texture = Some(tex_idx);
                                if !has_kd.get(idx).copied().unwrap_or(false) {
                                    m.base_color[0] = 1.0;
                                    m.base_color[1] = 1.0;
                                    m.base_color[2] = 1.0;
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn default_material(name: &str) -> Material {
    let g = srgb_to_linear(0.8);
    Material {
        name: name.to_string(),
        base_color: [g, g, g, 1.0],
        base_color_texture: None,
        emissive: [0.0; 3],
    }
}

/// Resolves a 1-based or negative relative OBJ index against `len` items.
fn resolve(tok: &str, len: usize, offset: u64) -> Result<usize, IoError> {
    let v: i64 = tok
        .parse()
        .map_err(|_| parse_error(FORMAT, offset, format!("bad index '{tok}'")))?;
    let len_i = i64::try_from(len).unwrap_or(i64::MAX);
    let idx = if v > 0 { v - 1 } else { len_i + v };
    if v == 0 || idx < 0 || idx >= len_i {
        return Err(parse_error(
            FORMAT,
            offset,
            format!("index {v} out of range ({len} defined)"),
        ));
    }
    Ok(usize::try_from(idx).unwrap_or(NONE))
}

fn parse(data: &[u8], dir: Option<&Path>, opts: &ImportOptions) -> Result<SceneAsset, IoError> {
    let mut vpos: Vec<[f64; 3]> = Vec::new();
    let mut vcol: Vec<Option<[u8; 4]>> = Vec::new();
    let mut any_color = false;
    let mut vn: Vec<[f32; 3]> = Vec::new();
    let mut vt: Vec<[f32; 2]> = Vec::new();
    let mut materials: Vec<Material> = Vec::new();
    let mut has_kd: Vec<bool> = Vec::new();
    let mut by_name: HashMap<String, usize> = HashMap::new();
    let mut textures: Vec<Texture> = Vec::new();
    let mut tex_cache: HashMap<PathBuf, usize> = HashMap::new();
    let mut groups: Vec<Pending> = vec![Pending::new(None, "mesh".to_string())];
    let mut group_of: HashMap<Option<String>, usize> = HashMap::new();
    group_of.insert(None, 0);
    let mut cur = 0usize;
    let mut p_idx: Vec<usize> = Vec::new();

    for (off, line) in lines(data) {
        let line = line.trim_start_matches('\u{feff}');
        let line = line.split('#').next().unwrap_or("").trim();
        let mut t = line.split_whitespace();
        let Some(key) = t.next() else { continue };
        match key {
            "v" => {
                let c: Vec<&str> = t.collect();
                if c.len() < 3 {
                    return Err(parse_error(FORMAT, off, "vertex needs 3 coordinates"));
                }
                vpos.push([
                    parse_f64(c.first().copied(), off, "x")?,
                    parse_f64(c.get(1).copied(), off, "y")?,
                    parse_f64(c.get(2).copied(), off, "z")?,
                ]);
                if c.len() >= 6 {
                    let mut col = [255u8; 4];
                    for (dst, s) in col.iter_mut().zip(&c[3..6]) {
                        *dst = unit_to_u8(parse_f64(Some(*s), off, "colour")? as f32);
                    }
                    vcol.push(Some(col));
                    any_color = true;
                } else {
                    vcol.push(None);
                }
            }
            "vn" => {
                vn.push([
                    parse_f64(t.next(), off, "nx")? as f32,
                    parse_f64(t.next(), off, "ny")? as f32,
                    parse_f64(t.next(), off, "nz")? as f32,
                ]);
            }
            "vt" => {
                let u = parse_f64(t.next(), off, "u")? as f32;
                let v = match t.next() {
                    Some(s) => parse_f64(Some(s), off, "v")? as f32,
                    None => 0.0,
                };
                vt.push([u, v]);
            }
            "mtllib" => {
                let name = line[key.len()..].trim();
                let rel = jail::validate_rel_path(name, FORMAT, off)?;
                if let Some(dir) = dir {
                    if let Some(canon) = jail::resolve_in_dir(dir, rel, FORMAT, off)? {
                        let text = jail::read_bounded(&canon, MAX_MTL_BYTES, FORMAT, off)?;
                        parse_mtl(
                            &text,
                            canon.parent(),
                            &mut materials,
                            &mut has_kd,
                            &mut by_name,
                            &mut textures,
                            &mut tex_cache,
                        )?;
                    }
                }
            }
            "usemtl" => {
                let name = line[key.len()..].trim().to_string();
                let key = Some(name.clone());
                cur = match group_of.get(&key) {
                    Some(&g) => g,
                    None => {
                        let mat = match by_name.get(&name) {
                            Some(&m) => m,
                            None => {
                                materials.push(default_material(&name));
                                has_kd.push(false);
                                by_name.insert(name.clone(), materials.len() - 1);
                                materials.len() - 1
                            }
                        };
                        groups.push(Pending::new(Some(mat), name));
                        group_of.insert(key, groups.len() - 1);
                        groups.len() - 1
                    }
                };
            }
            "f" => {
                let mut poly: Vec<Corner> = Vec::new();
                for tok in t {
                    let mut parts = tok.split('/');
                    let vi = resolve(parts.next().unwrap_or(""), vpos.len(), off)?;
                    let ti = match parts.next() {
                        Some(s) if !s.is_empty() => resolve(s, vt.len(), off)?,
                        _ => NONE,
                    };
                    let ni = match parts.next() {
                        Some(s) if !s.is_empty() => resolve(s, vn.len(), off)?,
                        _ => NONE,
                    };
                    poly.push((vi, ti, ni));
                }
                if poly.len() < 3 {
                    return Err(parse_error(FORMAT, off, "face needs at least 3 vertices"));
                }
                groups[cur].polys.push(poly);
            }
            "p" => {
                for tok in t {
                    p_idx.push(resolve(tok, vpos.len(), off)?);
                }
            }
            _ => {}
        }
    }

    let n = vpos.len();
    let (origin, local) = localize(&vpos, opts.recenter);
    let mut asset = SceneAsset {
        origin,
        source_format: FORMAT.to_string(),
        ..SceneAsset::default()
    };
    let has_faces = groups.iter().any(|g| !g.polys.is_empty());
    if n == 0 {
        return Err(parse_error(FORMAT, 0, "file contains no geometry"));
    }
    let mut face_used = vec![false; n];
    for c in groups.iter().flat_map(|g| g.polys.iter().flatten()) {
        face_used[c.0] = true;
    }
    let mut p_only = vec![false; n];
    if has_faces || !p_idx.is_empty() {
        for &i in &p_idx {
            p_only[i] = !face_used[i];
        }
    } else {
        p_only.fill(true);
    }
    let unified = groups
        .iter()
        .flat_map(|g| g.polys.iter().flatten())
        .all(|c| (c.1 == NONE || c.1 == c.0) && (c.2 == NONE || c.2 == c.0));
    let normals_by_vertex = vn.len() == n;
    let uvs_by_vertex = vt.len() == n;
    let color_of = |i: usize| vcol[i].unwrap_or([255; 4]);

    // Loose points: `p` vertices no face uses, or every vertex of a face-less, `p`-less file.
    let point_ids: Vec<usize> = (0..n).filter(|&i| p_only[i]).collect();
    if !point_ids.is_empty() {
        let stride = util::point_stride(point_ids.len(), opts.max_points);
        let ids = util::thin(&point_ids, stride);
        asset.points.push(PointData {
            name: "obj".to_string(),
            positions: ids.iter().map(|&i| local[i]).collect(),
            normals: normals_by_vertex.then(|| ids.iter().map(|&i| vn[i]).collect()),
            colors: any_color.then(|| ids.iter().map(|&i| color_of(i)).collect()),
            ..PointData::default()
        });
    }

    asset.materials = materials;
    asset.textures = textures;
    let live: Vec<Pending> = groups.into_iter().filter(|g| !g.polys.is_empty()).collect();
    let single = live.len() == 1;
    for g in live {
        let mut indices: Vec<u32> = Vec::new();
        let ids: Vec<Corner>;
        if unified {
            let mut used = vec![false; n];
            for c in g.polys.iter().flatten() {
                used[c.0] = true;
            }
            let verts: Vec<usize> = (0..n)
                .filter(|&i| if single { !p_only[i] } else { used[i] })
                .collect();
            let mut remap = vec![0u32; n];
            for (new, &old) in verts.iter().enumerate() {
                remap[old] =
                    u32::try_from(new).map_err(|_| parse_error(FORMAT, 0, "too many vertices"))?;
            }
            for poly in &g.polys {
                let mapped: Vec<u32> = poly.iter().map(|c| remap[c.0]).collect();
                earcut_triangulate(&mapped, |id| vpos[verts[id as usize]], &mut indices);
            }
            ids = verts.iter().map(|&i| (i, i, i)).collect();
        } else {
            let mut map: HashMap<Corner, u32> = HashMap::new();
            let mut keys: Vec<Corner> = Vec::new();
            for poly in &g.polys {
                let mut face: Vec<u32> = Vec::with_capacity(poly.len());
                for &c in poly {
                    let next = u32::try_from(keys.len())
                        .map_err(|_| parse_error(FORMAT, 0, "too many vertices"))?;
                    let id = *map.entry(c).or_insert_with(|| {
                        keys.push(c);
                        next
                    });
                    face.push(id);
                }
                earcut_triangulate(&face, |id| vpos[keys[id as usize].0], &mut indices);
            }
            ids = keys;
        }
        let (normals, uvs) = if unified {
            (
                normals_by_vertex.then(|| ids.iter().map(|k| vn[k.0]).collect()),
                uvs_by_vertex.then(|| ids.iter().map(|k| vt[k.0]).collect()),
            )
        } else {
            (
                ids.iter()
                    .all(|k| k.2 != NONE)
                    .then(|| ids.iter().map(|k| vn[k.2]).collect()),
                ids.iter()
                    .all(|k| k.1 != NONE)
                    .then(|| ids.iter().map(|k| vt[k.1]).collect()),
            )
        };
        asset.meshes.push(MeshData {
            name: g.name,
            positions: ids.iter().map(|k| local[k.0]).collect(),
            indices,
            normals,
            colors: any_color.then(|| ids.iter().map(|k| color_of(k.0)).collect()),
            uvs,
            material: g.material,
            weight: 1.0,
        });
    }
    Ok(asset)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn import(src: &str) -> Result<SceneAsset, IoError> {
        parse(src.as_bytes(), None, &ImportOptions::default())
    }

    #[test]
    fn separate_indices_split_vertices_and_relative_indices_work() {
        let a = import("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\nvn 0 0 -1\nf 1//1 2//1 3//1 4//2\nf -4 -3 -2\n")
            .unwrap();
        let m = &a.meshes[0];
        assert_eq!(m.indices, vec![0, 1, 2, 0, 2, 3, 4, 5, 6]);
        assert!(m.normals.is_none());
        assert_eq!(m.positions.len(), 7);
    }

    #[test]
    fn out_of_range_index_is_parse_error() {
        let e = import("v 0 0 0\nf 1 2 3\n").unwrap_err();
        assert!(matches!(e, IoError::Parse { offset: 8, .. }));
    }

    #[test]
    fn vertex_colours_and_points() {
        let a = import("v 0 0 0 1 0 0.5\nv 1 0 0 0 1 0\n").unwrap();
        let p = &a.points[0];
        assert_eq!(p.colors.as_ref().unwrap()[0], [255, 0, 128, 255]);
    }
}
