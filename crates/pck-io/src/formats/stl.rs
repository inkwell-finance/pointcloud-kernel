//! STL importer (binary and ASCII).
//!
//! Binary is detected by `80 + 4 + 50 * n == file length`, so a binary file whose header
//! starts with `solid` is still binary. Three vertices per triangle, flat normals.

use crate::util::{self, lines, localize, parse_error, ByteReader};
use pck_core::asset::{MeshData, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};
use std::path::Path;

const FORMAT: &str = "stl";
const HEADER: usize = 80;

/// STL reader (`.stl`).
pub struct StlImporter;

impl Importer for StlImporter {
    fn name(&self) -> &'static str {
        FORMAT
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["stl"]
    }

    fn sniff(&self, _head: &[u8]) -> bool {
        false
    }

    fn import(&self, path: &Path, opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        parse(&util::read_file(path)?, opts)
    }
}

/// True when the byte length matches the binary layout for the stored triangle count.
fn is_exact_binary(data: &[u8]) -> bool {
    let Some(count) = data.get(HEADER..HEADER + 4) else {
        return false;
    };
    let n = u64::from(u32::from_le_bytes([count[0], count[1], count[2], count[3]]));
    84 + 50 * n == data.len() as u64
}

/// True when the content looks like ASCII STL.
fn looks_ascii(data: &[u8]) -> bool {
    let head = &data[..data.len().min(512)];
    let trimmed = head.trim_ascii_start();
    trimmed.starts_with(b"solid") && head.windows(5).any(|w| w == b"facet" || w == b"endso")
}

fn normalize(n: [f64; 3]) -> [f64; 3] {
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if l > 0.0 && l.is_finite() {
        [n[0] / l, n[1] / l, n[2] / l]
    } else {
        [0.0; 3]
    }
}

fn face_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    normalize([
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ])
}

fn parse(data: &[u8], opts: &ImportOptions) -> Result<SceneAsset, IoError> {
    let (verts, norms) = if is_exact_binary(data) || !looks_ascii(data) {
        parse_binary(data)?
    } else {
        parse_ascii(data)?
    };
    let (origin, positions) = localize(&verts, opts.recenter);
    let count =
        u32::try_from(positions.len()).map_err(|_| parse_error(FORMAT, 0, "too many vertices"))?;
    let normals = norms
        .iter()
        .flat_map(|n| [*n; 3])
        .collect::<Vec<[f32; 3]>>();
    Ok(SceneAsset {
        meshes: vec![MeshData {
            name: "stl".to_string(),
            positions,
            indices: (0..count).collect(),
            normals: Some(normals),
            ..MeshData::default()
        }],
        origin,
        source_format: FORMAT.to_string(),
        ..SceneAsset::default()
    })
}

type Triangles = (Vec<[f64; 3]>, Vec<[f32; 3]>);

fn parse_binary(data: &[u8]) -> Result<Triangles, IoError> {
    let mut r = ByteReader::new(data, FORMAT);
    r.skip(HEADER)?;
    let n = r.u32(true)? as usize;
    if n.checked_mul(50).is_none_or(|b| b > r.remaining()) {
        return Err(parse_error(
            FORMAT,
            data.len() as u64,
            format!("truncated: {n} triangles declared, payload too short"),
        ));
    }
    let mut verts = Vec::with_capacity(n * 3);
    let mut norms = Vec::with_capacity(n);
    for _ in 0..n {
        let mut stored = [0.0f64; 3];
        for s in &mut stored {
            *s = f64::from(r.f32(true)?);
        }
        let mut tri = [[0.0f64; 3]; 3];
        for v in &mut tri {
            for c in v.iter_mut() {
                *c = f64::from(r.f32(true)?);
            }
        }
        r.skip(2)?;
        norms.push(pick_normal(stored, &tri));
        verts.extend_from_slice(&tri);
    }
    Ok((verts, norms))
}

fn pick_normal(stored: [f64; 3], tri: &[[f64; 3]; 3]) -> [f32; 3] {
    let n = if stored.iter().all(|c| *c == 0.0) || stored.iter().any(|c| !c.is_finite()) {
        face_normal(tri[0], tri[1], tri[2])
    } else {
        stored
    };
    [n[0] as f32, n[1] as f32, n[2] as f32]
}

fn triple(
    it: &mut std::str::SplitWhitespace<'_>,
    off: u64,
    what: &str,
) -> Result<[f64; 3], IoError> {
    let mut out = [0.0f64; 3];
    for c in &mut out {
        *c = it
            .next()
            .and_then(|s| s.parse::<f64>().ok())
            .ok_or_else(|| parse_error(FORMAT, off, format!("bad {what} coordinate")))?;
    }
    Ok(out)
}

fn parse_ascii(data: &[u8]) -> Result<Triangles, IoError> {
    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut norms: Vec<[f32; 3]> = Vec::new();
    let mut stored = [0.0f64; 3];
    let mut cur: Vec<[f64; 3]> = Vec::new();
    let mut in_facet = false;
    let mut ended = false;
    for (off, line) in lines(data) {
        let mut t = line.split_whitespace();
        match t.next() {
            Some("facet") => {
                if in_facet {
                    return Err(parse_error(FORMAT, off, "facet inside facet"));
                }
                in_facet = true;
                cur.clear();
                stored = match t.next() {
                    Some("normal") => triple(&mut t, off, "normal")?,
                    _ => [0.0; 3],
                };
            }
            Some("vertex") => {
                if !in_facet {
                    return Err(parse_error(FORMAT, off, "vertex outside facet"));
                }
                cur.push(triple(&mut t, off, "vertex")?);
            }
            Some("endfacet") => {
                if !in_facet || cur.len() != 3 {
                    return Err(parse_error(
                        FORMAT,
                        off,
                        format!("facet has {} vertices, expected 3", cur.len()),
                    ));
                }
                in_facet = false;
                let tri = [cur[0], cur[1], cur[2]];
                norms.push(pick_normal(stored, &tri));
                verts.extend_from_slice(&tri);
            }
            Some("endsolid") => ended = true,
            _ => {}
        }
    }
    if in_facet {
        return Err(parse_error(FORMAT, data.len() as u64, "unterminated facet"));
    }
    if verts.is_empty() && !ended {
        return Err(parse_error(FORMAT, 0, "no facets found"));
    }
    Ok((verts, norms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_with_zero_normal_recomputes_from_winding() {
        let src = "solid t\nfacet normal 0 0 0\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid t\n";
        let a = parse(src.as_bytes(), &ImportOptions::default()).unwrap();
        let m = &a.meshes[0];
        assert_eq!(m.indices, vec![0, 1, 2]);
        assert_eq!(m.normals.as_ref().unwrap()[0], [0.0, 0.0, 1.0]);
    }

    #[test]
    fn truncated_binary_is_parse_error() {
        let mut d = vec![0u8; 84 + 50];
        d[80] = 2;
        let e = parse(&d, &ImportOptions::default()).unwrap_err();
        assert!(matches!(e, IoError::Parse { offset: 134, .. }));
    }

    #[test]
    fn binary_with_solid_header_is_binary() {
        let mut d = vec![0u8; 84 + 50];
        d[..5].copy_from_slice(b"solid");
        d[80] = 1;
        let a = parse(&d, &ImportOptions::default()).unwrap();
        assert_eq!(a.meshes[0].positions.len(), 3);
    }
}
