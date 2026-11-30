//! OFF importer: `OFF`, `COFF`, `NOFF`, `CNOFF` (and an `ST` texture-coordinate prefix).
//!
//! Per-vertex order is position, normal, colour (RGBA as 0-255 ints, or 0-1 floats when any
//! component contains a decimal point), texture. Polygons are fan-triangulated; per-face
//! colours are ignored. A file without faces becomes a point cloud.

use crate::util::{self, earcut_triangulate, lines, localize, parse_error, unit_to_u8};
use pck_core::asset::{MeshData, PointData, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};
use std::path::Path;

const FORMAT: &str = "off";

/// OFF reader (`.off`, `.coff`).
pub struct OffImporter;

impl Importer for OffImporter {
    fn name(&self) -> &'static str {
        FORMAT
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["off", "coff"]
    }

    fn sniff(&self, head: &[u8]) -> bool {
        let text = String::from_utf8_lossy(&head[..head.len().min(64)]);
        text.split_whitespace()
            .next()
            .is_some_and(|tok| header_flags(tok).is_some())
    }

    fn import(&self, path: &Path, opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        parse(&util::read_file(path)?, opts)
    }
}

/// Parses `[ST][C][N]OFF` into `(texcoords, colour, normal)` flags.
fn header_flags(tok: &str) -> Option<(bool, bool, bool)> {
    let rest = tok.strip_suffix("OFF")?;
    let (st, rest) = rest.strip_prefix("ST").map_or((false, rest), |r| (true, r));
    let (c, rest) = rest.strip_prefix('C').map_or((false, rest), |r| (true, r));
    let (n, rest) = rest.strip_prefix('N').map_or((false, rest), |r| (true, r));
    rest.is_empty().then_some((st, c, n))
}

type Line<'a> = (u64, Vec<&'a str>);

fn number(tok: &str, off: u64) -> Result<f64, IoError> {
    tok.parse::<f64>()
        .map_err(|_| parse_error(FORMAT, off, format!("bad number '{tok}'")))
}

fn count(tok: Option<&&str>, off: u64, what: &str) -> Result<usize, IoError> {
    tok.and_then(|t| t.parse::<usize>().ok())
        .ok_or_else(|| parse_error(FORMAT, off, format!("bad {what} count")))
}

fn parse(data: &[u8], opts: &ImportOptions) -> Result<SceneAsset, IoError> {
    // Non-empty lines with comments stripped.
    let content: Vec<Line<'_>> = lines(data)
        .map(|(off, l)| {
            let l = l.trim_start_matches('\u{feff}');
            (
                off,
                l.split('#')
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .collect::<Vec<&str>>(),
            )
        })
        .filter(|(_, t)| !t.is_empty())
        .collect();
    let end = data.len() as u64;
    let mut it = content.iter();
    let Some((hoff, head)) = it.next() else {
        return Err(parse_error(FORMAT, 0, "empty file"));
    };
    let (st, has_color, has_normal) =
        header_flags(head[0]).ok_or_else(|| parse_error(FORMAT, *hoff, "missing OFF header"))?;
    let (coff, counts) = if head.len() > 1 {
        (*hoff, head[1..].to_vec())
    } else {
        let (o, t) = it
            .next()
            .ok_or_else(|| parse_error(FORMAT, end, "missing counts line"))?;
        (*o, t.clone())
    };
    let nv = count(counts.first(), coff, "vertex")?;
    let nf = count(counts.get(1), coff, "face")?;

    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut raw_colors: Vec<[f64; 4]> = Vec::new();
    let mut any_decimal = false;
    let normal_cols = if has_normal { 3 } else { 0 };
    let tex_cols = if st { 2 } else { 0 };
    for _ in 0..nv {
        let Some((off, t)) = it.next() else {
            return Err(parse_error(
                FORMAT,
                end,
                "unexpected end of data in vertices",
            ));
        };
        let color_cols = if has_color {
            let rest = t.len().saturating_sub(3 + normal_cols + tex_cols);
            if rest != 3 && rest != 4 {
                return Err(parse_error(
                    FORMAT,
                    *off,
                    "vertex colour needs 3 or 4 values",
                ));
            }
            rest
        } else {
            0
        };
        if t.len() < 3 + normal_cols + color_cols {
            return Err(parse_error(FORMAT, *off, "vertex has too few values"));
        }
        let mut v = [0.0f64; 3];
        for (dst, s) in v.iter_mut().zip(t.iter()) {
            *dst = number(s, *off)?;
        }
        pos.push(v);
        let mut at = 3;
        if has_normal {
            let mut n = [0.0f32; 3];
            for (dst, s) in n.iter_mut().zip(&t[at..at + 3]) {
                *dst = number(s, *off)? as f32;
            }
            normals.push(n);
            at += 3;
        }
        if has_color {
            let mut c = [f64::NAN; 4];
            for (dst, s) in c.iter_mut().zip(&t[at..at + color_cols]) {
                *dst = number(s, *off)?;
                any_decimal |= s.contains('.');
            }
            raw_colors.push(c);
        }
    }

    let mut indices: Vec<u32> = Vec::new();
    let mut poly: Vec<u32> = Vec::new();
    for _ in 0..nf {
        let Some((off, t)) = it.next() else {
            return Err(parse_error(FORMAT, end, "unexpected end of data in faces"));
        };
        let n = count(t.first(), *off, "face vertex")?;
        let end = n
            .checked_add(1)
            .ok_or_else(|| parse_error(FORMAT, *off, "face vertex count overflows"))?;
        if t.len() < end {
            return Err(parse_error(FORMAT, *off, "face has too few indices"));
        }
        poly.clear();
        for s in &t[1..end] {
            let i = s
                .parse::<usize>()
                .ok()
                .filter(|&i| i < nv)
                .and_then(|i| u32::try_from(i).ok())
                .ok_or_else(|| parse_error(FORMAT, *off, format!("bad vertex index '{s}'")))?;
            poly.push(i);
        }
        earcut_triangulate(&poly, |idx| pos[idx as usize], &mut indices);
    }

    let colors: Option<Vec<[u8; 4]>> = has_color.then(|| {
        raw_colors
            .iter()
            .map(|c| {
                let mut o = [0u8; 4];
                for (dst, v) in o.iter_mut().zip(c) {
                    *dst = if v.is_nan() {
                        255
                    } else if any_decimal {
                        unit_to_u8(*v as f32)
                    } else {
                        v.clamp(0.0, 255.0).round() as u8
                    };
                }
                o
            })
            .collect()
    });
    let normals = has_normal.then_some(normals);
    let (origin, positions) = localize(&pos, opts.recenter);
    let mut asset = SceneAsset {
        origin,
        source_format: FORMAT.to_string(),
        ..SceneAsset::default()
    };
    if indices.is_empty() {
        let stride = util::point_stride(positions.len(), opts.max_points);
        asset.points.push(PointData {
            name: "off".to_string(),
            positions: util::thin(&positions, stride),
            normals: normals.map(|n| util::thin(&n, stride)),
            colors: colors.map(|c| util::thin(&c, stride)),
            ..PointData::default()
        });
    } else {
        asset.meshes.push(MeshData {
            name: "off".to_string(),
            positions,
            indices,
            normals,
            colors,
            ..MeshData::default()
        });
    }
    Ok(asset)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn import(src: &str) -> Result<SceneAsset, IoError> {
        parse(src.as_bytes(), &ImportOptions::default())
    }

    #[test]
    fn counts_on_header_line_and_quad_fan() {
        let a = import("OFF 4 1 0 # c\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n4 0 1 2 3 255 0 0\n").unwrap();
        assert_eq!(a.meshes[0].indices, vec![0, 1, 2, 0, 2, 3]);
    }

    #[test]
    fn coff_float_and_int_colours() {
        let a = import("COFF\n1 0 0\n0 0 0 1.0 0.0 0.5 1.0\n").unwrap();
        assert_eq!(a.points[0].colors.as_ref().unwrap()[0], [255, 0, 128, 255]);
        let b = import("COFF\n1 0 0\n0 0 0 255 0 10 255\n").unwrap();
        assert_eq!(b.points[0].colors.as_ref().unwrap()[0], [255, 0, 10, 255]);
    }

    #[test]
    fn sniff_matches_flag_variants() {
        let i = OffImporter;
        assert!(i.sniff(b"CNOFF\n"));
        assert!(i.sniff(b"OFF 3 1 0"));
        assert!(!i.sniff(b"OFFSET"));
        assert!(!i.sniff(b"ply"));
    }

    #[test]
    fn truncated_is_parse_error() {
        let e = import("OFF\n3 1 0\n0 0 0\n").unwrap_err();
        assert!(matches!(e, IoError::Parse { .. }));
    }
}
