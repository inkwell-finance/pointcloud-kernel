//! XYZ / CSV / TXT / PTS text point-cloud importer.
//!
//! One point per line; separators are any mix of commas, semicolons, tabs and spaces; `#` and
//! `//` start comment lines. An optional header line whose first field is not a number names
//! the columns. Without a header 3 columns are `x y z`, 6 are `x y z r g b`, 9 are
//! `x y z r g b nx ny nz`. Colours are 0-255 when any value exceeds 1, otherwise unit floats.

use crate::util::{self, lines, localize, parse_error, unit_to_u8};
use pck_core::asset::{PointData, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};
use std::path::Path;

const FORMAT: &str = "xyz";

/// Text point-cloud reader (`.xyz`, `.csv`, `.txt`, `.pts`).
pub struct XyzImporter;

impl Importer for XyzImporter {
    fn name(&self) -> &'static str {
        FORMAT
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["xyz", "csv", "txt", "pts"]
    }

    fn sniff(&self, _head: &[u8]) -> bool {
        false
    }

    fn import(&self, path: &Path, opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        parse(&util::read_file(path)?, opts)
    }
}

/// Column assignment: index of each field in a row, if present.
#[derive(Default, Clone, Copy)]
struct Columns {
    pos: [Option<usize>; 3],
    color: [Option<usize>; 4],
    normal: [Option<usize>; 3],
}

impl Columns {
    fn from_header(fields: &[&str]) -> Option<Self> {
        let mut c = Self::default();
        for (i, f) in fields.iter().enumerate() {
            let f = f.to_ascii_lowercase();
            let slot = match f.as_str() {
                "x" => &mut c.pos[0],
                "y" => &mut c.pos[1],
                "z" => &mut c.pos[2],
                "r" | "red" | "diffuse_red" => &mut c.color[0],
                "g" | "green" | "diffuse_green" => &mut c.color[1],
                "b" | "blue" | "diffuse_blue" => &mut c.color[2],
                "a" | "alpha" | "diffuse_alpha" => &mut c.color[3],
                "nx" | "normal_x" | "normalx" | "normal x" => &mut c.normal[0],
                "ny" | "normal_y" | "normaly" => &mut c.normal[1],
                "nz" | "normal_z" | "normalz" => &mut c.normal[2],
                _ => continue,
            };
            *slot = Some(i);
        }
        c.pos.iter().all(Option::is_some).then_some(c)
    }

    fn positional(n: usize) -> Self {
        let mut c = Self {
            pos: [Some(0), Some(1), Some(2)],
            ..Self::default()
        };
        if n >= 6 {
            c.color = [Some(3), Some(4), Some(5), None];
        }
        if n >= 9 {
            c.normal = [Some(6), Some(7), Some(8)];
        }
        c
    }

    fn has_color(&self) -> bool {
        self.color[..3].iter().all(Option::is_some)
    }

    fn has_normal(&self) -> bool {
        self.normal.iter().all(Option::is_some)
    }

    fn needed(&self) -> usize {
        let mut m = 0;
        for i in self
            .pos
            .iter()
            .chain(&self.color)
            .chain(&self.normal)
            .flatten()
        {
            m = m.max(i + 1);
        }
        m
    }
}

fn fields(line: &str) -> Vec<&str> {
    line.split([',', ';', '\t', ' ', '\r'])
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse(data: &[u8], opts: &ImportOptions) -> Result<SceneAsset, IoError> {
    let mut cols: Option<Columns> = None;
    let mut seen_first = false;
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut raw_colors: Vec<[f64; 4]> = Vec::new();
    let mut max_color = 0.0f64;
    for (off, line) in lines(data) {
        let line = line.trim_start_matches('\u{feff}').trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let f = fields(line);
        let Some(&first) = f.first() else { continue };
        let first_line = !seen_first;
        seen_first = true;
        if cols.is_none() {
            if first.parse::<f64>().is_err() {
                // Header line naming the columns.
                cols = Some(Columns::from_header(&f).ok_or_else(|| {
                    parse_error(FORMAT, off, "header does not name x, y and z columns")
                })?);
                continue;
            }
            if first_line && f.len() == 1 && first.parse::<u64>().is_ok() {
                continue; // PTS point-count line
            }
            if f.len() < 3 {
                return Err(parse_error(FORMAT, off, "point needs at least 3 columns"));
            }
            cols = Some(Columns::positional(f.len()));
        }
        let Some(c) = cols else { continue };
        if f.len() < c.needed() {
            return Err(parse_error(
                FORMAT,
                off,
                format!(
                    "row has {} columns, expected at least {}",
                    f.len(),
                    c.needed()
                ),
            ));
        }
        let value = |i: usize| -> Result<f64, IoError> {
            f[i].parse::<f64>()
                .map_err(|_| parse_error(FORMAT, off, format!("bad number '{}'", f[i])))
        };
        let mut p = [0.0f64; 3];
        for (dst, i) in p.iter_mut().zip(c.pos) {
            *dst = value(i.unwrap_or(0))?;
        }
        pos.push(p);
        if c.has_normal() {
            let mut n = [0.0f32; 3];
            for (dst, i) in n.iter_mut().zip(c.normal) {
                *dst = value(i.unwrap_or(0))? as f32;
            }
            normals.push(n);
        }
        if c.has_color() {
            let mut col = [f64::NAN; 4];
            for (dst, i) in col.iter_mut().zip(c.color) {
                if let Some(i) = i {
                    *dst = value(i)?;
                    max_color = max_color.max(*dst);
                }
            }
            raw_colors.push(col);
        }
    }
    if pos.is_empty() {
        return Err(parse_error(FORMAT, data.len() as u64, "no points found"));
    }

    let bytes = max_color > 1.0;
    let colors: Option<Vec<[u8; 4]>> = (!raw_colors.is_empty()).then(|| {
        raw_colors
            .iter()
            .map(|c| {
                let mut o = [255u8; 4];
                for (dst, v) in o.iter_mut().zip(c) {
                    if !v.is_nan() {
                        *dst = if bytes {
                            v.clamp(0.0, 255.0).round() as u8
                        } else {
                            unit_to_u8(*v as f32)
                        };
                    }
                }
                o
            })
            .collect()
    });
    let normals = (!normals.is_empty()).then_some(normals);

    let stride = util::point_stride(pos.len(), opts.max_points);
    let (origin, positions) = localize(&util::thin(&pos, stride), opts.recenter);
    Ok(SceneAsset {
        points: vec![PointData {
            name: "xyz".to_string(),
            positions,
            normals: normals.map(|n| util::thin(&n, stride)),
            colors: colors.map(|c| util::thin(&c, stride)),
            ..PointData::default()
        }],
        origin,
        source_format: FORMAT.to_string(),
        ..SceneAsset::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn import(src: &str) -> Result<SceneAsset, IoError> {
        parse(src.as_bytes(), &ImportOptions::default())
    }

    #[test]
    fn header_order_maps_columns() {
        let a = import("b g r z y x\n1,2,3,4,5,6\n").unwrap();
        let p = &a.points[0];
        assert_eq!(p.positions[0], [6.0, 5.0, 4.0]);
        assert_eq!(p.colors.as_ref().unwrap()[0], [3, 2, 1, 255]);
    }

    #[test]
    fn pts_count_line_and_unit_colours() {
        let a = import("2\n0 0 0 1 0 0.5\n1;1;1;0;0;0\n").unwrap();
        let p = &a.points[0];
        assert_eq!(p.positions.len(), 2);
        assert_eq!(p.colors.as_ref().unwrap()[0], [255, 0, 128, 255]);
    }

    #[test]
    fn short_row_is_parse_error() {
        let e = import("0 0 0 1 2 3\n1 1 1\n").unwrap_err();
        assert!(matches!(e, IoError::Parse { offset: 12, .. }));
    }

    #[test]
    fn large_coordinates_are_recentered() {
        let a = import("1000000 0 0\n1000002 4 2\n").unwrap();
        assert_eq!(a.origin, [1_000_001.0, 2.0, 1.0]);
        assert_eq!(a.points[0].positions[0], [-1.0, -2.0, -1.0]);
    }

    #[test]
    fn max_points_strides() {
        let src: String = (0..10).map(|i| format!("{i} 0 0\n")).collect();
        let o = ImportOptions {
            max_points: Some(3),
            ..ImportOptions::default()
        };
        let a = parse(src.as_bytes(), &o).unwrap();
        let xs: Vec<f32> = a.points[0].positions.iter().map(|p| p[0]).collect();
        assert_eq!(xs, vec![0.0, 4.0, 8.0]);
    }
}
