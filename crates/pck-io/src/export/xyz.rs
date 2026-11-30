//! XYZ and CSV text exporter.

use crate::export::ply::flatten_nonempty;
use pck_core::asset::SceneAsset;
use pck_core::error::IoError;
use pck_core::traits::Exporter;
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;

/// Writes one vertex per line: `x y z [r g b] [nx ny nz]`; `.csv` uses commas and a header.
pub struct XyzExporter;

impl Exporter for XyzExporter {
    fn name(&self) -> &'static str {
        "xyz"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["xyz", "csv"]
    }

    fn export(&self, asset: &SceneAsset, path: &Path) -> Result<(), IoError> {
        let flat = flatten_nonempty(asset)?;
        let csv = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("csv"));
        let sep = if csv { ',' } else { ' ' };
        let big = flat.is_large();
        let mut out = String::new();
        if csv {
            out.push_str("x,y,z");
            if flat.colors.is_some() {
                out.push_str(",r,g,b");
            }
            if flat.normals.is_some() {
                out.push_str(",nx,ny,nz");
            }
            out.push('\n');
        }
        for (i, p) in flat.positions.iter().enumerate() {
            for (k, c) in p.iter().enumerate() {
                if k > 0 {
                    out.push(sep);
                }
                if big {
                    let _ = write!(out, "{c}");
                } else {
                    #[allow(clippy::cast_possible_truncation)]
                    let _ = write!(out, "{}", *c as f32);
                }
            }
            if let Some(c) = flat.colors.as_ref().and_then(|c| c.get(i)) {
                let _ = write!(out, "{sep}{}{sep}{}{sep}{}", c[0], c[1], c[2]);
            }
            if let Some(n) = flat.normals.as_ref().and_then(|n| n.get(i)) {
                let _ = write!(out, "{sep}{}{sep}{}{sep}{}", n[0], n[1], n[2]);
            }
            out.push('\n');
        }
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(out.as_bytes())?;
        f.flush()?;
        Ok(())
    }
}
