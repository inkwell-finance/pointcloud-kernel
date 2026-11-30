//! Wavefront OBJ exporter.

use crate::export::ply::flatten_nonempty;
use pck_core::asset::SceneAsset;
use pck_core::error::IoError;
use pck_core::traits::Exporter;
use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;

/// Writes `v`/`vn`/`f` and `p` lines.
pub struct ObjExporter;

impl Exporter for ObjExporter {
    fn name(&self) -> &'static str {
        "obj"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["obj"]
    }

    fn export(&self, asset: &SceneAsset, path: &Path) -> Result<(), IoError> {
        let flat = flatten_nonempty(asset)?;
        let big = flat.is_large();
        let mut out = String::from("# pointcloud-kernel\n");
        for (i, p) in flat.positions.iter().enumerate() {
            out.push('v');
            for c in p {
                if big {
                    let _ = write!(out, " {c}");
                } else {
                    #[allow(clippy::cast_possible_truncation)]
                    let _ = write!(out, " {}", *c as f32);
                }
            }
            if let Some(c) = flat.colors.as_ref().and_then(|c| c.get(i)) {
                for ch in &c[..3] {
                    let _ = write!(out, " {}", f32::from(*ch) / 255.0);
                }
            }
            out.push('\n');
        }
        if let Some(ns) = &flat.normals {
            for n in ns {
                let _ = writeln!(out, "vn {} {} {}", n[0], n[1], n[2]);
            }
        }
        let has_n = flat.normals.is_some();
        for t in flat.indices.chunks_exact(3) {
            out.push('f');
            for i in t {
                let k = u64::from(*i) + 1;
                if has_n {
                    let _ = write!(out, " {k}//{k}");
                } else {
                    let _ = write!(out, " {k}");
                }
            }
            out.push('\n');
        }
        for i in flat.point_start..flat.positions.len() {
            let _ = writeln!(out, "p {}", i + 1);
        }
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(out.as_bytes())?;
        f.flush()?;
        Ok(())
    }
}
