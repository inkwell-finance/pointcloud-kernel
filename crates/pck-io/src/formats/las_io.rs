//! LAS / LAZ importer built on the `las` crate.
//!
//! Positions are recentred around the centre of the header bounds (stored in
//! `SceneAsset::origin`) so that large projected coordinates survive `f32` storage.

use std::path::Path;

use pck_core::asset::{PointData, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};

use crate::util::parse_error;

const FORMAT: &str = "las";

/// Importer for LAS 1.0-1.4 and compressed LAZ point clouds.
pub struct LasImporter;

fn convert_error(e: ::las::Error) -> IoError {
    match e {
        ::las::Error::Io(io) => IoError::Io(io),
        other => parse_error(FORMAT, 0, other.to_string()),
    }
}

impl Importer for LasImporter {
    fn name(&self) -> &'static str {
        FORMAT
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["las", "laz"]
    }

    fn sniff(&self, head: &[u8]) -> bool {
        head.starts_with(b"LASF")
    }

    fn import(&self, path: &Path, opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        let mut reader = ::las::Reader::from_path(path).map_err(convert_error)?;
        let header = reader.header();
        let total = header.number_of_points();
        let has_color = header.point_format().has_color;
        let bounds = header.bounds();
        let centre = [
            0.5 * (bounds.min.x + bounds.max.x),
            0.5 * (bounds.min.y + bounds.max.y),
            0.5 * (bounds.min.z + bounds.max.z),
        ];
        let origin = if opts.recenter && centre.iter().all(|c| c.is_finite()) {
            centre
        } else {
            [0.0; 3]
        };
        let step = match opts.max_points {
            Some(max) if max > 0 && total > max => total.div_ceil(max),
            _ => 1,
        };
        let data = reader.read_all().map_err(convert_error)?;
        if data.len() as u64 != total {
            return Err(parse_error(
                FORMAT,
                0,
                format!(
                    "header declares {total} points but {} were read",
                    data.len()
                ),
            ));
        }
        let kept = usize::try_from(total.div_ceil(step)).unwrap_or(0);
        let mut positions = Vec::with_capacity(kept);
        let mut raw_colors: Vec<[u16; 3]> = Vec::with_capacity(if has_color { kept } else { 0 });
        let mut max_channel: u16 = 0;
        for (index, point) in (0_u64..).zip(data.points()) {
            let point = point.map_err(convert_error)?;
            let col = if has_color {
                let c = point.color.unwrap_or_default();
                max_channel = max_channel.max(c.red).max(c.green).max(c.blue);
                Some([c.red, c.green, c.blue])
            } else {
                None
            };
            if !index.is_multiple_of(step) {
                continue;
            }
            positions.push([
                (point.x - origin[0]) as f32,
                (point.y - origin[1]) as f32,
                (point.z - origin[2]) as f32,
            ]);
            if let Some(c) = col {
                raw_colors.push(c);
            }
        }
        let is_16bit = max_channel > 255;
        let colors: Vec<[u8; 4]> = raw_colors
            .into_iter()
            .map(|[r, g, b]| {
                if is_16bit {
                    [(r >> 8) as u8, (g >> 8) as u8, (b >> 8) as u8, 255]
                } else {
                    [r as u8, g as u8, b as u8, 255]
                }
            })
            .collect();
        let name = path
            .file_stem()
            .map_or_else(|| "las".to_string(), |s| s.to_string_lossy().into_owned());
        let points = PointData {
            name,
            positions,
            normals: None,
            colors: has_color.then_some(colors),
            radii: None,
            weight: 1.0,
        };
        let mut asset = SceneAsset::single_points(points);
        asset.origin = origin;
        asset.source_format = FORMAT.to_string();
        asset.validate()?;
        Ok(asset)
    }
}
