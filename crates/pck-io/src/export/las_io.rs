//! LAS 1.2 exporter (point format 2 with colours, else 0).

use crate::export::ply::flatten_nonempty;
use ::las::{Builder, Color, Point, Transform, Vector, Writer};
use pck_core::asset::SceneAsset;
use pck_core::error::IoError;
use pck_core::traits::Exporter;
use std::path::Path;

/// Writes every vertex and point as a LAS point.
pub struct LasExporter;

fn las_err(e: ::las::Error) -> IoError {
    IoError::Io(std::io::Error::other(e.to_string()))
}

fn axis_transform(lo: f64, hi: f64) -> Result<Transform, IoError> {
    if !lo.is_finite() || !hi.is_finite() {
        return Err(IoError::Unsupported(
            "non-finite bounds in LAS export".into(),
        ));
    }
    let offset = 0.5 * lo + 0.5 * hi;
    let half = (0.5 * hi - 0.5 * lo).abs();
    let raw = (half / 1.0e9).max(1.0e-12);
    let scale = 10.0_f64.powi(raw.log10().ceil() as i32);
    Ok(Transform { scale, offset })
}

impl Exporter for LasExporter {
    fn name(&self) -> &'static str {
        "las"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["las"]
    }

    fn export(&self, asset: &SceneAsset, path: &Path) -> Result<(), IoError> {
        let flat = flatten_nonempty(asset)?;
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &flat.positions {
            for ((l, h), c) in lo.iter_mut().zip(hi.iter_mut()).zip(p) {
                if !c.is_finite() {
                    return Err(IoError::Unsupported(
                        "non-finite coordinate in LAS export".into(),
                    ));
                }
                *l = l.min(*c);
                *h = h.max(*c);
            }
        }
        let mut b = Builder::from((1, 2));
        b.point_format = ::las::point::Format::new(if flat.colors.is_some() { 2 } else { 0 })
            .map_err(las_err)?;
        b.transforms = Vector {
            x: axis_transform(lo[0], hi[0])?,
            y: axis_transform(lo[1], hi[1])?,
            z: axis_transform(lo[2], hi[2])?,
        };
        b.generating_software = "pointcloud-kernel".into();
        let header = b.into_header().map_err(las_err)?;
        let mut w = Writer::from_path(path, header).map_err(las_err)?;
        for (i, p) in flat.positions.iter().enumerate() {
            let color = flat.colors.as_ref().and_then(|c| c.get(i)).map(|c| Color {
                red: u16::from(c[0]) * 257,
                green: u16::from(c[1]) * 257,
                blue: u16::from(c[2]) * 257,
            });
            w.write_point(Point {
                x: p[0],
                y: p[1],
                z: p[2],
                color,
                ..Point::default()
            })
            .map_err(las_err)?;
        }
        w.close().map_err(las_err)?;
        Ok(())
    }
}
