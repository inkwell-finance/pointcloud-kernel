//! PNG writers shared by the suites: linear RGB as sRGB8, depth as grey, masks and
//! absolute-difference images.

use std::path::Path;

use crate::verify::srgb_patch_code;
use pck_engine::error::EngineError;

fn save(path: &Path, width: u32, height: u32, rgb: Vec<u8>) -> Result<(), EngineError> {
    let file_err = |source: std::io::Error| EngineError::File {
        path: path.display().to_string(),
        source,
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(file_err)?;
    }
    let img = ::image::RgbImage::from_raw(width, height, rgb).ok_or_else(|| {
        EngineError::Config(format!(
            "{}: pixel buffer does not match {width}x{height}",
            path.display()
        ))
    })?;
    img.save(path)
        .map_err(|e| file_err(std::io::Error::other(e.to_string())))
}

/// Writes linear RGB pixels (row-major, `width * height` of them) as an sRGB8 PNG.
///
/// # Errors
/// [`EngineError::File`] when the file cannot be written; [`EngineError::Config`] when the
/// pixel count does not match the size.
pub fn write_color(
    path: &Path,
    width: u32,
    height: u32,
    linear: impl IntoIterator<Item = [f32; 3]>,
) -> Result<(), EngineError> {
    let rgb = linear
        .into_iter()
        .flat_map(|c| c.map(srgb_patch_code))
        .collect();
    save(path, width, height, rgb)
}

/// Writes view depth as grey: nearest valid depth white, farthest 25% grey, no depth black.
///
/// # Errors
/// As [`write_color`].
pub fn write_depth(path: &Path, width: u32, height: u32, depth: &[f32]) -> Result<(), EngineError> {
    let valid = depth.iter().copied().filter(|d| *d > 0.0);
    let lo = valid.clone().fold(f32::INFINITY, f32::min);
    let hi = valid.fold(0.0f32, f32::max);
    let span = (hi - lo).max(1e-12);
    let rgb = depth
        .iter()
        .flat_map(|&d| {
            let g = if d > 0.0 {
                (255.0 * (1.0 - 0.75 * (d - lo) / span))
                    .round()
                    .clamp(0.0, 255.0) as u8
            } else {
                0
            };
            [g; 3]
        })
        .collect();
    save(path, width, height, rgb)
}

/// Writes a boolean mask as black and white.
///
/// # Errors
/// As [`write_color`].
pub fn write_mask(
    path: &Path,
    width: u32,
    height: u32,
    mask: impl IntoIterator<Item = bool>,
) -> Result<(), EngineError> {
    let rgb = mask
        .into_iter()
        .flat_map(|m| [if m { 255u8 } else { 0 }; 3])
        .collect();
    save(path, width, height, rgb)
}

/// Writes `|a - b|` per channel (linear, no amplification) as an sRGB8 PNG.
///
/// # Errors
/// As [`write_color`].
pub fn write_abs_diff(
    path: &Path,
    width: u32,
    height: u32,
    a: &[[f32; 3]],
    b: &[[f32; 3]],
) -> Result<(), EngineError> {
    write_color(
        path,
        width,
        height,
        a.iter()
            .zip(b)
            .map(|(x, y)| [0, 1, 2].map(|c| (x[c] - y[c]).abs())),
    )
}
