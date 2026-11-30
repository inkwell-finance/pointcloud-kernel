//! PNG output: 8-bit RGBA colour images and 8-bit grey depth images.

use std::path::Path;

use image::ColorType;

use crate::error::{CliError, CliResult};

fn save(path: &Path, data: &[u8], width: u32, height: u32, color: ColorType) -> CliResult {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|source| CliError::File {
            path: parent.display().to_string(),
            source,
        })?;
    }
    image::save_buffer_with_format(path, data, width, height, color, image::ImageFormat::Png)
        .map_err(|e| CliError::Image {
            path: path.display().to_string(),
            message: e.to_string(),
        })
}

/// Writes tightly packed RGBA8 pixels as a PNG.
pub fn write_rgba(path: &Path, width: u32, height: u32, rgba: &[u8]) -> CliResult {
    save(path, rgba, width, height, ColorType::Rgba8)
}

/// Writes a depth buffer as an 8-bit grey PNG: the smallest finite depth value is white, the
/// largest black, non-finite pixels black. The mapping is linear between the finite extremes.
pub fn write_depth(path: &Path, width: u32, height: u32, depth: &[f32]) -> CliResult {
    let finite = || depth.iter().copied().filter(|d| d.is_finite());
    let near = finite().fold(f32::INFINITY, f32::min);
    let far = finite().fold(f32::NEG_INFINITY, f32::max);
    let span = (far - near).max(f32::MIN_POSITIVE);
    let grey: Vec<u8> = depth
        .iter()
        .map(|&d| {
            if d.is_finite() {
                (255.0 * (1.0 - (d - near) / span))
                    .round()
                    .clamp(0.0, 255.0) as u8
            } else {
                0
            }
        })
        .collect();
    save(path, &grey, width, height, ColorType::L8)
}
