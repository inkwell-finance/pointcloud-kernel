//! CPU reference oracle: an exact triangle rasterizer and the RUBRIC §3 image metrics.
//!
//! The oracle rasterizes the original triangles (never baked samples) with an 8x8 regular
//! subpixel grid in linear RGB, nearest depth per subsample, black background. Edge tests are
//! inclusive: a subsample lying exactly on a shared edge counts as covered.

mod metrics;
mod prep;
mod raster;

use glam::Mat4;
use pck_core::asset::SceneAsset;

pub use metrics::{
    depth_agreement, depth_agreement_counts, metrics, mse_ring, psnr, srgb_patch_code,
    temporal_error, Metrics,
};

/// Reference camera: world to clip transforms plus the image size and near distance.
#[derive(Clone, Copy, Debug)]
pub struct RefCamera {
    /// World to view matrix (right-handed, camera looks down -Z).
    pub view: Mat4,
    /// View to clip matrix (+Y up in NDC, depth 0..1).
    pub proj: Mat4,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Near distance; subsamples with interpolated view depth below it are rejected.
    pub near: f32,
}

/// Reference directional light.
#[derive(Clone, Copy, Debug)]
pub struct RefLight {
    /// Direction towards the light in world space (normalized on use).
    pub dir: [f32; 3],
    /// Ambient term in `0..=1`.
    pub ambient: f32,
    /// Skip shading and emit the unshaded colour.
    pub unlit: bool,
}

/// A rasterized reference image.
#[derive(Clone, Debug)]
pub struct RefImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Linear RGB, average of the 64 subsamples with uncovered subsamples black.
    pub color: Vec<[f32; 3]>,
    /// Fraction of the 64 subsamples covered.
    pub coverage: Vec<f32>,
    /// Nearest-surface view depth through the pixel centre; 0 = none.
    pub depth: Vec<f32>,
}

/// Rasterizes every mesh instance of `asset` (transformed by `model`) into a [`RefImage`].
///
/// Per-vertex colours are decoded from sRGB8 exactly and interpolated in linear light, then
/// multiplied by the material base colour and the clamp/bilinear-sampled base-colour texture
/// (texel centres) when the mesh has UVs and a textured material. Shading is
/// `rgb * (ambient + (1 - ambient) * max(0, n.l))` with the re-normalized inverse-transpose
/// world normal. Triangles are two-sided for coverage only.
pub fn rasterize(
    asset: &SceneAsset,
    model: Mat4,
    camera: &RefCamera,
    light: &RefLight,
) -> RefImage {
    raster::rasterize(asset, model, camera, light)
}
