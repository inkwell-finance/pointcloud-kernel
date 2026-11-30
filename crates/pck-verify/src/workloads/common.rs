//! Shared helpers of the workload recipes: directories, file errors, asset export and the
//! render settings and point program the recipes have in common.

use std::path::{Path, PathBuf};

use pck_core::asset::SceneAsset;
use pck_io::Registry;

use pck_engine::error::EngineError;
use pck_engine::scene::{AssetDesc, ModeDesc, RenderDesc, TonemapDesc};

/// Light direction of every workload: `(1, 2, 3)`.
pub(super) const LIGHT_DIR: [f32; 3] = [1.0, 2.0, 3.0];

/// Maps an I/O failure on `path` to the engine's file error.
pub(super) fn file_err(path: &Path, source: std::io::Error) -> EngineError {
    EngineError::File {
        path: path.display().to_string(),
        source,
    }
}

/// Creates `dir` when missing and returns its absolute form.
pub(super) fn prepare_dir(dir: &Path) -> Result<PathBuf, EngineError> {
    std::fs::create_dir_all(dir).map_err(|e| file_err(dir, e))?;
    std::path::absolute(dir).map_err(|e| file_err(dir, e))
}

/// Writes `asset` with the built-in exporter chosen by the extension of `path`.
pub(super) fn export_asset(asset: &SceneAsset, path: &Path) -> Result<(), EngineError> {
    Registry::with_defaults().export(asset, path)?;
    Ok(())
}

/// A scene asset declaration that imports the file at the absolute `path`.
pub(super) fn file_asset(path: &Path) -> AssetDesc {
    AssetDesc {
        path: Some(path.to_string_lossy().into_owned()),
        ..AssetDesc::default()
    }
}

/// The throughput settings of workloads R and D: fast mode, 4 samples per pixel capped at
/// `width * height`, no proxies, EDL and tonemap on, no bloom, not progressive.
pub(super) fn throughput_render(width: u32, height: u32, atoms_log2: u32) -> RenderDesc {
    RenderDesc {
        width,
        height,
        mode: ModeDesc::Fast,
        atoms_log2,
        target_spp: Some(4.0),
        sample_budget: Some(u64::from(width) * u64::from(height)),
        proxy_px: 0.0,
        edl: true,
        bloom: false,
        tonemap: TonemapDesc::Filmic,
        progressive: false,
        light_dir: LIGHT_DIR,
        ambient: 0.25,
        seed: 17,
        dt: 1.0 / 120.0,
        ..RenderDesc::default()
    }
}

/// The fidelity settings of workloads V and M: default HQ with EDL and bloom off, identity
/// tonemap and no progressive accumulation.
pub(super) fn fidelity_render(width: u32, height: u32) -> RenderDesc {
    RenderDesc {
        width,
        height,
        atoms_log2: 14,
        edl: false,
        bloom: false,
        tonemap: TonemapDesc::Identity,
        progressive: false,
        light_dir: LIGHT_DIR,
        ambient: 0.25,
        ..RenderDesc::default()
    }
}

/// The `point { .. }` block of the architecture's morph program. `displacement` is the literal
/// multiplying `seed.xyz`; `color_scale` is appended to the colour expression.
pub(super) fn point_block(displacement: &str, color_scale: &str) -> String {
    format!(
        "point {{\n  let l = clamp(1.55 * t - 0.55 * seed.w, 0, 1);\n  \
         let e = l * l * l * (l * (6 * l - 15) + 10);\n  \
         pos = mix(a.pos, b.pos, e) + {displacement} * seed.xyz * sin(PI * e);\n  \
         color = mix(a.color, b.color, e){color_scale};\n  \
         normal = normalize(mix(a.normal, b.normal, e));\n}}\n"
    )
}
