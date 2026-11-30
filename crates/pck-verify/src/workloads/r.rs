//! Workload R: one sustained trillion-point morph between two imported surfaces.

use std::path::Path;

use pck_core::asset::SceneAsset;

use super::common::{export_asset, file_asset, point_block, prepare_dir, throughput_render};
use super::surface::r_grid;
use super::Workload;
use pck_engine::error::EngineError;
use pck_engine::scene::{CameraDesc, ObjectDesc, SceneDesc};

/// Builds workload R: writes the source and target surfaces into `dir` and returns the scene.
///
/// The scene has `atoms_log2 = 19`, the object's `q` as given (22 for the reference run,
/// `N = 2^41`), hierarchy level 8, the camera at `(0, 0, 3)` and a script whose timeline binds
/// the morph to `0.5 + 0.25 sin(TAU time / 2)`.
///
/// # Errors
/// [`EngineError::File`] or [`EngineError::Io`] when a file cannot be written;
/// [`EngineError::Scene`] or [`EngineError::Script`] if the scene fails validation.
pub fn workload_r(dir: &Path, width: u32, height: u32, q: u32) -> Result<Workload, EngineError> {
    let dir = prepare_dir(dir)?;
    let (source, target) = r_grid(true);
    let source_path = dir.join("r_source.ply");
    let target_path = dir.join("r_target.ply");
    export_asset(&SceneAsset::single_mesh(source), &source_path)?;
    export_asset(&SceneAsset::single_mesh(target), &target_path)?;

    let script = format!(
        "timeline {{\n  bind morph \"target\" = 0.5 + 0.25 * sin(TAU * time / 2);\n}}\n\n{}",
        point_block("0.1", "")
    );
    let mut scene = SceneDesc {
        camera: CameraDesc::default(),
        render: throughput_render(width, height, 19),
        ..SceneDesc::default()
    };
    scene
        .assets
        .insert("source".into(), file_asset(&source_path));
    scene
        .assets
        .insert("target".into(), file_asset(&target_path));
    scene.objects.push(ObjectDesc {
        name: "surface".into(),
        source: "source".into(),
        q: Some(q),
        level: Some(8),
        script: Some(script),
        ..ObjectDesc::default()
    });
    scene.validate()?;
    Ok(Workload {
        name: "R".into(),
        scene,
        files: vec![source_path, target_path],
        notes: "Fixed by the recipe: 256x144-cell surfaces (reversed target triangle order), \
                P=19, level 8, camera (0,0,3), fast mode, 4 spp capped at W*H samples, no \
                proxies, EDL and tonemap on, seed 17, dt 1/120, one 240-frame morph cycle. \
                The caller still chooses the resolution and q (22 for the reference run), \
                perturbs the camera for the robustness probes, and supplies a shuffled \
                transport permutation for the G4 probe."
            .into(),
    })
}
