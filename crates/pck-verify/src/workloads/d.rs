//! Workload D(K): many independent morphing objects tiled over the viewport.

use std::path::Path;

use pck_core::asset::SceneAsset;

use super::common::{export_asset, file_asset, point_block, prepare_dir, throughput_render};
use super::surface::grid_pair;
use super::Workload;
use pck_engine::error::EngineError;
use pck_engine::scene::{CameraDesc, ObjectDesc, SceneDesc};

/// Width of the shared surface in world units (the R grid spans `3.2 x 1.8`).
const SURFACE_W: f32 = 3.2;
/// Height of the shared surface in world units.
const SURFACE_H: f32 = 1.8;

/// Placement of one object in the viewport grid.
struct Cell {
    /// World position of the object (at the plane `z = 0`).
    position: [f32; 3],
    /// Per-axis object scale filling 80% of the cell in x and y.
    scale: [f32; 3],
    /// World size of the cell used to scale the displacement: its smaller side.
    size: f32,
}

/// Grid dimensions `(columns, rows)` for `k` objects on a `width x height` viewport.
fn grid_dims(k: u32, width: u32, height: u32) -> (u32, u32) {
    let (kf, w, h) = (f64::from(k), f64::from(width), f64::from(height));
    let columns = ((kf * w / h).sqrt().ceil() as u32).max(1);
    (columns, k.div_ceil(columns))
}

/// Placement of object `i` of `k`: row-major viewport cells, camera at `(0, 0, d)` looking at
/// the origin, so a pixel spans `2 d tan(fov / 2) / height` world units at the object plane.
fn place(i: u32, k: u32, width: u32, height: u32, camera: &CameraDesc) -> Cell {
    let (columns, rows) = grid_dims(k, width, height);
    let distance = f64::from(camera.eye[2]);
    let per_pixel =
        2.0 * distance * (f64::from(camera.fov_y_deg).to_radians() * 0.5).tan() / f64::from(height);
    let cell_px_w = f64::from(width) / f64::from(columns);
    let cell_px_h = f64::from(height) / f64::from(rows);
    let (col, row) = (f64::from(i % columns), f64::from(i / columns));
    let x = ((col + 0.5) * cell_px_w - 0.5 * f64::from(width)) * per_pixel;
    let y = (0.5 * f64::from(height) - (row + 0.5) * cell_px_h) * per_pixel;
    let (cell_w, cell_h) = (cell_px_w * per_pixel, cell_px_h * per_pixel);
    let sx = (0.8 * cell_w) as f32 / SURFACE_W;
    let sy = (0.8 * cell_h) as f32 / SURFACE_H;
    Cell {
        position: [x as f32, y as f32, 0.0],
        scale: [sx, sy, sx.min(sy)],
        size: cell_w.min(cell_h) as f32,
    }
}

/// Script text of object `i` of `k`: the R point block with displacement `coefficient * cell
/// size` and the colour multiplied by the tweened param `mult`.
fn script(i: u32, k: u32, cell_size: f32) -> String {
    let coefficient = 0.04 + 0.02 * f64::from(i + 1) / f64::from(k);
    let displacement = format!("{}", (coefficient * f64::from(cell_size)) as f32);
    let wait = 1 + i % 13;
    format!(
        "param mult = 0.75;\n\n\
         timeline {{\n  loop {{\n    wait {wait} / 120;\n    par {{\n      \
         {{ tween mult to 1 over 0.25; }}\n      {{ morph \"target\" over 1; }}\n    }}\n    \
         morph \"source\" over 1;\n    set mult = 0.75;\n  }}\n}}\n\n{}",
        point_block(&displacement, " * mult")
    )
}

/// Builds workload D with `k` objects: writes the shared 16 x 9 cell source and target
/// surfaces into `dir` and returns the scene.
///
/// Object `i` sits in viewport cell `i` (row-major on `c = ceil(sqrt(k W / H))` columns and
/// `r = ceil(k / c)` rows), scaled to fill 80% of the cell in x and y, with seed `17 + i`,
/// speed `1 + (i mod 7) / 8`, phase `i / k` and its own script text. `atoms_log2 = 9`,
/// `q = 22`, hierarchy `level` as given.
///
/// # Errors
/// [`EngineError::Config`] for `k == 0`; [`EngineError::File`] or [`EngineError::Io`] when a
/// file cannot be written; [`EngineError::Scene`] if the scene fails validation (for example a
/// `level` above 9).
pub fn workload_d(
    dir: &Path,
    k: u32,
    width: u32,
    height: u32,
    level: u32,
) -> Result<Workload, EngineError> {
    if k == 0 {
        return Err(EngineError::Config(
            "workload D needs at least one object".into(),
        ));
    }
    let dir = prepare_dir(dir)?;
    let (source, target) = grid_pair(16, 9, true);
    let source_path = dir.join("d_source.ply");
    let target_path = dir.join("d_target.ply");
    export_asset(&SceneAsset::single_mesh(source), &source_path)?;
    export_asset(&SceneAsset::single_mesh(target), &target_path)?;

    let mut scene = SceneDesc {
        camera: CameraDesc::default(),
        render: throughput_render(width, height, 9),
        ..SceneDesc::default()
    };
    scene
        .assets
        .insert("source".into(), file_asset(&source_path));
    scene
        .assets
        .insert("target".into(), file_asset(&target_path));
    for i in 0..k {
        let cell = place(i, k, width, height, &scene.camera);
        scene.objects.push(ObjectDesc {
            name: format!("obj{i}"),
            source: "source".into(),
            q: Some(22),
            level: Some(level),
            script: Some(script(i, k, cell.size)),
            position: cell.position,
            scale: cell.scale,
            seed: 17 + i,
            phase: i as f32 / k as f32,
            speed: 1.0 + (i % 7) as f32 / 8.0,
            ..ObjectDesc::default()
        });
    }
    scene.validate()?;
    Ok(Workload {
        name: format!("D{k}"),
        scene,
        files: vec![source_path, target_path],
        notes: "Fixed by the recipe: shared 16x9-cell surfaces, P=9, q=22, one object per \
                viewport cell (row-major) filling 80% of it, per-object seed, speed, phase \
                and script (displacement coefficient 0.04+0.02(i+1)/K times the smaller world \
                side of the cell, written as a literal; the point program runs in world \
                units), fixed camera, same render settings as R. The caller still chooses \
                the hierarchy level (frozen before timing), the resolution and the capture \
                times, and binds other `mult` or morph values for the independence probe."
            .into(),
    })
}
