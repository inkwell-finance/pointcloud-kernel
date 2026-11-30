//! Robustness probes of workload R: camera perturbation, channel swap and the independently
//! projected coverage of the source and target meshes.

use glam::{Mat4, Vec3};
use pck_core::asset::{MeshData, SceneAsset};

use super::{file_error, ready_engine, PERTURB_FRAMES};
use crate::bench::validity::{budget_rows, replay_counts};
use pck_engine::camera::Camera;
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::scene::{AssetDesc, SceneDesc};
use pck_verify::suite::{Compare, Row, SuiteOptions, SuiteReport};
use pck_verify::verify::{rasterize, RefCamera, RefLight};
use pck_verify::workloads::r_grid;

fn mean_abs_diff(a: &[[f32; 4]], b: &[[f32; 4]]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (0..3).map(|c| f64::from((x[c] - y[c]).abs())).sum::<f64>())
        .sum();
    sum / (3 * a.len().max(1)) as f64
}

fn channel_means(img: &[[f32; 4]]) -> [f64; 3] {
    let mut m = [0.0; 3];
    for p in img {
        for (c, v) in m.iter_mut().enumerate() {
            *v += f64::from(p[c]);
        }
    }
    m.map(|v| v / img.len().max(1) as f64)
}

/// The image of `scene` after `steps` stepped frames.
fn image_after(
    scene: SceneDesc,
    opts: &SuiteOptions,
    steps: u32,
    dt: f32,
) -> Result<Vec<[f32; 4]>, EngineError> {
    let mut engine = ready_engine(scene, opts)?;
    replay_counts(&mut engine, steps, dt, &mut |_, _| Ok(()))?;
    engine.read_linear()
}

fn swapped(mesh: MeshData) -> MeshData {
    let colors = mesh
        .colors
        .map(|c| c.into_iter().map(|[r, g, b, a]| [b, g, r, a]).collect());
    MeshData { colors, ..mesh }
}

/// Camera perturbation and channel-swap probes.
pub(super) fn probe_rows(
    report: &mut SuiteReport,
    case: &str,
    engine: &mut Engine,
    scene: &SceneDesc,
    opts: &SuiteOptions,
    budget: u64,
    dt: f32,
) -> Result<(), EngineError> {
    let pixels = u64::from(opts.width) * u64::from(opts.height);
    let base = *engine.camera();
    let offset = |x: f32| Camera {
        eye: base.eye + Vec3::new(x, 0.0, 0.0),
        ..base
    };
    let counts = replay_counts(engine, PERTURB_FRAMES, dt, &mut |e, f| {
        let x = 0.1 * (std::f32::consts::TAU * f as f32 / PERTURB_FRAMES as f32).sin();
        e.set_camera(offset(x));
        Ok(())
    })?;
    let perturbed = format!("{case} camera perturbation");
    report
        .rows
        .extend(budget_rows(&perturbed, &counts, budget, pixels));
    engine.set_camera(offset(0.1));
    engine.render()?;
    let right = engine.read_linear()?;
    engine.set_camera(offset(-0.1));
    engine.render()?;
    let left = engine.read_linear()?;
    report.push(Row::new(
        &perturbed,
        "mean |image(+0.1) - image(-0.1)|",
        mean_abs_diff(&right, &left),
        f64::MIN_POSITIVE,
        Compare::AtLeast,
    ));

    // Channel swap: red/blue swapped copies of both meshes, same frame.
    let (source, target) = r_grid(true);
    let dir = opts.out_dir.join("assets");
    let mut swapped_scene = scene.clone();
    let registry = pck_io::Registry::with_defaults();
    for (id, mesh) in [("source", source), ("target", target)] {
        let path = std::path::absolute(dir.join(format!("r_{id}_swapped.ply")))
            .map_err(|e| file_error(&dir, e))?;
        registry.export(&SceneAsset::single_mesh(swapped(mesh)), &path)?;
        swapped_scene.assets.insert(
            id.into(),
            AssetDesc {
                path: Some(path.to_string_lossy().into_owned()),
                ..AssetDesc::default()
            },
        );
    }
    let steps = 60;
    let normal = image_after(scene.clone(), opts, steps, dt)?;
    let swap = image_after(swapped_scene, opts, steps, dt)?;
    let (n, s) = (channel_means(&normal), channel_means(&swap));
    let swapped_case = format!("{case} channel swap");
    report.push(Row::new(
        &swapped_case,
        "|mean_R(normal) - mean_B(swapped)|",
        (n[0] - s[2]).abs(),
        0.01,
        Compare::AtMost,
    ));
    report.push(Row::new(
        &swapped_case,
        "|mean_B(normal) - mean_R(swapped)|",
        (n[2] - s[0]).abs(),
        0.01,
        Compare::AtMost,
    ));
    report.push(Row::new(
        &swapped_case,
        "mean |image(normal) - image(swapped)|",
        mean_abs_diff(&normal, &swap),
        f64::MIN_POSITIVE,
        Compare::AtLeast,
    ));
    Ok(())
}

/// Independently projected coverage of the source and target meshes at the R camera.
pub(super) fn coverage_rows(
    report: &mut SuiteReport,
    case: &str,
    camera: &Camera,
    opts: &SuiteOptions,
) -> Result<(), EngineError> {
    let (w, h) = (opts.width, opts.height);
    let cam = RefCamera {
        view: camera.view(),
        proj: camera.proj(w as f32 / h as f32),
        width: w,
        height: h,
        near: camera.near,
    };
    let light = RefLight {
        dir: [1.0, 2.0, 3.0],
        ambient: 0.25,
        unlit: true,
    };
    let (source, target) = r_grid(true);
    for (what, mesh) in [("source", source), ("target", target)] {
        let image = rasterize(&SceneAsset::single_mesh(mesh), Mat4::IDENTITY, &cam, &light);
        let mean = image.coverage.iter().map(|c| f64::from(*c)).sum::<f64>()
            / image.coverage.len().max(1) as f64;
        report.push(Row::new(
            case,
            &format!("{what} mesh coverage (CPU projection) >= 0.45"),
            mean,
            0.45,
            Compare::AtLeast,
        ));
        report.push(Row::new(
            case,
            &format!("{what} mesh coverage (CPU projection) <= 0.65"),
            mean,
            0.65,
            Compare::AtMost,
        ));
    }
    Ok(())
}
