//! The V motion test: 120 frames of a slowly orbiting camera, the reference rasterized anew
//! for every frame.

use super::fixture::{ref_camera, ref_light, world_points, Fixture};
use crate::suite::{Compare, Row, SuiteReport};
use crate::verify::{metrics, rasterize, temporal_error, RefImage};
use pck_engine::camera::{fit_camera_points, Camera};
use pck_engine::error::EngineError;

/// Frames of the motion test.
const FRAMES: usize = 120;
/// Yaw advance per frame in degrees.
const YAW_STEP_DEG: f32 = 0.25;
/// Pitch of every V view (the constant of `workload_v`).
const PITCH_DEG: f32 = 19.0;
/// Vertical field of view of every V view (the constant of `workload_v`).
const FOV_DEG: f32 = 45.0;
/// Bounding-box fill of every V view (the constant of `workload_v`).
const FILL: f32 = 0.8;

/// Nearest-rank 95th percentile of `values` (sorted in place).
fn p95(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let rank = ((values.len() as f64) * 0.95).ceil() as usize;
    values.get(rank.saturating_sub(1)).copied().unwrap_or(0.0)
}

/// Orbits the camera of `fx` from `base_yaw` by 0.25 degrees per frame for 120 frames, each
/// frame a fresh single render; pushes the worst-frame fidelity rows, the 95th percentile of
/// the temporal error and the number of byte-identical consecutive frames.
pub(super) fn rows(
    fx: &mut Fixture,
    report: &mut SuiteReport,
    name: &str,
    base_yaw: f32,
) -> Result<(), EngineError> {
    let points = world_points(&fx.asset);
    let mut worst_q = f64::INFINITY;
    let mut worst_h = 0.0f64;
    let mut worst_i = f64::INFINITY;
    let mut temporal = Vec::with_capacity(FRAMES);
    let mut duplicates = 0u64;
    let mut prev: Option<(Vec<[f32; 4]>, RefImage, Vec<u8>)> = None;
    for k in 0..FRAMES {
        let yaw = base_yaw + YAW_STEP_DEG * k as f32;
        let desc = fit_camera_points(&points, yaw, PITCH_DEG, FOV_DEG, FILL);
        let camera = Camera::from_desc(&desc);
        fx.engine.set_camera(camera);
        let shot = fx.shoot()?;
        let reference = rasterize(
            &fx.asset,
            glam::Mat4::IDENTITY,
            &ref_camera(&camera, fx.size),
            &ref_light(&fx.render),
        );
        let m = metrics(&reference, &shot.linear, &shot.filled, &shot.raw);
        worst_q = worst_q.min(m.psnr_db);
        worst_h = worst_h.max(m.hole_fraction);
        worst_i = worst_i.min(m.iou);
        if let Some((prev_linear, prev_ref, prev_pixels)) = &prev {
            temporal.push(temporal_error(
                prev_linear,
                &shot.linear,
                prev_ref,
                &reference,
            ));
            duplicates += u64::from(*prev_pixels == shot.pixels);
        }
        prev = Some((shot.linear, reference, shot.pixels));
    }
    report.push(Row::new(
        name,
        "motion worst-frame Q (dB)",
        worst_q,
        30.0,
        Compare::AtLeast,
    ));
    report.push(Row::new(
        name,
        "motion worst-frame h",
        worst_h,
        0.001,
        Compare::AtMost,
    ));
    report.push(Row::new(
        name,
        "motion worst-frame I",
        worst_i,
        0.99,
        Compare::AtLeast,
    ));
    report.push(Row::new(
        name,
        "motion temporal error p95",
        p95(&mut temporal),
        0.025,
        Compare::AtMost,
    ));
    report.push(Row::new(
        name,
        "duplicated consecutive frames",
        duplicates as f64,
        0.0,
        Compare::Exactly,
    ));
    Ok(())
}
