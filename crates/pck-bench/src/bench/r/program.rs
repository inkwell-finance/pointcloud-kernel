//! Field check of the GPU program that actually rasterized workload R: sampled capture records
//! (specialised JIT program or VM program, whichever the engine ran) against the CPU reference.

use glam::Vec4;
use pck_gpu::passes::raster::CaptureRecord;

use crate::bench::address::CpuReference;
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_verify::suite::{Compare, Row, SuiteReport};

/// Records checked per capture.
const SAMPLES: usize = 2048;
/// Largest relative view-depth difference accepted.
const DEPTH_TOLERANCE: f64 = 1e-4;

/// Accumulated comparison of captured samples with the CPU reference.
#[derive(Default)]
pub(super) struct ProgramCheck {
    checked: u64,
    max_depth_error: f64,
    pixel_mismatch: u64,
    exact_pixels: u64,
    rejected: u64,
}

impl ProgramCheck {
    /// Compares a deterministic sample of `records` (captured from `engine`'s current frame)
    /// with the CPU evaluation of the same `(leaf, j)`: view depth and pixel.
    pub(super) fn add(
        &mut self,
        engine: &Engine,
        records: &[CaptureRecord],
        width: u32,
        height: u32,
    ) -> Result<(), EngineError> {
        let reference = CpuReference::build(engine, "surface")?;
        let view_proj = engine.camera().view_proj(width as f32 / height as f32);
        let stride = (records.len() / SAMPLES).max(1);
        for rec in records.iter().step_by(stride).take(SAMPLES) {
            self.checked += 1;
            let Ok(want) = reference.eval(rec.leaf, rec.j) else {
                self.rejected += 1;
                continue;
            };
            let clip = view_proj * Vec4::new(want.pos[0], want.pos[1], want.pos[2], 1.0);
            let depth = f64::from(clip.w);
            let got = f64::from(f32::from_bits(rec.depth_bits));
            self.max_depth_error = self
                .max_depth_error
                .max((got - depth).abs() / depth.abs().max(1.0));
            let fx = (clip.x / clip.w * 0.5 + 0.5) * width as f32;
            let fy = (0.5 - clip.y / clip.w * 0.5) * height as f32;
            let px = (fx as u32).min(width - 1);
            let py = (fy as u32).min(height - 1);
            let (gx, gy) = (rec.pix % width, rec.pix / width);
            if gx.abs_diff(px) > 1 || gy.abs_diff(py) > 1 {
                self.pixel_mismatch += 1;
            }
            if gx == px && gy == py {
                self.exact_pixels += 1;
            }
        }
        Ok(())
    }

    /// The rows of the check for the backend named `exec`.
    pub(super) fn rows(&self, report: &mut SuiteReport, case: &str, exec: &str) {
        let case = format!("{case} {exec} program fields");
        report.push(Row::new(
            &case,
            "samples checked",
            self.checked as f64,
            1.0,
            Compare::AtLeast,
        ));
        report.push(Row::new(
            &case,
            "max relative view-depth error vs CPU",
            self.max_depth_error,
            DEPTH_TOLERANCE,
            Compare::AtMost,
        ));
        report.push(Row::new(
            &case,
            "pixel mismatches (more than 1 px)",
            self.pixel_mismatch as f64,
            0.0,
            Compare::Exactly,
        ));
        report.push(Row::new(
            &case,
            "addresses rejected by the CPU reference",
            self.rejected as f64,
            0.0,
            Compare::Exactly,
        ));
        report.push(Row::info(
            &case,
            "exact pixel fraction",
            self.exact_pixels as f64 / self.checked.max(1) as f64,
        ));
    }
}
