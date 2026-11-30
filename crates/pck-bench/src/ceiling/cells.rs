//! Sweep cells of the ceiling measurement: one timed, validated kernel choice, the comparison
//! with the product's target, and the report rows built from them.

use pck_gpu::context::{GpuContext, TrackedBuffer};
use serde_json::json;

use super::join::SampleCheck;
use super::kernels::dims;
use super::timing::{time_job, Job, Timed};
use pck_engine::error::EngineError;
use pck_verify::suite::{Compare, Row};

/// Differences between a kernel's destination and the product's target.
#[derive(Clone, Copy, Default)]
pub(super) struct Diff {
    /// Pixels whose 64-bit words differ at all (informational).
    pub(super) pixels: u64,
    /// Pixels whose depth key differs at all (informational).
    pub(super) depth: u64,
    /// Pixels whose packed colour differs at all (informational).
    pub(super) color: u64,
    /// Pixels whose relative depth differs by more than `DEPTH_TOLERANCE` (or only one is empty).
    pub(super) depth_bad: u64,
    /// Pixels with a colour difference above one code on a channel and a depth difference
    /// above `TIE_TOLERANCE`.
    pub(super) color_bad: u64,
    /// Pixels with a colour difference above one code whose depths agree within
    /// `TIE_TOLERANCE`: another sample of the same depth won.
    pub(super) ties: u64,
}

/// The oracle's depth tolerance (relative).
const DEPTH_TOLERANCE: f64 = 1e-5;
/// Relative depth difference below which two samples count as tied.
const TIE_TOLERANCE: f64 = 1e-6;

pub(super) fn depth_of(key: u32) -> f64 {
    f64::from(f32::from_bits(!key))
}

pub(super) fn colors_differ(a: u32, b: u32) -> bool {
    if a == b {
        return false;
    }
    let ca = pck_core::math::unpack_rgb9e5(a, 255);
    let cb = pck_core::math::unpack_rgb9e5(b, 255);
    let exp = (a >> 27).max(b >> 27);
    let step = f32::from_bits((103 + exp) << 23);
    let tol = step * 1.01 + 1e-5;
    (0..3).any(|c| (ca[c] - cb[c]).abs() > tol)
}

pub(super) fn compare(a: &[u64], b: &[u64]) -> Diff {
    if a.len() != b.len() {
        let n = a.len().max(b.len()) as u64;
        return Diff {
            pixels: n,
            depth: n,
            color: n,
            depth_bad: n,
            color_bad: n,
            ties: 0,
        };
    }
    let mut d = Diff::default();
    for (x, y) in a.iter().zip(b) {
        let (kx, ky) = ((x >> 32) as u32, (y >> 32) as u32);
        let (cx, cy) = (*x as u32, *y as u32);
        d.pixels += u64::from(x != y);
        d.depth += u64::from(kx != ky);
        d.color += u64::from(cx != cy);
        let rel = if kx == 0 && ky == 0 {
            0.0
        } else if kx == 0 || ky == 0 {
            f64::INFINITY
        } else {
            (depth_of(kx) - depth_of(ky)).abs() / depth_of(ky)
        };
        d.depth_bad += u64::from(rel > DEPTH_TOLERANCE);
        if colors_differ(cx, cy) {
            if rel <= TIE_TOLERANCE {
                d.ties += 1;
            } else {
                d.color_bad += 1;
            }
        }
    }
    d
}

/// One swept kernel choice with its raw runs.
pub(super) struct Cell {
    pub(super) kind: &'static str,
    pub(super) wg: u32,
    pub(super) lanes: u32,
    pub(super) timed: Timed,
    pub(super) per_s: f64,
    pub(super) diff: Diff,
}

impl Cell {
    pub(super) fn json(&self) -> serde_json::Value {
        json!({
            "kernel": self.kind,
            "workgroup": self.wg,
            "lanes": self.lanes,
            "repetitions_per_run": self.timed.reps,
            "run_pass_seconds": self.timed.runs,
            "median_pass_seconds": self.timed.median_seconds,
            "samples_per_second": self.per_s,
            "pixels_differing_from_product": self.diff.pixels,
            "depth_keys_differing": self.diff.depth,
            "colours_differing": self.diff.color,
            "depth_bad_pixels": self.diff.depth_bad,
            "colour_bad_pixels": self.diff.color_bad,
            "winner_differs_pixels": self.diff.ties,
        })
    }
}

/// What every cell of a sweep shares.
pub(super) struct Sweep<'a> {
    pub(super) ctx: &'a GpuContext,
    pub(super) dest: &'a TrackedBuffer,
    pub(super) reference: &'a [u64],
    pub(super) valid: f64,
    pub(super) runs: u32,
}

impl Sweep<'_> {
    /// Times one pipeline with `bind_groups` over `samples` work units (`per_invocation` of them
    /// per invocation; `shape` is the reported workgroup size and steps per lane) and checks its
    /// destination against the product's target.
    pub(super) fn cell(
        &self,
        kind: &'static str,
        shape: (u32, u32),
        per_invocation: u32,
        pipeline: &wgpu::ComputePipeline,
        bind_groups: Vec<&wgpu::BindGroup>,
        samples: u64,
    ) -> Result<Cell, EngineError> {
        let (wg, lanes) = shape;
        let chunk = u64::from(wg) * u64::from(per_invocation);
        let workgroups = u32::try_from(samples.div_ceil(chunk))
            .map_err(|_| EngineError::Config("dispatch exceeds 2^32 workgroups".into()))?;
        let job = Job {
            pipeline,
            groups: bind_groups,
            dims: dims(workgroups),
            dest: self.dest,
        };
        let timed = time_job(self.ctx, &job, self.runs)?;
        job.run_untimed(self.ctx)?;
        let diff = compare(&read_u64(self.ctx, self.dest)?, self.reference);
        Ok(Cell {
            kind,
            wg,
            lanes,
            per_s: self.valid / timed.median_seconds,
            timed,
            diff,
        })
    }
}

pub(super) fn read_u64(ctx: &GpuContext, buf: &TrackedBuffer) -> Result<Vec<u64>, EngineError> {
    let bytes = ctx.read_buffer(buf, 0, buf.size())?;
    Ok(bytes
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .collect())
}

pub(super) fn best(cells: &[Cell]) -> Option<&Cell> {
    cells.iter().max_by(|a, b| a.per_s.total_cmp(&b.per_s))
}

/// Image-level rows of the direct kernel against the product's target (informational: a sample
/// whose projected position differs in the last ulp lands in a neighbouring pixel, which the
/// image cannot tell from a wrong sample), worst cell of the sweep.
pub(super) fn image_rows(case: &str, cells: &[Cell]) -> Vec<Row> {
    let worst = |f: fn(&Diff) -> u64| cells.iter().map(|c| f(&c.diff)).max().unwrap_or(0) as f64;
    vec![
        Row::info(
            case,
            "direct kernel pixels with different depth key",
            worst(|d| d.depth),
        ),
        Row::info(
            case,
            "direct kernel pixels with different colour",
            worst(|d| d.color),
        ),
        Row::info(
            case,
            "direct kernel pixels whose winner differs",
            worst(|d| d.ties + d.color_bad),
        ),
        Row::info(
            case,
            "direct kernel pixels differing from product (exact words)",
            worst(|d| d.pixels),
        ),
    ]
}

/// The gated per-sample rows (the rubric's ceiling oracle) and the atomic-versus-direct row.
pub(super) fn sample_rows(case: &str, s: &SampleCheck, atomic: &[Cell]) -> Vec<Row> {
    let atomic_bad = atomic.iter().map(|c| c.diff.pixels).max().unwrap_or(0) as f64;
    let exact = |name: &str, v: u64| Row::new(case, name, v as f64, 0.0, Compare::Exactly);
    vec![
        exact(
            "direct kernel samples whose address is missing from the product capture",
            s.missing_in_product,
        ),
        exact(
            "product samples missing from the direct kernel",
            s.missing_in_direct,
        ),
        exact(
            "direct kernel samples whose depth differs by more than 1e-5 relative",
            s.depth_bad,
        ),
        Row::new(
            case,
            "direct kernel samples landing in a different pixel (fraction)",
            s.moved as f64 / (s.matched.max(1)) as f64,
            1e-5,
            Compare::AtMost,
        ),
        Row::info(
            case,
            "direct kernel samples landing in a different pixel (count)",
            s.moved as f64,
        ),
        exact(
            "direct kernel samples whose packed colour differs by more than 1 code (same pixel)",
            s.colour_bad,
        ),
        Row::info(
            case,
            "pixels with a depth-key tie between samples",
            s.ties as f64,
        ),
        exact(
            "atomic kernel pixels differing from the direct kernel",
            atomic_bad as u64,
        ),
    ]
}
