//! Validity of the frames a benchmark measures: counter replays and independent de-duplication
//! of captured samples.

use pck_gpu::passes::raster::CaptureRecord;

use crate::suite::{Compare, Row};
use crate::timing::Drive;
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;

/// Counters of one replayed frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameCounts {
    /// Samples requested before scaling.
    pub requested: f32,
    /// Samples issued.
    pub issued: u32,
    /// Work items written.
    pub items: u32,
    /// Work items dropped for lack of capacity.
    pub overflow: u32,
    /// Issued samples that sampled the node proxy.
    pub proxy: u32,
    /// Pixels with resolved depth above zero.
    pub visible: u32,
    /// Distinct valid `(object, leaf, j)` of a capture of this frame, when one was taken.
    pub valid_distinct: Option<u32>,
}

/// Replays `frames` untimed frames (`drive`, `step(dt)`, `render`), reading the counters after
/// each and calling `after` with the frame index, the engine and that frame's counts.
///
/// # Errors
/// Any step, render, readback or `after` error.
pub fn replay_with(
    engine: &mut Engine,
    frames: u32,
    dt: f32,
    drive: Drive<'_>,
    after: &mut dyn FnMut(&mut Engine, u32, &mut FrameCounts) -> Result<(), EngineError>,
) -> Result<Vec<FrameCounts>, EngineError> {
    let mut out = Vec::with_capacity(frames as usize);
    for f in 0..frames {
        drive(engine, f)?;
        engine.step(dt)?;
        engine.render()?;
        let s = engine.stats()?;
        let mut c = FrameCounts {
            requested: s.frame.requested,
            issued: s.frame.issued,
            items: s.frame.items,
            overflow: s.frame.overflow,
            proxy: s.frame.proxy,
            visible: s.frame.visible,
            valid_distinct: None,
        };
        after(engine, f, &mut c)?;
        out.push(c);
    }
    Ok(out)
}

/// [`replay_with`] without a per-frame hook.
///
/// # Errors
/// Any step, render or readback error.
pub fn replay_counts(
    engine: &mut Engine,
    frames: u32,
    dt: f32,
    drive: Drive<'_>,
) -> Result<Vec<FrameCounts>, EngineError> {
    replay_with(engine, frames, dt, drive, &mut |_, _, _| Ok(()))
}

/// Captures the current frame and counts `(records, distinct (object, leaf, j), distinct
/// pixels)`, de-duplicating independently by sorting.
///
/// # Errors
/// [`EngineError::Gpu`] when the capture fails.
pub fn capture_distinct(engine: &mut Engine) -> Result<(u32, u32, u32), EngineError> {
    let records = engine.capture()?;
    Ok(reduce_records(&records))
}

/// Reduces capture records to `(records, distinct (object, leaf, j), distinct pixels)`,
/// de-duplicating independently by sorting.
pub fn reduce_records(records: &[CaptureRecord]) -> (u32, u32, u32) {
    let mut triples: Vec<(u32, u32, u32)> =
        records.iter().map(|r| (r.object, r.leaf, r.j)).collect();
    triples.sort_unstable();
    triples.dedup();
    let mut pixels: Vec<u32> = records.iter().map(|r| r.pix).collect();
    pixels.sort_unstable();
    pixels.dedup();
    let n = |len: usize| u32::try_from(len).unwrap_or(u32::MAX);
    (n(records.len()), n(triples.len()), n(pixels.len()))
}

/// The budget validity rows of a replay: issued within `[0.85 B, B]`, visible pixel fraction at
/// least 0.2, no overflow and no proxy samples.
pub fn budget_rows(case: &str, counts: &[FrameCounts], budget: u64, pixels: u64) -> Vec<Row> {
    let b = budget as f64;
    let min_issued = counts
        .iter()
        .map(|c| f64::from(c.issued))
        .fold(f64::INFINITY, f64::min);
    let max_issued = counts
        .iter()
        .map(|c| f64::from(c.issued))
        .fold(0.0, f64::max);
    let min_visible = counts
        .iter()
        .map(|c| f64::from(c.visible))
        .fold(f64::INFINITY, f64::min);
    let min_issued = if counts.is_empty() { 0.0 } else { min_issued };
    let min_visible = if counts.is_empty() { 0.0 } else { min_visible };
    let overflow: u64 = counts.iter().map(|c| u64::from(c.overflow)).sum();
    let proxy: u64 = counts.iter().map(|c| u64::from(c.proxy)).sum();
    vec![
        Row::new(
            case,
            "min issued / B",
            min_issued / b,
            0.85,
            Compare::AtLeast,
        ),
        Row::new(case, "max issued / B", max_issued / b, 1.0, Compare::AtMost),
        Row::new(
            case,
            "min visible / pixels",
            min_visible / pixels as f64,
            0.20,
            Compare::AtLeast,
        ),
        Row::new(
            case,
            "total overflow",
            overflow as f64,
            0.0,
            Compare::Exactly,
        ),
        Row::new(
            case,
            "total proxy samples",
            proxy as f64,
            0.0,
            Compare::Exactly,
        ),
    ]
}
