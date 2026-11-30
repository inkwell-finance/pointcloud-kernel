//! Scalability 9(5): force the work-item capacity of workload R to a fraction of its measured
//! demand, check the frame survives (drops counted, issued samples within `B`, no device
//! errors), then restore the capacity and compare the image with the clean run.

use pck_gpu::work::{GUARD_WORD, WORK_GUARD_WORDS};
use pck_gpu::GpuContext;

use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::error::EngineError;
use pck_engine::scene::SceneDesc;
use pck_verify::suite::{Compare, Row, SuiteOptions, SuiteReport};
use pck_verify::workloads::workload_r;

/// Case name of every row of this suite.
const CASE: &str = "R work-item overflow";
/// Steps `settle` may take before the run is rejected.
const SETTLE_STEPS: u32 = 2_000_000;

/// Parameters of the overflow run.
#[derive(Clone, Debug)]
pub struct OverflowArgs {
    /// Frames of each phase (the rubric uses one 240-frame cycle).
    pub frames: u32,
    /// The forced capacity is the measured demand divided by this (the rubric uses 8).
    pub divisor: u32,
}

impl Default for OverflowArgs {
    fn default() -> Self {
        Self {
            frames: 240,
            divisor: 8,
        }
    }
}

/// Counters accumulated over a run of frames.
#[derive(Clone, Debug, Default)]
struct Totals {
    /// Largest `items + overflow` of any frame: the work items the frame asked for.
    demand: u32,
    /// Largest `items` written by any frame.
    items: u32,
    /// Largest `issued` of any frame.
    issued: u32,
    /// Sum of dropped work items over all frames.
    overflow: u64,
    /// Frames after which the device reported an error.
    device_errors: u64,
}

/// Steps and renders `frames` frames of `dt`, reading the counters and the device error
/// slot after each.
fn drive(
    engine: &mut Engine,
    frames: u32,
    dt: f32,
    totals: &mut Totals,
) -> Result<(), EngineError> {
    for _ in 0..frames {
        engine.step(dt)?;
        engine.render()?;
        let frame = engine.stats()?.frame;
        totals.demand = totals
            .demand
            .max(frame.items.saturating_add(frame.overflow));
        totals.items = totals.items.max(frame.items);
        totals.issued = totals.issued.max(frame.issued);
        totals.overflow += u64::from(frame.overflow);
        if engine.ctx().take_device_error().is_some() {
            totals.device_errors += 1;
        }
    }
    Ok(())
}

/// A settled engine for `scene` on a fresh device.
fn settled_engine(scene: SceneDesc, opts: &SuiteOptions) -> Result<Engine, EngineError> {
    let ctx = GpuContext::new_blocking(&opts.context)?;
    let mut engine = Engine::new(ctx, scene, EngineOptions::default())?;
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Config(
            "the overflow workload did not settle (assets still loading)".into(),
        ));
    }
    Ok(engine)
}

/// Runs the Scalability 9(5) probe on workload R at `opts.width x opts.height`.
///
/// The clean run measures the demand (`items + overflow`, equal to `items` when nothing is
/// dropped). A second engine runs the same frames with `render.work_item_capacity` set to
/// `demand / divisor` through `Engine::set_render`, then restores the original render
/// description and renders the final phase again; its pixels must equal the clean run's.
///
/// The guard words after the item array are read before and after the reduced run; any word
/// different from `GUARD_WORD` counts as changed.
///
/// # Errors
/// [`EngineError::Config`] for zero `frames`, zero `divisor` or a zero measured demand or a
/// workload that does not settle; any engine or device error.
pub fn run(args: &OverflowArgs, opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    if args.frames == 0 || args.divisor == 0 {
        return Err(EngineError::Config(
            "overflow run needs frames >= 1 and divisor >= 1".into(),
        ));
    }
    let workload = workload_r(
        &opts.out_dir.join("overflow_r"),
        opts.width,
        opts.height,
        22,
    )?;
    let original = workload.scene.render.clone();
    let dt = original.dt;
    let budget = original.resolved_sample_budget();

    let mut clean = settled_engine(workload.scene.clone(), opts)?;
    let mut clean_totals = Totals::default();
    drive(&mut clean, args.frames, dt, &mut clean_totals)?;
    let clean_pixels = clean.read_pixels()?;
    drop(clean);
    if clean_totals.demand == 0 {
        return Err(EngineError::Config(
            "the clean run issued no work items".into(),
        ));
    }
    let forced = (clean_totals.demand / args.divisor).max(1);

    let mut engine = settled_engine(workload.scene, opts)?;
    let guard_before = engine.kernel().work_guard_words(engine.ctx())?;
    let guard_before_changed = guard_before.iter().filter(|w| **w != GUARD_WORD).count();
    let reduced = pck_engine::scene::RenderDesc {
        work_item_capacity: Some(forced),
        ..original.clone()
    };
    engine.set_render(reduced)?;
    let mut reduced_totals = Totals::default();
    drive(&mut engine, args.frames, dt, &mut reduced_totals)?;
    let guard_after = engine.kernel().work_guard_words(engine.ctx())?;
    let guard_changed = guard_after.iter().filter(|w| **w != GUARD_WORD).count()
        + WORK_GUARD_WORDS.abs_diff(guard_after.len());
    engine.set_render(original)?;
    engine.render()?;
    let restored_stats = engine.stats()?.frame;
    let restored_pixels = engine.read_pixels()?;
    let restore_errors = u64::from(engine.ctx().take_device_error().is_some());

    let differing = if clean_pixels.len() == restored_pixels.len() {
        clean_pixels
            .iter()
            .zip(&restored_pixels)
            .filter(|(a, b)| a != b)
            .count()
    } else {
        clean_pixels.len().max(restored_pixels.len())
    };
    let b = budget as f64;
    let mut report = SuiteReport::new("bench_overflow");
    report.notes.push(format!(
        "workload R {}x{} q=22; clean demand {} work items (max items + overflow over {} frames), \
         forced capacity {} = demand / {}; restore renders the phase of frame {}",
        opts.width,
        opts.height,
        clean_totals.demand,
        args.frames,
        forced,
        args.divisor,
        args.frames
    ));
    report.notes.push(format!(
        "guard words: {WORK_GUARD_WORDS} words after the item array read before and after the \
         reduced run; {guard_before_changed} differed from {GUARD_WORD:#x} before it"
    ));
    let rows = [
        Row::info(
            CASE,
            "clean work-item demand",
            f64::from(clean_totals.demand),
        ),
        Row::info(
            CASE,
            "clean max items written",
            f64::from(clean_totals.items),
        ),
        Row::info(CASE, "forced work-item capacity", f64::from(forced)),
        Row::info(CASE, "sample budget B", b),
        Row::new(
            CASE,
            "clean run dropped work items",
            clean_totals.overflow as f64,
            0.0,
            Compare::Exactly,
        ),
        Row::new(
            CASE,
            "dropped work items > 0",
            reduced_totals.overflow as f64,
            1.0,
            Compare::AtLeast,
        ),
        Row::info(
            CASE,
            "reduced max items written",
            f64::from(reduced_totals.items),
        ),
        Row::new(
            CASE,
            "max issued / B",
            f64::from(reduced_totals.issued) / b,
            1.0,
            Compare::AtMost,
        ),
        Row::new(
            CASE,
            "device errors == 0",
            (clean_totals.device_errors + reduced_totals.device_errors + restore_errors) as f64,
            0.0,
            Compare::Exactly,
        ),
        Row::new(
            CASE,
            "guard words read",
            guard_after.len() as f64,
            WORK_GUARD_WORDS as f64,
            Compare::Exactly,
        ),
        Row::new(
            CASE,
            "guard words changed == 0",
            guard_changed as f64,
            0.0,
            Compare::Exactly,
        ),
        Row::new(
            CASE,
            "restored frame dropped work items",
            f64::from(restored_stats.overflow),
            0.0,
            Compare::Exactly,
        ),
        Row::new(
            CASE,
            "bytes differing from the clean run at the same phase after restoring",
            differing as f64,
            0.0,
            Compare::Exactly,
        ),
    ];
    for row in rows {
        report.push(row);
    }
    Ok(report)
}
