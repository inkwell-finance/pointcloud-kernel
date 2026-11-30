//! The N sweep of workload R: only `q` changes; timing, valid counts, storage and the address
//! oracle must not depend on `N`.
//!
//! Regulation timing is the default (exactly 240 warm-up frames, three runs of at least 1,200
//! frames and 10 s). Per N the order is fixed: the UNPACED information run first, then the paced
//! warm-up and gated runs. Gated per-N times are the WORST run's p50; no run is repeated or
//! replaced. Sample counts are VALID counts reduced from captures of every phase of the cycle.

use serde_json::json;

use crate::bench::address::address_rows;
use crate::bench::disturb;
use crate::bench::r::{exec_name, r_scene, ready_engine};
use crate::bench::timing::{runs_json, time_runs_with, RunTiming, TimingOptions};
use crate::bench::validity::{reduce_records, replay_with};
use pck_engine::error::EngineError;
use pck_engine::scene::ExecDesc;
use pck_verify::suite::{Compare, Row, SuiteOptions, SuiteReport};

/// Frames of the untimed count cycle.
const CYCLE: u32 = 240;
/// Largest `q` the scene description accepts.
const MAX_Q: u32 = 31;

/// Arguments of the N sweep.
#[derive(Clone, Debug)]
pub struct SweepArgs {
    /// Execution backend to request.
    pub exec: ExecDesc,
    /// Values of `q` (with `P = 19`: `N = 2^29 .. 2^50` by default).
    pub qs: Vec<u32>,
    /// Timing settings of every point of the sweep (regulation timing by default).
    pub timing: TimingOptions,
    /// Addresses per address-oracle run (65,536 in the full run).
    pub addresses: usize,
    /// Capture every `phase_stride`-th frame of the 240-frame cycle (1 = every phase).
    pub phase_stride: u32,
}

impl Default for SweepArgs {
    fn default() -> Self {
        Self {
            exec: ExecDesc::Jit,
            qs: vec![10, 11, 15, 19, 22, 25, 28, 31],
            timing: TimingOptions::default(),
            addresses: 65_536,
            phase_stride: 1,
        }
    }
}

/// What one N contributes to the cross-N checks.
struct Point {
    wall_p50: f64,
    gpu_p50: f64,
    unpaced_p50: f64,
    multiple: u32,
    issued: f64,
    valid: f64,
    live: u64,
}

fn run_max(runs: &[RunTiming], pick: fn(&RunTiming) -> f64) -> f64 {
    runs.iter().map(pick).fold(0.0, f64::max)
}

fn spread(values: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let min = values.clone().fold(f64::INFINITY, f64::min);
    let max = values.fold(f64::NEG_INFINITY, f64::max);
    (min, max)
}

/// One measurement of one N: timing (paced and unpaced), then the untimed valid-count replay.
struct Measured {
    point: Point,
    runs: Vec<RunTiming>,
    valid_per_phase: Vec<(u32, u32, u32)>,
    ledger: Vec<(String, u64)>,
    rows: Vec<Row>,
    notes: Vec<String>,
}

fn measure(
    args: &SweepArgs,
    opts: &SuiteOptions,
    monitor: &disturb::LoadMonitor,
    q: u32,
    case: &str,
    with_addresses: bool,
) -> Result<Measured, EngineError> {
    let scene = r_scene(opts, args.exec, q)?;
    let mut engine = ready_engine(scene, opts)?;
    let unpaced = time_runs_with(
        &mut engine,
        &TimingOptions {
            max_fps: Some(0.0),
            ..args.timing.clone()
        },
        monitor,
        &mut |_, _| Ok(()),
    )?;
    let runs = time_runs_with(&mut engine, &args.timing, monitor, &mut |_, _| Ok(()))?;
    let stats = engine.stats()?;
    let ledger = engine.ctx().ledger.report();
    let stride = args.phase_stride.max(1);
    let mut valid_per_phase: Vec<(u32, u32, u32)> = Vec::new();
    let counts = replay_with(
        &mut engine,
        CYCLE,
        args.timing.dt,
        &mut |_, _| Ok(()),
        &mut |e, f, c| {
            if f.is_multiple_of(stride) {
                let records = e.capture()?;
                let (n, distinct, _) = reduce_records(&records);
                c.valid_distinct = Some(distinct);
                valid_per_phase.push((f, n, distinct));
            }
            Ok(())
        },
    )?;
    let valid: Vec<f64> = counts
        .iter()
        .filter_map(|c| c.valid_distinct.map(f64::from))
        .collect();
    let issued =
        counts.iter().map(|c| f64::from(c.issued)).sum::<f64>() / counts.len().max(1) as f64;
    let mut rows = Vec::new();
    let multiple = runs
        .iter()
        .map(|r| r.pacing_multiple_p50)
        .max()
        .unwrap_or(0);
    let wall_p50 = run_max(&runs, |r| r.completion_ms.p50);
    let gpu_p50 = run_max(&runs, |r| r.gpu_frame_ms.p50);
    let unpaced_p50 = run_max(&unpaced, |r| r.completion_ms.p50);
    let base = runs.first().map_or(0.0, |r| r.pacing_interval_ms);
    rows.push(Row::info(
        case,
        "wall completion p50 ms (worst run)",
        wall_p50,
    ));
    rows.push(Row::info(case, "GPU frame p50 ms (worst run)", gpu_p50));
    rows.push(Row::info(
        case,
        "pacing multiple (max over runs of the per-run median)",
        f64::from(multiple),
    ));
    rows.push(Row::info(
        case,
        "effective pacing interval ms",
        base * f64::from(multiple.max(1)),
    ));
    rows.push(Row::info(
        case,
        "unpaced wall completion p50 ms (worst of the runs)",
        unpaced_p50,
    ));
    rows.push(Row::info(case, "mean issued samples / frame", issued));
    rows.push(Row::info(
        case,
        "mean valid distinct samples / frame (captures)",
        valid.iter().sum::<f64>() / valid.len().max(1) as f64,
    ));
    rows.push(Row::info(
        case,
        "ledger live bytes",
        stats.frame.ledger_live as f64,
    ));
    rows.push(Row::info(
        case,
        "logical points (log2)",
        (stats.logical_points as f64).log2(),
    ));
    rows.push(Row::info(
        case,
        "resident prims",
        stats.resident_prims as f64,
    ));
    let mut extra = SuiteReport::new(case);
    disturb::spread_rows(&mut extra, case, &runs);
    disturb::disturbance_rows(&mut extra, case, &runs);
    rows.extend(extra.rows);
    if with_addresses {
        rows.extend(address_rows(&mut engine, "surface", case, args.addresses)?);
    }
    Ok(Measured {
        point: Point {
            wall_p50,
            gpu_p50,
            unpaced_p50,
            multiple,
            issued,
            valid: valid.iter().sum::<f64>() / valid.len().max(1) as f64,
            live: stats.frame.ledger_live,
        },
        runs,
        valid_per_phase,
        ledger,
        rows,
        notes: extra.notes,
    })
}

/// Runs the sweep.
///
/// # Errors
/// Device, step, readback or file errors abort it; a `q` the scene validation rejects is
/// reported as a failing row naming the enforcing file.
pub fn run(args: &SweepArgs, opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    let exec = exec_name(args.exec);
    let name = format!("bench_r_sweep_{}x{}_{exec}", opts.width, opts.height);
    let mut report = SuiteReport::new(&name);
    let mut points: Vec<Point> = Vec::new();
    let mut docs = Vec::new();
    // One monitor for the whole sweep, created before the first engine is built.
    let monitor = disturb::LoadMonitor::start();
    monitor.wait_ready(std::time::Duration::from_secs(5));
    let mut target: Option<u32> = None;
    let mut off_grid = 0u32;
    for &q in &args.qs {
        let case = format!("sweep q={q} N=2^{}", 19 + q);
        if let Err(e) = r_scene(opts, args.exec, q) {
            report.push(Row::new(
                &case,
                "q accepted by the scene description",
                0.0,
                1.0,
                Compare::Exactly,
            ));
            report.notes.push(format!(
                "q = {q} rejected ({e}); the limit q <= {MAX_Q} is enforced in crates/pck-engine/src/scene/validate.rs (object field `q`)"
            ));
            continue;
        }
        let measured = measure(args, opts, &monitor, q, &case, true)?;
        if target.is_some_and(|t| measured.point.multiple != t) {
            off_grid += 1;
        }
        target.get_or_insert(measured.point.multiple);
        report.rows.extend(measured.rows);
        report.notes.extend(measured.notes);
        docs.push(json!({
            "q": q,
            "runs": runs_json(&measured.runs),
            "mean_issued": measured.point.issued,
            "captures_frame_records_distinct": measured.valid_per_phase,
            "ledger_live": measured.point.live,
            "ledger_by_category": measured.ledger,
        }));
        points.push(measured.point);
    }
    if !points.is_empty() {
        let case = "sweep (all N)";
        let (wmin, wmax) = spread(points.iter().map(|p| p.wall_p50));
        report.push(Row::new(
            case,
            "wall completion max(p50)/min(p50) - 1",
            wmax / wmin - 1.0,
            0.15,
            Compare::AtMost,
        ));
        let (gmin, gmax) = spread(points.iter().map(|p| p.gpu_p50));
        if gmin > 0.0 {
            report.push(Row::new(
                case,
                "GPU frame max(p50)/min(p50) - 1",
                gmax / gmin - 1.0,
                0.15,
                Compare::AtMost,
            ));
        } else {
            report.push(Row::new(
                case,
                "GPU frame timings recorded",
                0.0,
                1.0,
                Compare::Exactly,
            ));
        }
        report.push(Row::new(
            case,
            "points measured on a different pacing grid",
            f64::from(off_grid),
            0.0,
            Compare::Exactly,
        ));
        let (imin, imax) = spread(points.iter().map(|p| p.issued));
        report.push(Row::info(
            case,
            "relative spread of mean issued",
            (imax - imin) / imax,
        ));
        let (vmin, vmax) = spread(points.iter().map(|p| p.valid));
        report.push(Row::new(
            case,
            "relative spread of mean valid distinct samples",
            (vmax - vmin) / vmax,
            0.02,
            Compare::AtMost,
        ));
        let (lmin, lmax) = spread(points.iter().map(|p| p.live as f64));
        report.push(Row::new(
            case,
            "ledger live bytes spread",
            lmax - lmin,
            0.0,
            Compare::Exactly,
        ));
        let (umin, umax) = spread(points.iter().map(|p| p.unpaced_p50));
        report.push(Row::info(
            case,
            "unpaced wall completion max(p50)/min(p50) - 1",
            umax / umin - 1.0,
        ));
    }
    report.notes.push(format!(
        "regulation timing: {} warm-up frames, {} runs of at least {} frames and {} s; per-N times are the worst run's p50; order per N, fixed in advance: the UNPACED information run first, then the paced 240-frame warm-up and the gated runs, no repeat or replacement of any run (a point on another pacing grid than the first fails the row `points measured on a different pacing grid`); gated spreads use each N's WORST run p50; sample counts are valid distinct samples reduced from captures of every {}th phase of the 240-frame cycle",
        args.timing.warmup_frames, args.timing.runs, args.timing.min_frames, args.timing.min_seconds, args.phase_stride.max(1)
    ));
    let path = opts.out_dir.join(format!("{name}_raw.json"));
    std::fs::create_dir_all(&opts.out_dir).map_err(|e| EngineError::File {
        path: opts.out_dir.display().to_string(),
        source: e,
    })?;
    let text = serde_json::to_string_pretty(&json!({"exec": exec, "points": docs}))
        .map_err(|e| EngineError::Config(e.to_string()))?;
    std::fs::write(&path, text).map_err(|e| EngineError::File {
        path: path.display().to_string(),
        source: e,
    })?;
    report.artifacts.push(format!("{name}_raw.json"));
    report.notes.push(disturb::INFO_NOTE.into());
    Ok(report)
}
