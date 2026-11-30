//! Benchmark of workload D(K): hierarchy level and backend chosen on untimed runs and frozen,
//! then timed runs, validity rows, the independence probe and a JSON record.

mod probe;

use pck_verify::d_select::{
    self as select, scene_for, settled_engine, validate, Check, Request, Selection, MIN_MASK,
};
use pck_verify::d_settings as settings;
pub use pck_verify::d_settings::{
    read_settings, selected_settings, settings_file_name, workload_fingerprint,
};

use serde_json::json;

use crate::bench::disturb;
use crate::bench::timing::{runs_json, time_runs_with, worst, RunTiming, TimingOptions};
use crate::bench::validity::budget_rows;
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::scene::ExecDesc;
use pck_verify::suite::{Compare, Row, SuiteOptions, SuiteReport};

/// Frame period the CPU fractions are capped at: `1/120 s` in milliseconds.
const CPU_REFERENCE_MS: f64 = 1000.0 / 120.0;

/// Parameters of a D(K) benchmark.
#[derive(Clone, Debug)]
pub struct DArgs {
    /// Number of objects.
    pub k: u32,
    /// Execution backend; `None` picks the faster of Jit and Vm on a short warm-up run.
    pub exec: Option<ExecDesc>,
    /// Hierarchy level; `None` picks from `0..=9`.
    pub level: Option<u32>,
    /// Timing settings of the timed runs (the selection and validity runs borrow `dt`,
    /// `cycle_frames` and `max_outstanding`).
    pub timing: TimingOptions,
}

/// A pixel rectangle `[x0, x1) x [y0, y1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// First column.
    pub x0: u32,
    /// First row.
    pub y0: u32,
    /// One past the last column.
    pub x1: u32,
    /// One past the last row.
    pub y1: u32,
}

/// Grid `(columns, rows)` of D(K) on a `width x height` viewport: `c = ceil(sqrt(K W / H))`
/// columns and `r = ceil(K / c)` rows.
pub fn grid(k: u32, width: u32, height: u32) -> (u32, u32) {
    let ratio = f64::from(k) * f64::from(width) / f64::from(height.max(1));
    let columns = (ratio.sqrt().ceil() as u32).max(1);
    (columns, k.div_ceil(columns))
}

/// The pixels of cell `index` of the D(K) layout (row-major cells, edges rounded outward).
pub fn cell_rect(index: u32, k: u32, width: u32, height: u32) -> Rect {
    let (columns, rows) = grid(k, width, height);
    let (col, row) = (u64::from(index % columns), u64::from(index / columns));
    let (c, r, w, h) = (
        u64::from(columns),
        u64::from(rows),
        u64::from(width),
        u64::from(height),
    );
    let edge = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    Rect {
        x0: edge(col * w / c),
        y0: edge(row * h / r),
        x1: edge(((col + 1) * w).div_ceil(c)),
        y1: edge(((row + 1) * h).div_ceil(r)),
    }
}

/// Seconds of script time the slowest object takes for one forward/back loop: the wait of
/// `(1 + i mod 13) / 120` local seconds plus a one-second morph each way, divided by the
/// local speed `1 + (i mod 7) / 8`.
pub fn longest_loop_seconds(k: u32) -> f64 {
    (0..k)
        .map(|i| {
            let wait = f64::from(1 + i % 13) / 120.0;
            (2.0 + wait) / (1.0 + f64::from(i % 7) / 8.0)
        })
        .fold(0.0, f64::max)
}

/// Published frame-rate threshold of D(K), if the rubric names one.
fn fps_threshold(k: u32) -> Option<f64> {
    match k {
        64 | 10_000 => Some(60.0),
        256 | 1000 => Some(120.0),
        _ => None,
    }
}

/// A row with a threshold when one applies, otherwise informational.
fn gated(case: &str, metric: &str, value: f64, limit: Option<(f64, Compare)>) -> Row {
    match limit {
        Some((threshold, compare)) => Row::new(case, metric, value, threshold, compare),
        None => Row::info(case, metric, value),
    }
}

/// Numeric code of a backend for info rows: 0 Vm, 1 Jit, 2 Auto.
fn exec_code(exec: ExecDesc) -> f64 {
    match exec {
        ExecDesc::Vm => 0.0,
        ExecDesc::Jit => 1.0,
        ExecDesc::Auto => 2.0,
    }
}

/// Selection table as rows and notes.
fn selection_rows(case: &str, sel: &Selection, report: &mut SuiteReport) {
    for l in &sel.levels {
        let v = &l.validity;
        let tag = format!("selection level {}", l.level);
        report.push(Row::info(
            case,
            &format!("{tag} satisfies constraints"),
            f64::from(u8::from(v.satisfied())),
        ));
        report.push(Row::info(
            case,
            &format!("{tag} objects missing a hit"),
            f64::from(v.missing_worst),
        ));
        report.push(Row::info(
            case,
            &format!("{tag} hit mask fraction"),
            v.mask_min,
        ));
        if let Some(p50) = l.completion_p50_ms {
            report.push(Row::info(case, &format!("{tag} completion p50 ms"), p50));
        }
    }
    for e in &sel.execs {
        let tag = format!("selection backend {:?}", e.exec);
        report.push(Row::info(
            case,
            &format!("{tag} completion p50 ms"),
            e.completion_p50_ms.unwrap_or(f64::NAN),
        ));
        if let Some(err) = &e.error {
            report.notes.push(format!("{tag} failed: {err}"));
        }
    }
    report.notes.push(format!(
        "selection (untimed, frozen before the timed runs): level {} backend {:?}; {}",
        sel.level,
        sel.exec,
        if sel.constraints_met {
            "chosen level satisfies every constraint"
        } else {
            "NO level satisfied every constraint: the best-coverage level is timed and the failing rows follow"
        }
    ));
    report.push(Row::info(
        case,
        "chosen hierarchy level",
        f64::from(sel.level),
    ));
    report.push(Row::info(
        case,
        "chosen backend (0 vm, 1 jit, 2 auto)",
        exec_code(sel.exec),
    ));
}

/// Information rows of the pacing: base and effective interval, adaptive multiple, sleep, GPU
/// time against the effective interval and the fraction of completion intervals later than
/// 1.25 effective intervals (0 when unlimited).
fn pacing_rows(case: &str, runs: &[RunTiming]) -> Vec<Row> {
    let w = worst(runs);
    let base = w.pacing_interval_ms;
    let effective_of = |r: &RunTiming| base * f64::from(r.pacing_multiple_p50.max(1));
    let effective = effective_of(&w);
    let (late, total) = runs.iter().fold((0usize, 0usize), |(l, t), r| {
        let limit = 1.25 * effective_of(r);
        let late = r
            .raw_completion_ms
            .iter()
            .filter(|ms| f64::from(**ms) > limit)
            .count();
        (l + late, t + r.raw_completion_ms.len())
    });
    let (gpu_ratio, fraction) = if base > 0.0 {
        (
            w.gpu_frame_ms.p50 / effective,
            late as f64 / total.max(1) as f64,
        )
    } else {
        (0.0, 0.0)
    };
    vec![
        Row::info(case, "pacing interval ms", base),
        Row::info(
            case,
            "pacing multiple (median)",
            f64::from(w.pacing_multiple_p50),
        ),
        Row::info(
            case,
            "pacing multiple (max)",
            f64::from(w.pacing_multiple_max),
        ),
        Row::info(
            case,
            "effective pacing interval ms",
            if base > 0.0 { effective } else { 0.0 },
        ),
        Row::info(case, "paced sleep p50 ms", w.paced_sleep_ms.p50),
        Row::info(case, "GPU frame p50 / effective pacing interval", gpu_ratio),
        Row::info(
            case,
            "frames later than their grid point (fraction)",
            fraction,
        ),
    ]
}

/// Information rows of the free-running runs: minimum, median and maximum over runs of fps,
/// completion p50 and GPU frame p50 only (no tail percentiles).
fn unpaced_rows(runs: &[RunTiming]) -> Vec<Row> {
    let case = "UNPACED (information)";
    let mut rows = Vec::new();
    type Stat = (&'static str, fn(&RunTiming) -> f64);
    let stats: [Stat; 3] = [
        ("fps", |r| r.fps),
        ("completion p50 ms", |r| r.completion_ms.p50),
        ("gpu frame p50 ms", |r| r.gpu_frame_ms.p50),
    ];
    for (name, pick) in stats {
        let (min, median, max) = disturb::run_stat(runs, pick);
        rows.push(Row::info(
            case,
            &format!("unpaced {name} (min over runs)"),
            min,
        ));
        rows.push(Row::info(
            case,
            &format!("unpaced {name} (median over runs)"),
            median,
        ));
        rows.push(Row::info(
            case,
            &format!("unpaced {name} (max over runs)"),
            max,
        ));
    }
    rows
}

/// Worst over runs of `pick(run) / min(run completion p50, 1/120 s)`, each run on its own.
fn worst_cpu_share(runs: &[RunTiming], pick: fn(&RunTiming) -> f64) -> f64 {
    runs.iter()
        .map(|r| {
            let reference = r.completion_ms.p50.min(CPU_REFERENCE_MS);
            if reference > 0.0 {
                pick(r) / reference
            } else {
                f64::INFINITY
            }
        })
        .fold(0.0, f64::max)
}

/// Rows of the timed runs. J and the CPU shares are computed per run, then the worst run is
/// taken.
fn timing_rows(case: &str, k: u32, runs: &[RunTiming], timing: &TimingOptions) -> Vec<Row> {
    let w = worst(runs);
    let j_worst = runs
        .iter()
        .map(|r| {
            if r.completion_ms.p50 > 0.0 {
                r.completion_ms.p99 / r.completion_ms.p50
            } else {
                f64::INFINITY
            }
        })
        .fold(0.0, f64::max);
    let cpu_p50 = worst_cpu_share(runs, |r| r.cpu_frame_ms.p50);
    let cpu_p99 = worst_cpu_share(runs, |r| r.cpu_frame_ms.p99);
    let k1000 = k == 1000;
    let shortest = runs
        .iter()
        .map(|r| f64::from(r.frames) * f64::from(timing.dt))
        .fold(f64::INFINITY, f64::min);
    vec![
        gated(
            case,
            "fps (worst run)",
            w.fps,
            fps_threshold(k).map(|t| (t, Compare::AtLeast)),
        ),
        Row::info(case, "J = p99/p50 completion (per run, worst run)", j_worst),
        Row::info(case, "completion p50 ms (worst run)", w.completion_ms.p50),
        Row::info(case, "gpu frame p50 ms (worst run)", w.gpu_frame_ms.p50),
        Row::info(case, "gpu frame p99 ms (worst run)", w.gpu_frame_ms.p99),
        Row::info(case, "completion p99 ms (worst run)", w.completion_ms.p99),
        Row::info(case, "cpu step p50 ms", w.cpu_step_ms.p50),
        Row::info(case, "cpu step p99 ms", w.cpu_step_ms.p99),
        Row::info(case, "cpu render p50 ms", w.cpu_render_ms.p50),
        Row::info(case, "cpu render p99 ms", w.cpu_render_ms.p99),
        gated(
            case,
            "cpu frame p50 / min(completion p50, 1/120 s)",
            cpu_p50,
            k1000.then_some((0.24, Compare::AtMost)),
        ),
        gated(
            case,
            "cpu frame p99 / min(completion p50, 1/120 s)",
            cpu_p99,
            k1000.then_some((0.50, Compare::AtMost)),
        ),
        Row::new(
            case,
            "run script seconds (shortest run) vs longest loop",
            shortest,
            longest_loop_seconds(k),
            Compare::AtLeast,
        ),
    ]
}

/// Runs the D(K) benchmark at `opts.width x opts.height`.
///
/// Order: selection (untimed; every level and, when not given, both backends), freeze, an
/// untimed validity cycle on the frozen engine, the timed runs, then the independence and
/// distinct-state probes. Writes `bench_d<K>_<w>x<h>.json` into `opts.out_dir`.
///
/// # Errors
/// [`EngineError::Config`] for `k == 0`, zero timed runs, a workload that does not settle or
/// no usable backend; any engine, device or file error.
pub fn run(args: &DArgs, opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    if args.k == 0 || args.timing.runs == 0 {
        return Err(EngineError::Config(
            "workload D needs k >= 1 and at least one timed run".into(),
        ));
    }
    let (k, timing) = (args.k, &args.timing);
    let case = format!("D{k} {}x{}", opts.width, opts.height);
    let dir = opts.out_dir.join(format!("d{k}"));
    let mut report = SuiteReport::new(&format!("bench_d{k}_{}x{}", opts.width, opts.height));
    // One monitor for the whole command, created before the first engine is built.
    let monitor = disturb::LoadMonitor::start();
    monitor.wait_ready(std::time::Duration::from_secs(5));

    let request = Request {
        k,
        level: args.level,
        exec: args.exec,
        timing,
        monitor: &monitor,
        dir: &dir,
    };
    let sel = select::select(&request, opts)?;
    selection_rows(&case, &sel, &mut report);
    std::fs::create_dir_all(&opts.out_dir).map_err(|source| EngineError::File {
        path: opts.out_dir.display().to_string(),
        source,
    })?;
    settings::write_settings(
        &opts.out_dir.join(settings_file_name(k)),
        k,
        opts,
        &dir,
        &sel,
    )?;

    let scene = scene_for(&dir, k, opts, sel.level, sel.exec)?;
    let mut engine = settled_engine(scene.clone(), opts)?;
    let render = engine.scene().render.clone();
    let (budget, pixels) = (
        render.resolved_sample_budget(),
        u64::from(render.width) * u64::from(render.height),
    );
    let check = Check {
        k,
        frames: timing.cycle_frames,
        dt: timing.dt,
        every_frame: true,
    };
    let validity = validate(&mut engine, &check)?;
    let stats = engine.stats()?;

    let free = TimingOptions {
        runs: 3,
        max_fps: Some(0.0),
        ..timing.clone()
    };
    // The unpaced block runs immediately before the gated warm-up; nothing idles in between.
    let unpaced = time_runs_with(
        &mut engine,
        &free,
        &monitor,
        &mut |_: &mut Engine, _: u32| Ok(()),
    )?;
    let runs = time_runs_with(
        &mut engine,
        timing,
        &monitor,
        &mut |_: &mut Engine, _: u32| Ok(()),
    )?;
    report.rows.extend(timing_rows(&case, k, &runs, timing));
    report.rows.extend(pacing_rows(&case, &runs));
    disturb::spread_rows(&mut report, &case, &runs);
    disturb::disturbance_rows(&mut report, &case, &runs);
    report.rows.extend(unpaced_rows(&unpaced));
    disturb::disturbance_rows(&mut report, "UNPACED (information)", &unpaced);
    let cadence = match timing.max_fps {
        None => "the scene's render.max_fps".to_owned(),
        Some(f) if f > 0.0 => format!("{f} fps (--max-fps)"),
        Some(_) => "unlimited (--max-fps 0)".to_owned(),
    };
    report.notes.push(format!(
        "selection of level and backend is a free-running comparison (max_fps = 0, {} warm-up frames, {} frames, 1 run per candidate): it picks what is fastest for the GPU and CPU. The gated block is {} run(s) of at least {} frames and {} s, warm-up {} frames, paced at {cadence}; the UNPACED (information) block is {} free-running run(s) of at least {} frames and {} s with the same warm-up, run immediately before the gated warm-up; GPU times and sample counts do not depend on pacing",
        select::SHORT_WARMUP,
        select::SHORT_FRAMES,
        timing.runs,
        timing.min_frames,
        timing.min_seconds,
        timing.warmup_frames,
        free.runs,
        free.min_frames,
        free.min_seconds,
    ));
    report.notes.push(disturb::cadence_note());
    report
        .rows
        .extend(budget_rows(&case, &validity.counts, budget, pixels));
    report.push(Row::new(
        &case,
        "objects missing a depth hit (worst capture)",
        f64::from(validity.missing_worst),
        0.0,
        Compare::Exactly,
    ));
    report.push(Row::new(
        &case,
        "combined hit mask fraction (worst capture)",
        validity.mask_min,
        MIN_MASK,
        Compare::AtLeast,
    ));
    report.push(Row::new(
        &case,
        "device errors during validity cycle",
        validity.device_errors as f64,
        0.0,
        Compare::Exactly,
    ));
    let distinct_programs = stats.jit_groups + u32::from(stats.groups > stats.jit_groups);
    for (metric, value) in [
        ("groups", f64::from(stats.groups)),
        ("jit_groups", f64::from(stats.jit_groups)),
        (
            "distinct programs (jit shapes + vm)",
            f64::from(distinct_programs),
        ),
        (
            "logical points (log2 of the sum)",
            (stats.logical_points as f64).log2(),
        ),
        ("resident prims", stats.resident_prims as f64),
        ("sample budget B", budget as f64),
    ] {
        report.push(Row::info(&case, metric, value));
    }

    let probe = probe::run(&scene, k, opts)?;
    report.push(Row::new(
        &case,
        "changed pixels inside the probed object's cell",
        probe.inside as f64,
        1.0,
        Compare::AtLeast,
    ));
    report.push(Row::new(
        &case,
        "changed pixels outside the probed object's cell",
        probe.outside as f64,
        0.0,
        Compare::Exactly,
    ));
    report.push(Row::info(
        &case,
        "distinct (morph, multiplier) states / K",
        f64::from(probe.distinct_states) / f64::from(k),
    ));
    report.push(Row::new(
        &case,
        "distinct script source texts",
        f64::from(probe.distinct_texts),
        f64::from(k),
        Compare::Exactly,
    ));
    for (metric, value) in [
        (
            "objects whose captured sample count differs between the two states",
            f64::from(probe.objects_differing),
        ),
        ("issued samples difference", probe.issued_diff as f64),
        (
            "changed pixels outside: min Chebyshev distance to the probed cell (px)",
            probe.min_distance,
        ),
        (
            "changed pixels outside: number of distinct cells touched",
            f64::from(probe.cells_touched),
        ),
    ] {
        report.push(Row::info(&case, metric, value));
    }
    report.notes.push(format!(
        "independence probe: one engine at step {} with object {} mid-morph; the same source/target pair, morph phase {:.3} -> {:.3} and multiplier 0.25 (Runtime::set_morph / set_param, no step, no asset delivery) between two renders",
        probe.step, probe.object, probe.phases.0, probe.phases.1
    ));

    let file = format!("bench_d{k}_{}x{}_raw.json", opts.width, opts.height);
    let record = json!({
        "k": k,
        "width": opts.width,
        "height": opts.height,
        "settings": {
            "level": sel.level,
            "exec": format!("{:?}", sel.exec),
            "constraints_met": sel.constraints_met,
            "sample_budget": budget,
            "target_spp": render.resolved_target_spp(),
            "timing": {
                "warmup_frames": timing.warmup_frames,
                "runs": timing.runs,
                "min_frames": timing.min_frames,
                "min_seconds": timing.min_seconds,
                "cycle_frames": timing.cycle_frames,
                "dt": timing.dt,
                "max_outstanding": timing.max_outstanding,
                "max_fps": timing.max_fps,
            },
        },
        "selection": {
            "levels": sel.levels.iter().map(|l| json!({
                "level": l.level,
                "satisfies": l.validity.satisfied(),
                "issued_ok": l.validity.issued_ok,
                "objects_missing_worst": l.validity.missing_worst,
                "hit_mask_fraction_worst": l.validity.mask_min,
                "completion_p50_ms": l.completion_p50_ms,
            })).collect::<Vec<_>>(),
            "backends": sel.execs.iter().map(|e| json!({
                "exec": format!("{:?}", e.exec),
                "completion_p50_ms": e.completion_p50_ms,
                "error": e.error,
            })).collect::<Vec<_>>(),
        },
        "runs": runs_json(&runs),
        "unpaced_runs": runs_json(&unpaced),
        "counts": {
            "groups": stats.groups,
            "jit_groups": stats.jit_groups,
            "logical_points": stats.logical_points.to_string(),
            "resident_prims": stats.resident_prims,
            "frames": validity.counts.iter().map(|c| json!({
                "requested": c.requested,
                "issued": c.issued,
                "items": c.items,
                "overflow": c.overflow,
                "proxy": c.proxy,
                "visible": c.visible,
                "valid_distinct": c.valid_distinct,
            })).collect::<Vec<_>>(),
        },
    });
    std::fs::create_dir_all(&opts.out_dir).map_err(|e| EngineError::File {
        path: opts.out_dir.display().to_string(),
        source: e,
    })?;
    let path = opts.out_dir.join(&file);
    let text = serde_json::to_string_pretty(&record)
        .map_err(|e| EngineError::Config(format!("cannot encode {file}: {e}")))?;
    std::fs::write(&path, text).map_err(|e| EngineError::File {
        path: path.display().to_string(),
        source: e,
    })?;
    report.artifacts.push(file);
    Ok(report)
}
