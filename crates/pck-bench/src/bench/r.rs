//! Workload R benchmark: paced timing, budget validity, capture de-duplication, throughput
//! `T` and the robustness probes (coverage, camera perturbation, channel swap).

use std::path::Path;

use pck_gpu::GpuContext;
use serde_json::json;

use crate::bench::disturb;
use crate::bench::timing::{runs_json, time_runs_with, worst, RunTiming, TimingOptions};
use crate::bench::validity::{budget_rows, reduce_records, replay_with, FrameCounts};
use pck_engine::engine::{Engine, EngineOptions, EngineStats};
use pck_engine::error::EngineError;
use pck_engine::scene::{ExecDesc, SceneDesc};
use pck_verify::suite::{Compare, Row, SuiteOptions, SuiteReport};
use pck_verify::workloads::workload_r;

mod probe_fields;
mod probes;
mod program;

/// Steps `settle` may take.
const SETTLE_STEPS: u32 = 2_000_000;
/// Frames of one morph cycle.
const CYCLE: u32 = 240;
/// Frames of the camera perturbation probe.
const PERTURB_FRAMES: u32 = 120;
/// Frames at which the cycle is captured.
const CAPTURE_FRAMES: [u32; 3] = [0, 120, 239];

/// Arguments of the R benchmark.
#[derive(Clone, Debug)]
pub struct RArgs {
    /// Execution backend to request.
    pub exec: ExecDesc,
    /// Object `q` (22 for the reference run, `N = 2^41`).
    pub q: u32,
    /// Timing settings.
    pub timing: TimingOptions,
    /// Also run the coverage, camera and channel-swap probes.
    pub probes: bool,
}

impl Default for RArgs {
    fn default() -> Self {
        Self {
            exec: ExecDesc::Jit,
            q: 22,
            timing: TimingOptions::default(),
            probes: true,
        }
    }
}

/// Short name of a backend.
pub fn exec_name(exec: ExecDesc) -> &'static str {
    match exec {
        ExecDesc::Auto => "auto",
        ExecDesc::Jit => "jit",
        ExecDesc::Vm => "vm",
    }
}

/// An engine for `scene` on a fresh device, rendered once so programs are requested, then
/// settled (assets uploaded, transports ready, compiles finished) and rendered again.
///
/// # Errors
/// Device, scene or settle failures.
pub fn ready_engine(scene: SceneDesc, opts: &SuiteOptions) -> Result<Engine, EngineError> {
    let ctx = GpuContext::new_blocking(&opts.context)?;
    let mut engine = Engine::new(ctx, scene, EngineOptions::default())?;
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Job("assets did not settle".into()));
    }
    engine.render()?;
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Job("programs did not settle".into()));
    }
    engine.render()?;
    Ok(engine)
}

/// The R scene at `q` with the requested backend.
///
/// # Errors
/// Workload construction failures (including a `q` the scene validation rejects).
pub fn r_scene(opts: &SuiteOptions, exec: ExecDesc, q: u32) -> Result<SceneDesc, EngineError> {
    let mut scene = workload_r(&opts.out_dir.join("assets"), opts.width, opts.height, q)?.scene;
    scene.render.exec = exec;
    Ok(scene)
}

/// Mean of a per-run distribution weighted by sample count.
pub fn weighted_mean(runs: &[RunTiming], pick: fn(&RunTiming) -> (usize, f64)) -> f64 {
    let (n, sum) = runs
        .iter()
        .map(pick)
        .fold((0usize, 0.0), |(n, s), (m, mean)| {
            (n + m, s + mean * m as f64)
        });
    if n == 0 {
        0.0
    } else {
        sum / n as f64
    }
}

fn json_counts(c: &[FrameCounts]) -> serde_json::Value {
    c.iter()
        .map(|c| {
            json!({"requested": c.requested, "issued": c.issued, "items": c.items,
                   "overflow": c.overflow, "proxy": c.proxy, "visible": c.visible,
                   "valid_distinct": c.valid_distinct})
        })
        .collect()
}

fn file_error(path: &Path, source: std::io::Error) -> EngineError {
    EngineError::File {
        path: path.display().to_string(),
        source,
    }
}

/// Runs the R benchmark.
///
/// # Errors
/// Any device, step, readback or file error aborts the measurement.
pub fn run(args: &RArgs, opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    let (w, h) = (opts.width, opts.height);
    let exec = exec_name(args.exec);
    let case = format!("R {w}x{h} {exec} q={}", args.q);
    let name = format!("bench_r_{w}x{h}_{exec}");
    let mut report = SuiteReport::new(&name);
    let scene = r_scene(opts, args.exec, args.q)?;
    let budget = scene
        .render
        .sample_budget
        .unwrap_or(u64::from(w) * u64::from(h));
    let pixels = u64::from(w) * u64::from(h);

    // One monitor for the whole command, created before the first engine is built.
    let monitor = disturb::LoadMonitor::start();
    monitor.wait_ready(std::time::Duration::from_secs(5));
    let mut engine = ready_engine(scene.clone(), opts)?;
    let unpaced = time_runs_with(
        &mut engine,
        &TimingOptions {
            max_fps: Some(0.0),
            ..args.timing.clone()
        },
        &monitor,
        &mut |_, _| Ok(()),
    )?;
    let runs = time_runs_with(&mut engine, &args.timing, &monitor, &mut |_, _| Ok(()))?;
    let stats: EngineStats = engine.stats()?;
    let caps = engine.ctx().caps.clone();
    drop(engine);
    let slow = worst(&runs);

    // Untimed validity replay of one cycle from a fresh engine, with captures.
    let mut replay_engine = ready_engine(scene.clone(), opts)?;
    let mut captures: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut check = program::ProgramCheck::default();
    let mut probe_check = probe_fields::ProbeCheck::default();
    let other_exec = if args.exec == ExecDesc::Vm {
        ExecDesc::Jit
    } else {
        ExecDesc::Vm
    };
    let mut other = if args.probes {
        Some(ready_engine(r_scene(opts, other_exec, args.q)?, opts)?)
    } else {
        None
    };
    let counts = replay_with(
        &mut replay_engine,
        CYCLE,
        args.timing.dt,
        &mut |_, _| Ok(()),
        &mut |e, f, c| {
            if let Some(o) = other.as_mut() {
                o.step(args.timing.dt)?;
                o.render()?;
            }
            let records = e.capture()?;
            let (n, distinct, pix) = reduce_records(&records);
            c.valid_distinct = Some(distinct);
            captures.push((f, n, distinct, pix));
            if CAPTURE_FRAMES.contains(&f) {
                check.add(e, &records, w, h)?;
                if let Some(o) = other.as_mut() {
                    probe_check.add(e, o, &records)?;
                }
            }
            Ok(())
        },
    )?;
    report
        .rows
        .extend(budget_rows(&case, &counts, budget, pixels));
    check.rows(&mut report, &case, exec);
    if args.probes {
        probe_check.rows(&mut report, &case, exec, exec_name(other_exec));
    }
    let vcase = format!("{case} valid samples (every phase)");
    let duplicates: u64 = captures.iter().map(|c| u64::from(c.1 - c.2)).sum();
    let min_distinct = captures.iter().map(|c| c.2).min().unwrap_or(0);
    let over_issued = captures
        .iter()
        .filter(|c| counts.get(c.0 as usize).is_none_or(|k| c.2 > k.issued))
        .count();
    report.push(Row::new(
        &vcase,
        "phases captured",
        captures.len() as f64,
        f64::from(CYCLE),
        Compare::Exactly,
    ));
    report.push(Row::new(
        &vcase,
        "duplicates (records - distinct), all phases",
        duplicates as f64,
        0.0,
        Compare::Exactly,
    ));
    report.push(Row::new(
        &vcase,
        "distinct / B (min over phases)",
        f64::from(min_distinct) / budget as f64,
        0.85,
        Compare::AtLeast,
    ));
    report.push(Row::new(
        &vcase,
        "distinct <= issued (phases violating)",
        over_issued as f64,
        0.0,
        Compare::Exactly,
    ));
    let mean_distinct =
        captures.iter().map(|c| f64::from(c.2)).sum::<f64>() / captures.len().max(1) as f64;

    // Throughput and frame-rate rows.
    let jit = args.exec == ExecDesc::Jit;
    let (fps_threshold, fps_cmp) = match (jit, h >= 2160) {
        (true, false) => (144.0, Compare::AtLeast),
        (true, true) => (60.0, Compare::AtLeast),
        _ => (0.0, Compare::Info),
    };
    report.push(Row::new(
        &case,
        "fps (worst run)",
        slow.fps,
        fps_threshold,
        fps_cmp,
    ));
    let ratio = runs
        .iter()
        .map(|r| {
            if r.completion_ms.p50 > 0.0 {
                r.completion_ms.p99 / r.completion_ms.p50
            } else {
                f64::INFINITY
            }
        })
        .fold(0.0, f64::max);
    let (j_threshold, j_cmp) = if jit {
        (2.0, Compare::AtMost)
    } else {
        (0.0, Compare::Info)
    };
    report.push(Row::new(
        &case,
        "J = p99 / p50 completion (per run, worst run)",
        ratio,
        j_threshold,
        j_cmp,
    ));
    report.push(Row::info(
        &case,
        "completion p50 ms",
        slow.completion_ms.p50,
    ));
    report.push(Row::info(&case, "GPU frame p50 ms", slow.gpu_frame_ms.p50));
    report.push(Row::info(&case, "CPU frame p50 ms", slow.cpu_frame_ms.p50));
    let raster_ms = weighted_mean(&runs, |r| (r.gpu_raster_ms.n, r.gpu_raster_ms.mean));
    let t_name = if jit {
        "T_j samples/s"
    } else {
        "T_v samples/s"
    };
    if raster_ms > 0.0 {
        let numerator = mean_distinct * f64::from(CYCLE);
        let denominator = raster_ms * f64::from(CYCLE) / 1e3;
        report.push(Row::info(
            &case,
            "T numerator: sum of valid distinct samples over all 240 phases",
            numerator,
        ));
        report.push(Row::info(
            &case,
            "T denominator: sum of raster-dispatch GPU seconds over the same 240 frames",
            denominator,
        ));
        report.push(Row::info(&case, t_name, numerator / denominator));
        for (i, r) in runs.iter().enumerate() {
            let j = if r.completion_ms.p50 > 0.0 {
                r.completion_ms.p99 / r.completion_ms.p50
            } else {
                f64::INFINITY
            };
            report.push(Row::info(
                &format!("{case} run {}", i + 1),
                "J = p99 / p50 completion",
                j,
            ));
        }
    } else if caps.timestamp_query {
        report.push(Row::new(
            &case,
            "GPU raster timings recorded",
            0.0,
            1.0,
            Compare::Exactly,
        ));
    } else {
        report
            .notes
            .push(format!("{t_name}: the adapter has no timestamp queries"));
    }
    report.push(Row::info(
        &case,
        "end-to-end samples/s",
        mean_distinct * slow.fps,
    ));
    report.push(Row::info(
        &case,
        "logical points (log2)",
        (stats.logical_points as f64).log2(),
    ));
    report.push(Row::info(
        &case,
        "resident prims",
        stats.resident_prims as f64,
    ));
    report.push(Row::info(
        &case,
        "cap B (per-frame sample budget)",
        budget as f64,
    ));
    report.push(Row::info(
        &case,
        "mean distinct samples / frame",
        mean_distinct,
    ));
    report.push(Row::info(
        &case,
        "ledger peak bytes",
        stats.frame.ledger_peak as f64,
    ));
    report.push(Row::info(&case, "groups", f64::from(stats.groups)));
    report.push(Row::info(&case, "jit_groups", f64::from(stats.jit_groups)));
    let backend_ok = match args.exec {
        ExecDesc::Jit => stats.jit_groups > 0,
        ExecDesc::Vm => stats.jit_groups == 0,
        ExecDesc::Auto => true,
    };
    report.push(Row::new(
        &case,
        "requested backend actually ran",
        f64::from(u8::from(backend_ok)),
        1.0,
        Compare::Exactly,
    ));
    report.push(Row::new(
        &case,
        "profiler dropped frames",
        slow.profiler_dropped as f64,
        0.0,
        Compare::Info,
    ));
    let first_phase = runs.first().and_then(|r| r.script_phase);
    let phase_diff = runs
        .iter()
        .filter(|r| r.script_phase != first_phase)
        .count()
        + usize::from(first_phase.is_none());
    report.push(Row::new(
        &case,
        "first timed frame: script phase difference from run 1 (runs differing, bitwise local time and morph t)",
        phase_diff as f64,
        0.0,
        Compare::Exactly,
    ));
    disturb::spread_rows(&mut report, &case, &runs);
    disturb::disturbance_rows(&mut report, &case, &runs);
    report.push(Row::info(
        &case,
        "pacing interval ms",
        slow.pacing_interval_ms,
    ));
    report.push(Row::info(
        &case,
        "paced sleep p50 ms",
        slow.paced_sleep_ms.p50,
    ));
    if slow.pacing_interval_ms > 0.0 {
        let eff = slow.pacing_interval_ms * f64::from(slow.pacing_multiple_p50.max(1));
        report.push(Row::info(
            &case,
            "pacing multiple (median)",
            f64::from(slow.pacing_multiple_p50),
        ));
        report.push(Row::info(&case, "effective pacing interval ms", eff));
        report.push(Row::info(
            &case,
            "GPU frame p50 / effective pacing interval",
            slow.gpu_frame_ms.p50 / eff,
        ));
        let all: Vec<f32> = runs
            .iter()
            .flat_map(|r| r.raw_completion_ms.iter().copied())
            .collect();
        let late = all.iter().filter(|v| f64::from(**v) > 1.25 * eff).count();
        report.push(Row::info(
            &case,
            "frames later than their grid point (fraction)",
            late as f64 / all.len().max(1) as f64,
        ));
        report.notes.push(disturb::cadence_note());
    }
    let ucase = format!("{case} UNPACED (information)");
    disturb::robust_rows(&mut report, &ucase, &unpaced);

    if args.probes {
        let camera = *replay_engine.camera();
        probes::probe_rows(
            &mut report,
            &case,
            &mut replay_engine,
            &scene,
            opts,
            budget,
            args.timing.dt,
        )?;
        probes::coverage_rows(&mut report, &case, &camera, opts)?;
    }
    drop(replay_engine);

    let path = opts.out_dir.join(format!("{name}_raw.json"));
    let doc = json!({
        "settings": {"width": w, "height": h, "exec": exec, "q": args.q, "budget": budget,
                     "warmup_frames": args.timing.warmup_frames, "runs": args.timing.runs,
                     "min_frames": args.timing.min_frames, "min_seconds": args.timing.min_seconds,
                     "cycle_frames": args.timing.cycle_frames, "dt": args.timing.dt,
                     "max_outstanding": args.timing.max_outstanding, "probes": args.probes,
                     "max_fps": args.timing.max_fps, "pacing_interval_ms": slow.pacing_interval_ms},
        "adapter": {"name": caps.adapter_name, "backend": caps.backend, "device_type": caps.device_type,
                    "timestamp_query": caps.timestamp_query, "int64_atomics": caps.int64_atomics},
        "timestamp_period_ns": slow.timestamp_period_ns,
        "runs": runs_json(&runs),
        "unpaced_runs": runs_json(&unpaced),
        "counts": json_counts(&counts),
        "t_evidence": {"numerator_sum_valid_distinct_240_phases": mean_distinct * f64::from(CYCLE), "denominator_raster_seconds_240_frames": raster_ms * f64::from(CYCLE) / 1e3},
        "captures": captures.iter().map(|c| json!({"frame": c.0, "records": c.1, "distinct": c.2, "distinct_pixels": c.3})).collect::<Vec<_>>(),
        "stats": {"logical_points_log2": (stats.logical_points as f64).log2(), "resident_prims": stats.resident_prims,
                  "groups": stats.groups, "jit_groups": stats.jit_groups, "ledger_peak": stats.frame.ledger_peak,
                  "ledger_live": stats.frame.ledger_live},
    });
    std::fs::create_dir_all(&opts.out_dir).map_err(|e| file_error(&opts.out_dir, e))?;
    let text =
        serde_json::to_string_pretty(&doc).map_err(|e| EngineError::Config(e.to_string()))?;
    std::fs::write(&path, text).map_err(|e| file_error(&path, e))?;
    report.artifacts.push(format!("{name}_raw.json"));
    report.notes.push(format!(
        "logical points N = 2^{} are addressable; {} resident prims are stored; the per-frame cap B is {budget} samples (the scheduled count, issued, is reported separately from the valid distinct count)",
        (stats.logical_points as f64).log2(),
        stats.resident_prims
    ));
    report.notes.push(format!(
        "frames are paced at render.max_fps (shipping default 250 per second, a 4 ms grid, the default of the viewer; \
         pacing interval {:.4} ms, 0 = unlimited); no idle gap is removed from the wall time or the \
         completion intervals. GPU frame times, T_j/T_v and sample counts are measured inside the frames \
         and do not depend on pacing. The benchmark order is fixed in advance: the UNPACED information run first (it loads the GPU at full rate), then the 240-frame warm-up and the gated paced runs. The unpaced block (max_fps = 0) shows \
         the free-running rate on this machine. If frames do not fit their grid the cadence does not \
         limit and the run is effectively unpaced (see `frames later than their grid point`)",
        slow.pacing_interval_ms
    ));
    report.notes.push(disturb::INFO_NOTE.into());
    Ok(report)
}
