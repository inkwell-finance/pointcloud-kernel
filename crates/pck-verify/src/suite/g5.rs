//! Gate G5: parallel and asynchronous behaviour of D(64) (`docs/RUBRIC.md` gate G5).
//!
//! Three stepped runs of the same scene: an unloaded control with a pause window on object 0
//! and GPU probes against each object's own closed-form schedule; a loaded run in which object 0
//! awaits an L asset through the job pool while every step is rendered with at most two frames in
//! flight; and a replay of the loaded run from its recorded event log.

mod check;
mod drive;
mod schedule;

use std::path::Path;

use drive::{drive, Mode, Outcome, Settings, StepRec, K};
use serde::Serialize;

use super::{Compare, Row, SuiteOptions, SuiteReport};
use crate::workloads::{workload_d, workload_l_mesh};
use pck_engine::error::EngineError;
use pck_engine::scene::{AssetDesc, SceneDesc};

/// The `q` quantile of `values` (nearest rank); zero for an empty slice.
fn percentile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    match v.len() {
        0 => 0.0,
        n => v[((n as f64 * q).ceil() as usize).clamp(1, n) - 1],
    }
}

/// The 99th percentile of `values` (nearest rank); zero for an empty slice.
fn p99(values: &[f64]) -> f64 {
    percentile(values, 0.99)
}

fn write_text(path: &Path, text: &str) -> Result<(), EngineError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|source| EngineError::File {
            path: parent.display().to_string(),
            source,
        })?;
    }
    std::fs::write(path, text).map_err(|source| EngineError::File {
        path: path.display().to_string(),
        source,
    })
}

/// The loaded variant of the D scene: object 0 waits one second, awaits the L asset, then
/// morphs to it and keeps it.
fn loaded_scene(base: &SceneDesc, mesh: &Path) -> Result<SceneDesc, EngineError> {
    let mut scene = base.clone();
    scene.assets.insert(
        "big".into(),
        AssetDesc {
            path: Some(mesh.to_string_lossy().into_owned()),
            ..AssetDesc::default()
        },
    );
    let object = scene
        .objects
        .first_mut()
        .ok_or_else(|| EngineError::Config("D scene has no objects".into()))?;
    object.fit = Some(1.0);
    object.script = Some(
        "param mult = 0.75;\n\ntimeline {\n  wait 1;\n  load \"big\";\n  morph \"big\" over 0.5;\n}\n\n\
         point {\n  let l = clamp(1.55 * t - 0.55 * seed.w, 0, 1);\n  \
         let e = l * l * l * (l * (6 * l - 15) + 10);\n  \
         pos = mix(a.pos, b.pos, e) + 0.02 * seed.xyz * sin(PI * e);\n  \
         color = mix(a.color, b.color, e) * mult;\n  \
         normal = normalize(mix(a.normal, b.normal, e));\n}\n"
            .into(),
    );
    scene.validate()?;
    Ok(scene)
}

fn count_differences(a: &[u64], b: &[u64]) -> f64 {
    (a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())) as f64
}

fn control_rows(report: &mut SuiteReport, control: &Outcome) {
    let case = "G5 D(64) control";
    let sum = |f: fn(&check::Check) -> u64| control.checks.iter().map(f).sum::<u64>() as f64;
    let worst = control
        .checks
        .iter()
        .map(|c| c.worst)
        .fold(0.0f32, f32::max);
    report.push(Row::new(
        case,
        "objects deviating from own schedule > 1e-5",
        sum(|c| c.deviating),
        0.0,
        Compare::Exactly,
    ));
    report.push(Row::new(
        case,
        "object probes made (64 objects x 8 probes)",
        sum(|c| c.probed),
        f64::from(K * 8),
        Compare::Exactly,
    ));
    report.push(Row::info(
        case,
        "probes skipped on a stage boundary",
        sum(|c| c.skipped),
    ));
    report.push(Row::info(case, "worst deviation", f64::from(worst)));
    report.push(Row::new(
        case,
        "paused object advanced while paused",
        control.pause.advanced as f64,
        0.0,
        Compare::Exactly,
    ));
    let after = control.pause.after_release;
    report.push(Row::new(
        case,
        "post-release probes of object 0",
        after.probed as f64,
        1.0,
        Compare::AtLeast,
    ));
    report.push(Row::new(
        case,
        "paused object continues from its paused state (max diff)",
        f64::from(after.worst),
        1e-5,
        Compare::AtMost,
    ));
    deviation_rows(report, case, &control.deviations);
}

/// The two latency ratios of a free-running control and loaded run, as information.
fn unpaced_rows(report: &mut SuiteReport, control: &Outcome, loaded: &Outcome) {
    let case = "UNPACED (information)";
    let Some((start, end)) = loaded.trace.window else {
        return;
    };
    let unloaded: Vec<f64> = control
        .intervals
        .iter()
        .filter(|(s, _)| *s > 10)
        .map(|(_, ms)| *ms)
        .collect();
    let during: Vec<f64> = loaded
        .intervals
        .iter()
        .filter(|(s, _)| (start..=end).contains(s))
        .map(|(_, ms)| *ms)
        .collect();
    let base = p99(&unloaded);
    let ratio = |v: f64| if base > 0.0 { v / base } else { f64::INFINITY };
    report.push(Row::info(
        case,
        "unloaded p99 completion interval (ms)",
        base,
    ));
    report.push(Row::info(
        case,
        "p99 interval during load / unloaded p99",
        ratio(p99(&during)),
    ));
    report.push(Row::info(
        case,
        "max interval during load / unloaded p99",
        ratio(during.iter().copied().fold(0.0, f64::max)),
    ));
}

fn loaded_rows(
    report: &mut SuiteReport,
    control: &Outcome,
    loaded: &Outcome,
    pacing_ms: f64,
    upload_mib: f32,
) -> Result<(), EngineError> {
    let case = "G5 D(64) loaded";
    let (start, end) = loaded
        .trace
        .window
        .ok_or_else(|| EngineError::Config("the load window never opened and closed".into()))?;
    let unloaded: Vec<f64> = control
        .intervals
        .iter()
        .filter(|(s, _)| *s > 10)
        .map(|(_, ms)| *ms)
        .collect();
    let during: Vec<f64> = loaded
        .intervals
        .iter()
        .filter(|(s, _)| (start..=end).contains(s))
        .map(|(_, ms)| *ms)
        .collect();
    let base = p99(&unloaded);
    let max_load = during.iter().copied().fold(0.0, f64::max);
    let ratio = |v: f64| if base > 0.0 { v / base } else { f64::INFINITY };
    report.push(Row::info(case, "pacing interval ms", pacing_ms));
    report.push(Row::info(
        case,
        "unloaded completion p50 ms",
        percentile(&unloaded, 0.5),
    ));
    report.push(Row::info(case, "unloaded completion p99 ms", base));
    report.push(Row::info(case, "loaded completion p99 ms", p99(&during)));
    report.push(Row::info(case, "loaded completion max ms", max_load));
    slowest_rows(report, case, loaded, (start, end), upload_mib);
    report.push(Row::info(
        case,
        "load window (steps)",
        (end - start + 1) as f64,
    ));
    report.push(Row::info(
        case,
        "intervals inside the window",
        during.len() as f64,
    ));
    report.push(Row::new(
        case,
        "p99 interval during load / unloaded p99",
        ratio(p99(&during)),
        1.5,
        Compare::AtMost,
    ));
    report.push(Row::new(
        case,
        "max interval during load / unloaded p99",
        ratio(max_load),
        3.0,
        Compare::AtMost,
    ));
    report.push(Row::new(
        case,
        "frames rendered while the job was running",
        loaded.overlap_frames as f64,
        1.0,
        Compare::AtLeast,
    ));
    report.push(Row::new(
        case,
        "asset attached and drawn",
        f64::from(u8::from(loaded.drawn)),
        1.0,
        Compare::Exactly,
    ));
    let sum = |f: fn(&check::Check) -> u64| loaded.checks.iter().map(f).sum::<u64>() as f64;
    report.push(Row::new(
        case,
        "objects 1..63 deviating from own schedule > 1e-5",
        sum(|c| c.deviating),
        0.0,
        Compare::Exactly,
    ));
    report.push(Row::new(
        case,
        "object probes made (63 objects x 8 probes)",
        sum(|c| c.probed),
        f64::from((K - 1) * 8),
        Compare::Exactly,
    ));
    deviation_rows(report, case, &loaded.deviations);
    Ok(())
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// Per-phase wall time of one step in milliseconds.
#[derive(Serialize)]
struct PhasesMs {
    deliveries: f64,
    runtime_step: f64,
    events: f64,
    build: f64,
    upload: f64,
    submit: f64,
}

/// One slow completion interval of the load window with what the frame thread did that step.
#[derive(Serialize)]
struct Slow {
    step: u64,
    interval_ms: f64,
    deliveries: Vec<String>,
    pending_jobs: usize,
    uploading_bytes: u64,
    phases_ms: PhasesMs,
}

/// The contents of `g5_trace.json`.
#[derive(Serialize)]
struct GateTrace<'a> {
    loaded: &'a drive::Trace,
    slowest_load_intervals: Vec<Slow>,
    control_deviations: &'a [check::Deviation],
    loaded_deviations: &'a [check::Deviation],
}

fn phases_ms(r: &StepRec) -> PhasesMs {
    let p = &r.phases;
    PhasesMs {
        deliveries: ms(p.deliveries),
        runtime_step: ms(p.runtime_step),
        events: ms(p.events),
        build: ms(p.build),
        upload: ms(p.upload),
        submit: ms(p.submit),
    }
}

/// The `n` slowest completion intervals inside the load window, slowest first.
fn slowest(loaded: &Outcome, start: u64, end: u64, n: usize) -> Vec<Slow> {
    let mut v: Vec<(u64, f64)> = loaded
        .intervals
        .iter()
        .filter(|(s, _)| (start..=end).contains(s))
        .copied()
        .collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.into_iter()
        .take(n)
        .filter_map(|(step, interval_ms)| {
            let rec = loaded
                .per_step
                .get(usize::try_from(step).ok()?.checked_sub(1)?)?;
            Some(Slow {
                step,
                interval_ms,
                deliveries: loaded
                    .trace
                    .deliveries
                    .iter()
                    .filter(|(s, _)| *s == step)
                    .map(|(_, d)| d.clone())
                    .collect(),
                pending_jobs: rec.pending_jobs,
                uploading_bytes: rec.uploading_bytes,
                phases_ms: phases_ms(rec),
            })
        })
        .collect()
}

/// Info rows describing the first recorded deviation of a run.
fn deviation_rows(report: &mut SuiteReport, case: &str, devs: &[check::Deviation]) {
    let distinct: std::collections::BTreeSet<usize> = devs.iter().map(|d| d.object).collect();
    report.push(Row::info(
        case,
        "distinct deviating objects recorded",
        distinct.len() as f64,
    ));
    let Some(d) = devs.first() else {
        return;
    };
    report.push(Row::info(case, "first deviating object", d.object as f64));
    report.push(Row::info(case, "its step", d.step as f64));
    report.push(Row::info(case, "expected morph t", d.expected_t));
    report.push(Row::info(case, "actual morph t", d.actual_t));
    report.push(Row::info(
        case,
        "first deviation position error",
        f64::from(d.pos_err),
    ));
    report.push(Row::info(
        case,
        "first deviation normal error",
        f64::from(d.normal_err),
    ));
    report.push(Row::info(
        case,
        "first deviation colour error",
        f64::from(d.color_err),
    ));
    report.notes.push(format!(
        "{case}: object {} at step {}: expected {} (mult {:.4}) vs runtime {} (mult {:.4}), \
         local time {:.6}, structure ok: {}",
        d.object,
        d.step,
        d.expected_stage,
        d.expected_mult,
        d.actual_stage,
        d.actual_mult,
        d.local_time,
        d.structure_ok
    ));
}

/// Info rows with the phase breakdown of the single slowest completion interval of the window.
fn slowest_rows(
    report: &mut SuiteReport,
    case: &str,
    loaded: &Outcome,
    window: (u64, u64),
    upload_mib: f32,
) {
    report.push(Row::info(
        case,
        "upload MiB per frame",
        f64::from(upload_mib),
    ));
    let Some(s) = slowest(loaded, window.0, window.1, 1).into_iter().next() else {
        return;
    };
    report.push(Row::info(case, "slowest interval step", s.step as f64));
    report.push(Row::info(case, "slowest interval ms", s.interval_ms));
    report.push(Row::info(
        case,
        "slowest: pending jobs",
        s.pending_jobs as f64,
    ));
    report.push(Row::info(
        case,
        "slowest: uploading MiB",
        s.uploading_bytes as f64 / 1_048_576.0,
    ));
    report.push(Row::info(
        case,
        "slowest: deliveries this step",
        s.deliveries.len() as f64,
    ));
    let p = &s.phases_ms;
    for (name, v) in [
        ("deliveries", p.deliveries),
        ("runtime step", p.runtime_step),
        ("events", p.events),
        ("record build", p.build),
        ("upload", p.upload),
        ("encode + submit", p.submit),
    ] {
        report.push(Row::info(case, &format!("slowest: {name} ms"), v));
    }
}

/// Runs gate G5 at 1,200 steps (480 and a 0.2M-triangle asset in quick mode).
///
/// # Errors
/// Engine, device, import or file errors; failing thresholds are rows, not errors.
pub fn run(opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    run_with(opts, None)
}

/// [`run`] on the D(64) settings of `settings` (a `d64_settings.json` written by
/// `bench::d::run`, verified against the workload hash). Without a file the selection runs here
/// and writes the same file into `opts.out_dir`; a note says which happened.
///
/// # Errors
/// As [`run`], plus [`EngineError::Config`] for a malformed or mismatching settings file.
pub fn run_with(opts: &SuiteOptions, settings: Option<&Path>) -> Result<SuiteReport, EngineError> {
    let (steps, triangles) = if opts.quick {
        (480u64, 200_000u64)
    } else {
        (1200, 2_000_000)
    };
    let dir = opts.out_dir.join("g5_assets");
    let sel_dir = dir.join("select");
    let (level, exec, origin) = match settings {
        Some(p) => {
            let (l, e) = crate::d_settings::read_settings(p, K, opts, &sel_dir)?;
            (l, e, format!("consumed settings file {}", p.display()))
        }
        None => {
            let (l, e) = crate::d_settings::selected_settings(K, &sel_dir, opts)?;
            (
                l,
                e,
                "performed the selection itself and wrote it".to_owned(),
            )
        }
    };
    let mut work = workload_d(&dir, K, opts.width, opts.height, level)?;
    work.scene.render.exec = exec;
    let scripts = work
        .scene
        .objects
        .iter()
        .map(|o| pck_script::compile(o.script.as_deref().unwrap_or("")).map_err(EngineError::from))
        .collect::<Result<Vec<_>, _>>()?;
    let at = |f: f64| (steps as f64 * f) as u64;
    let cfg = Settings {
        steps,
        probes: [0.10, 0.25, 0.35, 0.43, 0.47, 0.55, 0.75, 0.95].map(at),
        pause: (at(0.40), at(0.50)),
    };
    let mesh = workload_l_mesh(&dir, triangles)?;
    let loaded_scene = loaded_scene(&work.scene, &mesh)?;
    // Control and loaded runs render through the product's paced real-time loop (the scene's
    // `render.max_fps`); the replay compares state only and runs free.
    let control = drive(
        opts,
        work.scene.clone(),
        &scripts,
        &Mode::Control,
        &cfg,
        true,
    )?;
    let loaded = drive(
        opts,
        loaded_scene.clone(),
        &scripts,
        &Mode::Loaded,
        &cfg,
        true,
    )?;
    let unpaced = if opts.quick {
        let c = drive(
            opts,
            work.scene.clone(),
            &scripts,
            &Mode::Control,
            &cfg,
            false,
        )?;
        let l = drive(
            opts,
            loaded_scene.clone(),
            &scripts,
            &Mode::Loaded,
            &cfg,
            false,
        )?;
        Some((c, l))
    } else {
        None
    };
    let upload_mib = loaded_scene.render.upload_mib_per_frame;
    let max_fps = work.scene.render.max_fps;
    let pacing_ms = if max_fps > 0.0 {
        1000.0 / f64::from(max_fps)
    } else {
        0.0
    };
    let replay_mode = Mode::Replay {
        log: loaded.log.clone(),
        warm: loaded.warm,
        total: loaded.total,
    };
    let replay = drive(opts, loaded_scene, &scripts, &replay_mode, &cfg, false)?;

    let mut report = SuiteReport::new("G5");
    report.notes.push(format!(
        "D(64) settings: level {level}, exec {exec:?}; {origin}"
    ));
    control_rows(&mut report, &control);
    loaded_rows(&mut report, &control, &loaded, pacing_ms, upload_mib)?;
    match &unpaced {
        Some((c, l)) => unpaced_rows(&mut report, c, l),
        None => report.notes.push(
            "UNPACED (information) pair skipped at full size: it would add a free-running \
             control and a second loaded run"
                .to_owned(),
        ),
    }
    let case = "G5 D(64) replay";
    report.push(Row::new(
        case,
        "steps whose serialized snapshot differs",
        count_differences(&loaded.snapshots, &replay.snapshots),
        0.0,
        Compare::Exactly,
    ));
    report.push(Row::new(
        case,
        "steps whose object transforms/records differ",
        count_differences(&loaded.records, &replay.records),
        0.0,
        Compare::Exactly,
    ));
    report.push(Row::info(case, "steps compared", loaded.total as f64));
    report.push(Row::info(
        case,
        "logged deliveries and signals",
        loaded.log.entries.len() as f64,
    ));
    let trace_path = opts.out_dir.join("g5_trace.json");
    let (start, end) = loaded.trace.window.unwrap_or((0, 0));
    let trace = GateTrace {
        loaded: &loaded.trace,
        slowest_load_intervals: slowest(&loaded, start, end, 20),
        control_deviations: &control.deviations,
        loaded_deviations: &loaded.deviations,
    };
    let json = serde_json::to_string_pretty(&trace)
        .map_err(|e| EngineError::Config(format!("cannot serialise the trace: {e}")))?;
    write_text(&trace_path, &json)?;
    report.artifacts.push("g5_trace.json".to_owned());
    report.notes.push(format!(
        "D(64) at {}x{}, selected level {level} and backend {exec:?} (the D(64) benchmark selection), dt 1/120, {} control steps, L mesh of {triangles} \
         triangles; frames paced with at most two in flight; schedule equations in g5/schedule.rs \
         (first forward morph at max(w, phase): the host answers only after warm-up)",
        opts.width, opts.height, steps
    ));
    Ok(report)
}
