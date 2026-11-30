//! One stepped run of the D(64) scene: pacing, schedule probes, pause window, load window,
//! per-step state hashes and the delivery trace.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Duration;

use pck_bake::TransportOptions;
use pck_gpu::GpuContext;
use pck_script::runtime::Event;
use pck_script::CompiledScript;
use serde::Serialize;

use super::check::{check_objects, Check, Deviation, Probe};
use super::schedule::{expected, Timeline};
use crate::suite::SuiteOptions;
use pck_engine::engine::{Engine, EngineOptions, PhaseTimes};
use pck_engine::error::EngineError;
use pck_engine::events::{EventLog, Schedule};
use pck_engine::pace::{Cadence, FramePacer};
use pck_engine::scene::SceneDesc;

/// What one step looked like to the frame thread.
#[derive(Clone, Copy, Default)]
pub(super) struct StepRec {
    /// Jobs submitted and not finished at the end of the step.
    pub pending_jobs: usize,
    /// Bytes of atlases still waiting to be written.
    pub uploading_bytes: u64,
    /// Wall time per phase of the step and its render.
    pub phases: PhaseTimes,
}

/// Object 0's state at the start of its pause: time, morph t, params, source, target.
type PausedState = (u32, u32, Vec<u32>, String, Option<String>);

/// Objects in the scene.
pub(super) const K: u32 = 64;

/// Which run this is.
pub(super) enum Mode {
    /// Unloaded: pause window and schedule probes, nothing asynchronous.
    Control,
    /// Object 0 awaits the L asset; the log of deliveries is recorded.
    Loaded,
    /// Replay of the loaded run: deliveries at the logged steps, `warm` warm-up steps and
    /// `total` main steps.
    Replay {
        log: EventLog,
        warm: u64,
        total: u64,
    },
}

/// Step counts and probe steps of a run.
pub(super) struct Settings {
    /// Fixed steps of the run (the loaded run continues until completion + 240).
    pub steps: u64,
    /// The eight probe steps.
    pub probes: [u64; 8],
    /// Pause window: object 0 is paused for steps `start + 1 ..= end`.
    pub pause: (u64, u64),
}

/// What the pause window observed on object 0.
#[derive(Default)]
pub(super) struct PauseResult {
    /// Observed steps inside the window at which object 0's state differed from its paused state.
    pub advanced: u64,
    /// Schedule checks of object 0 after the release (probe steps only).
    pub after_release: Check,
}

/// The delivery trace written to `g5_trace.json`.
#[derive(Default, Serialize)]
pub(super) struct Trace {
    /// `(step, delivery)` in delivery order.
    pub deliveries: Vec<(u64, String)>,
    /// `(step, bytes still uploading)` for every step with a pending upload.
    pub uploading_bytes: Vec<(u64, u64)>,
    /// `(request step, attach step)` of the load window.
    pub window: Option<(u64, u64)>,
}

/// Everything a run measured.
#[derive(Default)]
pub(super) struct Outcome {
    /// `(frame step, milliseconds since the previous frame completed)`.
    pub intervals: Vec<(u64, f64)>,
    /// Hash of the serialized snapshot after every step.
    pub snapshots: Vec<u64>,
    /// Hash of the object records after every rendered step.
    pub records: Vec<u64>,
    /// Warm-up steps taken.
    pub warm: u64,
    /// Main steps taken.
    pub total: u64,
    /// Schedule checks of the probe steps (all objects but those left out).
    pub checks: Vec<Check>,
    /// Pause window result (control run).
    pub pause: PauseResult,
    /// Frames rendered while a job was running inside the load window.
    pub overlap_frames: u64,
    /// Object 0 shows the L asset and has captured samples.
    pub drawn: bool,
    /// Event log of the run.
    pub log: EventLog,
    /// Delivery trace.
    pub trace: Trace,
    /// Pending jobs, upload backlog and phase times of every step (index = step - 1).
    pub per_step: Vec<StepRec>,
    /// Probed objects that left their schedule (at most 64 per run).
    pub deviations: Vec<Deviation>,
}

fn hash_of<T: Hash + ?Sized>(value: &T) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

/// Runs the scene in `mode`. `scripts` are the compiled scripts of the unmodified D objects.
pub(super) fn drive(
    opts: &SuiteOptions,
    scene: SceneDesc,
    scripts: &[CompiledScript],
    mode: &Mode,
    cfg: &Settings,
    paced: bool,
) -> Result<Outcome, EngineError> {
    let schedule = match mode {
        Mode::Replay { log, .. } => Schedule::Replay(log.clone()),
        _ => Schedule::Live,
    };
    let ctx = GpuContext::new_blocking(&opts.context)?;
    let mut engine = Engine::new(
        ctx,
        scene,
        EngineOptions {
            schedule,
            phase_timing: true,
            ..EngineOptions::default()
        },
    )?;
    let options = TransportOptions::default();
    engine.assets_mut().request("source")?;
    engine.assets_mut().request("target")?;
    engine
        .assets_mut()
        .request_transport("source", "target", false, &options)?;
    engine
        .assets_mut()
        .request_transport("target", "source", false, &options)?;
    let warm = warm_up(&mut engine, mode)?;
    let mut out = Outcome {
        warm,
        ..Outcome::default()
    };
    let dt = engine.scene().render.dt;
    let dt64 = f64::from(dt);
    let timelines: Vec<Timeline> = (0..K).map(|i| Timeline::of(i, K)).collect();
    let loaded = !matches!(mode, Mode::Control);
    let mut next_probe = 0usize;
    let mut pacer = FramePacer::new(2);
    let mut cadence = paced.then(|| Cadence::new(engine.scene().render.max_fps));
    let mut paused_ref: Option<PausedState> = None;
    let (mut window_start, mut window_end) = (None::<u64>, None::<u64>);
    let mut step = 0u64;
    loop {
        if let Some(c) = cadence.as_mut() {
            c.wait();
        }
        step += 1;
        if matches!(mode, Mode::Loaded) && step == cfg.steps * 5 / 8 {
            engine.raise_signal("tick");
        }
        if matches!(mode, Mode::Control) {
            if step == cfg.pause.0 + 1 {
                engine.set_paused("obj0", true)?;
            }
            if step == cfg.pause.1 + 1 {
                engine.set_paused("obj0", false)?;
            }
        }
        let report = engine.step(dt)?;
        for event in &report.events {
            match event {
                Event::AssetRequested { asset, .. } if &**asset == "big" => {
                    window_start.get_or_insert(step);
                }
                Event::MorphCompleted { to, .. } if &**to == "big" => {
                    window_end.get_or_insert(step);
                }
                _ => {}
            }
        }
        for d in &report.deliveries {
            out.trace.deliveries.push((step, format!("{d:?}")));
        }
        if report.uploading_bytes > 0 {
            out.trace
                .uploading_bytes
                .push((step, report.uploading_bytes));
        }
        pacer.wait_for_slot(engine.ctx())?;
        engine.render()?;
        if let Some(index) = engine.last_submission().cloned() {
            pacer.submitted(engine.ctx(), step, index);
        }
        if window_start.is_some() && window_end.is_none() && report.pending_jobs > 0 {
            out.overlap_frames += 1;
        }
        out.per_step.push(StepRec {
            pending_jobs: report.pending_jobs,
            uploading_bytes: report.uploading_bytes,
            phases: engine.phase_times(),
        });
        out.snapshots.push(hash_of(&engine.snapshot()));
        out.records
            .push(hash_of(bytemuck::cast_slice::<_, u8>(engine.gpu_objects())));
        observe_pause(
            &mut engine,
            mode,
            cfg,
            step,
            &mut paused_ref,
            &mut out.pause,
        )?;
        // Each probe waits for the first step at or after its nominal one at which no probed
        // object sits on a stage boundary (schedule margin >= 1 ms), so every object is
        // compared at every probe and none is skipped.
        let probe_taus = (!matches!(mode, Mode::Replay { .. })
            && next_probe < cfg.probes.len()
            && step >= cfg.probes[next_probe])
            .then(|| {
                let paused = if matches!(mode, Mode::Control) {
                    step.saturating_sub(cfg.pause.0)
                        .min(cfg.pause.1 - cfg.pause.0)
                } else {
                    0
                };
                timelines
                    .iter()
                    .enumerate()
                    .map(|(i, t)| t.local_time(step, if i == 0 { paused } else { 0 }, dt64))
                    .collect::<Vec<f64>>()
            })
            .filter(|taus| {
                timelines
                    .iter()
                    .zip(taus)
                    .enumerate()
                    .all(|(i, (tl, tau))| (loaded && i == 0) || expected(tl, *tau).margin >= 1e-3)
            });
        if let Some(taus) = probe_taus {
            next_probe += 1;
            let probe = Probe {
                step,
                taus: &taus,
                exclude: loaded.then_some(0),
            };
            let check = check_objects(
                &mut engine,
                scripts,
                &timelines,
                &probe,
                &mut out.deviations,
            )?;
            if matches!(mode, Mode::Control) && step > cfg.pause.1 {
                let only0 = Probe {
                    exclude: None,
                    ..probe
                };
                out.pause.after_release = after_release(
                    &mut engine,
                    scripts,
                    &timelines[..1],
                    &only0,
                    out.pause.after_release,
                    &mut out.deviations,
                )?;
            }
            out.checks.push(check);
            // The probes' own record builds must not be charged to the next step.
            let _ = engine.phase_times();
        }
        let done = match mode {
            Mode::Control => step >= cfg.steps,
            Mode::Loaded => step >= cfg.steps && window_end.is_some_and(|e| step >= e + 240),
            Mode::Replay { total, .. } => step >= *total,
        };
        if done {
            break;
        }
        if step > 400_000 {
            return Err(EngineError::Config(
                "the loaded run did not complete within 400000 steps".into(),
            ));
        }
    }
    pacer.drain(engine.ctx())?;
    out.total = step;
    out.intervals = intervals(&pacer);
    out.trace.window = window_start.zip(window_end);
    out.log = engine.event_log().clone();
    if matches!(mode, Mode::Loaded) {
        let source = engine
            .runtime()
            .state(
                engine
                    .object_id("obj0")
                    .ok_or_else(|| EngineError::UnknownObject("obj0".into()))?,
            )
            .map(|s| s.source.clone());
        let samples = engine.capture()?.iter().filter(|r| r.object == 0).count();
        out.drawn = source.as_deref() == Some("big") && samples > 0;
    }
    Ok(out)
}

/// Schedule check of object 0 alone, folded into the running worst/deviation totals.
fn after_release(
    engine: &mut Engine,
    scripts: &[CompiledScript],
    timelines: &[Timeline],
    probe: &Probe<'_>,
    so_far: Check,
    sink: &mut Vec<Deviation>,
) -> Result<Check, EngineError> {
    let c = check_objects(engine, scripts, timelines, probe, sink)?;
    Ok(Check {
        probed: so_far.probed + c.probed,
        skipped: so_far.skipped + c.skipped,
        deviating: so_far.deviating + c.deviating,
        worst: so_far.worst.max(c.worst),
    })
}

/// Steps with `dt = 0` until the four D assets/transports are delivered (live), or exactly the
/// recorded number of steps (replay).
fn warm_up(engine: &mut Engine, mode: &Mode) -> Result<u64, EngineError> {
    if let Mode::Replay { warm, .. } = mode {
        for _ in 0..*warm {
            engine.step(0.0)?;
        }
        return Ok(*warm);
    }
    let mut steps = 0u64;
    loop {
        engine.step(0.0)?;
        steps += 1;
        let a = engine.assets();
        if a.is_ready("source")
            && a.is_ready("target")
            && a.transport_ready("source", "target", false)
            && a.transport_ready("target", "source", false)
        {
            return Ok(steps);
        }
        if steps > 600_000 {
            return Err(EngineError::Config("D assets never became ready".into()));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Records object 0's state when its pause starts and counts later steps inside the window at
/// which that state changed.
fn observe_pause(
    engine: &mut Engine,
    mode: &Mode,
    cfg: &Settings,
    step: u64,
    reference: &mut Option<PausedState>,
    result: &mut PauseResult,
) -> Result<(), EngineError> {
    if !matches!(mode, Mode::Control) || step < cfg.pause.0 || step > cfg.pause.1 {
        return Ok(());
    }
    let id = engine
        .object_id("obj0")
        .ok_or_else(|| EngineError::UnknownObject("obj0".into()))?;
    let Some(s) = engine.runtime().state(id) else {
        return Ok(());
    };
    let now = (
        s.time.to_bits(),
        s.morph_t.to_bits(),
        s.params
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<u32>>(),
        s.source.clone(),
        s.target.clone(),
    );
    match reference {
        None => *reference = Some(now),
        Some(r) => result.advanced += u64::from(*r != now),
    }
    Ok(())
}

/// Completion intervals in milliseconds, labelled with the step of the later frame.
fn intervals(pacer: &FramePacer) -> Vec<(u64, f64)> {
    pacer
        .completed()
        .windows(2)
        .map(|w| (w[1].0, w[1].1.duration_since(w[0].1).as_secs_f64() * 1000.0))
        .collect()
}
