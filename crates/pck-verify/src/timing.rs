//! Paced frame timing: host completion intervals, CPU frame-thread time and GPU timestamps.
//!
//! Nothing is read back inside the timed loop: completions come from `on_submitted_work_done`
//! callbacks, GPU times from the timestamp profiler's non-blocking harvest.

use std::time::Instant;

use pck_gpu::profiler::FrameTiming;
use serde_json::json;

use std::time::Duration;

mod json;
mod warmup;
mod worst;
pub use json::runs_json;
use warmup::{warm_up, Warmup};
pub use worst::worst;

use crate::disturb::{judge, GpuState, LoadMonitor};
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::pace::{Cadence, FramePacer};

/// A monitor GPU-state sample older than this counts as unknown.
const STATE_MAX_AGE: Duration = Duration::from_millis(2500);
/// Readback slots of the profiler ring used while timing.
const RING_SLOTS: usize = 64;
/// Frames between non-blocking profiler harvests.
const HARVEST_EVERY: u32 = 8;

/// Settings of a timed measurement.
#[derive(Clone, Debug, PartialEq)]
pub struct TimingOptions {
    /// Untimed frames before the first run.
    pub warmup_frames: u32,
    /// Number of timed runs.
    pub runs: u32,
    /// Minimum frames per run.
    pub min_frames: u32,
    /// Minimum wall seconds per run.
    pub min_seconds: f64,
    /// A run ends on a multiple of this many frames.
    pub cycle_frames: u32,
    /// Step size in seconds.
    pub dt: f32,
    /// Frames allowed in flight.
    pub max_outstanding: usize,
    /// Frame cadence: `None` uses the scene's `render.max_fps`, `Some(0.0)` is unlimited.
    pub max_fps: Option<f32>,
    /// Exploratory, non-default: continue warming past `warmup_frames` until the GPU is stable
    /// (results are labelled exploratory). Gated runs use exactly `warmup_frames`.
    pub stabilize_warmup: bool,
}

impl Default for TimingOptions {
    fn default() -> Self {
        Self {
            warmup_frames: 240,
            runs: 3,
            min_frames: 1200,
            min_seconds: 10.0,
            cycle_frames: 240,
            dt: 1.0 / 120.0,
            max_outstanding: 2,
            max_fps: None,
            stabilize_warmup: false,
        }
    }
}

/// A distribution summary in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dist {
    /// Sample count.
    pub n: usize,
    /// Mean.
    pub mean: f64,
    /// Median (rank `ceil(50 n / 100)`).
    pub p50: f64,
    /// 90th percentile.
    pub p90: f64,
    /// 99th percentile.
    pub p99: f64,
    /// Maximum.
    pub max: f64,
}

impl Dist {
    /// Summary of `samples`; percentile X is the sorted value at 1-based rank `ceil(X n / 100)`.
    /// All zero when `samples` is empty.
    pub fn from_samples(samples: &[f64]) -> Dist {
        let n = samples.len();
        if n == 0 {
            return Dist::default();
        }
        let mut s = samples.to_vec();
        s.sort_by(f64::total_cmp);
        let at = |x: usize| s[(x * n).div_ceil(100).clamp(1, n) - 1];
        Dist {
            n,
            mean: s.iter().sum::<f64>() / n as f64,
            p50: at(50),
            p90: at(90),
            p99: at(99),
            max: s[n - 1],
        }
    }

    fn worst_of(dists: &[&Dist]) -> Dist {
        let mut out = Dist::default();
        for (i, d) in dists.iter().enumerate() {
            out = Dist {
                n: if i == 0 { d.n } else { out.n.min(d.n) },
                mean: out.mean.max(d.mean),
                p50: out.p50.max(d.p50),
                p90: out.p90.max(d.p90),
                p99: out.p99.max(d.p99),
                max: out.max.max(d.max),
            };
        }
        out
    }

    fn json(&self) -> serde_json::Value {
        json!({"n": self.n, "mean": self.mean, "p50": self.p50, "p90": self.p90,
               "p99": self.p99, "max": self.max})
    }
}

/// Everything measured in one timed run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunTiming {
    /// Frames rendered.
    pub frames: u32,
    /// Wall seconds from the first frame's start to the last completion.
    pub wall_seconds: f64,
    /// `frames / wall_seconds`.
    pub fps: f64,
    /// Intervals between consecutive completions, ms.
    pub completion_ms: Dist,
    /// GPU first-to-last timestamp per frame, ms.
    pub gpu_frame_ms: Dist,
    /// GPU raster stage time per frame, ms.
    pub gpu_raster_ms: Dist,
    /// CPU frame-thread time per frame (step + render), ms.
    pub cpu_frame_ms: Dist,
    /// CPU time in `step` (and the drive callback), ms.
    pub cpu_step_ms: Dist,
    /// CPU time in `render`, ms.
    pub cpu_render_ms: Dist,
    /// Grid interval of the frame cadence in ms; 0 when unlimited.
    pub pacing_interval_ms: f64,
    /// Time spent waiting for the cadence per frame, ms.
    pub paced_sleep_ms: Dist,
    /// Cadence grid multiple of the base interval in force at each frame: median.
    pub pacing_multiple_p50: u32,
    /// Cadence grid multiple: largest over the run.
    pub pacing_multiple_max: u32,
    /// GPU graphics clock (MHz) just before the run.
    pub gpu_clock_start_mhz: Option<u32>,
    /// GPU graphics clock (MHz) just after the run.
    pub gpu_clock_end_mhz: Option<u32>,
    /// GPU performance state number just before the run.
    pub gpu_pstate_start: Option<u8>,
    /// GPU performance state number just after the run.
    pub gpu_pstate_end: Option<u8>,
    /// Mean GPU load (percent) of other processes during the run.
    pub other_gpu_util_mean: Option<f64>,
    /// Maximum GPU load (percent) of other processes during the run.
    pub other_gpu_util_max: Option<f64>,
    /// Priority class of this process.
    pub priority_class: Option<String>,
    /// The run broke the fixed disturbance rule of `bench::disturb`.
    pub disturbed: bool,
    /// Why the run was flagged (empty when it was not).
    pub disturbed_reason: String,
    /// Milliseconds between the last completed frame of the previous block and the first warm-up
    /// frame; `None` for the first block of a command.
    pub idle_before_warmup_ms: Option<f64>,
    /// Bits of object 0's local time and morph `t` at the first timed frame.
    pub script_phase: Option<(Option<u64>, u32)>,
    /// Highest graphics clock (MHz) the monitor saw in the command up to the end of this run.
    pub gpu_clock_command_max_mhz: Option<u32>,
    /// Frames the warm-up used before the first timed run (same for every run of a call).
    pub warmup_frames_used: u32,
    /// Seconds the warm-up took.
    pub warmup_seconds: f64,
    /// True when the warm-up ended stable, false when it hit its time limit.
    pub warmup_stable: bool,
    /// `stable`, `frame time unstable`, `clock low` or `monitor not ready`.
    pub warmup_ended_by: String,
    /// False when no fresh clock sample existed during the warm-up.
    pub warmup_clock_known: bool,
    /// The last two window GPU frame p50 values (ms) of the warm-up.
    pub warmup_last_p50_ms: Vec<f64>,
    /// GPU time per profiler stage label, ms.
    pub stages_ms: Vec<(String, Dist)>,
    /// Frames that have GPU timings.
    pub gpu_timed_frames: u32,
    /// Frames the profiler could not time.
    pub profiler_dropped: u64,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period_ns: f64,
    /// Every completion interval, ms.
    pub raw_completion_ms: Vec<f32>,
    /// Every GPU frame time, ms.
    pub raw_gpu_frame_ms: Vec<f32>,
    /// Every CPU frame-thread time, ms.
    pub raw_cpu_frame_ms: Vec<f32>,
}

/// Per-frame hook of a timed loop: receives the engine and the frame index within the run.
pub type Drive<'a> = &'a mut dyn FnMut(&mut Engine, u32) -> Result<(), EngineError>;

fn ms(a: Instant, b: Instant) -> f64 {
    b.saturating_duration_since(a).as_secs_f64() * 1e3
}

fn harvest(engine: &mut Engine, out: &mut Vec<FrameTiming>, block: bool) {
    let (kernel, ctx) = engine.kernel_and_ctx();
    if block {
        out.extend(kernel.profiler().drain(ctx));
    } else {
        out.extend(kernel.profiler().harvest(ctx));
    }
}

fn wait_idle(engine: &Engine) -> Result<(), EngineError> {
    engine
        .ctx()
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| EngineError::Job(format!("device poll failed: {e}")))?;
    if let Some(m) = engine.ctx().take_device_error() {
        return Err(EngineError::Gpu(pck_gpu::GpuError::InvalidInput(m)));
    }
    Ok(())
}

/// One paced frame; returns `(step ms, render ms, cadence sleep ms)`. The cadence wait comes
/// first and is not CPU frame-thread time.
fn one_frame(
    engine: &mut Engine,
    pacer: &mut FramePacer,
    cadence: &mut Cadence,
    opts: &TimingOptions,
    drive: Drive<'_>,
    f: u32,
    id: u64,
) -> Result<(f64, f64, f64), EngineError> {
    let w0 = Instant::now();
    cadence.wait();
    let t0 = Instant::now();
    drive(engine, f)?;
    engine.step(opts.dt)?;
    let t1 = Instant::now();
    pacer.wait_for_slot(engine.ctx())?;
    let t2 = Instant::now();
    engine.render()?;
    let t3 = Instant::now();
    if let Some(index) = engine.last_submission().cloned() {
        pacer.submitted(engine.ctx(), id, index);
    }
    Ok((ms(t0, t1), ms(t2, t3), ms(w0, t0)))
}

/// Warms up, then times `opts.runs` runs of paced frames.
///
/// # Errors
/// Any step, render or device error aborts the measurement.
pub fn time_runs(
    engine: &mut Engine,
    opts: &TimingOptions,
    drive: Drive<'_>,
) -> Result<Vec<RunTiming>, EngineError> {
    let monitor = LoadMonitor::start();
    monitor.wait_ready(Duration::from_secs(5));
    time_runs_with(engine, opts, &monitor, drive)
}

/// [`time_runs`] with a caller-owned monitor, created once per benchmark command (before the
/// first engine is built) so no call waits for monitor start-up. The monitor also carries the
/// instant the GPU last finished work, from which `idle before warm-up` is measured.
///
/// # Errors
/// Any step, render or device error aborts the measurement.
pub fn time_runs_with(
    engine: &mut Engine,
    opts: &TimingOptions,
    monitor: &LoadMonitor,
    drive: Drive<'_>,
) -> Result<Vec<RunTiming>, EngineError> {
    // Started first so its start-up (about a second) overlaps the warm-up, not the idle gap.
    {
        let (kernel, ctx) = engine.kernel_and_ctx();
        kernel.set_profiler_ring(ctx, RING_SLOTS);
    }
    let mut pacer = FramePacer::new(opts.max_outstanding);
    let mut cadence = Cadence::new(opts.max_fps.unwrap_or(engine.scene().render.max_fps));
    let interval_ms = cadence.interval().map_or(0.0, |d| d.as_secs_f64() * 1e3);
    let mut next_id = 0u64;
    if !opts.stabilize_warmup {
        // Fixed protocol: the monitor is ready before the first block, so no idle gap follows.
        monitor.wait_ready(Duration::from_secs(5));
    }
    let cycle = opts.cycle_frames.max(1);
    let mut runs = Vec::new();
    let mut warm: Option<Warmup> = None;
    let mut state_start = GpuState::default();
    for i in 0..opts.runs {
        // Every run starts from the exact spawn state of every script (CPU-side, short); its
        // duration is added to the idle gap since the previous block.
        let gap = monitor.idle_since_gpu_done_ms();
        let t_restart = Instant::now();
        engine.restart_scripts()?;
        let idle_before_warmup_ms = gap.map(|g| g + ms(t_restart, Instant::now()));
        if !opts.stabilize_warmup || i == 0 {
            warm = Some(warm_up(
                engine,
                &mut pacer,
                &mut cadence,
                monitor,
                opts,
                drive,
                &mut next_id,
            )?);
            pacer.drain(engine.ctx())?;
            wait_idle(engine)?;
            if opts.stabilize_warmup {
                monitor.wait_ready(Duration::from_secs(5));
            }
        }
        let Some(warm) = warm.as_ref() else {
            return Err(EngineError::Config("warm-up did not run".into()));
        };
        wait_idle(engine)?;
        pacer.clear_completed();
        engine.kernel_mut().profiler().set_active(true);
        let dropped0 = engine.kernel_mut().profiler().dropped();
        let first_id = next_id;
        let (mut cpu_step, mut cpu_render, mut sleep) = (Vec::new(), Vec::new(), Vec::new());
        let mut multiples: Vec<u32> = Vec::new();
        let mut timings: Vec<FrameTiming> = Vec::new();
        // The run's start state is the monitor's newest sample at the first timed frame (no
        // process is started between the warm-up and that frame).
        state_start = monitor.latest_state(STATE_MAX_AGE).unwrap_or(state_start);
        let script_phase = engine.runtime().states().next().map(|(id, st)| {
            (
                engine.runtime().local_time(id).map(f64::to_bits),
                st.morph_t.to_bits(),
            )
        });
        let start = Instant::now();
        let mut f = 0u32;
        while !(f >= opts.min_frames
            && start.elapsed().as_secs_f64() >= opts.min_seconds
            && f.is_multiple_of(cycle))
        {
            let (s, r, z) = one_frame(engine, &mut pacer, &mut cadence, opts, drive, f, next_id)?;
            next_id += 1;
            cpu_step.push(s);
            cpu_render.push(r);
            sleep.push(z);
            multiples.push(cadence.multiple());
            f += 1;
            if f.is_multiple_of(HARVEST_EVERY) {
                harvest(engine, &mut timings, false);
            }
        }
        pacer.drain(engine.ctx())?;
        wait_idle(engine)?;
        let end = Instant::now();
        monitor.mark_gpu_done(end);
        let state_end = monitor.latest_state(STATE_MAX_AGE).unwrap_or_default();
        let machine = MachineState {
            start: state_start,
            end: state_end,
            load: monitor.window(start, end),
            max_clock: monitor.max_clock_seen(),
            priority: monitor.priority(),
        };
        state_start = state_end;
        harvest(engine, &mut timings, true);
        let dropped = engine.kernel_mut().profiler().dropped() - dropped0;
        engine.kernel_mut().profiler().set_active(false);
        let mut run = summarize(
            engine,
            &pacer,
            Collected {
                first_id,
                frames: f,
                wall: ms(start, end) / 1e3,
                cpu_step,
                cpu_render,
                sleep,
                interval_ms,
                multiples,
                timings,
                dropped,
                machine,
            },
        )?;
        run.idle_before_warmup_ms = idle_before_warmup_ms;
        run.script_phase = script_phase;
        run.warmup_frames_used = warm.frames;
        run.warmup_seconds = warm.seconds;
        run.warmup_stable = warm.stable;
        run.warmup_ended_by.clone_from(&warm.ended_by);
        run.warmup_clock_known = warm.clock_known;
        run.warmup_last_p50_ms.clone_from(&warm.last_p50_ms);
        if i == 0 && !warm.stable {
            run.disturbed = true;
            if !run.disturbed_reason.is_empty() {
                run.disturbed_reason.push_str("; ");
            }
            run.disturbed_reason.push_str(&format!(
                "the warm-up hit its time limit ({})",
                warm.ended_by
            ));
        }
        runs.push(run);
    }
    monitor.mark_gpu_done(Instant::now());
    Ok(runs)
}

/// GPU state around a run and the other-process load during it.
struct MachineState {
    start: GpuState,
    end: GpuState,
    load: Option<(f64, f64)>,
    max_clock: Option<u32>,
    priority: Option<String>,
}

struct Collected {
    first_id: u64,
    frames: u32,
    wall: f64,
    cpu_step: Vec<f64>,
    cpu_render: Vec<f64>,
    sleep: Vec<f64>,
    interval_ms: f64,
    multiples: Vec<u32>,
    timings: Vec<FrameTiming>,
    dropped: u64,
    machine: MachineState,
}

fn summarize(engine: &Engine, pacer: &FramePacer, c: Collected) -> Result<RunTiming, EngineError> {
    let last_id = c.first_id + u64::from(c.frames);
    let mut seen = std::collections::BTreeSet::new();
    let mut done: Vec<Instant> = pacer
        .completed()
        .iter()
        .filter(|(id, _)| (c.first_id..last_id).contains(id) && seen.insert(*id))
        .map(|(_, at)| *at)
        .collect();
    if done.len() != c.frames as usize {
        return Err(EngineError::Job(format!(
            "pacer recorded {} completions for {} frames",
            done.len(),
            c.frames
        )));
    }
    done.sort();
    let intervals: Vec<f64> = done.windows(2).map(|w| ms(w[0], w[1])).collect();
    let cpu: Vec<f64> = c
        .cpu_step
        .iter()
        .zip(&c.cpu_render)
        .map(|(a, b)| a + b)
        .collect();
    let gpu: Vec<f64> = c.timings.iter().map(|t| t.gpu_ms).collect();
    let raster: Vec<f64> = c.timings.iter().map(|t| t.raster_ms).collect();
    let mut labels: Vec<String> = Vec::new();
    for t in &c.timings {
        for (l, _) in &t.spans {
            if !labels.contains(l) {
                labels.push(l.clone());
            }
        }
    }
    let stages_ms = labels
        .into_iter()
        .map(|l| {
            let per: Vec<f64> = c
                .timings
                .iter()
                .map(|t| {
                    t.spans
                        .iter()
                        .filter(|(n, _)| *n == l)
                        .map(|(_, v)| v)
                        .sum()
                })
                .collect();
            (l, Dist::from_samples(&per))
        })
        .collect();
    let to32 = |v: &[f64]| v.iter().map(|x| *x as f32).collect::<Vec<f32>>();
    Ok(RunTiming {
        frames: c.frames,
        wall_seconds: c.wall,
        fps: if c.wall > 0.0 {
            f64::from(c.frames) / c.wall
        } else {
            0.0
        },
        completion_ms: Dist::from_samples(&intervals),
        gpu_frame_ms: Dist::from_samples(&gpu),
        gpu_raster_ms: Dist::from_samples(&raster),
        cpu_frame_ms: Dist::from_samples(&cpu),
        cpu_step_ms: Dist::from_samples(&c.cpu_step),
        cpu_render_ms: Dist::from_samples(&c.cpu_render),
        pacing_interval_ms: c.interval_ms,
        paced_sleep_ms: Dist::from_samples(&c.sleep),
        pacing_multiple_p50: {
            let mut m = c.multiples.clone();
            m.sort_unstable();
            m.get(m.len().div_ceil(2).saturating_sub(1))
                .copied()
                .unwrap_or(0)
        },
        pacing_multiple_max: c.multiples.iter().copied().max().unwrap_or(0),
        stages_ms,
        gpu_timed_frames: u32::try_from(c.timings.len()).unwrap_or(u32::MAX),
        profiler_dropped: c.dropped,
        idle_before_warmup_ms: None,
        script_phase: None,
        gpu_clock_command_max_mhz: c.machine.max_clock,
        warmup_frames_used: 0,
        warmup_seconds: 0.0,
        warmup_stable: true,
        warmup_ended_by: String::new(),
        warmup_clock_known: false,
        warmup_last_p50_ms: Vec::new(),
        gpu_clock_start_mhz: c.machine.start.graphics_mhz,
        gpu_clock_end_mhz: c.machine.end.graphics_mhz,
        gpu_pstate_start: c.machine.start.pstate,
        gpu_pstate_end: c.machine.end.pstate,
        other_gpu_util_mean: c.machine.load.map(|l| l.0),
        other_gpu_util_max: c.machine.load.map(|l| l.1),
        priority_class: c.machine.priority.clone(),
        disturbed: judge(
            c.machine.start,
            c.machine.end,
            c.machine.load.map(|l| l.0),
            c.machine.max_clock,
        )
        .0,
        disturbed_reason: judge(
            c.machine.start,
            c.machine.end,
            c.machine.load.map(|l| l.0),
            c.machine.max_clock,
        )
        .1,
        timestamp_period_ns: f64::from(engine.ctx().queue.get_timestamp_period()),
        raw_completion_ms: to32(&intervals),
        raw_gpu_frame_ms: to32(&gpu),
        raw_cpu_frame_ms: to32(&cpu),
    })
}
