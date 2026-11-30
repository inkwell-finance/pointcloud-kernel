//! Warm-up of a timed measurement: same workload and pacing as the timed runs, continued until
//! the GPU is in a stable working state. Nothing in the loop starts a process or blocks on
//! anything but the frame pacing: the clock comes from the background monitor's latest sample.

use std::time::{Duration, Instant};

use pck_gpu::profiler::FrameTiming;

use super::{harvest, one_frame, Dist, Drive, TimingOptions, HARVEST_EVERY};
use crate::disturb::LoadMonitor;
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::pace::{Cadence, FramePacer};

/// How the warm-up ended.
pub(super) struct Warmup {
    pub(super) frames: u32,
    pub(super) seconds: f64,
    pub(super) stable: bool,
    /// `stable`, `frame time unstable` or `clock low`.
    pub(super) ended_by: String,
    /// False when no fresh clock sample was ever available (frame time alone decided).
    pub(super) clock_known: bool,
    /// The last two window GPU frame p50 values (ms), oldest first; empty without timestamps.
    pub(super) last_p50_ms: Vec<f64>,
}

/// Frames per warm-up stability window.
const WARMUP_WINDOW: u32 = 120;
/// Warm-up limit, measured on frame time (the loop contains nothing else).
const WARMUP_LIMIT: Duration = Duration::from_secs(10);
/// Longest the warm-up waits for the background monitor's first sample.
const MONITOR_WAIT: Duration = Duration::from_secs(6);
/// A clock sample older than this counts as no sample.
const CLOCK_MAX_AGE: Duration = Duration::from_millis(2500);

/// Warm-up: at least `opts.warmup_frames` frames of the timed workload at the timed pacing,
/// then more until the GPU frame p50 of two consecutive 120-frame windows agrees within 3 %
/// and the graphics clock, when a fresh monitor sample exists, is at least 0.9 of the maximum
/// seen or reported; bounded by 10 s. Without GPU timestamps only the clock condition applies.
pub(super) fn warm_up(
    engine: &mut Engine,
    pacer: &mut FramePacer,
    cadence: &mut Cadence,
    monitor: &LoadMonitor,
    opts: &TimingOptions,
    drive: Drive<'_>,
    next_id: &mut u64,
) -> Result<Warmup, EngineError> {
    if !opts.stabilize_warmup {
        // Frozen protocol: exactly `warmup_frames` frames of the timed workload and pacing.
        // `warmup_frames` is a whole number of cycles, so every run starts at script phase 0.
        let t0 = Instant::now();
        for f in 0..opts.warmup_frames {
            one_frame(engine, pacer, cadence, opts, drive, f, *next_id)?;
            *next_id += 1;
        }
        return Ok(Warmup {
            frames: opts.warmup_frames,
            seconds: t0.elapsed().as_secs_f64(),
            stable: true,
            ended_by: "fixed frames (frozen protocol)".into(),
            clock_known: false,
            last_p50_ms: Vec::new(),
        });
    }
    if opts.warmup_frames == 0 {
        return Ok(Warmup {
            frames: 0,
            seconds: 0.0,
            stable: true,
            ended_by: "stable".into(),
            clock_known: false,
            last_p50_ms: Vec::new(),
        });
    }
    engine.kernel_mut().profiler().set_active(true);
    let t0 = Instant::now();
    let mut frames = 0u32;
    let mut buf: Vec<FrameTiming> = Vec::new();
    let mut p50s: Vec<f64> = Vec::new();
    let mut max_clock = 0u32;
    let mut clock_known = false;
    let ended_by = loop {
        one_frame(engine, pacer, cadence, opts, drive, frames, *next_id)?;
        *next_id += 1;
        frames += 1;
        if frames.is_multiple_of(HARVEST_EVERY) {
            harvest(engine, &mut buf, false);
        }
        if !frames.is_multiple_of(WARMUP_WINDOW) {
            continue;
        }
        let window: Vec<f64> = buf.drain(..).map(|t| t.gpu_ms).collect();
        let have_gpu = !window.is_empty();
        if have_gpu {
            p50s.push(Dist::from_samples(&window).p50);
        }
        let state = monitor.latest_state(CLOCK_MAX_AGE);
        if let Some(s) = state {
            max_clock = max_clock
                .max(s.graphics_mhz.unwrap_or(0))
                .max(s.max_graphics_mhz.unwrap_or(0));
        }
        let clock = state.and_then(|s| s.graphics_mhz);
        clock_known |= clock.is_some();
        let clock_ok = clock.is_none_or(|c| f64::from(c) >= 0.9 * f64::from(max_clock));
        let gpu_ok = !have_gpu
            || match p50s.as_slice() {
                [.., a, b] => (a - b).abs() <= 0.03 * a.max(*b),
                _ => false,
            };
        let monitor_ok = monitor.is_ready() || t0.elapsed() > MONITOR_WAIT;
        if frames >= opts.warmup_frames && gpu_ok && clock_ok && monitor_ok {
            break "exploratory: stable";
        }
        if t0.elapsed() >= WARMUP_LIMIT {
            break if !gpu_ok {
                "exploratory: frame time unstable"
            } else if !clock_ok {
                "exploratory: clock low"
            } else {
                "exploratory: monitor not ready"
            };
        }
    };
    engine.kernel_mut().profiler().set_active(false);
    harvest(engine, &mut buf, true);
    let n = p50s.len().saturating_sub(2);
    Ok(Warmup {
        frames,
        seconds: t0.elapsed().as_secs_f64(),
        stable: ended_by == "exploratory: stable",
        ended_by: ended_by.into(),
        clock_known,
        last_p50_ms: p50s.split_off(n),
    })
}
