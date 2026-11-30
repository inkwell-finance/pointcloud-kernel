//! Making machine disturbance visible: GPU clock and performance state around each timed run,
//! GPU load from other processes during it, this process's priority class, and the fixed rule
//! that flags a run as disturbed. A disturbed run is flagged, never dropped or repeated.
//!
//! Sources (no extra dependency): `nvidia-smi` for clocks and performance state; one
//! long-lived PowerShell process reading the Windows `GPU Engine` counters, per process, for
//! other processes' 3D/compute load and `Process.PriorityClass` for ours. A source that is not
//! available yields `None`, never a made-up value.

use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::suite::{Row, SuiteReport};
use crate::timing::RunTiming;

/// A run is disturbed when other processes used more than this share of the GPU (percent,
/// mean over the run) ...
pub const OTHER_UTIL_LIMIT: f64 = 10.0;
/// ... or when the graphics clock at run start was below this fraction of its value at run end.
pub const CLOCK_RATIO_LIMIT: f64 = 0.5;

/// ... or when the lower of its start and end clocks is below this fraction of the highest
/// clock the monitor has seen in the command (information only; nothing is dropped).
pub const CLOCK_COMMAND_LIMIT: f64 = 0.9;

/// Graphics clock and performance state of the first GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuState {
    /// Graphics clock in MHz.
    pub graphics_mhz: Option<u32>,
    /// Performance state number (`P0` is 0).
    pub pstate: Option<u8>,
    /// Highest graphics clock the GPU supports in MHz.
    pub max_graphics_mhz: Option<u32>,
}

/// Reads the GPU state now (about 50 to 100 ms); both fields `None` without `nvidia-smi`.
pub fn gpu_state() -> GpuState {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=clocks.gr,pstate,clocks.max.gr",
            "--format=csv,noheader,nounits",
        ])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    let Ok(out) = out else {
        return GpuState::default();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().next() else {
        return GpuState::default();
    };
    parse_state(line)
}

/// Parses `clocks.gr, pstate, clocks.max.gr` (as printed by `nvidia-smi` csv output).
fn parse_state(line: &str) -> GpuState {
    let mut parts = line.split(',');
    GpuState {
        graphics_mhz: parts.next().and_then(|s| s.trim().parse().ok()),
        pstate: parts
            .next()
            .and_then(|s| s.trim().strip_prefix('P'))
            .and_then(|s| s.parse().ok()),
        max_graphics_mhz: parts.next().and_then(|s| s.trim().parse().ok()),
    }
}

#[derive(Default)]
struct Shared {
    ticks: Vec<(Instant, f64)>,
    states: Vec<(Instant, GpuState)>,
    priority: Option<String>,
}

/// Samples other processes' GPU load once per second for the lifetime of the monitor.
pub struct LoadMonitor {
    child: Option<Child>,
    shared: Arc<Mutex<Shared>>,
    reader: Option<JoinHandle<()>>,
    gpu_done: Mutex<Option<Instant>>,
}

fn script(pid: u32) -> String {
    format!(
        "$p={pid}; 'PRIO ' + (Get-Process -Id $p).PriorityClass; \
         Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -Continuous -SampleInterval 1 | \
         ForEach-Object {{ $t=0.0; foreach($s in $_.CounterSamples) {{ \
         if($s.InstanceName -match '^pid_(\\d+)_.*engtype_(3D|Compute)' -and [int]$matches[1] -ne $p) \
         {{ $t+=$s.CookedValue }} }}; \
         $g=''; try {{ $g = (& nvidia-smi --query-gpu=clocks.gr,pstate,clocks.max.gr --format=csv,noheader,nounits 2>$null | Select-Object -First 1) }} catch {{ }}; \
         'STATE ' + $g; 'TICK ' + $t.ToString([cultureinfo]::InvariantCulture) }}"
    )
}

impl LoadMonitor {
    /// Starts the PowerShell sampler; without PowerShell or the counters the monitor stays
    /// empty and every query returns `None`.
    pub fn start() -> Self {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let child = Command::new("powershell")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                &script(std::process::id()),
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok();
        let mut monitor = Self {
            child,
            shared: Arc::clone(&shared),
            reader: None,
            gpu_done: Mutex::new(None),
        };
        let stdout = monitor.child.as_mut().and_then(|c| c.stdout.take());
        monitor.reader = stdout.map(|out| {
            std::thread::spawn(move || {
                for line in BufReader::new(out).lines().map_while(Result::ok) {
                    let mut g = shared.lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(p) = line.strip_prefix("PRIO ") {
                        g.priority = Some(p.trim().to_owned());
                    } else if let Some(v) = line.strip_prefix("STATE ") {
                        let st = parse_state(v);
                        if st.graphics_mhz.is_some() {
                            g.states.push((Instant::now(), st));
                        }
                    } else if let Some(v) = line.strip_prefix("TICK ") {
                        if let Ok(v) = v.trim().parse::<f64>() {
                            g.ticks.push((Instant::now(), v.clamp(0.0, 100.0)));
                        }
                    }
                }
            })
        });
        monitor
    }

    /// True when the sampler has produced a load sample, or does not exist.
    pub fn is_ready(&self) -> bool {
        self.child.is_none()
            || !self
                .shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .ticks
                .is_empty()
    }

    /// The newest GPU state sample taken within `max_age`; never starts a process.
    pub fn latest_state(&self, max_age: Duration) -> Option<GpuState> {
        let g = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        g.states
            .last()
            .filter(|(t, _)| t.elapsed() <= max_age)
            .map(|(_, s)| *s)
    }

    /// Waits up to `timeout` for the first load sample (a no-op without the sampler).
    pub fn wait_ready(&self, timeout: Duration) {
        if self.child.is_none() {
            return;
        }
        let end = Instant::now() + timeout;
        while Instant::now() < end {
            let ready = !self
                .shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .ticks
                .is_empty();
            if ready {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Mean and maximum other-process GPU load (percent) of the samples inside `[from, to]`.
    pub fn window(&self, from: Instant, to: Instant) -> Option<(f64, f64)> {
        let g = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        let v: Vec<f64> = g
            .ticks
            .iter()
            .filter(|(t, _)| *t >= from && *t <= to)
            .map(|(_, v)| *v)
            .collect();
        if v.is_empty() {
            return None;
        }
        Some((
            v.iter().sum::<f64>() / v.len() as f64,
            v.iter().copied().fold(0.0, f64::max),
        ))
    }

    /// This process's priority class as reported by the OS.
    pub fn priority(&self) -> Option<String> {
        self.shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .priority
            .clone()
    }

    /// Highest graphics clock (MHz) the sampler has observed so far.
    pub fn max_clock_seen(&self) -> Option<u32> {
        self.shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .states
            .iter()
            .filter_map(|(_, s)| s.graphics_mhz)
            .max()
    }

    /// Records the instant the GPU last finished a block of frames.
    pub fn mark_gpu_done(&self, at: Instant) {
        *self.gpu_done.lock().unwrap_or_else(PoisonError::into_inner) = Some(at);
    }

    /// Milliseconds since [`LoadMonitor::mark_gpu_done`]; `None` before the first block.
    pub fn idle_since_gpu_done_ms(&self) -> Option<f64> {
        self.gpu_done
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .map(|t| t.elapsed().as_secs_f64() * 1e3)
    }

    /// Stops the sampler.
    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Some(r) = self.reader.take() {
            let _ = r.join();
        }
    }
}

impl Drop for LoadMonitor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The fixed disturbance rule: other-process GPU load mean above [`OTHER_UTIL_LIMIT`] percent,
/// or the start graphics clock below [`CLOCK_RATIO_LIMIT`] of the end clock. Returns the flag
/// and the reasons (empty when undisturbed).
pub fn judge(
    start: GpuState,
    end: GpuState,
    other_mean: Option<f64>,
    command_max: Option<u32>,
) -> (bool, String) {
    let mut reasons = Vec::new();
    if let Some(m) = other_mean.filter(|m| *m > OTHER_UTIL_LIMIT) {
        reasons.push(format!("other processes used {m:.1} % of the GPU"));
    }
    if let (Some(a), Some(b)) = (start.graphics_mhz, end.graphics_mhz) {
        if f64::from(a) < CLOCK_RATIO_LIMIT * f64::from(b) {
            reasons.push(format!("graphics clock {a} MHz at start, {b} MHz at end"));
        }
    }
    let lowest = [start.graphics_mhz, end.graphics_mhz]
        .into_iter()
        .flatten()
        .min();
    if let (Some(m), Some(lo)) = (command_max, lowest) {
        if f64::from(lo) < CLOCK_COMMAND_LIMIT * f64::from(m) {
            reasons.push(format!(
                "lowest graphics clock of the run {lo} MHz, command maximum {m} MHz"
            ));
        }
    }
    (!reasons.is_empty(), reasons.join("; "))
}

/// `(minimum, median, maximum)` over runs of `pick`.
pub fn run_stat(runs: &[RunTiming], pick: fn(&RunTiming) -> f64) -> (f64, f64, f64) {
    let mut v: Vec<f64> = runs.iter().map(pick).collect();
    v.sort_by(f64::total_cmp);
    (
        v.first().copied().unwrap_or(0.0),
        v.get(v.len() / 2).copied().unwrap_or(0.0),
        v.last().copied().unwrap_or(0.0),
    )
}

/// Information rows that show the spread over runs next to a gated worst-run number: fps,
/// completion p50 and p99, GPU frame p50 and `J`, each as minimum, median and maximum.
pub fn spread_rows(report: &mut SuiteReport, case: &str, runs: &[RunTiming]) {
    let j = |r: &RunTiming| {
        if r.completion_ms.p50 > 0.0 {
            r.completion_ms.p99 / r.completion_ms.p50
        } else {
            f64::INFINITY
        }
    };
    let stats: [(&str, (f64, f64, f64)); 8] = [
        ("fps", run_stat(runs, |r| r.fps)),
        ("completion p50 ms", run_stat(runs, |r| r.completion_ms.p50)),
        ("completion p99 ms", run_stat(runs, |r| r.completion_ms.p99)),
        ("GPU frame p50 ms", run_stat(runs, |r| r.gpu_frame_ms.p50)),
        ("GPU frame p99 ms", run_stat(runs, |r| r.gpu_frame_ms.p99)),
        ("CPU frame p50 ms", run_stat(runs, |r| r.cpu_frame_ms.p50)),
        ("CPU frame p99 ms", run_stat(runs, |r| r.cpu_frame_ms.p99)),
        ("J", run_stat(runs, j)),
    ];
    for (name, (min, median, max)) in stats {
        report.push(Row::info(case, &format!("{name} over runs: min"), min));
        report.push(Row::info(
            case,
            &format!("{name} over runs: median"),
            median,
        ));
        report.push(Row::info(case, &format!("{name} over runs: max"), max));
    }
}

/// Note every report carries about its information rows.
pub const INFO_NOTE: &str = "information rows are measurements of this run on this machine, published as min/median/max over runs; they are not thresholds";

/// Robust-only rows of a block (fps, completion p50, GPU frame p50), each as min/median/max
/// over the runs. Tail percentiles of the block stay in the raw JSON only.
pub fn robust_rows(report: &mut SuiteReport, case: &str, runs: &[RunTiming]) {
    let stats: [(&str, (f64, f64, f64)); 3] = [
        ("fps", run_stat(runs, |r| r.fps)),
        ("completion p50 ms", run_stat(runs, |r| r.completion_ms.p50)),
        ("GPU frame p50 ms", run_stat(runs, |r| r.gpu_frame_ms.p50)),
    ];
    for (name, (min, median, max)) in stats {
        report.push(Row::info(
            case,
            &format!("{name} over {} runs: min", runs.len()),
            min,
        ));
        report.push(Row::info(
            case,
            &format!("{name} over {} runs: median", runs.len()),
            median,
        ));
        report.push(Row::info(
            case,
            &format!("{name} over {} runs: max", runs.len()),
            max,
        ));
    }
}

/// The adaptive-cadence rule as a note, with every number taken from the `pace` constants.
pub fn cadence_note() -> String {
    use pck_engine::pace::{CALM_FRACTION, CALM_FRAMES, CALM_QUOTA, LATE_FRAMES, MAX_CALM_WINDOWS};
    format!(
        "the cadence is adaptive: its grid interval is a whole multiple of the base interval; it moves to the next slower multiple when {LATE_FRAMES} of the last 24 frames were late, and back after a {CALM_FRAMES}-frame window in which at least {:.0}% of the frames fit {:.0}% of the faster interval (the windows required double, up to {MAX_CALM_WINDOWS}, when the faster interval fails right away); it is settled during warm-up and not reset between runs. `frames later than their grid point` is the fraction of completion intervals longer than 1.25 effective intervals",
        CALM_QUOTA * 100.0,
        CALM_FRACTION * 100.0
    )
}

/// True when the priority class name is below Normal.
fn below_normal(priority: &str) -> bool {
    let p = priority.to_ascii_lowercase();
    p == "idle" || p == "belownormal"
}

/// Per-run machine-state rows and the `runs disturbed` count; a note carries the rule and the
/// priority class. Disturbed runs stay in every gated number.
pub fn disturbance_rows(report: &mut SuiteReport, case: &str, runs: &[RunTiming]) {
    for (i, r) in runs.iter().enumerate() {
        let c = format!("{case} run {}", i + 1);
        let opt = |v: Option<f64>| v.unwrap_or(f64::NAN);
        report.push(Row::info(
            &c,
            "GPU graphics clock at start MHz",
            opt(r.gpu_clock_start_mhz.map(f64::from)),
        ));
        report.push(Row::info(
            &c,
            "GPU graphics clock at end MHz",
            opt(r.gpu_clock_end_mhz.map(f64::from)),
        ));
        report.push(Row::info(
            &c,
            "GPU performance state at start",
            opt(r.gpu_pstate_start.map(f64::from)),
        ));
        report.push(Row::info(
            &c,
            "GPU performance state at end",
            opt(r.gpu_pstate_end.map(f64::from)),
        ));
        report.push(Row::info(
            &c,
            "other-process GPU load mean %",
            opt(r.other_gpu_util_mean),
        ));
        report.push(Row::info(
            &c,
            "other-process GPU load max %",
            opt(r.other_gpu_util_max),
        ));
        if let (Some(e), Some(m)) = (r.gpu_clock_end_mhz, r.gpu_clock_command_max_mhz) {
            report.push(Row::info(
                &c,
                "graphics clock at end / command maximum",
                f64::from(e) / f64::from(m),
            ));
        }
        report.push(Row::info(
            &c,
            "disturbed (1 = yes)",
            f64::from(u8::from(r.disturbed)),
        ));
        if r.disturbed {
            report
                .notes
                .push(format!("{c} disturbed: {}", r.disturbed_reason));
        }
    }
    if let Some(r) = runs.first() {
        report.push(Row::info(
            case,
            "idle before warm-up ms",
            r.idle_before_warmup_ms.unwrap_or(f64::NAN),
        ));
        report.push(Row::info(
            case,
            "warm-up frames used",
            f64::from(r.warmup_frames_used),
        ));
        report.push(Row::info(case, "warm-up seconds", r.warmup_seconds));
        report.push(Row::info(
            case,
            "warm-up ended by (1 = stable, 0 = time limit)",
            f64::from(u8::from(r.warmup_stable)),
        ));
        report.push(Row::info(
            case,
            "warm-up clock condition known (1 = yes)",
            f64::from(u8::from(r.warmup_clock_known)),
        ));
        report.notes.push(format!(
            "warm-up ended by: {}; clock {}; last two window GPU frame p50 (ms): {:?}",
            r.warmup_ended_by,
            if r.warmup_clock_known {
                "known"
            } else {
                "unknown (frame time alone decided)"
            },
            r.warmup_last_p50_ms
        ));
        report.notes.push(format!(
            "warm-up: the frozen protocol uses exactly the requested warm-up frames (240) of the timed workload; the stabilising warm-up below is exploratory and only runs when explicitly requested. Rule of the exploratory warm-up: at least the requested warm-up frames (240 by default), then the same workload at the same pacing as the timed runs until the GPU frame p50 of two consecutive 120-frame windows agrees within 3 % and, where readable, the graphics clock (from the background monitor's once-per-second sample, never a process started in the loop; no fresh sample means unknown and frame time alone decides) is at least 0.9 of the maximum seen or reported, bounded by 10 s of frame time; this warm-up is longer than the 240-frame minimum ({} frames, {:.2} s here); if the 10 s limit ends it, run 1 is flagged disturbed",
            r.warmup_frames_used, r.warmup_seconds
        ));
    }
    let low = runs
        .first()
        .and_then(|r| r.priority_class.as_deref())
        .is_some_and(below_normal);
    report.push(Row::info(
        case,
        "process priority class below normal (1 = yes)",
        f64::from(u8::from(low)),
    ));
    if low {
        report.notes.push("process priority class below normal: completion-interval rows (fps, J, late frames, CPU frame share) measure the scheduler of a deprioritised process, not the product default (High)".into());
    }
    let n = runs.iter().filter(|r| r.disturbed).count();
    report.push(Row::info(case, "runs disturbed", n as f64));
    let priority = runs
        .first()
        .and_then(|r| r.priority_class.clone())
        .unwrap_or_else(|| "unknown".into());
    report.notes.push(format!(
        "process priority class: {priority}. \"Not flagged\" is not a claim of an idle GPU: it only means the sampled counters stayed under the fixed limits (samples are one per second and may be missing). A run is flagged disturbed (information only) when other processes' mean GPU load exceeds {OTHER_UTIL_LIMIT} %, its start graphics clock is below {CLOCK_RATIO_LIMIT} of its end clock, or the lower of its start and end clocks is below {CLOCK_COMMAND_LIMIT} of the highest clock seen in the command; flagged runs stay in every gated (worst-run) number and are never dropped or repeated"
    ));
}
