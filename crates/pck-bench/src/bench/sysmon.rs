//! Resource sampling for the benches: process working set, per-CPU utilisation and adapter
//! dedicated memory (through `nvidia-smi`, when present).

use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use sysinfo::{get_current_pid, ProcessesToUpdate, System};

use pck_engine::error::EngineError;

/// Period of the CPU and working-set sampler.
const PERIOD: Duration = Duration::from_millis(20);
/// Period of the GPU memory sampler.
const GPU_PERIOD: Duration = Duration::from_millis(200);

/// Peaks seen between `Monitor::start` and `Monitor::stop`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Peaks {
    /// Highest working set of this process in bytes.
    pub peak_working_set_bytes: u64,
    /// CPU time (user + kernel) this process consumed between the first and last sample, in
    /// milliseconds.
    pub process_cpu_ms: u64,
    /// Highest utilisation (percent, 0..=100) seen per logical CPU.
    pub cpu_peak_percent: Vec<f32>,
    /// Samples taken by the CPU sampler.
    pub samples: u64,
    /// GPU dedicated memory in use at the first sample (MiB); `None` without `nvidia-smi`.
    pub gpu_idle_mib: Option<u64>,
    /// Highest GPU dedicated memory in use (MiB); `None` without `nvidia-smi`.
    pub gpu_peak_mib: Option<u64>,
}

impl Peaks {
    /// Logical CPUs whose peak utilisation reached `percent`.
    pub fn cpus_at_least(&self, percent: f32) -> usize {
        self.cpu_peak_percent
            .iter()
            .filter(|&&p| p >= percent)
            .count()
    }

    /// Peak working set in GiB.
    pub fn peak_working_set_gib(&self) -> f64 {
        self.peak_working_set_bytes as f64 / (1u64 << 30) as f64
    }

    /// GPU dedicated-memory peak minus the idle sample, in GiB, when both exist.
    pub fn gpu_delta_gib(&self) -> Option<f64> {
        let (idle, peak) = (self.gpu_idle_mib?, self.gpu_peak_mib?);
        Some(peak.saturating_sub(idle) as f64 / 1024.0)
    }
}

/// Dedicated GPU memory in use right now (MiB, first GPU), or `None` when `nvidia-smi` is
/// missing or its output cannot be parsed.
pub fn gpu_used_mib() -> Option<u64> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    text.lines().next()?.trim().parse::<u64>().ok()
}

fn join_err() -> EngineError {
    EngineError::Job("sampler thread panicked".into())
}

/// Samples the adapter's dedicated memory about every 200 ms. The first sample is taken
/// synchronously in [`GpuSampler::start`], so it is the idle value for anything started after.
pub struct GpuSampler {
    stop: Arc<AtomicBool>,
    idle: Option<u64>,
    handle: Option<JoinHandle<Option<u64>>>,
}

impl GpuSampler {
    /// Takes the idle sample and starts the sampler thread (none when `nvidia-smi` is missing).
    pub fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let idle = gpu_used_mib();
        let handle = idle.map(|first| {
            let flag = Arc::clone(&stop);
            std::thread::spawn(move || {
                let mut peak = first;
                while !flag.load(Ordering::Relaxed) {
                    std::thread::sleep(GPU_PERIOD);
                    if let Some(v) = gpu_used_mib() {
                        peak = peak.max(v);
                    }
                }
                if let Some(v) = gpu_used_mib() {
                    peak = peak.max(v);
                }
                Some(peak)
            })
        });
        Self { stop, idle, handle }
    }

    /// Stops and joins the thread; returns `(idle, peak)` in MiB, both `None` without the tool.
    pub fn stop(mut self) -> Result<(Option<u64>, Option<u64>), EngineError> {
        self.stop.store(true, Ordering::Relaxed);
        let peak = match self.handle.take() {
            Some(h) => h.join().map_err(|_| join_err())?,
            None => None,
        };
        Ok((self.idle, peak))
    }
}

impl Drop for GpuSampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// A sampler thread recording the process's peak working set and the per-CPU peak
/// utilisation every 20 ms, plus optionally the GPU dedicated memory.
pub struct Monitor {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<Peaks>>,
    gpu: Option<GpuSampler>,
}

fn sample(
    sys: &mut System,
    pid: Option<sysinfo::Pid>,
    peaks: &mut Peaks,
    first_cpu: &mut Option<u64>,
) {
    sys.refresh_cpu_usage();
    if let Some(pid) = pid {
        sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
        if let Some(p) = sys.process(pid) {
            peaks.peak_working_set_bytes = peaks.peak_working_set_bytes.max(p.memory());
            let total = p.accumulated_cpu_time();
            let base = *first_cpu.get_or_insert(total);
            peaks.process_cpu_ms = total.saturating_sub(base);
        }
    }
    let cpus = sys.cpus();
    if peaks.cpu_peak_percent.len() < cpus.len() {
        peaks.cpu_peak_percent.resize(cpus.len(), 0.0);
    }
    for (peak, cpu) in peaks.cpu_peak_percent.iter_mut().zip(cpus) {
        *peak = peak.max(cpu.cpu_usage());
    }
    peaks.samples += 1;
}

impl Monitor {
    /// Starts sampling; `with_gpu` also runs a [`GpuSampler`].
    pub fn start(with_gpu: bool) -> Self {
        let gpu = with_gpu.then(GpuSampler::start);
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            let mut sys = System::new();
            let pid = get_current_pid().ok();
            let mut peaks = Peaks::default();
            let mut first_cpu = None;
            // The first CPU refresh only establishes the baseline.
            sample(&mut sys, pid, &mut peaks, &mut first_cpu);
            while !flag.load(Ordering::Relaxed) {
                std::thread::sleep(PERIOD);
                sample(&mut sys, pid, &mut peaks, &mut first_cpu);
            }
            sample(&mut sys, pid, &mut peaks, &mut first_cpu);
            peaks
        });
        Self {
            stop,
            handle: Some(handle),
            gpu,
        }
    }

    /// Stops sampling, joins the threads and returns the peaks.
    ///
    /// # Errors
    /// [`EngineError::Job`] when a sampler thread panicked.
    pub fn stop(mut self) -> Result<Peaks, EngineError> {
        self.stop.store(true, Ordering::Relaxed);
        let mut peaks = match self.handle.take() {
            Some(h) => h.join().map_err(|_| join_err())?,
            None => Peaks::default(),
        };
        if let Some(g) = self.gpu.take() {
            let (idle, peak) = g.stop()?;
            peaks.gpu_idle_mib = idle;
            peaks.gpu_peak_mib = peak;
        }
        Ok(peaks)
    }
}

impl Drop for Monitor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
