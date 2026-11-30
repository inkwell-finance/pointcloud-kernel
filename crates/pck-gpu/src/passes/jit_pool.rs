//! Bounded worker pool for asynchronous JIT shader compilation with epoch cancellation.

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};

use crate::error::GpuError;
use crate::passes::raster::{PreparedProgram, ProgramCompiler, RasterVariant};

/// One queued background JIT compilation job.
pub(crate) struct JitJob {
    pub epoch: u64,
    pub shape_hash: u64,
    pub wgsl_body: String,
    pub variants: Vec<RasterVariant>,
    pub compiler: ProgramCompiler,
}

/// Completed background JIT compilation result.
pub(crate) struct JitResult {
    pub epoch: u64,
    pub shape_hash: u64,
    pub wgsl_body: String,
    pub variants: Vec<RasterVariant>,
    pub outcome: Result<PreparedProgram, GpuError>,
}

#[derive(Default)]
struct QueueState {
    jobs: VecDeque<JitJob>,
    shutdown: bool,
}

struct PoolState {
    epoch: AtomicU64,
    queue: Mutex<QueueState>,
    cvar: Condvar,
    results: Mutex<Vec<JitResult>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Lazily started pool of `1..=4` named worker threads (`"pck-jit-{i}"`) compiling JIT variants.
pub struct JitPool {
    state: Arc<PoolState>,
    workers: Vec<JoinHandle<()>>,
    target_workers: usize,
}

impl Default for JitPool {
    fn default() -> Self {
        Self::new()
    }
}

impl JitPool {
    /// Creates an idle pool; worker threads are not spawned until the first [`JitPool::submit`].
    pub fn new() -> Self {
        Self {
            state: Arc::new(PoolState {
                epoch: AtomicU64::new(0),
                queue: Mutex::new(QueueState::default()),
                cvar: Condvar::new(),
                results: Mutex::new(Vec::new()),
            }),
            workers: Vec::new(),
            target_workers: pck_core::bounded_pool_threads().clamp(1, 4),
        }
    }

    /// Current cancellation epoch.
    pub fn epoch(&self) -> u64 {
        self.state.epoch.load(Ordering::Acquire)
    }

    /// Number of worker threads currently spawned (`0` until the first job is submitted).
    pub fn spawned_workers(&self) -> usize {
        self.workers.len()
    }

    /// Increments the cancellation epoch and discards queued jobs and unread stale results.
    pub fn cancel_all(&self) -> u64 {
        let next = self.state.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        lock(&self.state.queue).jobs.clear();
        lock(&self.state.results).clear();
        next
    }

    /// Enqueues `job`, lazily starting the bounded worker threads on first use.
    pub(crate) fn submit(&mut self, job: JitJob) {
        self.ensure_workers();
        if self.workers.is_empty() {
            // Fallback when the OS refuses thread creation: run inline safely.
            if let Some(res) = run_job(&self.state, job) {
                lock(&self.state.results).push(res);
            }
            return;
        }
        lock(&self.state.queue).jobs.push_back(job);
        self.state.cvar.notify_one();
    }

    /// Drains all completed jobs without blocking.
    pub(crate) fn drain_results(&self) -> Vec<JitResult> {
        std::mem::take(&mut *lock(&self.state.results))
    }

    fn ensure_workers(&mut self) {
        if !self.workers.is_empty() {
            return;
        }
        for i in 0..self.target_workers {
            let state = Arc::clone(&self.state);
            let builder = thread::Builder::new().name(format!("pck-jit-{i}"));
            if let Ok(handle) = builder.spawn(move || worker_loop(state)) {
                self.workers.push(handle);
            }
        }
    }
}

impl Drop for JitPool {
    fn drop(&mut self) {
        self.state.epoch.fetch_add(1, Ordering::AcqRel);
        {
            let mut q = lock(&self.state.queue);
            q.shutdown = true;
            q.jobs.clear();
        }
        self.state.cvar.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(state: Arc<PoolState>) {
    loop {
        let job = {
            let mut q = lock(&state.queue);
            loop {
                if q.shutdown {
                    return;
                }
                if let Some(job) = q.jobs.pop_front() {
                    break job;
                }
                q = state.cvar.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
        };
        if let Some(res) = run_job(&state, job) {
            if res.epoch == state.epoch.load(Ordering::Acquire) {
                lock(&state.results).push(res);
            }
        }
    }
}

fn run_job(state: &PoolState, job: JitJob) -> Option<JitResult> {
    if job.epoch != state.epoch.load(Ordering::Acquire) {
        return None;
    }
    let hash = job.shape_hash;
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let mut built = Vec::with_capacity(job.variants.len());
        for &variant in &job.variants {
            if job.epoch != state.epoch.load(Ordering::Acquire) {
                return Ok(None);
            }
            let one = job
                .compiler
                .compile_variant(hash, &job.wgsl_body, variant)?;
            built.extend(one.into_pipelines());
        }
        Ok(Some(PreparedProgram::from_parts(hash, built)))
    }));
    match outcome {
        Ok(Ok(Some(prepared))) => Some(JitResult {
            epoch: job.epoch,
            shape_hash: hash,
            wgsl_body: job.wgsl_body,
            variants: job.variants,
            outcome: Ok(prepared),
        }),
        Ok(Ok(None)) => None,
        Ok(Err(e)) => Some(JitResult {
            epoch: job.epoch,
            shape_hash: hash,
            wgsl_body: job.wgsl_body,
            variants: job.variants,
            outcome: Err(e),
        }),
        Err(_) => Some(JitResult {
            epoch: job.epoch,
            shape_hash: hash,
            wgsl_body: job.wgsl_body,
            variants: job.variants,
            outcome: Err(GpuError::Shader {
                name: format!("program {hash:#x}"),
                message: "compile thread panicked".to_owned(),
            }),
        }),
    }
}
