//! A small worker pool for import, bake and transport jobs; the frame thread never blocks on it.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use crossbeam_channel::{unbounded, Sender};
use thread_priority::{set_current_thread_priority, ThreadPriority};

/// Identifier of a submitted job, unique within one pool and increasing in submission order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JobId(pub u64);

type Task = Box<dyn FnOnce() + Send + 'static>;

/// Result slot shared between a worker and the handle.
enum Slot<T> {
    Pending,
    Done(T),
    Failed,
    Taken,
}

struct Shared<T> {
    slot: Mutex<Slot<T>>,
    ready: Condvar,
}

impl<T> Shared<T> {
    fn lock(&self) -> MutexGuard<'_, Slot<T>> {
        self.slot.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn finish(&self, value: Option<T>) {
        let mut slot = self.lock();
        *slot = match value {
            Some(v) => Slot::Done(v),
            None => Slot::Failed,
        };
        drop(slot);
        self.ready.notify_all();
    }
}

/// Handle to the result of one submitted job.
pub struct JobHandle<T> {
    id: JobId,
    shared: Arc<Shared<T>>,
}

impl<T> JobHandle<T> {
    /// The id this job was given at submission.
    pub fn id(&self) -> JobId {
        self.id
    }

    /// Non-blocking: the result, exactly once, after the job finished successfully.
    pub fn try_take(&mut self) -> Option<T> {
        let mut slot = self.shared.lock();
        match std::mem::replace(&mut *slot, Slot::Taken) {
            Slot::Done(v) => Some(v),
            Slot::Pending => {
                *slot = Slot::Pending;
                None
            }
            Slot::Failed => {
                *slot = Slot::Failed;
                None
            }
            Slot::Taken => None,
        }
    }

    /// True once the job has panicked (it will never produce a result).
    pub fn failed(&self) -> bool {
        matches!(*self.shared.lock(), Slot::Failed)
    }

    /// True while the job has neither finished nor failed.
    pub fn is_pending(&self) -> bool {
        matches!(*self.shared.lock(), Slot::Pending)
    }

    /// Blocks until the job finished; `None` if it panicked or the result was already taken.
    pub fn wait(self) -> Option<T> {
        let mut slot = self.shared.lock();
        while matches!(*slot, Slot::Pending) {
            slot = self
                .shared
                .ready
                .wait(slot)
                .unwrap_or_else(|e| e.into_inner());
        }
        match std::mem::replace(&mut *slot, Slot::Taken) {
            Slot::Done(v) => Some(v),
            _ => None,
        }
    }
}

/// Worker count used when none is asked for: [`pck_core::bounded_pool_threads`] (CPUs this
/// process may run on minus two, at least 1, capped by `RAYON_NUM_THREADS` when set), so
/// background work leaves room for the frame thread and the graphics driver.
pub fn automatic_workers() -> usize {
    pck_core::bounded_pool_threads()
}

/// Lowers the calling thread to the lowest priority of the process class. Failure is ignored.
fn lower_priority() {
    let _ = set_current_thread_priority(ThreadPriority::Min);
}

/// A fixed set of named worker threads running submitted closures in FIFO order.
///
/// Every job body runs inside the pool's own rayon pool (`pck-rayon-N`, the same size as the job
/// pool), so nested `par_iter`s never touch rayon's global pool. A job thread (`pck-job-N`)
/// only blocks in `install` while its body runs on the rayon pool. With `N` workers there are
/// therefore at most `N` runnable background threads at any time (the `N` rayon threads;
/// the `N` job threads wait), plus the brief wake-up of a job thread to start or finish a job.
/// All of these run at the lowest priority of the process class; the frame thread is never
/// touched.
///
/// Dropping the pool finishes the queued jobs and joins the workers.
pub struct JobPool {
    sender: Option<Sender<Task>>,
    threads: Vec<JoinHandle<()>>,
    compute: Option<Arc<rayon::ThreadPool>>,
    pending: Arc<AtomicUsize>,
    next_id: AtomicU64,
}

impl JobPool {
    /// A pool with `workers` threads; `0` means [`automatic_workers`] (logical cores minus two,
    /// at least 1, so the frame thread and the GPU driver keep a core). Explicit counts are
    /// honoured.
    pub fn new(workers: usize) -> Self {
        let count = if workers == 0 {
            automatic_workers()
        } else {
            workers
        };
        let (sender, receiver) = unbounded::<Task>();
        let threads = (0..count)
            .filter_map(|i| {
                let rx = receiver.clone();
                std::thread::Builder::new()
                    .name(format!("pck-job-{i}"))
                    .spawn(move || {
                        lower_priority();
                        while let Ok(task) = rx.recv() {
                            task();
                        }
                    })
                    .ok()
            })
            .collect();
        let build = |n: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(|i| format!("pck-rayon-{i}"))
                .start_handler(|_| lower_priority())
                .build()
                .ok()
        };
        let compute = build(count).or_else(|| build(1)).map(Arc::new);
        Self {
            sender: Some(sender),
            threads,
            compute,
            pending: Arc::new(AtomicUsize::new(0)),
            next_id: AtomicU64::new(0),
        }
    }

    /// Queues `work` and returns the handle of its result. Never blocks.
    pub fn submit<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> JobHandle<T> {
        let id = JobId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let shared = Arc::new(Shared {
            slot: Mutex::new(Slot::Pending),
            ready: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let pending = Arc::clone(&self.pending);
        pending.fetch_add(1, Ordering::AcqRel);
        let compute = self.compute.clone();
        let task: Task = Box::new(move || {
            let run = move || match &compute {
                Some(pool) => pool.install(work),
                None => work(),
            };
            let value = catch_unwind(AssertUnwindSafe(run)).ok();
            pending.fetch_sub(1, Ordering::AcqRel);
            worker_shared.finish(value);
        });
        match &self.sender {
            Some(tx) if !self.threads.is_empty() => {
                if let Err(rejected) = tx.send(task) {
                    (rejected.into_inner())();
                }
            }
            _ => task(),
        }
        JobHandle { id, shared }
    }

    /// Jobs submitted and not yet finished.
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::Acquire)
    }

    /// Number of worker threads.
    pub fn workers(&self) -> usize {
        self.threads.len()
    }
}

impl Drop for JobPool {
    fn drop(&mut self) {
        self.sender = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
