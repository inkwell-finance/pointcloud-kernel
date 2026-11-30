//! Deterministic frame-stepped executor: every object owns a virtual clock and a set of
//! cooperative tasks (its timeline plus `spawn`/`par` children) that advance by explicit state
//! machines. See `docs/ARCHITECTURE.md` section 8.
//!
//! A step has three phases.
//!
//! 1. **Parallel phase** (rayon above a threshold, otherwise serial). Each unpaused object
//!    advances its clock, re-evaluates its bindings and runs its tasks, touching only its own
//!    state, the signal snapshot of the previous step and the host answers cached in its own
//!    tasks. A task that needs the host (`morph`, `load`, `bind morph`) records its leftover
//!    budget and *stalls*; the host is never called here, so the phase is read-only with respect
//!    to everything shared.
//! 2. **Serial host rounds.** In ascending object id, each stalled object asks the host about
//!    its waiting tasks (skipped while the host's generation is unchanged and the cached answer
//!    was "not ready") and resumes its stalled tasks with their saved budget, until no object
//!    is stalled. Only stalled objects are visited, and only when phase 1 reported a stall.
//! 3. **Merge.** If any object produced events or signals, they are appended to the runtime's
//!    queues in ascending object id. Signals raised in a step become visible in the next step.
//!
//! Objects never read each other's state, so phase 1 gives every object the same result in any
//! execution order; the only cross-object effects (host calls, events, signals) happen in
//! ascending object id in phases 2 and 3. Parallel and serial stepping are therefore
//! bit-identical.
//!
//! An expression that fails to evaluate ends the task that contains it (the compiler rejects
//! invalid expressions, so this only affects hand-built scripts).

use std::sync::Arc;

use rayon::prelude::*;

use crate::ir::CompiledScript;

mod bind;
mod control;
mod program;
mod snapshot;
mod state;
mod task;

pub use state::{Event, Host, ObjectId, ObjectState, SpawnOptions};

use bind::Bindings;
use program::Program;
use task::{answer_queries, run_round, Ctx, Task};

/// Largest slice of local time simulated at once while pre-advancing a spawned object.
const PHASE_STEP: f64 = 1.0 / 120.0;
/// Safety cap on host-answer rounds within one step.
const MAX_ROUNDS: usize = 1000;

/// The public state is `f32`; times are kept in `f64` and rounded only here.
#[allow(clippy::cast_possible_truncation)]
fn to_f32(x: f64) -> f32 {
    x as f32
}

/// Phase-1 flag: the object has a stalled task.
const STALL: u8 = 1;
/// Phase-1 flag: the object has events or signals to merge.
const OUTPUT: u8 = 2;

#[derive(Clone)]
struct Object {
    id: ObjectId,
    program: Arc<Program>,
    state: ObjectState,
    tasks: Vec<Task>,
    /// Finished tasks kept so that starting a task does not allocate.
    pool: Vec<Task>,
    next_task: u32,
    events: Vec<Event>,
    signals_out: Vec<Arc<str>>,
    /// Name of the asset shown, kept in step with `state.source`.
    source_name: Arc<str>,
    /// A string that circulates between `state.source` and `state.target`.
    spare: String,
    bindings: Bindings,
    local_dt: f64,
    /// Exact object-local time in seconds; `state.time` is this rounded to `f32`.
    clock: f64,
    /// Steps this object has run; stamps host answers.
    step_no: u64,
    /// A root task is waiting for the host this step.
    stalled: bool,
}

impl Object {
    fn begin(&mut self, dt: f64) {
        self.step_no += 1;
        self.local_dt = dt * f64::from(self.state.speed);
        self.clock += self.local_dt;
        self.state.time = to_f32(self.clock);
        for t in &mut self.tasks {
            t.ran = false;
            t.executed = 0;
            t.stall = None;
        }
    }

    fn ask_host(&mut self, host: &mut dyn Host) {
        answer_queries(
            &self.program,
            &self.state,
            &mut self.tasks,
            host,
            self.id,
            self.step_no,
        );
    }

    fn run(&mut self, visible: &[Arc<str>], first: bool) {
        if first {
            self.bindings.eval_all(&mut self.state);
        }
        let mut ctx = Ctx {
            program: self.program.as_ref(),
            state: &mut self.state,
            tasks: &mut self.tasks,
            pool: &mut self.pool,
            next_task: &mut self.next_task,
            events: &mut self.events,
            signals_out: &mut self.signals_out,
            bindings: &mut self.bindings,
            visible,
            source_name: &mut self.source_name,
            spare: &mut self.spare,
            object: self.id,
            local_dt: self.local_dt,
            step: self.step_no,
        };
        run_round(&mut ctx, first);
        self.stalled = self
            .tasks
            .iter()
            .any(|t| t.parent.is_none() && t.stall.is_some());
    }

    fn has_output(&self) -> bool {
        !self.events.is_empty() || !self.signals_out.is_empty()
    }

    /// Phase 1 for one object; returns the flags it contributes.
    fn advance(&mut self, dt: f64, visible: &[Arc<str>]) -> u8 {
        if self.state.paused {
            return 0;
        }
        self.begin(dt);
        self.run(visible, true);
        let mut flags = 0;
        if self.stalled {
            flags |= STALL;
        } else {
            self.finish_step();
        }
        if self.has_output() {
            flags |= OUTPUT;
        }
        flags
    }

    fn finish_step(&mut self) {
        let mut root_removed = false;
        let mut i = 0;
        while i < self.tasks.len() {
            let t = &mut self.tasks[i];
            t.stall = None;
            if t.done {
                t.leftover = f64::INFINITY;
                if t.parent.is_none() {
                    root_removed |= t.id == 0;
                    let finished = self.tasks.remove(i);
                    self.pool.push(finished);
                    continue;
                }
            }
            i += 1;
        }
        if root_removed {
            self.state.finished = true;
        }
    }
}

/// Host that never has anything ready; used while pre-advancing a spawned object.
struct NotReady;

impl Host for NotReady {
    fn asset_ready(&mut self, _object: ObjectId, _asset: &str) -> bool {
        false
    }
    fn transport_ready(&mut self, _object: ObjectId, _from: &str, _to: &str) -> bool {
        false
    }
}

/// Run phases 1 and 2; returns the OR of the object flags (`OUTPUT` set when any object has
/// something to merge).
fn step_objects(
    objs: &mut [Object],
    dt: f64,
    visible: &[Arc<str>],
    host: &mut dyn Host,
    chunk: usize,
    pool: Option<&rayon::ThreadPool>,
) -> u8 {
    let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
    let mut flags = if chunk > 0 {
        let work = || {
            objs.par_chunks_mut(chunk)
                .map(|c| {
                    c.iter_mut()
                        .fold(0u8, |acc, o| acc | o.advance(dt, visible))
                })
                .reduce(|| 0, |a, b| a | b)
        };
        match pool {
            Some(p) => p.install(work),
            None => objs
                .iter_mut()
                .fold(0u8, |acc, o| acc | o.advance(dt, visible)),
        }
    } else {
        objs.iter_mut()
            .fold(0u8, |acc, o| acc | o.advance(dt, visible))
    };
    if flags & STALL != 0 {
        let mut more = true;
        for _ in 0..MAX_ROUNDS {
            if !more {
                break;
            }
            more = false;
            for o in objs.iter_mut() {
                if o.stalled && !o.state.paused {
                    o.ask_host(host);
                    o.run(visible, false);
                    if o.stalled {
                        more = true;
                    } else {
                        o.finish_step();
                    }
                    if o.has_output() {
                        flags |= OUTPUT;
                    }
                }
            }
        }
        if more {
            for o in objs.iter_mut().filter(|o| o.stalled) {
                o.stalled = false;
                o.finish_step();
            }
        }
    }
    flags
}

/// The scripting runtime: a set of objects stepped together, each on its own clock.
pub struct Runtime {
    objects: Vec<Object>,
    programs: Vec<Arc<Program>>,
    next_id: u32,
    step_index: u64,
    /// Signals that become visible on the next step.
    pending: Vec<Arc<str>>,
    /// Signals visible during the current step.
    visible: Vec<Arc<str>>,
    events: Vec<Event>,
    threshold: usize,
    /// Each object exactly as `spawn` produced it, parallel to `objects`, for restarts.
    initials: Vec<Object>,
    chunk: usize,
    threads: usize,
    pool: Option<rayon::ThreadPool>,
}

impl Default for Runtime {
    fn default() -> Self {
        Self::new()
    }
}

impl Runtime {
    /// An empty runtime.
    pub fn new() -> Self {
        Self {
            objects: Vec::new(),
            programs: Vec::new(),
            next_id: 0,
            step_index: 0,
            pending: Vec::new(),
            visible: Vec::new(),
            events: Vec::new(),
            threshold: 4096,
            initials: Vec::new(),
            chunk: 512,
            threads: 0,
            pool: None,
        }
    }

    fn program_for(&mut self, script: &CompiledScript) -> Arc<Program> {
        if let Some(p) = self.programs.iter().find(|p| p.script == *script) {
            return Arc::clone(p);
        }
        let p = Arc::new(Program::new(script));
        self.programs.push(Arc::clone(&p));
        p
    }

    /// Add an object showing `source`, running `script`'s timeline. Ids are sequential from 0.
    pub fn spawn(
        &mut self,
        name: &str,
        source: &str,
        script: &CompiledScript,
        opts: SpawnOptions,
    ) -> ObjectId {
        let id = ObjectId(self.next_id);
        self.next_id += 1;
        let mut params = [[0.0f32; 4]; 8];
        for (slot, decl) in params.iter_mut().zip(&script.params) {
            *slot = decl.default;
        }
        let mut o = Object {
            id,
            program: self.program_for(script),
            state: ObjectState {
                name: name.to_string(),
                source: source.to_string(),
                target: None,
                morph_t: 0.0,
                params,
                position: opts.position,
                rotation: opts.rotation,
                scale: opts.scale,
                density: 1.0,
                energy: 1.0,
                time: 0.0,
                speed: 1.0,
                paused: false,
                finished: false,
            },
            tasks: vec![Task::new(0, None, 0)],
            pool: Vec::new(),
            next_task: 1,
            events: Vec::new(),
            signals_out: Vec::new(),
            bindings: Bindings::default(),
            local_dt: 0.0,
            clock: 0.0,
            source_name: Arc::from(source),
            spare: String::new(),
            step_no: 0,
            stalled: false,
        };
        let mut remaining = if opts.phase.is_finite() {
            f64::from(opts.phase)
        } else {
            0.0
        };
        while remaining > 0.0 {
            let d = remaining.min(PHASE_STEP);
            step_objects(std::slice::from_mut(&mut o), d, &[], &mut NotReady, 0, None);
            remaining -= d;
        }
        o.state.speed = if opts.speed.is_finite() {
            opts.speed.max(0.0)
        } else {
            0.0
        };
        self.initials.push(o.clone());
        self.events.append(&mut o.events);
        self.pending.append(&mut o.signals_out);
        self.objects.push(o);
        id
    }

    /// Remove an object; false if it does not exist.
    pub fn remove(&mut self, id: ObjectId) -> bool {
        match self.index(id) {
            Some(i) => {
                self.objects.remove(i);
                self.initials.remove(i);
                true
            }
            None => false,
        }
    }

    /// Advance every unpaused object by `dt * speed` seconds of its own time.
    pub fn step(&mut self, dt: f32, host: &mut dyn Host) {
        std::mem::swap(&mut self.visible, &mut self.pending);
        self.pending.clear();
        if self.visible.len() > 1 {
            self.visible.sort();
            self.visible.dedup();
        }
        let chunk = if self.objects.len() >= self.threshold {
            self.chunk
        } else {
            0
        };
        if chunk > 0 && self.pool.is_none() {
            let count = self.parallel_threads();
            let build = |n: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .thread_name(|i| format!("pck-script-{i}"))
                    .build()
                    .ok()
            };
            self.pool = build(count).or_else(|| build(1));
        }
        let flags = step_objects(
            &mut self.objects,
            f64::from(dt),
            &self.visible,
            host,
            chunk,
            self.pool.as_ref(),
        );
        if flags & OUTPUT != 0 {
            for o in &mut self.objects {
                if !o.events.is_empty() {
                    self.events.append(&mut o.events);
                }
                if !o.signals_out.is_empty() {
                    self.pending.append(&mut o.signals_out);
                }
            }
        }
        self.step_index += 1;
    }

    fn index(&self, id: ObjectId) -> Option<usize> {
        self.objects.binary_search_by_key(&id, |o| o.id).ok()
    }

    /// State of one object.
    pub fn state(&self, id: ObjectId) -> Option<&ObjectState> {
        self.index(id).map(|i| &self.objects[i].state)
    }

    /// The exact object-local time in seconds (`ObjectState::time` is this rounded to `f32`).
    pub fn local_time(&self, id: ObjectId) -> Option<f64> {
        self.index(id).map(|i| self.objects[i].clock)
    }

    /// All object states in ascending id order.
    pub fn states(&self) -> impl Iterator<Item = (ObjectId, &ObjectState)> {
        self.objects.iter().map(|o| (o.id, &o.state))
    }

    /// Number of live objects.
    pub fn object_count(&self) -> usize {
        self.objects.len()
    }

    /// Pause or resume an object; false if it does not exist.
    pub fn set_paused(&mut self, id: ObjectId, paused: bool) -> bool {
        match self.index(id) {
            Some(i) => {
                self.objects[i].state.paused = paused;
                true
            }
            None => false,
        }
    }

    /// Raise a signal from outside; visible to `await` on the next step.
    pub fn raise_signal(&mut self, name: &str) {
        self.pending.push(Arc::from(name));
    }

    /// Events since the last drain, in step order then object order.
    pub fn drain_events(&mut self) -> Vec<Event> {
        std::mem::take(&mut self.events)
    }

    /// Like [`Runtime::drain_events`], but swaps buffers so no capacity is lost: `out` is
    /// cleared and receives the pending events, and the runtime keeps `out`'s old allocation
    /// for the next steps. Call it every step with the same `out`.
    pub fn drain_events_into(&mut self, out: &mut Vec<Event>) {
        out.clear();
        std::mem::swap(&mut self.events, out);
    }

    /// Number of completed steps.
    pub fn step_index(&self) -> u64 {
        self.step_index
    }

    /// Canonical byte serialization of the full runtime state; identical state gives identical bytes.
    pub fn snapshot(&self) -> Vec<u8> {
        snapshot::encode(self)
    }

    /// Step objects with rayon when `object_count >= objects` (default 4,096: below that one
    /// rayon join costs more than the work it spreads).
    pub fn set_parallel_threshold(&mut self, objects: usize) {
        self.threshold = objects;
    }

    /// Number of objects per rayon job when stepping in parallel (default 512, minimum 1).
    pub fn set_parallel_chunk(&mut self, objects: usize) {
        self.chunk = objects.max(1);
    }

    /// Worker thread count for the runtime's private rayon pool (`0` means
    /// [`pck_core::bounded_pool_threads`]). Rebuilds the pool lazily on the next parallel step.
    pub fn set_parallel_threads(&mut self, threads: usize) {
        if self.threads != threads {
            self.threads = threads;
            self.pool = None;
        }
    }

    /// Configured worker thread count for the runtime's private rayon pool.
    pub fn parallel_threads(&self) -> usize {
        if self.threads == 0 {
            pck_core::bounded_pool_threads()
        } else {
            self.threads
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompiledScript, PointProgram};

    #[test]
    fn parallel_step_uses_private_bounded_pool_not_global() {
        let mut rt = Runtime::new();
        rt.set_parallel_threshold(1);
        rt.set_parallel_chunk(1);
        let empty = CompiledScript {
            params: Vec::new(),
            timeline: Vec::new(),
            point: PointProgram {
                code: Vec::new(),
                pool: Vec::new(),
                shape_hash: 0,
                uses_b: false,
                reads_time: false,
                bound: 0.0,
            },
        };
        for i in 0..8 {
            rt.spawn(&format!("o{i}"), "a", &empty, SpawnOptions::default());
        }
        assert!(rt.pool.is_none(), "pool is built lazily on parallel step");
        rt.step(0.016, &mut NotReady);
        let pool = rt.pool.as_ref().expect("pool initialized on parallel step");
        let want = pck_core::bounded_pool_threads();
        assert_eq!(rt.parallel_threads(), want);
        assert_eq!(pool.current_num_threads(), want);
        let names: Vec<String> = pool.install(|| {
            (0..64u32)
                .into_par_iter()
                .map(|_| std::thread::current().name().unwrap_or("").to_string())
                .collect()
        });
        assert!(
            names.iter().all(|n| n.starts_with("pck-script-")),
            "expected private pck-script-* pool threads, got {names:?}"
        );
    }
}
