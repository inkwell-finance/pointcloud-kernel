//! Data types of the task state machine: frames, tasks, host answers and the execution context.

use std::sync::Arc;

use crate::ir::{Ease, Target};

use crate::runtime::bind::Bindings;
use crate::runtime::program::Program;
use crate::runtime::state::{Event, ObjectId, ObjectState};

/// How a frame's statement list repeats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::runtime) enum Iter {
    /// Run once.
    Once,
    /// Run forever.
    Loop,
    /// Run this many more times after the current pass.
    Repeat(u32),
}

/// A running morph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::runtime) struct MorphRun {
    /// Seconds elapsed.
    pub progress: f64,
    /// Total seconds.
    pub duration: f64,
    /// Curve applied to `progress / duration`.
    pub ease: Ease,
}

/// Per-statement state of the statement a frame is currently executing.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::runtime) enum Active {
    /// Seconds left to wait, and the completion tolerance (1e-7 of the wait).
    Wait {
        /// Seconds left.
        left: f64,
        /// Tolerance.
        tol: f64,
    },
    /// A running tween; carries everything needed to advance without the statement.
    Tween {
        /// Value at start.
        start: [f32; 4],
        /// Final value.
        to: [f32; 4],
        /// Seconds elapsed.
        elapsed: f64,
        /// Total seconds.
        duration: f64,
        /// Destination.
        target: Target,
        /// Curve.
        ease: Ease,
    },
    /// A morph; `Some` once it is running.
    Morph(Option<MorphRun>),
    /// Waiting for an asset.
    Load,
    /// Waiting for a signal; `true` once suspended at least once.
    Await(bool),
    /// Waiting for the `count` par children with consecutive ids starting at `first`.
    Join {
        /// Id of the first child.
        first: u32,
        /// Number of children.
        count: u32,
    },
    /// A child frame (loop or repeat body) is executing.
    Block,
}

/// One statement list being executed.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::runtime) struct Frame {
    /// Block id in the script's [`Program`].
    pub block: u32,
    /// Index of the current statement.
    pub idx: usize,
    /// Repetition mode.
    pub iter: Iter,
    /// State of the current statement.
    pub active: Option<Active>,
}

/// Host answer for one waiting task.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::runtime) struct Answer {
    /// False once the task is reset (keeps `String` allocations across pool reuse).
    pub valid: bool,
    /// Asset asked about.
    pub asset: String,
    /// Source asset of the transport (empty for `load`).
    pub from: String,
    /// `asset_ready` answer.
    pub ready: bool,
    /// `transport_ready` answer (true for `load`).
    pub transport: bool,
    /// Host generation when asked.
    pub generation: u64,
    /// Object step on which the answer was obtained or last confirmed.
    pub step: u64,
}

/// A cooperative task.
#[derive(Clone, Debug, Default, PartialEq)]
pub(in crate::runtime) struct Task {
    /// Id, unique within the object, increasing in creation order.
    pub id: u32,
    /// Owning `par` task, if this is a branch.
    pub parent: Option<u32>,
    /// Frame stack, innermost last.
    pub frames: Vec<Frame>,
    /// True once all frames have ended.
    pub done: bool,
    /// Budget left when the task finished this step (infinite once the step is over).
    pub leftover: f64,
    /// Budget saved while the task waits for a host answer within the step.
    pub stall: Option<f64>,
    /// Statements started this step.
    pub executed: u32,
    /// True once the task has run this step.
    pub ran: bool,
    /// Latest host answer.
    pub answer: Option<Answer>,
    /// Object step for which `await_mask` / `await_extra` record consumed `visible` indices.
    pub await_step: u64,
    /// Bitmask of indices `< 64` in `visible` already consumed by this task on `await_step`.
    pub await_mask: u64,
    /// Overflow bitset for `visible` indices `>= 64` (empty unless >64 signals exist).
    pub await_extra: Vec<u64>,
}

impl Task {
    /// A task executing `block`.
    pub fn new(id: u32, parent: Option<u32>, block: u32) -> Self {
        let mut t = Self::default();
        t.reset(id, parent, block);
        t
    }

    /// Re-initialise a recycled task, keeping its frame stack and buffer capacities.
    pub fn reset(&mut self, id: u32, parent: Option<u32>, block: u32) {
        self.id = id;
        self.parent = parent;
        self.frames.clear();
        self.frames.push(Frame {
            block,
            idx: 0,
            iter: Iter::Once,
            active: None,
        });
        self.done = false;
        self.leftover = 0.0;
        self.stall = None;
        self.executed = 0;
        self.ran = false;
        if let Some(a) = &mut self.answer {
            a.valid = false;
        }
        self.await_step = 0;
        self.await_mask = 0;
        self.await_extra.clear();
    }

    /// True if this task already consumed `visible[idx]` during `step`.
    pub fn has_consumed_signal(&self, step: u64, idx: usize) -> bool {
        if self.await_step != step {
            return false;
        }
        if idx < 64 {
            (self.await_mask >> idx) & 1 != 0
        } else {
            let word = (idx - 64) / 64;
            let bit = (idx - 64) % 64;
            self.await_extra
                .get(word)
                .is_some_and(|w| (w >> bit) & 1 != 0)
        }
    }

    /// Record that this task consumed `visible[idx]` during `step`.
    pub fn mark_consumed_signal(&mut self, step: u64, idx: usize) {
        if self.await_step != step {
            self.await_step = step;
            self.await_mask = 0;
            self.await_extra.clear();
        }
        if idx < 64 {
            self.await_mask |= 1u64 << idx;
        } else {
            let word = (idx - 64) / 64;
            let bit = (idx - 64) % 64;
            if self.await_extra.len() <= word {
                self.await_extra.resize(word + 1, 0);
            }
            self.await_extra[word] |= 1u64 << bit;
        }
    }
}

/// Everything a task needs from its object while running.
pub(in crate::runtime) struct Ctx<'a> {
    /// The object's program.
    pub program: &'a Program,
    /// Observable state.
    pub state: &'a mut ObjectState,
    /// All tasks of the object, sorted by id.
    pub tasks: &'a mut Vec<Task>,
    /// Finished tasks kept for reuse.
    pub pool: &'a mut Vec<Task>,
    /// Next free task id.
    pub next_task: &'a mut u32,
    /// Events emitted so far.
    pub events: &'a mut Vec<Event>,
    /// Signals raised this step.
    pub signals_out: &'a mut Vec<Arc<str>>,
    /// The object's persistent bindings.
    pub bindings: &'a mut Bindings,
    /// Signals visible this step, sorted.
    pub visible: &'a [Arc<str>],
    /// Name of the asset the object currently shows.
    pub source_name: &'a mut Arc<str>,
    /// A spare string that circulates between `source` and `target` across morphs.
    pub spare: &'a mut String,
    /// The object's id.
    pub object: ObjectId,
    /// This step's full local budget.
    pub local_dt: f64,
    /// The object's step counter.
    pub step: u64,
}
