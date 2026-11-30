//! Public value types of the engine: construction options, per-step report and statistics.

use std::sync::Arc;
use std::time::Duration;

use pck_core::MathProfile;
use pck_gpu::{ContextOptions, FrameStats};
use pck_io::Registry;
use pck_script::runtime::Event;

use crate::events::{Delivery, Schedule};

/// Live delivery is the default schedule: deliver as soon as work is available and record it.
#[allow(clippy::derivable_impls)]
impl Default for Schedule {
    fn default() -> Self {
        Schedule::Live
    }
}

/// How an [`super::Engine`] is constructed beyond the scene itself.
#[derive(Clone, Default)]
pub struct EngineOptions {
    /// Device options used by `Engine::from_file` (ignored by `Engine::new`, which receives a context).
    pub context: ContextOptions,
    /// Worker threads of the job pool; `0` is automatic.
    pub workers: usize,
    /// Delivery schedule: live (default) or replay of a recorded log.
    pub schedule: Schedule,
    /// Importer registry; `None` uses every built-in format and generator.
    pub registry: Option<Arc<Registry>>,
    /// Accumulate wall time per frame-path phase (see [`PhaseTimes`]); off by default.
    pub phase_timing: bool,
    /// Optional math profile override (`None` uses `scene.render.math_profile`).
    pub math_profile: Option<MathProfile>,
}

/// What one `step` did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepReport {
    /// Step index after this step (the first step is 1).
    pub step: u64,
    /// Asset, transport and replayed signal deliveries made at this step.
    pub deliveries: Vec<Delivery>,
    /// Script runtime events since the previous report, in order.
    pub events: Vec<Event>,
    /// Import, bake and transport jobs submitted and not yet finished.
    pub pending_jobs: usize,
    /// Bytes of baked atlases still waiting to be written to the GPU.
    pub uploading_bytes: u64,
}

/// Counters of the last built frame. The three scale numbers are never combined:
/// logical points are addressable, resident prims are stored, samples are drawn per frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineStats {
    /// Kernel counters of the last rendered frame.
    pub frame: FrameStats,
    /// Sum of `2^(P + q)` over the drawn objects.
    pub logical_points: u128,
    /// Geometry prims of every distinct asset referenced by an object with a ready atlas.
    pub resident_prims: u64,
    /// Samples issued by the last rendered frame.
    pub samples_issued: u32,
    /// Objects in the scene.
    pub objects: u32,
    /// Objects with at least one node instance in the last built frame.
    pub visible_objects: u32,
    /// Groups of the last built frame.
    pub groups: u32,
    /// Groups running a specialized (JIT) program.
    pub jit_groups: u32,
}

/// Wall time per phase of the frame path, accumulated since the last
/// [`super::Engine::phase_times`] call. Measured only when [`EngineOptions::phase_timing`] is on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseTimes {
    /// `step` calls measured.
    pub steps: u64,
    /// `render` calls measured.
    pub frames: u64,
    /// Asset store step (collect, upload pump, deliver) and applying deliveries.
    pub deliveries: Duration,
    /// `Runtime::step`.
    pub runtime_step: Duration,
    /// Draining runtime events into the object table, program compiles and report accounting.
    pub events: Duration,
    /// Building the object records and the group list (CPU only).
    pub build: Duration,
    /// Writing the object records to the GPU buffer.
    pub upload: Duration,
    /// Reset decision, globals, kernel encode and submit.
    pub submit: Duration,
}
