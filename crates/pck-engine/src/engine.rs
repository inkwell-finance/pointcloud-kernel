//! The engine facade: a scene description, a GPU kernel, the asset store, the script runtime and
//! the object table assembled into one steppable, renderable whole.
//!
//! `step` advances time (deliveries, scripts, events, program compiles) and never blocks on a
//! job; `render` builds the object records of the current state and submits one frame.
//! See `docs/ARCHITECTURE.md` section 9.

mod control;
mod frame;
mod host;
pub mod interact;
mod jit;
mod options;
mod setup;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use pck_core::abi::GpuObject;
use pck_core::MathProfile;
use pck_gpu::passes::raster::DEFAULT_MAX_JIT_PIPELINES;
use pck_gpu::probe::Probe;
use pck_gpu::scene::SceneBuffers;
use pck_gpu::{ContextOptions, GpuContext, GroupDesc, Kernel, RasterMode};
use pck_io::Registry;
use pck_script::runtime::{Event, ObjectId, Runtime};

pub use options::{EngineOptions, EngineStats, PhaseTimes, StepReport};

use crate::assets::{AssetStatus, AssetStore};
use crate::camera::Camera;
use crate::error::EngineError;
use crate::events::{Delivery, EventLog, Schedule};
use crate::jobs::JobPool;
use crate::objects::ObjectTable;
use crate::scene::{RenderDesc, SceneDesc, SCENE_VERSION};
use host::EngineHost;
use jit::JitState;

/// What the previous rendered frame looked like, for the accumulation reset decision.
#[derive(Default)]
struct Prev {
    camera: Option<Camera>,
    render: Option<RenderDesc>,
    objects: Vec<GpuObject>,
}

/// A scene running on a GPU: step it, render it, read it back, probe it.
pub struct Engine {
    ctx: GpuContext,
    scene: SceneDesc,
    pool: Arc<JobPool>,
    assets: AssetStore,
    buffers: SceneBuffers,
    kernel: Kernel,
    probe: Option<Probe>,
    runtime: Runtime,
    objects: ObjectTable,
    camera: Camera,
    /// Object ids by name. A script replacement respawns the runtime object under a new id, so
    /// an id is not an index: `ObjectTable::slot_of` gives the table / GPU record slot.
    by_name: BTreeMap<String, ObjectId>,
    /// `fitted[id]` is true when that object places shapes by their fit transform.
    fitted: Vec<bool>,
    step_index: u64,
    /// Seconds of simulated time (sum of the `dt` of every step).
    time: f64,
    log: EventLog,
    /// True when deliveries come from a recorded log.
    replay: bool,
    /// Runtime events processed since the last step report.
    carry: Vec<Event>,
    /// Kernel groups of the last built frame (storage reused across frames).
    group_descs: Vec<GroupDesc>,
    /// Changes whenever cached asset-dependent object records may be stale.
    asset_epoch: u64,
    /// Generation the script host reports: asset and transport deliveries plus explicit
    /// transport installs. Signals do not count, so a live run and its replay agree on it.
    host_generation: u64,
    /// Steps the upload accounting stays awake after the last sign of asset activity.
    upload_hot: u8,
    prev: Prev,
    /// The next render discards accumulated history.
    force_reset: bool,
    /// Frames rendered since the last accumulation reset.
    accum_frame: u32,
    jit: JitState,
    /// Submission of the most recent `render`.
    last_submission: Option<wgpu::SubmissionIndex>,
    /// Reused buffer the runtime's events are drained into.
    event_buf: Vec<Event>,
    /// Whether phases are timed.
    timing: bool,
    /// Phase times since the last `phase_times` call.
    times: PhaseTimes,
    /// Names of the scene-file post passes currently in the kernel's chain.
    user_passes: Vec<String>,
    /// Positive host answers, so repeated runtime queries skip the asset store.
    ready_cache: host::ReadyCache,
    /// Active math profile resolved from `EngineOptions::math_profile` or `RenderDesc`.
    math_profile: MathProfile,
    /// Explicit `EngineOptions::math_profile` override, if any.
    math_profile_override: Option<MathProfile>,
    /// True when the last rendered visibility buffer may not reflect the current engine state.
    pick_dirty: bool,
    /// Raster mode of the last rendered frame (for O(1) visibility-ID picking).
    last_render_mode: Option<RasterMode>,
    /// True when the last rendered frame included any additive group.
    last_render_has_additive: bool,
    /// Configured LRU capacity of the kernel's JIT pipeline cache.
    max_jit_pipelines: usize,
}

impl Engine {
    /// Builds an engine for `scene` on `ctx`: defines every asset, creates the kernel, spawns
    /// every object (script compiled, source asset requested) and applies the render toggles.
    pub fn new(
        ctx: GpuContext,
        scene: SceneDesc,
        opts: EngineOptions,
    ) -> Result<Self, EngineError> {
        if scene.version != SCENE_VERSION {
            return Err(EngineError::UnsupportedVersion {
                found: scene.version,
                supported: SCENE_VERSION,
            });
        }
        scene.validate()?;
        let replay = matches!(opts.schedule, Schedule::Replay(_));
        let pool = Arc::new(JobPool::new(opts.workers));
        let registry = opts
            .registry
            .unwrap_or_else(|| Arc::new(Registry::with_defaults()));
        let mut assets = AssetStore::new(registry, Arc::clone(&pool), opts.schedule);
        for (id, desc) in &scene.assets {
            assets.define(id, setup::asset_spec(id, desc, &scene.render)?)?;
        }
        let buffers = SceneBuffers::new(&ctx)?;
        let math_profile_override = opts.math_profile;
        let math_profile =
            math_profile_override.unwrap_or_else(|| scene.render.math_profile.into());
        let mut kernel = Kernel::new(
            &ctx,
            &buffers,
            setup::kernel_config(&scene.render, math_profile),
        )?;
        setup::apply_post(&mut kernel, &scene.render);
        let mut user_passes = Vec::new();
        setup::sync_user_passes(&mut kernel, &ctx, &mut user_passes, &scene.render)?;
        let camera = Camera::from_desc(&scene.camera);
        let descs = scene.objects.clone();
        let mut engine = Self {
            ctx,
            scene,
            pool,
            assets,
            buffers,
            kernel,
            probe: None,
            runtime: Runtime::new(),
            objects: ObjectTable::new(),
            camera,
            by_name: BTreeMap::new(),
            fitted: Vec::new(),
            step_index: 0,
            time: 0.0,
            log: EventLog::default(),
            replay,
            carry: Vec::new(),
            group_descs: Vec::new(),
            asset_epoch: 0,
            host_generation: 0,
            upload_hot: 3,
            prev: Prev::default(),
            force_reset: true,
            accum_frame: 0,
            jit: JitState::default(),
            last_submission: None,
            event_buf: Vec::new(),
            timing: opts.phase_timing,
            times: PhaseTimes::default(),
            user_passes,
            ready_cache: host::ReadyCache::default(),
            math_profile,
            math_profile_override,
            pick_dirty: true,
            last_render_mode: None,
            last_render_has_additive: false,
            max_jit_pipelines: DEFAULT_MAX_JIT_PIPELINES,
        };
        for desc in descs {
            engine.add_object(desc)?;
        }
        Ok(engine)
    }

    /// Loads a scene file and opens a device for it; the memory budget comes from
    /// `render.memory_budget_mib` unless `opts.context` sets one.
    pub fn from_file(path: &Path, opts: EngineOptions) -> Result<Self, EngineError> {
        let scene = SceneDesc::load(path)?;
        let context = ContextOptions {
            memory_budget_bytes: opts.context.memory_budget_bytes.or_else(|| {
                scene
                    .render
                    .memory_budget_mib
                    .map(|mib| mib.saturating_mul(1 << 20))
            }),
            ..opts.context.clone()
        };
        let ctx = GpuContext::new_blocking(&context)?;
        Self::new(ctx, scene, opts)
    }

    /// The device context.
    pub fn ctx(&self) -> &GpuContext {
        &self.ctx
    }

    /// Active shader math profile (`FastGpu` or `StrictDeterministic`).
    pub fn math_profile(&self) -> MathProfile {
        self.math_profile
    }

    /// The scene as constructed, with the render settings currently in force.
    pub fn scene(&self) -> &SceneDesc {
        &self.scene
    }

    /// The camera.
    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// Replaces the camera; the next render resets accumulation.
    pub fn set_camera(&mut self, camera: Camera) {
        self.camera = camera;
        self.pick_dirty = true;
    }

    /// Object-table slot, which is also the GPU object record index, of the named object.
    pub fn object_index(&self, name: &str) -> Option<u32> {
        let id = self.by_name.get(name)?;
        self.objects
            .slot_of(*id)
            .and_then(|s| u32::try_from(s).ok())
    }

    /// Runtime id of the named object.
    pub fn object_id(&self, name: &str) -> Option<ObjectId> {
        self.by_name.get(name).copied()
    }

    /// The object records as last built.
    pub fn gpu_objects(&self) -> &[GpuObject] {
        &self.objects.frame().objects
    }

    /// The script runtime.
    pub fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// The script runtime, mutable.
    pub fn runtime_mut(&mut self) -> &mut Runtime {
        self.pick_dirty = true;
        &mut self.runtime
    }

    /// The asset store.
    pub fn assets(&self) -> &AssetStore {
        &self.assets
    }

    /// The asset store, mutable.
    pub fn assets_mut(&mut self) -> &mut AssetStore {
        self.pick_dirty = true;
        self.touch_assets();
        &mut self.assets
    }

    /// The GPU kernel.
    pub fn kernel(&self) -> &Kernel {
        &self.kernel
    }

    /// The GPU kernel, mutable.
    pub fn kernel_mut(&mut self) -> &mut Kernel {
        self.pick_dirty = true;
        &mut self.kernel
    }

    /// The kernel (mutable) and the device context together, for callers that drive the
    /// kernel's profiler, which needs both.
    pub fn kernel_and_ctx(&mut self) -> (&mut Kernel, &GpuContext) {
        self.pick_dirty = true;
        (&mut self.kernel, &self.ctx)
    }

    /// The object table.
    pub fn objects(&self) -> &ObjectTable {
        &self.objects
    }

    /// True when the object table's runtime ids ascend in table order (enabling the linear-zip
    /// fast path during per-frame object updates).
    pub fn objects_ascending(&self) -> bool {
        self.objects.ascending()
    }

    /// Every external delivery of this run so far (asset arrivals, transports, signals).
    pub fn event_log(&self) -> &EventLog {
        &self.log
    }

    /// The scene's GPU buffers (atlas heap, objects, globals), for diagnostics that bind them.
    pub fn scene_buffers(&self) -> &SceneBuffers {
        &self.buffers
    }

    /// Submission index of the most recent [`Engine::render`], for callers that pace frames
    /// with `device.poll` (a benchmark keeping at most two frames in flight).
    pub fn last_submission(&self) -> Option<&wgpu::SubmissionIndex> {
        self.last_submission.as_ref()
    }

    /// Steps taken so far.
    pub fn step_index(&self) -> u64 {
        self.step_index
    }

    /// Frames rendered since the last progressive accumulation reset.
    pub fn accum_frame(&self) -> u32 {
        self.accum_frame
    }

    /// Step index followed by the canonical runtime snapshot; equal states give equal bytes.
    pub fn snapshot(&self) -> Vec<u8> {
        let mut out = self.step_index.to_le_bytes().to_vec();
        out.extend(self.runtime.snapshot());
        out
    }

    /// Bytes of baked atlases still waiting to be written, by walking every asset.
    fn uploading_exact(&self) -> u64 {
        self.assets
            .ids()
            .iter()
            .map(|id| match self.assets.status(id) {
                Some(AssetStatus::Uploading { remaining_bytes }) => remaining_bytes,
                _ => 0,
            })
            .sum()
    }

    /// The `uploading_bytes` of a step report. Uploads can only exist while a job is pending,
    /// right after one, or after an asset request, so the asset walk (which allocates) is
    /// skipped in a quiet steady state and for three steps after the last sign of activity.
    fn uploading_report(&mut self, pending_jobs: usize, active: bool) -> u64 {
        if pending_jobs > 0 || active {
            self.upload_hot = 3;
        }
        if self.upload_hot == 0 {
            return 0;
        }
        let bytes = self.uploading_exact();
        self.upload_hot = if bytes > 0 { 3 } else { self.upload_hot - 1 };
        bytes
    }

    /// Marks the asset side as possibly changed by the caller: invalidates cached
    /// asset-dependent records and keeps the upload accounting awake.
    pub(super) fn touch_assets(&mut self) {
        self.asset_epoch += 1;
        self.upload_hot = 3;
    }

    fn any_asset_working(&self) -> bool {
        self.assets
            .ids()
            .iter()
            .any(|id| self.assets.status(id) == Some(AssetStatus::Working))
    }

    /// Advances one step of `dt` seconds: deliveries, script runtime, events, program compiles.
    ///
    /// Never waits for a job. A failed asset or transport delivery, an unknown asset a script
    /// asked for, or a failed `exec = jit` compile is returned after the step is complete.
    pub fn step(&mut self, dt: f32) -> Result<StepReport, EngineError> {
        self.pick_dirty = true;
        self.step_index += 1;
        self.time += f64::from(dt);
        let budget = (f64::from(self.scene.render.upload_mib_per_frame) * 1_048_576.0) as u64;
        let started = self.lap();
        let deliveries = self
            .assets
            .step(&self.ctx, &mut self.buffers, self.step_index, budget)?;
        let mut failure: Option<EngineError> = None;
        for delivery in &deliveries {
            self.log.record(self.step_index, delivery.clone());
            match delivery {
                Delivery::Signal(name) => self.runtime.raise_signal(name),
                Delivery::AssetFailed(name, message) => {
                    self.host_generation += 1;
                    failure.get_or_insert(EngineError::Job(format!("{name}: {message}")));
                }
                Delivery::AssetReady(_) | Delivery::TransportReady(..) => self.host_generation += 1,
            }
        }
        Self::charge(started, &mut self.times.deliveries);
        let started = self.lap();
        let mut host = EngineHost {
            assets: &mut self.assets,
            fitted: &self.fitted,
            transport: setup::transport_options(&self.scene.render),
            errors: Vec::new(),
            epoch: self.host_generation,
            cache: &mut self.ready_cache,
        };
        self.runtime.step(dt, &mut host);
        let host_errors = host.errors;
        Self::charge(started, &mut self.times.runtime_step);
        let started = self.lap();
        if let Err(e) = self.process_events() {
            failure.get_or_insert(e);
        }
        if let Some(e) = self.service_programs() {
            failure.get_or_insert(e);
        }
        let events_seen = !self.carry.is_empty();
        let delivered = !deliveries.is_empty();
        if delivered {
            // An asset became ready or failed: cached records of objects whose assets were not
            // resolved yet must look again.
            self.asset_epoch += 1;
        }
        let pending_jobs = self.pool.pending();
        let uploading_bytes = self.uploading_report(pending_jobs, events_seen || delivered);
        let report = StepReport {
            step: self.step_index,
            deliveries,
            events: std::mem::take(&mut self.carry),
            pending_jobs,
            uploading_bytes,
        };
        Self::charge(started, &mut self.times.events);
        if self.timing {
            self.times.steps += 1;
        }
        match failure.or_else(|| host_errors.into_iter().next()) {
            Some(e) => Err(e),
            None => Ok(report),
        }
    }

    /// Start of a timed phase: `None` (no clock read) unless `phase_timing` is on.
    pub(crate) fn lap(&self) -> Option<Instant> {
        self.timing.then(Instant::now)
    }

    /// Adds the time since `start` to `into` when a phase was being timed.
    pub(crate) fn charge(start: Option<Instant>, into: &mut Duration) {
        if let Some(start) = start {
            *into += start.elapsed();
        }
    }

    /// Wall time per phase since the last call (reading resets it). All zero unless the engine
    /// was built with `EngineOptions::phase_timing`.
    pub fn phase_times(&mut self) -> PhaseTimes {
        std::mem::take(&mut self.times)
    }

    /// `step(render.dt)` then `render`. It does not pace: it runs as fast as the caller loops.
    /// Real-time callers wait on a `pace::Cadence` built from `render.max_fps` before each call
    /// (the viewer and the benchmarks do).
    pub fn frame(&mut self) -> Result<StepReport, EngineError> {
        let report = self.step(self.scene.render.dt)?;
        self.render()?;
        Ok(report)
    }

    /// Steps with `dt = 0` (sleeping 1 ms between steps) until no job is pending, no upload
    /// remains and no JIT compile is in flight. False if `max_steps` ran out first.
    pub fn settle(&mut self, max_steps: u32) -> Result<bool, EngineError> {
        // A job can finish between a step's collection and the pending count, so the engine
        // must look idle on two consecutive steps without deliveries.
        let mut quiet = 0u32;
        for _ in 0..max_steps {
            let report = self.step(0.0)?;
            let idle = report.pending_jobs == 0
                && self.uploading_exact() == 0
                && report.deliveries.is_empty()
                && self.jit.inflight.is_empty()
                && !self.any_asset_working();
            if idle {
                quiet += 1;
                if quiet >= 2 {
                    return Ok(true);
                }
            } else {
                quiet = 0;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(false)
    }
}
