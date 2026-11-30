//! The asset store: background import + bake, budgeted GPU upload, and replayable delivery.
//!
//! `AssetStore::step` is the only place state advances. Work finished by the pool becomes
//! *deliverable*; what the script side sees (`is_ready`, `handle`, `transport`, ...) changes only
//! when a delivery is made. Live runs record each delivery in an [`EventLog`]; replay runs
//! deliver exactly the logged entries at the logged steps, blocking if the work is not finished.

mod fit;
mod transport;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use glam::{Mat4, Vec3};
use pck_bake::{bake_asset, BakeOptions};
use pck_core::asset::SceneAsset;
use pck_core::atlas::Atlas;
use pck_core::traits::ImportOptions;
use pck_gpu::scene::{AtlasUpload, SceneBuffers};
use pck_gpu::{AtlasHandle, GpuContext};
use pck_io::Registry;

use crate::error::EngineError;
use crate::events::{Delivery, EventLog, Schedule};
use crate::jobs::{JobHandle, JobPool};
use transport::TransportEntry;

/// Where an asset comes from.
#[derive(Clone)]
pub enum AssetSource {
    /// A file path or a `proc:` specification, imported on a worker.
    Uri(String),
    /// An already imported scene, baked on a worker.
    Memory(Arc<SceneAsset>),
    /// An already baked atlas; only uploaded.
    Baked(Arc<Atlas>),
}

/// Everything needed to produce an atlas.
#[derive(Clone)]
pub struct AssetSpec {
    /// The source.
    pub source: AssetSource,
    /// Import options (ignored for `Memory` and `Baked`).
    pub import: ImportOptions,
    /// Bake options (ignored for `Baked`).
    pub bake: BakeOptions,
}

/// Lifecycle of an asset as seen by the script side.
#[derive(Clone, Debug, PartialEq)]
pub enum AssetStatus {
    /// Defined but never requested.
    Unrequested,
    /// Importing or baking.
    Working,
    /// Baked; the upload has this many bytes left (0 while awaiting delivery).
    Uploading {
        /// Bytes not yet written to the GPU.
        remaining_bytes: u64,
    },
    /// Delivered and usable.
    Ready,
    /// Delivered as failed, with the error text.
    Failed(String),
}

/// Statistics and fit sphere of a baked asset.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AssetInfo {
    /// Import time in milliseconds (0 for `Memory` and `Baked`).
    pub import_ms: f64,
    /// Bake time in milliseconds (0 for `Baked`).
    pub bake_ms: f64,
    /// Geometry prims (proxy prims excluded).
    pub prims: u64,
    /// Fragments.
    pub fragments: u64,
    /// Atoms of all hierarchy levels.
    pub atoms: u64,
    /// Bytes the atlas occupies on the GPU.
    pub gpu_bytes: u64,
    /// Total surface mass of the atlas.
    pub total_area: f64,
    /// Centre of the atlas bounds.
    pub fit_center: [f32; 3],
    /// Largest distance from the centre to any geometry vertex.
    pub fit_radius: f32,
}

#[derive(Clone, Debug, PartialEq)]
enum Stage {
    Unrequested,
    Working,
    Uploading,
    /// Upload complete, delivery pending.
    Settled,
    Ready,
    /// Failed, delivery pending.
    FailedHeld(String),
    Failed(String),
}

struct Baked {
    atlas: Arc<Atlas>,
    info: AssetInfo,
}

struct Entry {
    spec: AssetSpec,
    stage: Stage,
    job: Option<JobHandle<Result<Baked, String>>>,
    atlas: Option<Arc<Atlas>>,
    upload: Option<AtlasUpload>,
    handle: Option<AtlasHandle>,
    info: Option<AssetInfo>,
}

fn millis(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// Import (if needed) and bake one asset; runs on a pool worker.
fn run_job(registry: &Registry, spec: &AssetSpec) -> Result<Baked, String> {
    let t_import = Instant::now();
    let (scene, import_ms): (Arc<SceneAsset>, f64) = match &spec.source {
        AssetSource::Baked(atlas) => {
            return Ok(Baked {
                info: fit::describe(atlas),
                atlas: Arc::clone(atlas),
            });
        }
        AssetSource::Memory(scene) => (Arc::clone(scene), 0.0),
        AssetSource::Uri(uri) => {
            let scene = registry
                .import_uri(uri, &spec.import)
                .map_err(|e| format!("{uri}: {e}"))?;
            (Arc::new(scene), millis(t_import))
        }
    };
    let t_bake = Instant::now();
    // `threads = 0`: bake inside the engine pool this job already runs in, never a pool of its own.
    let bake = BakeOptions {
        threads: 0,
        ..spec.bake.clone()
    };
    let atlas = Arc::new(bake_asset(&scene, &bake).map_err(|e| e.to_string())?);
    let bake_ms = millis(t_bake);
    let mut info = fit::describe(&atlas);
    info.import_ms = import_ms;
    info.bake_ms = bake_ms;
    Ok(Baked { atlas, info })
}

/// Owns every asset and transport of a run and advances them in `step`.
pub struct AssetStore {
    registry: Arc<Registry>,
    pool: Arc<JobPool>,
    schedule: Schedule,
    assets: BTreeMap<String, Entry>,
    transports: BTreeMap<transport::Key, TransportEntry>,
    log: EventLog,
}

impl AssetStore {
    /// An empty store running its jobs on `pool` and delivering per `schedule`.
    pub fn new(registry: Arc<Registry>, pool: Arc<JobPool>, schedule: Schedule) -> Self {
        Self {
            registry,
            pool,
            schedule,
            assets: BTreeMap::new(),
            transports: BTreeMap::new(),
            log: EventLog::default(),
        }
    }

    /// Declares an asset. A duplicate id is [`EngineError::Config`].
    pub fn define(&mut self, id: &str, spec: AssetSpec) -> Result<(), EngineError> {
        if self.assets.contains_key(id) {
            return Err(EngineError::Config(format!(
                "asset `{id}` is already defined"
            )));
        }
        self.assets.insert(
            id.to_string(),
            Entry {
                spec,
                stage: Stage::Unrequested,
                job: None,
                atlas: None,
                upload: None,
                handle: None,
                info: None,
            },
        );
        Ok(())
    }

    /// All defined ids, sorted.
    pub fn ids(&self) -> Vec<String> {
        self.assets.keys().cloned().collect()
    }

    /// Starts the import + bake job of an unrequested asset; a no-op otherwise.
    pub fn request(&mut self, id: &str) -> Result<(), EngineError> {
        let entry = self
            .assets
            .get_mut(id)
            .ok_or_else(|| EngineError::UnknownAsset(id.to_string()))?;
        if entry.stage != Stage::Unrequested {
            return Ok(());
        }
        let registry = Arc::clone(&self.registry);
        let spec = entry.spec.clone();
        entry.job = Some(self.pool.submit(move || run_job(&registry, &spec)));
        entry.stage = Stage::Working;
        Ok(())
    }

    /// The status the script side sees.
    pub fn status(&self, id: &str) -> Option<AssetStatus> {
        let e = self.assets.get(id)?;
        Some(match &e.stage {
            Stage::Unrequested => AssetStatus::Unrequested,
            Stage::Working | Stage::FailedHeld(_) => AssetStatus::Working,
            Stage::Uploading | Stage::Settled => AssetStatus::Uploading {
                remaining_bytes: e.upload.as_ref().map_or(0, AtlasUpload::remaining_bytes),
            },
            Stage::Ready => AssetStatus::Ready,
            Stage::Failed(m) => AssetStatus::Failed(m.clone()),
        })
    }

    /// True once `Ready` was delivered.
    pub fn is_ready(&self, id: &str) -> bool {
        self.assets.get(id).is_some_and(|e| e.stage == Stage::Ready)
    }

    /// The baked atlas, available from `Uploading` on.
    pub fn atlas(&self, id: &str) -> Option<&Arc<Atlas>> {
        self.assets.get(id)?.atlas.as_ref()
    }

    /// Where the atlas lives in the scene buffers; only when `Ready`.
    pub fn handle(&self, id: &str) -> Option<AtlasHandle> {
        let e = self.assets.get(id)?;
        if e.stage == Stage::Ready {
            e.handle
        } else {
            None
        }
    }

    /// Statistics, available from `Uploading` on.
    pub fn info(&self, id: &str) -> Option<&AssetInfo> {
        self.assets.get(id)?.info.as_ref()
    }

    /// `scale(1 / fit_radius) * translate(-fit_center)`; `None` before the atlas exists.
    pub fn fit_matrix(&self, id: &str) -> Option<Mat4> {
        let info = self.assets.get(id)?.info.as_ref()?;
        let s = if info.fit_radius > 0.0 {
            1.0 / info.fit_radius
        } else {
            1.0
        };
        Some(
            Mat4::from_scale(Vec3::splat(s)) * Mat4::from_translation(-Vec3::from(info.fit_center)),
        )
    }

    /// Deliveries made so far (Live and Replay).
    pub fn log(&self) -> &EventLog {
        &self.log
    }

    /// Moves a finished job's outcome into the entry, reserving and queueing the upload.
    fn settle_job(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        id: &str,
        result: Option<Result<Baked, String>>,
    ) {
        let Some(e) = self.assets.get_mut(id) else {
            return;
        };
        let baked = match result {
            None => {
                e.stage = Stage::FailedHeld(format!("asset `{id}`: job panicked"));
                return;
            }
            Some(Err(m)) => {
                e.stage = Stage::FailedHeld(m);
                return;
            }
            Some(Ok(b)) => b,
        };
        match scene.begin_atlas(ctx, Arc::clone(&baked.atlas)) {
            Ok(up) => {
                e.handle = Some(up.handle());
                e.upload = Some(up);
                e.atlas = Some(baked.atlas);
                e.info = Some(baked.info);
                e.stage = Stage::Uploading;
            }
            Err(err) => e.stage = Stage::FailedHeld(format!("asset `{id}`: {err}")),
        }
    }

    /// Non-blocking: collects every finished asset job.
    fn collect_asset_jobs(&mut self, ctx: &GpuContext, scene: &mut SceneBuffers) {
        let ids: Vec<String> = self
            .assets
            .iter()
            .filter(|(_, e)| e.stage == Stage::Working)
            .map(|(id, _)| id.clone())
            .collect();
        for id in ids {
            let outcome = match self.assets.get_mut(&id).and_then(|e| e.job.as_mut()) {
                Some(job) => match job.try_take() {
                    Some(r) => Some(Some(r)),
                    None if job.failed() => Some(None),
                    None => None,
                },
                None => Some(None),
            };
            if let Some(result) = outcome {
                if let Some(e) = self.assets.get_mut(&id) {
                    e.job = None;
                }
                self.settle_job(ctx, scene, &id, result);
            }
        }
    }

    /// Marks uploads that have been fully written.
    fn settle_uploads(&mut self, scene: &SceneBuffers) {
        for e in self.assets.values_mut() {
            if e.stage == Stage::Uploading
                && e.upload.as_ref().is_none_or(|u| scene.upload_complete(u))
            {
                e.stage = Stage::Settled;
            }
        }
    }

    /// Replay: blocks until the asset's job is done (the upload is queued, not necessarily written).
    fn force_job(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        id: &str,
    ) -> Result<(), EngineError> {
        let e = self
            .assets
            .get_mut(id)
            .ok_or_else(|| EngineError::Replay(format!("log names unknown asset `{id}`")))?;
        match e.stage {
            Stage::Unrequested => Err(EngineError::Replay(format!(
                "log delivers asset `{id}` which this run never requested"
            ))),
            Stage::Working => {
                let result = e.job.take().and_then(JobHandle::wait);
                self.settle_job(ctx, scene, id, result);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Replay: blocks until the asset is deliverable (job done and upload fully written).
    fn force_asset(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        id: &str,
    ) -> Result<(), EngineError> {
        self.force_job(ctx, scene, id)?;
        if self
            .assets
            .get(id)
            .is_some_and(|e| e.stage == Stage::Uploading)
        {
            while self
                .assets
                .get(id)
                .and_then(|e| e.upload.as_ref())
                .is_some_and(|u| !scene.upload_complete(u))
            {
                if scene.pump_uploads(ctx, u64::MAX) == 0 {
                    break;
                }
            }
            self.settle_uploads(scene);
        }
        Ok(())
    }

    /// Makes a deliverable asset visible; returns its delivery.
    fn deliver_asset(&mut self, id: &str) -> Option<Delivery> {
        let e = self.assets.get_mut(id)?;
        match &e.stage {
            Stage::Settled => {
                e.stage = Stage::Ready;
                Some(Delivery::AssetReady(id.to_string()))
            }
            Stage::FailedHeld(m) => {
                let m = m.clone();
                e.stage = Stage::Failed(m.clone());
                Some(Delivery::AssetFailed(id.to_string(), m))
            }
            _ => None,
        }
    }

    /// Advances everything one step: collect jobs, pump uploads once, then deliver.
    ///
    /// Returns the deliveries made at this step in deterministic order (assets by id, then
    /// transports by `(from, to)`; in replay, the log's order).
    pub fn step(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        step: u64,
        upload_budget_bytes: u64,
    ) -> Result<Vec<Delivery>, EngineError> {
        // Nothing can change while every asset and transport is at rest: skip the scans (and
        // their allocations) entirely. Replay still runs the step: the log may demand a
        // delivery.
        if matches!(self.schedule, Schedule::Live)
            && self.assets.values().all(|e| {
                matches!(
                    e.stage,
                    Stage::Unrequested | Stage::Ready | Stage::Failed(_)
                )
            })
            && self.transports_idle()
        {
            return Ok(Vec::new());
        }
        self.collect_asset_jobs(ctx, scene);
        self.start_transports();
        self.collect_transport_jobs();
        self.resolve_derived();
        scene.pump_uploads(ctx, upload_budget_bytes);
        self.settle_uploads(scene);
        let due = match &self.schedule {
            Schedule::Live => None,
            Schedule::Replay(log) => Some(log.due(step)),
        };
        let out = match due {
            None => self.deliver_live(),
            Some(due) => self.deliver_replay(ctx, scene, due)?,
        };
        for d in &out {
            self.log.record(step, d.clone());
        }
        Ok(out)
    }

    fn deliver_live(&mut self) -> Vec<Delivery> {
        let ids = self.ids();
        let mut out: Vec<Delivery> = ids.iter().filter_map(|id| self.deliver_asset(id)).collect();
        let keys: Vec<transport::Key> = self.transports.keys().cloned().collect();
        out.extend(keys.iter().filter_map(|k| self.deliver_transport(k)));
        out
    }

    fn deliver_replay(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        due: Vec<Delivery>,
    ) -> Result<Vec<Delivery>, EngineError> {
        let mut out = Vec::with_capacity(due.len());
        for want in due {
            let got = match &want {
                Delivery::Signal(_) => Some(want.clone()),
                Delivery::AssetReady(id) => {
                    self.force_asset(ctx, scene, id)?;
                    self.deliver_asset(id)
                }
                Delivery::AssetFailed(name, _) if self.assets.contains_key(name) => {
                    self.force_asset(ctx, scene, name)?;
                    self.deliver_asset(name)
                }
                Delivery::AssetFailed(name, _) => match self.find_failed_transport(name) {
                    Some(key) => {
                        self.force_transport(ctx, scene, &key)?;
                        self.deliver_transport(&key)
                    }
                    None => None,
                },
                Delivery::TransportReady(from, to) => match self.find_transport(from, to) {
                    Some(key) => {
                        self.force_transport(ctx, scene, &key)?;
                        self.deliver_transport(&key)
                    }
                    None => None,
                },
            };
            match got {
                Some(d) if kind_matches(&d, &want) => out.push(d),
                other => {
                    return Err(EngineError::Replay(format!(
                        "logged {want:?} but this run produced {other:?}"
                    )))
                }
            }
        }
        Ok(out)
    }
}

/// Same variant and same subject (the failure message may differ in wording only by run).
fn kind_matches(got: &Delivery, want: &Delivery) -> bool {
    match (got, want) {
        (Delivery::AssetFailed(a, _), Delivery::AssetFailed(b, _)) => a == b,
        _ => got == want,
    }
}
