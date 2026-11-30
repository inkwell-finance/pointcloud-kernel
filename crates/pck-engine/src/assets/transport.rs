//! Transport jobs of the asset store: deferred start, sharing, delivery and replay waiting.
//!
//! A transport is identified by `(from, to, fitted)`. In event logs it appears as
//! `TransportReady(from, to)` for fitted placement and `TransportReady(from, "{to}#units")`
//! for asset units, so the two never collide; failures are `AssetFailed("{from}->{to}", message)`
//! with the same `to` spelling.

use std::sync::Arc;

use glam::Mat4;
use pck_bake::{compute_transport, TransportOptions};
use pck_core::atlas::Atlas;
use pck_core::transport::Transport;
use pck_gpu::scene::SceneBuffers;
use pck_gpu::GpuContext;

use super::{AssetStore, Stage};
use crate::error::EngineError;
use crate::events::Delivery;
use crate::jobs::JobHandle;

/// `(from, to, fitted)`.
pub(super) type Key = (String, String, bool);

pub(super) enum TStage {
    /// Waiting for both atlases to be baked.
    Deferred,
    Working,
    /// Computed, delivery pending.
    Done(Arc<Transport>),
    /// Failed, delivery pending.
    FailedHeld(String),
    Ready(Arc<Transport>),
    Failed,
    /// Waiting for the reverse transport; inverted when it completes, no job of its own.
    Derived(Key),
}

pub(super) struct TransportEntry {
    opts: TransportOptions,
    stage: TStage,
    job: Option<JobHandle<Result<Transport, String>>>,
    /// Installed by `set_transport`: never derived from and never overridden.
    installed: bool,
}

/// The reverse correspondence: `inv[perm[i]] = i`. Both costs are symmetric and carry over.
fn inverse(t: &Transport) -> Transport {
    let mut perm = vec![0u32; t.perm.len()];
    for (i, &p) in t.perm.iter().enumerate() {
        if let Some(slot) = perm.get_mut(p as usize) {
            *slot = i as u32;
        }
    }
    Transport {
        perm,
        mean_sq_cost: t.mean_sq_cost,
        identity_mean_sq_cost: t.identity_mean_sq_cost,
    }
}

fn label(key: &Key) -> (String, String) {
    if key.2 {
        (key.0.clone(), key.1.clone())
    } else {
        (key.0.clone(), format!("{}#units", key.1))
    }
}

fn failure_name(key: &Key) -> String {
    let (f, t) = label(key);
    format!("{f}->{t}")
}

fn key_of(from: &str, to: &str, fitted: bool) -> Key {
    (from.to_string(), to.to_string(), fitted)
}

enum Start {
    Wait,
    Fail(String),
    Go(Arc<Atlas>, Mat4, Arc<Atlas>, Mat4),
}

impl AssetStore {
    fn require(&self, id: &str) -> Result<(), EngineError> {
        if self.assets.contains_key(id) {
            Ok(())
        } else {
            Err(EngineError::UnknownAsset(id.to_string()))
        }
    }

    /// The stage of a new request `key` given the reverse transport: inverted at once when the
    /// reverse is delivered, waiting on it when it is still being computed, otherwise a normal
    /// deferred job. Installed transports and different options never qualify.
    fn derive_stage(&self, key: &Key, opts: &TransportOptions) -> TStage {
        let reverse = (key.1.clone(), key.0.clone(), key.2);
        match self.transports.get(&reverse) {
            Some(e) if !e.installed && e.opts == *opts => match &e.stage {
                TStage::Ready(t) => TStage::Ready(Arc::new(inverse(t))),
                TStage::Done(_) | TStage::Working | TStage::Deferred => TStage::Derived(reverse),
                _ => TStage::Deferred,
            },
            _ => TStage::Deferred,
        }
    }

    /// Requests the leaf permutation from `from` to `to` (requesting both assets if needed).
    ///
    /// The job starts once both atlases are baked. Identical requests share one job;
    /// `from == to` yields the identity without a job. `fitted` places both shapes by their
    /// fit transform (centre to origin, radius to 1), otherwise in asset units.
    pub fn request_transport(
        &mut self,
        from: &str,
        to: &str,
        fitted: bool,
        opts: &TransportOptions,
    ) -> Result<(), EngineError> {
        self.require(from)?;
        self.require(to)?;
        let key = key_of(from, to, fitted);
        if self.transports.contains_key(&key) {
            return Ok(());
        }
        self.request(from)?;
        self.request(to)?;
        let identity = if from == to && self.is_ready(from) {
            self.atlas(from)
                .map(|a| Transport::identity(1 << a.atoms_log2))
        } else {
            None
        };
        let stage = match identity {
            Some(t) => TStage::Ready(Arc::new(t)),
            None if from != to => self.derive_stage(&key, opts),
            None => TStage::Deferred,
        };
        self.transports.insert(
            key,
            TransportEntry {
                opts: opts.clone(),
                stage,
                job: None,
                installed: false,
            },
        );
        Ok(())
    }

    /// The delivered transport, if any.
    pub fn transport(&self, from: &str, to: &str, fitted: bool) -> Option<&Arc<Transport>> {
        match &self.transports.get(&key_of(from, to, fitted))?.stage {
            TStage::Ready(t) => Some(t),
            _ => None,
        }
    }

    /// True once the transport was delivered.
    pub fn transport_ready(&self, from: &str, to: &str, fitted: bool) -> bool {
        self.transport(from, to, fitted).is_some()
    }

    /// Installs `transport` as the delivered result for the pair, replacing any job.
    ///
    /// The permutation is validated, and its length must match the atlases that are already baked.
    pub fn set_transport(
        &mut self,
        from: &str,
        to: &str,
        fitted: bool,
        transport: Transport,
    ) -> Result<(), EngineError> {
        self.require(from)?;
        self.require(to)?;
        transport.validate()?;
        for id in [from, to] {
            if let Some(a) = self.atlas(id) {
                let m = 1usize << a.atoms_log2;
                if transport.perm.len() != m {
                    return Err(EngineError::Config(format!(
                        "transport has {} leaves but asset `{id}` has {m}",
                        transport.perm.len()
                    )));
                }
            }
        }
        self.transports.insert(
            key_of(from, to, fitted),
            TransportEntry {
                opts: TransportOptions::default(),
                stage: TStage::Ready(Arc::new(transport)),
                job: None,
                installed: true,
            },
        );
        Ok(())
    }

    fn start_verdict(&self, key: &Key) -> Start {
        let (from, to, fitted) = key;
        let mut atlases = Vec::with_capacity(2);
        for id in [from, to] {
            match self.assets.get(id) {
                Some(e) if matches!(e.stage, Stage::FailedHeld(_) | Stage::Failed(_)) => {
                    return Start::Fail(format!("asset `{id}` failed"));
                }
                Some(e) => match (&e.atlas, self.fit_matrix(id)) {
                    (Some(a), Some(fit)) => atlases.push((Arc::clone(a), fit)),
                    _ => return Start::Wait,
                },
                None => return Start::Fail(format!("unknown asset `{id}`")),
            }
        }
        let (b, fit_b) = atlases.remove(1);
        let (a, fit_a) = atlases.remove(0);
        if *fitted {
            Start::Go(a, fit_a, b, fit_b)
        } else {
            Start::Go(a, Mat4::IDENTITY, b, Mat4::IDENTITY)
        }
    }

    /// True when every transport is delivered or failed (nothing to start, collect or deliver).
    pub(super) fn transports_idle(&self) -> bool {
        self.transports
            .values()
            .all(|t| matches!(t.stage, TStage::Ready(_) | TStage::Failed))
    }

    /// Starts every deferred transport whose atlases exist; fails those whose assets failed.
    pub(super) fn start_transports(&mut self) {
        let keys: Vec<Key> = self
            .transports
            .iter()
            .filter(|(_, t)| matches!(t.stage, TStage::Deferred))
            .map(|(k, _)| k.clone())
            .collect();
        for key in keys {
            let verdict = self.start_verdict(&key);
            let Some(entry) = self.transports.get(&key) else {
                continue;
            };
            let opts = entry.opts.clone();
            let (stage, job) = match verdict {
                Start::Wait => continue,
                Start::Fail(m) => (TStage::FailedHeld(m), None),
                Start::Go(a, _, _, _) if key.0 == key.1 => (
                    TStage::Done(Arc::new(Transport::identity(1 << a.atoms_log2))),
                    None,
                ),
                Start::Go(a, xa, b, xb) => (
                    TStage::Working,
                    Some(self.pool.submit(move || {
                        compute_transport(&a, xa, &b, xb, &opts).map_err(|e| e.to_string())
                    })),
                ),
            };
            if let Some(entry) = self.transports.get_mut(&key) {
                entry.stage = stage;
                entry.job = job;
            }
        }
    }

    /// Non-blocking: collects finished transport jobs.
    pub(super) fn collect_transport_jobs(&mut self) {
        for entry in self.transports.values_mut() {
            if !matches!(entry.stage, TStage::Working) {
                continue;
            }
            let Some(job) = entry.job.as_mut() else {
                entry.stage = TStage::FailedHeld("transport job lost".to_string());
                continue;
            };
            let result = match job.try_take() {
                Some(r) => Some(r),
                None if job.failed() => Some(Err("transport job panicked".to_string())),
                None => None,
            };
            if let Some(r) = result {
                entry.job = None;
                entry.stage = finished(r);
            }
        }
    }

    /// Makes a finished transport visible; returns its delivery.
    pub(super) fn deliver_transport(&mut self, key: &Key) -> Option<Delivery> {
        let name = failure_name(key);
        let (f, t) = label(key);
        let entry = self.transports.get_mut(key)?;
        match &entry.stage {
            TStage::Done(tr) => {
                entry.stage = TStage::Ready(Arc::clone(tr));
                Some(Delivery::TransportReady(f, t))
            }
            TStage::FailedHeld(m) => {
                let m = m.clone();
                entry.stage = TStage::Failed;
                Some(Delivery::AssetFailed(name, m))
            }
            _ => None,
        }
    }

    /// Resolves every transport waiting on its reverse: when the reverse is computed (or
    /// delivered) the permutation is inverted on the frame thread, in the same step; when the
    /// reverse failed so does this one; when the reverse was replaced by an installed transport
    /// this one falls back to its own job.
    pub(super) fn resolve_derived(&mut self) {
        let waiting: Vec<(Key, Key)> = self
            .transports
            .iter()
            .filter_map(|(k, t)| match &t.stage {
                TStage::Derived(of) => Some((k.clone(), of.clone())),
                _ => None,
            })
            .collect();
        for (key, of) in waiting {
            let next = match self.transports.get(&of) {
                Some(e) if !e.installed => match &e.stage {
                    TStage::Done(t) | TStage::Ready(t) => Some(TStage::Done(Arc::new(inverse(t)))),
                    TStage::FailedHeld(m) => {
                        Some(TStage::FailedHeld(format!("reverse transport failed: {m}")))
                    }
                    TStage::Failed => {
                        Some(TStage::FailedHeld("reverse transport failed".to_string()))
                    }
                    _ => None,
                },
                _ => Some(TStage::Deferred),
            };
            if let (Some(stage), Some(entry)) = (next, self.transports.get_mut(&key)) {
                entry.stage = stage;
            }
        }
    }

    /// The key whose `TransportReady(from, to)` spelling is this.
    pub(super) fn find_transport(&self, from: &str, to: &str) -> Option<Key> {
        self.transports
            .keys()
            .find(|k| {
                let (f, t) = label(k);
                f == from && t == to
            })
            .cloned()
    }

    /// The key whose failure name is `name`.
    pub(super) fn find_failed_transport(&self, name: &str) -> Option<Key> {
        self.transports
            .keys()
            .find(|k| failure_name(k) == name)
            .cloned()
    }

    /// Replay: blocks until the transport is deliverable.
    pub(super) fn force_transport(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        key: &Key,
    ) -> Result<(), EngineError> {
        if !self.transports.contains_key(key) {
            return Err(EngineError::Replay(format!(
                "log delivers transport {} which this run never requested",
                failure_name(key)
            )));
        }
        let derived_of = match self.transports.get(key).map(|t| &t.stage) {
            Some(TStage::Derived(of)) => Some(of.clone()),
            _ => None,
        };
        if let Some(of) = derived_of {
            if self.transports.contains_key(&of) {
                self.force_transport(ctx, scene, &of)?;
            }
            self.resolve_derived();
        }
        if self
            .transports
            .get(key)
            .is_some_and(|t| matches!(t.stage, TStage::Deferred))
        {
            for id in [&key.0, &key.1] {
                self.force_job(ctx, scene, id)?;
            }
            self.start_transports();
        }
        if let Some(entry) = self.transports.get_mut(key) {
            match entry.stage {
                TStage::Working => {
                    let r = entry
                        .job
                        .take()
                        .and_then(JobHandle::wait)
                        .unwrap_or_else(|| Err("transport job panicked".to_string()));
                    entry.stage = finished(r);
                }
                TStage::Deferred => {
                    return Err(EngineError::Replay(format!(
                        "transport {} cannot start: its assets are not baked",
                        failure_name(key)
                    )));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

fn finished(result: Result<Transport, String>) -> TStage {
    match result {
        Ok(t) => TStage::Done(Arc::new(t)),
        Err(m) => TStage::FailedHeld(m),
    }
}
