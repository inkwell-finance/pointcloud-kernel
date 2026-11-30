//! Specialized point programs: lazy single-variant compilation, bounded worker pool and LRU cache.

use std::collections::HashMap;

use super::{Kernel, RasterMode};
use crate::error::GpuError;
use crate::passes::jit_pool::{JitJob, JitPool};
use crate::passes::raster::RasterVariant;

struct Pending {
    hash: u64,
    body: String,
    variants: Vec<RasterVariant>,
}

/// Sources of installed programs, pending async requests, and the bounded background worker pool.
#[derive(Default)]
pub(super) struct Programs {
    pub(super) sources: HashMap<u64, String>,
    pending: Vec<Pending>,
    pub(super) pool: JitPool,
}

fn dedup_variants(variants: &[RasterVariant]) -> Vec<RasterVariant> {
    let mut out = Vec::with_capacity(variants.len());
    for &v in variants {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

impl Kernel {
    fn default_primary_variants(&self) -> Vec<RasterVariant> {
        if self.targets.int64() {
            vec![RasterVariant::FastU64]
        } else {
            vec![RasterVariant::FastDepth, RasterVariant::FastColor]
        }
    }

    fn prune_evicted_sources(&mut self, evicted: &[u64]) {
        for &hash in evicted {
            if !self.raster.has_program(hash) {
                self.programs.sources.remove(&hash);
            }
        }
    }

    /// Returns the exact raster variants needed to render a frame with `mode`, opaque presence,
    /// and additive presence on the current device.
    pub fn needed_variants_for(
        &self,
        mode: RasterMode,
        has_opaque: bool,
        has_additive: bool,
    ) -> Vec<RasterVariant> {
        let mut out = Vec::new();
        if has_opaque {
            match (mode, self.targets.int64()) {
                (RasterMode::Fast, true) => out.push(RasterVariant::FastU64),
                (RasterMode::Fast, false) => {
                    out.push(RasterVariant::FastDepth);
                    out.push(RasterVariant::FastColor);
                }
                (RasterMode::Hq, _) => {
                    out.push(RasterVariant::HqDepth);
                    out.push(RasterVariant::HqColor);
                }
            }
        }
        if has_additive {
            out.push(RasterVariant::Additive);
        }
        out
    }

    /// Starts compiling the default primary raster variant(s) of a program on the bounded worker
    /// pool; no-op if already installed or in flight.
    pub fn request_program(&mut self, shape_hash: u64, wgsl_body: String) {
        let variants = self.default_primary_variants();
        self.request_program_variants(shape_hash, wgsl_body, &variants);
    }

    /// Starts compiling only the missing valid variants of `variants` for `hash` on the bounded
    /// worker pool; no-op if every requested variant is already installed or in flight.
    pub fn request_program_variants(
        &mut self,
        hash: u64,
        wgsl_body: String,
        variants: &[RasterVariant],
    ) {
        let int64 = self.targets.int64();
        let needed: Vec<RasterVariant> = dedup_variants(variants)
            .into_iter()
            .filter(|v| v.valid_for(int64))
            .filter(|&v| !self.raster.has_program_variant(hash, v))
            .filter(|&v| {
                !self
                    .programs
                    .pending
                    .iter()
                    .any(|p| p.hash == hash && p.variants.contains(&v))
            })
            .collect();
        if needed.is_empty() {
            return;
        }
        let epoch = self.programs.pool.epoch();
        let compiler = self.raster.compiler();
        self.programs.pending.push(Pending {
            hash,
            body: wgsl_body.clone(),
            variants: needed.clone(),
        });
        self.programs.pool.submit(JitJob {
            epoch,
            shape_hash: hash,
            wgsl_body,
            variants: needed,
            compiler,
        });
    }

    /// Installs finished background compiles from the current math-profile epoch; never blocks.
    pub fn poll_programs(&mut self) -> Vec<(u64, Result<(), GpuError>)> {
        let current_epoch = self.programs.pool.epoch();
        let finished = self.programs.pool.drain_results();
        let mut out = Vec::new();
        for res in finished {
            if res.epoch != current_epoch {
                continue;
            }
            if let Some(pos) = self
                .programs
                .pending
                .iter()
                .position(|p| p.hash == res.shape_hash && p.variants == res.variants)
            {
                self.programs.pending.swap_remove(pos);
            }
            let result = match res.outcome {
                Ok(prepared) => {
                    let evicted = self.raster.install(prepared);
                    self.prune_evicted_sources(&evicted);
                    if self.raster.has_program(res.shape_hash) {
                        self.programs.sources.insert(res.shape_hash, res.wgsl_body);
                    }
                    Ok(())
                }
                Err(e) => Err(e),
            };
            out.push((res.shape_hash, result));
        }
        out
    }

    /// Compiles and installs the default primary raster variant(s) of a program, blocking until
    /// ready. Additional variants compile lazily on demand when a frame or capture needs them.
    pub fn add_program_blocking(
        &mut self,
        shape_hash: u64,
        wgsl_body: &str,
    ) -> Result<(), GpuError> {
        let variants = self.default_primary_variants();
        self.add_program_variants_blocking(shape_hash, wgsl_body.to_owned(), &variants)
    }

    /// Compiles and installs `variants` for `hash`, blocking until ready.
    pub fn add_program_variants_blocking(
        &mut self,
        hash: u64,
        wgsl_body: String,
        variants: &[RasterVariant],
    ) -> Result<(), GpuError> {
        let unique = dedup_variants(variants);
        let same_body = self
            .programs
            .sources
            .get(&hash)
            .is_some_and(|s| s == &wgsl_body);
        let missing: Vec<RasterVariant> = unique
            .iter()
            .copied()
            .filter(|&v| !same_body || !self.raster.has_program_variant(hash, v))
            .collect();
        if !missing.is_empty() {
            let evicted = self
                .raster
                .add_program_variants(hash, &wgsl_body, &missing)?;
            self.prune_evicted_sources(&evicted);
        }
        if self.raster.has_program(hash) {
            self.programs.sources.insert(hash, wgsl_body);
        }
        Ok(())
    }

    /// Lazily compiles any missing `variants` for an already-registered JIT `hash`; rejects
    /// unregistered hashes with [`GpuError::InvalidInput`].
    pub(super) fn ensure_program_variants(
        &mut self,
        hash: u64,
        variants: &[RasterVariant],
    ) -> Result<(), GpuError> {
        let missing: Vec<RasterVariant> = dedup_variants(variants)
            .into_iter()
            .filter(|&v| !self.raster.has_program_variant(hash, v))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let body = self.programs.sources.get(&hash).cloned().ok_or_else(|| {
            GpuError::InvalidInput(format!("group program Jit({hash:#x}) is not installed"))
        })?;
        let evicted = self.raster.add_program_variants(hash, &body, &missing)?;
        self.prune_evicted_sources(&evicted);
        if !self.raster.has_program_for(hash, variants) {
            return Err(GpuError::InvalidInput(format!(
                "group program Jit({hash:#x}) does not fit in max_jit_pipelines ({})",
                self.raster.max_jit_pipelines()
            )));
        }
        Ok(())
    }

    /// True when at least one variant of `shape_hash` is installed.
    pub fn has_program(&self, shape_hash: u64) -> bool {
        self.raster.has_program(shape_hash)
    }

    /// True when every variant in `variants` is installed for `hash`.
    pub fn has_program_for(&self, hash: u64, variants: &[RasterVariant]) -> bool {
        self.raster.has_program_for(hash, variants)
    }

    /// Sets the LRU capacity of the JIT pipeline cache (at least 1), evicting LRU entries if
    /// shrinking below the current count.
    pub fn set_max_jit_pipelines(&mut self, cap: usize) {
        let evicted = self.raster.set_max_jit_pipelines(cap);
        self.prune_evicted_sources(&evicted);
    }

    /// Total number of LRU evictions performed on the JIT cache.
    pub fn jit_evictions(&self) -> u64 {
        self.raster.jit_evictions()
    }

    /// Number of JIT pipelines currently resident in the cache.
    pub fn jit_pipeline_count(&self) -> usize {
        self.raster.jit_pipeline_count()
    }

    /// Total number of JIT pipelines compiled and installed into this kernel's current raster pass.
    pub fn jit_compiled_count(&self) -> u64 {
        self.raster.jit_compiled_count()
    }

    /// Number of built-in (`Unscripted` + `Vm`) raster pipelines lazily compiled so far.
    pub fn builtin_pipeline_count(&self) -> usize {
        self.raster.builtin_pipeline_count()
    }

    /// Re-queues every pending async compile under the current `RasterPass::compiler()` and epoch.
    pub(super) fn requeue_pending_programs(&mut self) {
        let pending = std::mem::take(&mut self.programs.pending);
        for p in pending {
            self.request_program_variants(p.hash, p.body, &p.variants);
        }
    }
}
