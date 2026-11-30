//! Specialized (JIT) point programs: staged WGSL emission, lazy per-variant requesting,
//! background compilation, installation and LRU eviction sync.

use std::collections::{HashMap, HashSet};

use pck_core::isa::wgsl_jit_staged;
use pck_gpu::passes::raster::RasterVariant;
use pck_gpu::Kernel;

use super::Engine;
use crate::error::EngineError;
use crate::objects::ProgramInfo;
use crate::scene::ExecDesc;

const ALL_VARIANTS: [RasterVariant; 9] = [
    RasterVariant::FastU64,
    RasterVariant::FastDepth,
    RasterVariant::FastColor,
    RasterVariant::HqDepth,
    RasterVariant::HqColor,
    RasterVariant::Additive,
    RasterVariant::Capture,
    RasterVariant::PickFast,
    RasterVariant::PickHq,
];

/// Unique bit position for a [`RasterVariant`] in a `u16` bitmask.
fn variant_bit(v: RasterVariant) -> u16 {
    let shift = match v {
        RasterVariant::FastU64 => 0,
        RasterVariant::FastDepth => 1,
        RasterVariant::FastColor => 2,
        RasterVariant::HqDepth => 3,
        RasterVariant::HqColor => 4,
        RasterVariant::Additive => 5,
        RasterVariant::Capture => 6,
        RasterVariant::PickFast => 7,
        RasterVariant::PickHq => 8,
    };
    1u16 << shift
}

fn variants_mask(variants: &[RasterVariant]) -> u16 {
    variants.iter().fold(0u16, |acc, &v| acc | variant_bit(v))
}

/// Subset of bits in `mask` whose `(hash, variant)` pipeline is currently resident in `kernel`.
pub(super) fn installed_mask(kernel: &Kernel, hash: u64, mask: u16) -> u16 {
    let mut out = 0u16;
    for v in ALL_VARIANTS {
        let bit = variant_bit(v);
        if (mask & bit) != 0 && kernel.has_program_for(hash, &[v]) {
            out |= bit;
        }
    }
    out
}

/// Bookkeeping of specialized point program compiles.
#[derive(Default)]
pub(super) struct JitState {
    /// Per-shape bitmask of `RasterVariant`s already handed to the kernel (or found invalid).
    pub requested: HashMap<u64, u16>,
    /// Per-shape `(in-flight background job count, in-flight variant bitmask)`.
    pub inflight: HashMap<u64, (u32, u16)>,
    /// Shapes whose WGSL generation or compile failed under the current math profile / exec mode.
    pub failed: HashSet<u64>,
    /// Last observed `Kernel::jit_evictions()` counter.
    pub last_evictions: u64,
    /// New programs or variants may be needed by the object table.
    pub dirty: bool,
}

impl Engine {
    /// Sets the LRU capacity of the kernel's JIT pipeline cache (clamped to at least 1),
    /// evicting LRU entries immediately when shrinking.
    pub fn set_max_jit_pipelines(&mut self, cap: usize) {
        self.max_jit_pipelines = cap.max(1);
        self.kernel.set_max_jit_pipelines(cap);
        self.jit.dirty = true;
    }

    /// Number of compiled JIT pipelines currently resident in the kernel's cache.
    pub fn jit_pipeline_count(&self) -> usize {
        self.kernel.jit_pipeline_count()
    }

    /// Total number of JIT pipelines compiled and installed into the kernel's current raster pass.
    pub fn jit_compiled_count(&self) -> u64 {
        self.kernel.jit_compiled_count()
    }

    /// Total number of LRU evictions performed on the kernel's JIT cache.
    pub fn jit_evictions(&self) -> u64 {
        self.kernel.jit_evictions()
    }

    /// Drains finished background compiles, syncs LRU cache evictions, and requests only the
    /// missing raster variants needed for the current render mode and object blends.
    ///
    /// `exec = vm` only drains any already in-flight compiles. `exec = jit` compiles on the
    /// calling thread and reports a failed compile; `exec = auto` compiles in the background and
    /// an object whose compile failed stays on the interpreter.
    pub(super) fn service_programs(&mut self) -> Option<EngineError> {
        let exec = self.scene.render.exec;
        let strict = exec == ExecDesc::Jit;
        let mut error = None;
        self.poll_inflight(strict, &mut error);
        if exec == ExecDesc::Vm {
            return None;
        }
        if self.sync_evictions() {
            self.jit.dirty = true;
        }
        if self.jit.dirty {
            self.jit.dirty = false;
            self.request_missing_variants(strict, &mut error);
            if strict {
                // Blocking compiles can evict older variants; keep `requested` in sync.
                let _ = self.sync_evictions();
            }
        }
        error
    }

    fn poll_inflight(&mut self, strict: bool, error: &mut Option<EngineError>) {
        if self.jit.inflight.is_empty() {
            return;
        }
        for (hash, result) in self.kernel.poll_programs() {
            let mut done = false;
            if let Some((count, bits)) = self.jit.inflight.get_mut(&hash) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    done = true;
                } else {
                    *bits &= !installed_mask(&self.kernel, hash, *bits);
                }
            }
            if done {
                self.jit.inflight.remove(&hash);
            }
            if let Err(e) = result {
                self.jit.failed.insert(hash);
                if strict {
                    error.get_or_insert(EngineError::from(e));
                }
            }
        }
    }

    /// Prunes any evicted `(hash, variant)` bits from `requested` when `Kernel::jit_evictions()`
    /// advances; returns true if at least one tracked bit was removed.
    fn sync_evictions(&mut self) -> bool {
        let evictions = self.kernel.jit_evictions();
        if evictions == self.jit.last_evictions {
            return false;
        }
        self.jit.last_evictions = evictions;
        let kernel = &self.kernel;
        let inflight = &self.jit.inflight;
        let failed = &self.jit.failed;
        let mut pruned = false;
        self.jit.requested.retain(|&hash, mask| {
            if failed.contains(&hash) {
                return true;
            }
            let inflight_bits = inflight.get(&hash).map_or(0, |&(_, b)| b);
            let keep = installed_mask(kernel, hash, *mask) | (*mask & inflight_bits);
            if keep != *mask {
                pruned = true;
                *mask = keep;
            }
            *mask != 0
        });
        pruned
    }

    fn request_missing_variants(&mut self, strict: bool, error: &mut Option<EngineError>) {
        let mode = self.raster_mode();
        let programs = self.objects.programs();
        let mut plan: Vec<(ProgramInfo, Vec<RasterVariant>)> = Vec::with_capacity(programs.len());
        let mut live_occupied = 0usize;
        for program in programs {
            if self.jit.failed.contains(&program.shape_hash) {
                continue;
            }
            let (has_opaque, has_additive) = self.objects.program_blends(program.shape_hash);
            let needed = self
                .kernel
                .needed_variants_for(mode, has_opaque, has_additive);
            if needed.is_empty() || needed.len() > self.max_jit_pipelines {
                continue;
            }
            let inflight_bits = if strict {
                0
            } else {
                self.jit
                    .inflight
                    .get(&program.shape_hash)
                    .map_or(0, |&(_, b)| b)
            };
            for &v in &needed {
                if self.kernel.has_program_for(program.shape_hash, &[v])
                    || (inflight_bits & variant_bit(v)) != 0
                {
                    live_occupied += 1;
                }
            }
            plan.push((program, needed));
        }
        let mut budget = self.max_jit_pipelines.saturating_sub(live_occupied);
        for (program, needed) in plan {
            let hash = program.shape_hash;
            let req_mask = self.jit.requested.get(&hash).copied().unwrap_or(0);
            let inflight_bits = if strict {
                0
            } else {
                self.jit.inflight.get(&hash).map_or(0, |&(_, b)| b)
            };
            let mut installed_bits = 0u16;
            let mut missing = Vec::new();
            for &v in &needed {
                let bit = variant_bit(v);
                if self.kernel.has_program_for(hash, &[v]) {
                    installed_bits |= bit;
                } else if (req_mask & bit) == 0 && (inflight_bits & bit) == 0 {
                    missing.push(v);
                }
            }
            if installed_bits != 0 {
                *self.jit.requested.entry(hash).or_insert(0) |= installed_bits;
            }
            if missing.is_empty() || missing.len() > budget {
                continue;
            }
            let missing_mask = variants_mask(&missing);
            let body = match wgsl_jit_staged(&program.code) {
                Ok(body) => body,
                Err(e) => {
                    self.jit.failed.insert(hash);
                    *self.jit.requested.entry(hash).or_insert(0) |= missing_mask;
                    if strict {
                        error.get_or_insert(EngineError::from(e));
                    }
                    continue;
                }
            };
            *self.jit.requested.entry(hash).or_insert(0) |= missing_mask;
            budget -= missing.len();
            if strict {
                if let Err(e) = self
                    .kernel
                    .add_program_variants_blocking(hash, body, &missing)
                {
                    self.jit.failed.insert(hash);
                    error.get_or_insert(EngineError::from(e));
                }
            } else {
                self.kernel.request_program_variants(hash, body, &missing);
                let entry = self.jit.inflight.entry(hash).or_insert((0, 0));
                entry.0 += 1;
                entry.1 |= missing_mask;
            }
        }
    }
}
