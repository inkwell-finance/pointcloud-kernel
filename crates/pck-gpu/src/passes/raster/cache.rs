//! Bounded LRU cache of compiled specialized (JIT) raster pipelines.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::RasterVariant;

/// Default upper bound on cached `(shape_hash, variant)` JIT compute pipelines.
pub const DEFAULT_MAX_JIT_PIPELINES: usize = 128;

struct Entry {
    pipeline: Arc<wgpu::ComputePipeline>,
    last_used: AtomicU64,
}

/// Bounded LRU cache keyed by `(shape_hash, RasterVariant)` with lock-free read-side touch.
pub struct JitCache {
    entries: HashMap<(u64, RasterVariant), Entry>,
    capacity: usize,
    clock: AtomicU64,
    eviction_count: u64,
    total_compiled_count: u64,
}

impl Default for JitCache {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_JIT_PIPELINES)
    }
}

impl JitCache {
    /// Creates an empty cache holding at most `capacity.max(1)` pipelines.
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            capacity: capacity.max(1),
            clock: AtomicU64::new(0),
            eviction_count: 0,
            total_compiled_count: 0,
        }
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    /// Configured maximum number of cached pipelines.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of pipelines currently resident in the cache.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no JIT pipelines are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Total number of LRU evictions performed so far.
    pub fn eviction_count(&self) -> u64 {
        self.eviction_count
    }

    /// Total number of compiled JIT pipelines installed into this cache.
    pub fn total_compiled_count(&self) -> u64 {
        self.total_compiled_count
    }

    /// Updates the maximum capacity (clamped to at least 1), evicting LRU entries immediately
    /// when shrinking. Returns the shape hashes touched by eviction.
    pub fn set_capacity(&mut self, cap: usize) -> Vec<u64> {
        self.capacity = cap.max(1);
        self.evict_to_capacity()
    }

    /// Fetches `(hash, variant)`, advancing its LRU timestamp on hit.
    pub fn get(&self, hash: u64, variant: RasterVariant) -> Option<Arc<wgpu::ComputePipeline>> {
        let entry = self.entries.get(&(hash, variant))?;
        entry.last_used.store(self.tick(), Ordering::Relaxed);
        Some(Arc::clone(&entry.pipeline))
    }

    /// True when `(hash, variant)` is cached (does not alter LRU recency).
    pub fn contains(&self, hash: u64, variant: RasterVariant) -> bool {
        self.entries.contains_key(&(hash, variant))
    }

    /// True when at least one variant of `hash` is cached.
    pub fn has_any(&self, hash: u64) -> bool {
        self.entries.keys().any(|&(h, _)| h == hash)
    }

    /// True when `hash` is cached and every variant in `variants` is resident.
    pub fn has_all(&self, hash: u64, variants: &[RasterVariant]) -> bool {
        if variants.is_empty() {
            return self.has_any(hash);
        }
        variants.iter().all(|&v| self.contains(hash, v))
    }

    /// Every `(shape_hash, cached variants)` currently resident in the cache.
    pub fn installed_variants(&self) -> Vec<(u64, Vec<RasterVariant>)> {
        let mut by_hash: HashMap<u64, Vec<RasterVariant>> = HashMap::new();
        for &(hash, variant) in self.entries.keys() {
            by_hash.entry(hash).or_default().push(variant);
        }
        by_hash.into_iter().collect()
    }

    /// Installs one compiled pipeline for `(hash, variant)`, bumping `total_compiled_count` and
    /// evicting LRU entries if over capacity. Returns the shape hashes touched by eviction.
    pub fn insert(
        &mut self,
        hash: u64,
        variant: RasterVariant,
        pipeline: wgpu::ComputePipeline,
    ) -> Vec<u64> {
        self.total_compiled_count += 1;
        let now = self.tick();
        self.entries.insert(
            (hash, variant),
            Entry {
                pipeline: Arc::new(pipeline),
                last_used: AtomicU64::new(now),
            },
        );
        self.evict_to_capacity()
    }

    fn evict_to_capacity(&mut self) -> Vec<u64> {
        let mut evicted = Vec::new();
        while self.entries.len() > self.capacity {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(&(h, v), e)| (e.last_used.load(Ordering::Relaxed), h, v as u8))
                .map(|(&k, _)| k);
            let Some(key) = victim else {
                break;
            };
            self.entries.remove(&key);
            self.eviction_count += 1;
            evicted.push(key.0);
        }
        evicted
    }
}
