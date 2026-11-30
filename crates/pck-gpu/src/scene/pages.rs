//! The paged prim store: up to `PRIM_PAGES` page buffers of `page_prims` prims each.
//!
//! A single storage binding cannot exceed 2^31 - 4 bytes in wgpu, so prims live in pages and
//! shaders resolve a global index with `load_prim` (page `i >> shift`, slot `i & (page - 1)`).
//! Growing the store appends pages; only the last, partially filled page is ever reallocated.

use std::mem::size_of;

use pck_core::abi::{GpuPrim, PRIM_PAGES, PRIM_PAGE_PRIMS};

use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;

const PRIM_BYTES: u64 = size_of::<GpuPrim>() as u64;
const USAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

struct Page {
    buf: TrackedBuffer,
    cap: u64,
}

pub(super) struct PrimPages {
    pages: Vec<Page>,
    dummy: TrackedBuffer,
    page_prims: u64,
    pub(super) used: u64,
}

fn page_label(k: usize) -> String {
    format!("scene.prims.page{k}")
}

impl PrimPages {
    /// Creates the store with room for `cap` prims; `page_prims` must be a power of two.
    pub(super) fn new(ctx: &GpuContext, page_prims: u64, cap: u64) -> Result<Self, GpuError> {
        if !page_prims.is_power_of_two() || page_prims > u64::from(PRIM_PAGE_PRIMS) {
            return Err(GpuError::InvalidInput(format!(
                "prim page size {page_prims} must be a power of two of at most {PRIM_PAGE_PRIMS}"
            )));
        }
        if page_prims * PRIM_BYTES > ctx.caps.max_storage_binding {
            return Err(GpuError::TooLarge {
                what: "scene.prims.page",
                bytes: page_prims * PRIM_BYTES,
                limit: ctx.caps.max_storage_binding,
            });
        }
        let dummy = ctx.create_buffer("scene.prims.dummy", PRIM_BYTES, USAGE)?;
        let mut s = Self {
            pages: Vec::new(),
            dummy,
            page_prims,
            used: 0,
        };
        s.ensure(ctx, cap.max(1))?;
        Ok(s)
    }

    pub(super) fn page_prims(&self) -> u64 {
        self.page_prims
    }

    /// The page shift shaders must use (`log2(page_prims)`).
    pub(super) fn shift(&self) -> u32 {
        self.page_prims.trailing_zeros()
    }

    /// Prims the allocated pages can hold.
    pub(super) fn capacity(&self) -> u64 {
        self.pages.iter().map(|p| p.cap).sum()
    }

    /// Allocated page buffers in order.
    pub(super) fn buffers(&self) -> Vec<&wgpu::Buffer> {
        self.pages.iter().map(|p| &*p.buf).collect()
    }

    /// Buffer bound at page slot `k` (`0..PRIM_PAGES`): the page, or the dummy when unallocated.
    pub(super) fn bound(&self, k: usize) -> &wgpu::Buffer {
        self.pages.get(k).map_or(&*self.dummy, |p| &*p.buf)
    }

    /// Grows to hold at least `needed` prims. Returns whether any buffer changed (the bind group
    /// must be rebuilt). All allocations are made before anything is replaced, so a failure
    /// leaves the store unchanged.
    pub(super) fn ensure(&mut self, ctx: &GpuContext, needed: u64) -> Result<bool, GpuError> {
        let max_prims = self.page_prims * u64::from(PRIM_PAGES);
        if needed > max_prims {
            return Err(GpuError::TooLarge {
                what: "scene.prims",
                bytes: needed.saturating_mul(PRIM_BYTES),
                limit: max_prims * PRIM_BYTES,
            });
        }
        if needed <= self.capacity() {
            return Ok(false);
        }
        let n_pages = usize::try_from(needed.div_ceil(self.page_prims)).unwrap_or(usize::MAX);
        let mut staged: Vec<(usize, TrackedBuffer, u64)> = Vec::new();
        for k in 0..n_pages {
            let last = k + 1 == n_pages;
            let in_page = needed - (k as u64) * self.page_prims;
            let required = in_page.min(self.page_prims);
            let cur = self.pages.get(k).map(|p| p.cap);
            let new_cap = match (cur, last) {
                (Some(c), true) if c >= required => continue,
                (Some(c), true) => required.max((c * 3 / 2).min(self.page_prims)),
                (Some(c), false) if c >= self.page_prims => continue,
                (None, true) => required,
                (_, false) => self.page_prims,
            };
            let buf = ctx.create_buffer(&page_label(k), new_cap * PRIM_BYTES, USAGE)?;
            staged.push((k, buf, new_cap));
        }
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pck-scene-grow-prims"),
            });
        let mut copies = false;
        for (k, buf, _) in &staged {
            if let Some(old) = self.pages.get(*k) {
                let in_old = self
                    .used
                    .saturating_sub((*k as u64) * self.page_prims)
                    .min(old.cap);
                if in_old > 0 {
                    enc.copy_buffer_to_buffer(&old.buf, 0, buf, 0, in_old * PRIM_BYTES);
                    copies = true;
                }
            }
        }
        if copies {
            ctx.queue.submit(std::iter::once(enc.finish()));
        }
        for (k, buf, cap) in staged {
            if k < self.pages.len() {
                self.pages[k] = Page { buf, cap };
            } else {
                self.pages.push(Page { buf, cap });
            }
        }
        Ok(true)
    }

    /// Writes `data` at global byte offset `byte_off`, splitting at page boundaries.
    pub(super) fn write(&self, ctx: &GpuContext, byte_off: u64, data: &[u8]) {
        let page_bytes = self.page_prims * PRIM_BYTES;
        let (mut off, mut rest) = (byte_off, data);
        while !rest.is_empty() {
            let k = usize::try_from(off / page_bytes).unwrap_or(usize::MAX);
            let local = off % page_bytes;
            let Some(page) = self.pages.get(k) else { break };
            let n = usize::try_from(page_bytes - local)
                .unwrap_or(usize::MAX)
                .min(rest.len());
            let (head, tail) = rest.split_at(n);
            ctx.queue.write_buffer(&page.buf, local, head);
            off += n as u64;
            rest = tail;
        }
    }

    /// Reads `count` prims starting at global prim index `first`.
    pub(super) fn read(
        &self,
        ctx: &GpuContext,
        first: u64,
        count: u64,
    ) -> Result<Vec<u8>, GpuError> {
        let mut out = Vec::new();
        let (mut at, end) = (first, first + count);
        while at < end {
            let k = usize::try_from(at / self.page_prims).unwrap_or(usize::MAX);
            let page = self.pages.get(k).ok_or_else(|| {
                GpuError::InvalidInput(format!("prim {at} lies outside the allocated pages"))
            })?;
            let local = at % self.page_prims;
            let n = (self.page_prims - local).min(end - at);
            out.extend(ctx.read_buffer(&page.buf, local * PRIM_BYTES, n * PRIM_BYTES)?);
            at += n;
        }
        Ok(out)
    }
}
