//! Incremental atlas uploads: the FIFO queue behind `SceneBuffers::pump_uploads`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use pck_core::atlas::Atlas;

use super::pages::PrimPages;
use super::{len64, AtlasHandle, ATOM_BYTES, CHUNK_BYTES, FRAG_BYTES, PRIM_BYTES};
use crate::context::{GpuContext, TrackedBuffer};

/// Handle to an atlas whose upload may still be in progress.
#[derive(Clone, Debug)]
pub struct AtlasUpload {
    handle: AtlasHandle,
    remaining: Arc<AtomicU64>,
}

impl AtlasUpload {
    /// Where the atlas lives.
    pub fn handle(&self) -> AtlasHandle {
        self.handle
    }

    /// True once every byte has been handed to the queue.
    pub fn is_complete(&self) -> bool {
        self.remaining_bytes() == 0
    }

    /// Bytes not yet written.
    pub fn remaining_bytes(&self) -> u64 {
        self.remaining.load(Ordering::Acquire)
    }
}

struct Pending {
    atlas: Arc<Atlas>,
    handle: AtlasHandle,
    done: u64,
    total: u64,
    remaining: Arc<AtomicU64>,
}

/// Destination stores of one pump.
pub(super) struct Targets<'a> {
    pub prims: &'a PrimPages,
    pub fragments: &'a TrackedBuffer,
    pub atoms: &'a TrackedBuffer,
}

impl Targets<'_> {
    /// Writes `chunk` at byte offset `byte_off` of store `kind` (0 prims, 1 fragments, 2 atoms);
    /// prim writes are split at page boundaries.
    fn write(&self, ctx: &GpuContext, kind: usize, byte_off: u64, chunk: &[u8]) {
        match kind {
            0 => self.prims.write(ctx, byte_off, chunk),
            1 => ctx.queue.write_buffer(self.fragments, byte_off, chunk),
            _ => ctx.queue.write_buffer(self.atoms, byte_off, chunk),
        }
    }
}

/// FIFO of atlases waiting to be written.
#[derive(Default)]
pub(super) struct UploadQueue {
    pending: VecDeque<Pending>,
}

impl UploadQueue {
    /// Queues an atlas whose ranges are already reserved.
    pub(super) fn push(&mut self, atlas: Arc<Atlas>, handle: AtlasHandle) -> AtlasUpload {
        let total = u64::from(handle.prim_count) * PRIM_BYTES
            + u64::from(handle.frag_count) * FRAG_BYTES
            + u64::from(handle.atom_count) * ATOM_BYTES;
        let remaining = Arc::new(AtomicU64::new(total));
        if total > 0 {
            self.pending.push_back(Pending {
                atlas,
                handle,
                done: 0,
                total,
                remaining: Arc::clone(&remaining),
            });
        }
        AtlasUpload { handle, remaining }
    }

    /// Writes up to `byte_budget` bytes (rounded up to one element); returns bytes written.
    pub(super) fn pump(&mut self, ctx: &GpuContext, byte_budget: u64, t: &Targets<'_>) -> u64 {
        let mut written = 0u64;
        while written < byte_budget {
            let Some(p) = self.pending.front_mut() else {
                break;
            };
            if p.done >= p.total {
                self.pending.pop_front();
                continue;
            }
            let atlas = Arc::clone(&p.atlas);
            let h = p.handle;
            let sections: [(&[u8], usize, u64, u64); 3] = [
                (
                    bytemuck::cast_slice(&atlas.prims),
                    0,
                    u64::from(h.prim_base),
                    PRIM_BYTES,
                ),
                (
                    bytemuck::cast_slice(&atlas.fragments),
                    1,
                    u64::from(h.frag_base),
                    FRAG_BYTES,
                ),
                (
                    bytemuck::cast_slice(&atlas.atoms),
                    2,
                    u64::from(h.atom_base),
                    ATOM_BYTES,
                ),
            ];
            let mut start = 0u64;
            for (bytes, kind, base, elem) in sections {
                let len = len64(bytes.len());
                if p.done < start + len {
                    let in_off = p.done - start;
                    let want = (byte_budget - written).div_ceil(elem).saturating_mul(elem);
                    let n = want.min(CHUNK_BYTES).min(len - in_off);
                    let (a, b) = (
                        usize::try_from(in_off).unwrap_or(usize::MAX),
                        usize::try_from(in_off + n).unwrap_or(usize::MAX),
                    );
                    if let Some(chunk) = bytes.get(a..b) {
                        t.write(ctx, kind, base * elem + in_off, chunk);
                    }
                    p.done += n;
                    written += n;
                    break;
                }
                start += len;
            }
            p.remaining.store(p.total - p.done, Ordering::Release);
            if p.done >= p.total {
                self.pending.pop_front();
            }
        }
        written
    }
}
