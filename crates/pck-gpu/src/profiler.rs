//! GPU timestamp profiler: marks written between stages of a frame, resolved into a ring of
//! readback buffers and picked up later without ever stalling the frame loop.
//!
//! The frame path (`begin_frame`, `mark`, `end_frame`, `after_submit`) allocates nothing of its
//! own: every slot owns its buffers, label list and map-state flag for the life of the
//! profiler. `map_async` boxes its callback inside wgpu. Timings are assembled (and allocate)
//! only in [`Profiler::harvest`] and [`Profiler::drain`].

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use crate::context::{GpuContext, TrackedBuffer};
use crate::kernel::cost::Cost;

/// Map request still outstanding.
const PENDING: u8 = 0;
/// Map request completed successfully.
const MAPPED: u8 = 1;
/// Map request failed.
const FAILED: u8 = 2;
/// Bytes of one timestamp.
const STAMP: u64 = 8;

/// GPU timings of one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameTiming {
    /// Frame index passed to [`Profiler::begin_frame`].
    pub frame: u64,
    /// Milliseconds from the first to the last mark.
    pub gpu_ms: f64,
    /// Sum of the spans labelled `raster`, in milliseconds.
    pub raster_ms: f64,
    /// Consecutive mark-to-mark spans in milliseconds, labelled by the stage that ran between.
    pub spans: Vec<(String, f64)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Free,
    Recording,
    InFlight,
}

struct Slot {
    resolve: TrackedBuffer,
    readback: TrackedBuffer,
    state: Arc<AtomicU8>,
    labels: Vec<&'static str>,
    frame: u64,
    phase: Phase,
}

/// Timestamp profiler; every method is a no-op when the device lacks timestamp queries.
pub struct Profiler {
    enabled: bool,
    active: bool,
    period_ns: f64,
    max_marks: u32,
    query: Option<wgpu::QuerySet>,
    slots: Vec<Slot>,
    next: usize,
    current: Option<usize>,
    dropped: u64,
}

impl Profiler {
    /// A profiler with room for `max_marks` marks per frame and `ring` readback slots.
    pub fn new(ctx: &GpuContext, max_marks: u32, ring: usize) -> Self {
        let wanted =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        let total_queries = u32::try_from(ring)
            .ok()
            .and_then(|r| max_marks.checked_mul(r))
            .filter(|&total| total > 0 && total <= wgpu::QUERY_SET_MAX_QUERIES);
        let enabled =
            ctx.device.features().contains(wanted) && max_marks >= 2 && total_queries.is_some();
        let mut query = None;
        let mut slots = Vec::new();
        let mut failed = false;
        if enabled {
            let size = u64::from(max_marks) * STAMP;
            for _ in 0..ring {
                let (Ok(resolve), Ok(readback)) = (
                    ctx.create_buffer(
                        "staging.timestamp.resolve",
                        size,
                        wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    ),
                    ctx.create_buffer(
                        "staging.timestamp.readback",
                        size,
                        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    ),
                ) else {
                    // Over the memory budget: run without timestamps rather than untracked.
                    failed = true;
                    break;
                };
                slots.push(Slot {
                    resolve,
                    readback,
                    state: Arc::new(AtomicU8::new(PENDING)),
                    labels: Vec::with_capacity(max_marks as usize),
                    frame: 0,
                    phase: Phase::Free,
                });
            }
            if !failed {
                if let Some(total) = total_queries {
                    query = Some(ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                        label: Some("pck timestamps"),
                        ty: wgpu::QueryType::Timestamp,
                        count: total,
                    }));
                }
            }
        }
        if failed {
            slots.clear();
        }
        Self {
            enabled: enabled && !failed && query.is_some(),
            active: false,
            period_ns: f64::from(ctx.queue.get_timestamp_period()),
            max_marks,
            query,
            slots,
            next: 0,
            current: None,
            dropped: 0,
        }
    }

    /// True when the device supports the timestamps the profiler needs.
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Turns marking on or off; inactive profilers write nothing.
    pub fn set_active(&mut self, on: bool) {
        self.active = on;
        if !on {
            self.release_current();
        }
    }

    /// Frames that were not timed because every ring slot was still pending.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Frames submitted with timestamps whose timings have not been harvested yet.
    pub fn pending(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.phase == Phase::InFlight)
            .count()
    }

    fn release_current(&mut self) {
        if let Some(slot) = self.current.take().and_then(|i| self.slots.get_mut(i)) {
            slot.phase = Phase::Free;
        }
    }

    /// Starts timing `frame`; the frame is skipped (and counted in `dropped`) when no slot is
    /// free.
    pub fn begin_frame(&mut self, frame: u64) {
        self.release_current();
        if !self.enabled || !self.active {
            return;
        }
        let n = self.slots.len();
        let found = (0..n).map(|i| (self.next + i) % n).find(|&s| {
            self.slots
                .get(s)
                .is_some_and(|slot| slot.phase == Phase::Free)
        });
        match found.and_then(|i| self.slots.get_mut(i).map(|slot| (i, slot))) {
            Some((i, slot)) => {
                slot.phase = Phase::Recording;
                slot.frame = frame;
                slot.labels.clear();
                self.current = Some(i);
            }
            None => self.dropped += 1,
        }
    }

    /// Writes a timestamp; the span that ends here is labelled `stage`.
    pub fn mark(&mut self, encoder: &mut wgpu::CommandEncoder, stage: &'static str) {
        let Some(slot_idx) = self.current else {
            return;
        };
        let (Some(query), Some(slot), Ok(slot_u32)) = (
            &self.query,
            self.slots.get_mut(slot_idx),
            u32::try_from(slot_idx),
        ) else {
            return;
        };
        let Ok(local_idx) = u32::try_from(slot.labels.len()) else {
            return;
        };
        if local_idx >= self.max_marks {
            return;
        }
        let query_idx = slot_u32 * self.max_marks + local_idx;
        encoder.write_timestamp(query, query_idx);
        slot.labels.push(stage);
    }

    /// Resolves the frame's timestamps into its ring slot.
    pub fn end_frame(&mut self, encoder: &mut wgpu::CommandEncoder, cost: &Cost) {
        let Some(slot_idx) = self.current else {
            return;
        };
        let marks = self.slots.get(slot_idx).map_or(0, |s| s.labels.len());
        if marks < 2 {
            self.release_current();
            return;
        }
        let (Ok(count), Ok(slot_u32)) = (u32::try_from(marks), u32::try_from(slot_idx)) else {
            return;
        };
        let base = slot_u32 * self.max_marks;
        if let (Some(query), Some(slot)) = (&self.query, self.slots.get(slot_idx)) {
            encoder.resolve_query_set(query, base..(base + count), &slot.resolve, 0);
            encoder.copy_buffer_to_buffer(
                &slot.resolve,
                0,
                &slot.readback,
                0,
                u64::from(count) * STAMP,
            );
            cost.note_copy();
            cost.note_copy();
        }
    }

    /// Requests the mapping of the frame's slot; call right after `queue.submit`.
    pub fn after_submit(&mut self) {
        let Some(i) = self.current.take() else {
            return;
        };
        let Some(slot) = self.slots.get_mut(i) else {
            return;
        };
        slot.state.store(PENDING, Ordering::Release);
        let writer = Arc::clone(&slot.state);
        slot.readback.map_async(wgpu::MapMode::Read, .., move |r| {
            let v = if r.is_ok() { MAPPED } else { FAILED };
            writer.store(v, Ordering::Release);
        });
        slot.phase = Phase::InFlight;
        self.next = (i + 1) % self.slots.len();
    }

    /// Reads a mapped slot into a timing and frees it.
    fn finish_slot(&mut self, i: usize) -> Option<FrameTiming> {
        let period = self.period_ns;
        let slot = self.slots.get_mut(i)?;
        slot.phase = Phase::Free;
        if slot.state.load(Ordering::Acquire) != MAPPED {
            self.dropped += 1;
            return None;
        }
        let n = slot.labels.len();
        let ticks: Vec<u64> = match slot.readback.slice(..).get_mapped_range() {
            Ok(view) => view
                .chunks_exact(8)
                .take(n)
                .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
                .collect(),
            Err(_) => Vec::new(),
        };
        slot.readback.unmap();
        if ticks.len() != n || n < 2 {
            self.dropped += 1;
            return None;
        }
        let ms = |a: u64, b: u64| b.saturating_sub(a) as f64 * period * 1.0e-6;
        let spans: Vec<(String, f64)> = ticks
            .windows(2)
            .zip(slot.labels.iter().skip(1))
            .map(|(w, label)| ((*label).to_owned(), ms(w[0], w[1])))
            .collect();
        let raster_ms = spans
            .iter()
            .filter(|(l, _)| l == "raster")
            .map(|(_, v)| v)
            .sum();
        Some(FrameTiming {
            frame: slot.frame,
            gpu_ms: ms(ticks[0], ticks[n - 1]),
            raster_ms,
            spans,
        })
    }

    fn collect(&mut self, out: &mut Vec<FrameTiming>) {
        for i in 0..self.slots.len() {
            let done = self.slots.get(i).is_some_and(|s| {
                s.phase == Phase::InFlight && s.state.load(Ordering::Acquire) != PENDING
            });
            if done {
                out.extend(self.finish_slot(i));
            }
        }
        out.sort_by_key(|t| t.frame);
    }

    /// Polls the device without blocking and returns every frame whose timings arrived, in
    /// frame order; their slots become free again.
    pub fn harvest(&mut self, ctx: &GpuContext) -> Vec<FrameTiming> {
        let mut out = Vec::new();
        if !self.enabled {
            return out;
        }
        let _ = ctx.device.poll(wgpu::PollType::Poll);
        self.collect(&mut out);
        out
    }

    /// Blocks until every pending slot is mapped and returns all timings, in frame order.
    pub fn drain(&mut self, ctx: &GpuContext) -> Vec<FrameTiming> {
        let mut out = Vec::new();
        if !self.enabled {
            return out;
        }
        for _ in 0..16 {
            let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
            self.collect(&mut out);
            if self.pending() == 0 {
                break;
            }
        }
        out
    }
}
