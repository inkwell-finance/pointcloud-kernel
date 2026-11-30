//! Frame pacing: an even frame cadence, a bounded number of frames in flight and the
//! host-observed completion time of every submitted frame.
//!
//! A [`Cadence`] starts frames on a fixed time grid (`render.max_fps`, 250 per second by
//! default) so that frames are delivered at even intervals instead of as fast as the device
//! happens to allow at each instant; it sleeps via a high-resolution waitable timer with a
//! sub-millisecond spin tail on Windows (`std::thread::sleep` elsewhere). A [`FramePacer`] never reads
//! anything back. It registers a completion callback for each
//! submitted frame, waits for the oldest frame only when the in-flight bound would be exceeded,
//! and timestamps each completion when the device reports it.

use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant};

use pck_gpu::{GpuContext, GpuError};

use crate::error::EngineError;

/// Late frames within the last `LATE_FRAMES * 3 / 2` frames after which the cadence moves to
/// the next slower grid multiple. A short burst of preempted frames does not halve the rate;
/// frames that cannot keep the grid at all reach the quota at once.
pub const LATE_FRAMES: u32 = 16;
/// Length in frames of the window over which the cadence judges whether a faster multiple
/// would fit.
pub const CALM_FRAMES: u32 = 240;
/// A frame has ample slack for the next faster multiple when its busy time is at most this
/// fraction of that faster interval.
pub const CALM_FRACTION: f64 = 0.7;
/// Share of the frames of a window that must have ample slack for the window to count as
/// calm. Isolated slow frames do not pin the cadence to a slow grid.
pub const CALM_QUOTA: f64 = 0.95;
/// Largest number of consecutive calm windows required before moving to a faster multiple;
/// the requirement doubles each time a faster multiple had to be abandoned right away.
pub const MAX_CALM_WINDOWS: u32 = 8;

/// Starts frames on a time grid.
///
/// `wait` sleeps until the next grid point and returns. The grid interval is a whole multiple
/// of the base interval `1 / max_fps`: when frames cannot keep the current interval
/// ([`LATE_FRAMES`] late arrivals within a window half as long again) the cadence moves to the
/// next multiple, as a display at half rate does, so frames stay evenly spaced instead of
/// free-running. It moves
/// back after a window of [`CALM_FRAMES`] frames of which at least [`CALM_QUOTA`] would
/// comfortably fit the faster multiple. A slow grid lowers the load on the device, and a
/// lightly loaded graphics card may lower its clock and make frames slower still, so the way
/// back must not require every single frame to be fast. If the faster multiple has to be
/// abandoned within one window, the number of calm windows required doubles (up to
/// [`MAX_CALM_WINDOWS`]) so the cadence does not oscillate. A late frame restarts the grid at
/// the current time, so a stall is never followed by a burst of catch-up frames. With no
/// limit `wait` returns immediately. The first paced `wait` raises the calling thread to the
/// highest thread priority ([`crate::os::raise_frame_thread`]): a frame thread works for a
/// fraction of a millisecond per frame and must not wait behind other threads to do it.
#[derive(Clone, Copy, Debug)]
pub struct Cadence {
    base: Option<Duration>,
    multiple: u32,
    late_frames: u32,
    late_window: u32,
    calm_frames: u32,
    next: Option<Instant>,
    /// One bit per recent frame, newest lowest: set when the frame arrived late.
    late_bits: u32,
    raised: bool,
    /// Frames seen and frames with ample slack in the current window.
    seen: u32,
    calm: u32,
    /// Consecutive calm windows so far and how many are required.
    calm_windows: u32,
    need_windows: u32,
    /// Frames since the last move to a faster multiple.
    since_faster: u32,
    #[cfg(windows)]
    sleeper: spin_sleep::SpinSleeper,
}

impl Cadence {
    /// A cadence of at most `max_fps` frames per second; `0` (or a non-finite or negative
    /// value) is unlimited.
    pub fn new(max_fps: f32) -> Self {
        Self::with_policy(max_fps, LATE_FRAMES, CALM_FRAMES)
    }

    /// Like [`Cadence::new`] with an explicit late-frame quota for moving to a slower multiple
    /// (`late_frames` late arrivals within `late_frames * 3 / 2` frames, at most 32) and window
    /// length for moving back to a faster one (`calm_frames`); both at least 1.
    pub fn with_policy(max_fps: f32, late_frames: u32, calm_frames: u32) -> Self {
        let base = (max_fps.is_finite() && max_fps > 0.0)
            .then(|| Duration::try_from_secs_f64(1.0 / f64::from(max_fps)).ok())
            .flatten();
        let late_frames = late_frames.clamp(1, 32);
        Self {
            base,
            multiple: 1,
            late_frames,
            late_window: (late_frames + late_frames / 2).min(32),
            calm_frames: calm_frames.max(1),
            next: None,
            late_bits: 0,
            raised: false,
            seen: 0,
            calm: 0,
            calm_windows: 0,
            need_windows: 1,
            since_faster: u32::MAX,
            #[cfg(windows)]
            sleeper: spin_sleep::SpinSleeper::default(),
        }
    }

    /// The base grid interval `1 / max_fps`, `None` when unlimited.
    pub fn interval(&self) -> Option<Duration> {
        self.base
    }

    /// The current grid multiple: frames start every `multiple` base intervals.
    pub fn multiple(&self) -> u32 {
        self.multiple
    }

    /// Forgets the grid and the adaptation state; the next `wait` returns immediately and
    /// starts a new grid at the base interval.
    pub fn reset(&mut self) {
        self.next = None;
        self.multiple = 1;
        self.late_bits = 0;
        self.seen = 0;
        self.calm = 0;
        self.calm_windows = 0;
        self.need_windows = 1;
        self.since_faster = u32::MAX;
    }

    /// Sleeps until `due` using a Windows high-resolution waitable timer plus a sub-millisecond
    /// spin tail (`std::thread::sleep` on non-Windows targets).
    fn sleep_until(&self, due: Instant) {
        #[cfg(windows)]
        {
            self.sleeper.sleep_until(due);
        }
        #[cfg(not(windows))]
        {
            if let Some(rem) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(rem);
            }
        }
    }

    /// Waits until the next grid point (using high-resolution waitable timers on Windows),
    /// advances the grid and adapts the grid multiple to how the frames have been keeping up.
    pub fn wait(&mut self) {
        let Some(base) = self.base else {
            return;
        };
        if !self.raised {
            self.raised = true;
            crate::os::raise_frame_thread();
        }
        let interval = base.saturating_mul(self.multiple);
        let now = Instant::now();
        self.late_bits <<= 1;
        self.since_faster = self.since_faster.saturating_add(1);
        self.seen += 1;
        let due = match self.next {
            None => now,
            Some(due) if now <= due => {
                // On time: the frame was busy for `interval - slack`.
                let busy = interval.saturating_sub(due - now);
                let faster = base.saturating_mul((self.multiple - 1).max(1));
                if busy.as_secs_f64() <= CALM_FRACTION * faster.as_secs_f64() {
                    self.calm += 1;
                }
                self.sleep_until(due);
                due
            }
            Some(_) => {
                self.late_bits |= 1;
                now
            }
        };
        let window_mask = if self.late_window >= 32 {
            u32::MAX
        } else {
            (1u32 << self.late_window) - 1
        };
        if (self.late_bits & window_mask).count_ones() >= self.late_frames {
            // A faster multiple that fails within one window was tried too early.
            self.need_windows = if self.since_faster < self.calm_frames {
                (self.need_windows * 2).min(MAX_CALM_WINDOWS)
            } else {
                1
            };
            self.multiple += 1;
            self.late_bits = 0;
            self.seen = 0;
            self.calm = 0;
            self.calm_windows = 0;
        } else if self.seen >= self.calm_frames {
            let calm_window = f64::from(self.calm) >= CALM_QUOTA * f64::from(self.seen);
            self.calm_windows = if calm_window {
                self.calm_windows + 1
            } else {
                0
            };
            self.seen = 0;
            self.calm = 0;
            if self.multiple > 1 && self.calm_windows >= self.need_windows {
                self.multiple -= 1;
                self.calm_windows = 0;
                self.since_faster = 0;
            }
        }
        let next_interval = base.saturating_mul(self.multiple);
        self.next = due.checked_add(next_interval);
    }
}

/// Tracks submitted frames and when the host observed each one complete.
pub struct FramePacer {
    max_outstanding: usize,
    inflight: VecDeque<(u64, Option<wgpu::SubmissionIndex>)>,
    tx: Sender<(u64, Instant)>,
    rx: Receiver<(u64, Instant)>,
    completed: Vec<(u64, Instant)>,
}

impl FramePacer {
    /// A pacer that keeps at most `max_outstanding` frames in flight (at least one).
    pub fn new(max_outstanding: usize) -> Self {
        let (tx, rx) = channel();
        Self {
            max_outstanding: max_outstanding.max(1),
            inflight: VecDeque::new(),
            tx,
            rx,
            completed: Vec::new(),
        }
    }

    /// Frames submitted and not yet observed complete.
    pub fn outstanding(&self) -> usize {
        self.inflight.len()
    }

    /// `(frame, completion time)` of every frame observed complete, in completion order.
    pub fn completed(&self) -> &[(u64, Instant)] {
        &self.completed
    }

    /// Forgets recorded completions (frames in flight are kept).
    pub fn clear_completed(&mut self) {
        self.completed.clear();
    }

    /// Blocks until fewer than the bound are in flight, so one more frame may be submitted.
    ///
    /// # Errors
    /// [`EngineError::Gpu`] when the device reports an error while waiting.
    pub fn wait_for_slot(&mut self, ctx: &GpuContext) -> Result<(), EngineError> {
        self.collect(ctx, None)?;
        while self.inflight.len() >= self.max_outstanding {
            self.wait_oldest(ctx)?;
        }
        Ok(())
    }

    /// Records that `frame` was submitted as `index`. Call [`FramePacer::wait_for_slot`] first.
    pub fn submitted(&mut self, ctx: &GpuContext, frame: u64, index: wgpu::SubmissionIndex) {
        let tx = self.tx.clone();
        ctx.queue.on_submitted_work_done(move || {
            // The receiver lives as long as the pacer; a send after it is gone is harmless.
            let _ = tx.send((frame, Instant::now()));
        });
        self.inflight.push_back((frame, Some(index)));
    }

    /// Blocks until every submitted frame has completed.
    ///
    /// # Errors
    /// [`EngineError::Gpu`] when the device reports an error while waiting.
    pub fn drain(&mut self, ctx: &GpuContext) -> Result<(), EngineError> {
        while !self.inflight.is_empty() {
            self.wait_oldest(ctx)?;
        }
        Ok(())
    }

    /// Waits for the oldest frame in flight, then records every completion reported so far.
    fn wait_oldest(&mut self, ctx: &GpuContext) -> Result<(), EngineError> {
        let Some((oldest, index)) = self.inflight.front().cloned() else {
            return Ok(());
        };
        if let Some(index) = index {
            ctx.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(index),
                    timeout: None,
                })
                .map_err(poll_error)?;
        }
        self.collect(ctx, Some(oldest))
    }

    /// Moves reported completions into the record. With `oldest_done = Some(oldest)` the waited
    /// oldest frame is known complete even if its callback has not been delivered through `rx` yet.
    fn collect(&mut self, ctx: &GpuContext, oldest_done: Option<u64>) -> Result<(), EngineError> {
        if oldest_done.is_none() {
            ctx.device.poll(wgpu::PollType::Poll).map_err(poll_error)?;
        }
        self.drain_rx(oldest_done);
        if let Some(message) = ctx.take_device_error() {
            return Err(EngineError::Gpu(GpuError::InvalidInput(message)));
        }
        Ok(())
    }

    /// Drains `rx` and records completions only for frames still in `inflight`, synthesizing a
    /// completion for `oldest_done` only if it is still at the front of `inflight`.
    fn drain_rx(&mut self, oldest_done: Option<u64>) {
        while let Ok((frame, at)) = self.rx.try_recv() {
            if let Some(pos) = self.inflight.iter().position(|(f, _)| *f == frame) {
                self.inflight.remove(pos);
                self.completed.push((frame, at));
            }
        }
        if let Some(oldest) = oldest_done {
            if self.inflight.front().is_some_and(|(f, _)| *f == oldest) {
                self.inflight.pop_front();
                self.completed.push((oldest, Instant::now()));
            }
        }
    }
}

fn poll_error(e: wgpu::PollError) -> EngineError {
    EngineError::Gpu(GpuError::Readback(format!("device poll failed: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delayed_callback_after_wait_oldest_is_not_duplicated() {
        let mut pacer = FramePacer::new(2);
        pacer.inflight.push_back((1, None));
        // wait_oldest completed frame 1 before its callback arrived on tx.
        pacer.drain_rx(Some(1));
        assert_eq!(pacer.outstanding(), 0);
        assert_eq!(pacer.completed().len(), 1);
        assert_eq!(pacer.completed()[0].0, 1);

        // The delayed callback now arrives on tx and must not be recorded a second time.
        pacer.tx.send((1, Instant::now())).ok();
        pacer.drain_rx(None);
        assert_eq!(pacer.outstanding(), 0);
        assert_eq!(pacer.completed().len(), 1);
    }

    #[test]
    fn out_of_order_callback_does_not_skip_synthesizing_waited_oldest() {
        let mut pacer = FramePacer::new(2);
        pacer.inflight.push_back((1, None));
        pacer.inflight.push_back((2, None));
        // Frame 2's callback arrives while frame 1 is still waiting for its callback.
        pacer.tx.send((2, Instant::now())).ok();
        pacer.drain_rx(Some(1));
        assert_eq!(pacer.outstanding(), 0);
        let frames: Vec<u64> = pacer.completed().iter().map(|(f, _)| *f).collect();
        assert_eq!(frames, vec![2, 1]);

        // Delayed callback for frame 1 arrives later: must not duplicate.
        pacer.tx.send((1, Instant::now())).ok();
        pacer.drain_rx(None);
        assert_eq!(pacer.completed().len(), 2);
    }

    #[test]
    fn huge_base_interval_wait_never_panics_on_multiple_or_instant_add() {
        for fps in [1e-12_f32, 1e-16_f32, 1e-19_f32] {
            let mut c = Cadence::with_policy(fps, 1, 5);
            assert!(c.interval().is_some());
            c.multiple = 4;
            c.next = Some(Instant::now());
            c.wait();
            c.next = Instant::now().checked_add(Duration::from_millis(1));
            c.wait();
        }
    }
}
