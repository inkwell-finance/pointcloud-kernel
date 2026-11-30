//! Fixed per-frame encode cost of `Kernel::render`: the steady-state frame records a bounded
//! number of passes, dispatches, bind-group sets and buffer writes, creates no new ledgered
//! resource, and renders the same bytes as the cold first frame.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "kernel/support.rs"]
mod support;

use std::sync::OnceLock;

use pck_gpu::kernel::{FrameCommandCounts, RasterMode};
use pck_gpu::{ContextOptions, GpuContext};
use support::*;

/// Frames rendered before a frame counts as steady (caches filled, parameters written).
const WARM: u32 = 4;

fn steady(r: &mut Rig, g: &pck_core::abi::GpuGlobals) -> FrameCommandCounts {
    for _ in 0..WARM {
        r.frame(RasterMode::Fast, g);
    }
    r.kernel.frame_command_counts()
}

/// Upper bounds of a steady FAST frame with one group; the standard post chain with `edl`
/// off runs hole_fill (2 dispatches), coverage, energy and tonemap plus the output encode in
/// one compute pass. `extra` is 1 on devices without 64-bit atomics (a second raster dispatch).
fn assert_steady(c: FrameCommandCounts, extra: u32) {
    assert_eq!(c.bind_groups_created, 0, "{c:?}");
    assert!(c.passes <= 4, "{c:?}");
    assert!(c.dispatches <= 15 + extra, "{c:?}");
    assert!(c.pipeline_sets <= 14 + extra, "{c:?}");
    assert!(c.bind_group_sets <= 19 + extra, "{c:?}");
    assert!(c.buffer_writes <= 1, "{c:?}");
    assert!(c.clears_and_copies <= 5, "{c:?}");
    assert!(c.passes >= 4 && c.dispatches >= 12, "{c:?}");
}

#[test]
fn steady_frame_stays_within_the_command_budget() {
    let mut r = rig_on(ctx(), W, H);
    r.flat();
    let c = steady(&mut r, &flat_globals());
    assert_steady(c, u32::from(!ctx().caps.int64_atomics));
}

#[test]
fn steady_frame_without_int64_stays_within_the_command_budget() {
    let mut r = rig_on(ctx_no64(), W, H);
    r.flat();
    let c = steady(&mut r, &flat_globals());
    assert_steady(c, 1);
}

#[test]
fn first_frame_writes_parameters_once_and_steady_frames_do_not() {
    let mut r = rig_on(ctx(), W, H);
    r.flat();
    r.frame(RasterMode::Fast, &flat_globals());
    let first = r.kernel.frame_command_counts();
    let steady = steady(&mut r, &flat_globals());
    assert!(
        first.buffer_writes > steady.buffer_writes,
        "{first:?} {steady:?}"
    );
    assert_eq!(steady.buffer_writes, 1, "only the globals change per frame");
}

#[test]
fn steady_frames_create_no_ledgered_resources() {
    static PRIVATE: OnceLock<GpuContext> = OnceLock::new();
    // A context of its own: the ledger is per context and other tests allocate concurrently.
    let private: &'static GpuContext = PRIVATE.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("kernel tests need a hardware GPU adapter: {e}"))
    });
    let mut r = rig_on(private, W, H);
    r.flat();
    let timed = r.kernel.profiler().enabled();
    r.kernel.profiler().set_active(timed);
    let g = flat_globals();
    steady(&mut r, &g);
    let (live, peak) = (private.ledger.live_bytes(), private.ledger.peak_bytes());
    for _ in 0..3 {
        r.frame(RasterMode::Fast, &g);
        let _ = r.kernel.profiler().harvest(private);
    }
    assert_eq!(private.ledger.live_bytes(), live);
    assert_eq!(private.ledger.peak_bytes(), peak);
    if timed {
        assert!(r.kernel.frame_command_counts().clears_and_copies <= 7);
    }
    let _ = r.kernel.profiler().drain(private);
}

#[test]
fn steady_frames_after_a_resize_create_no_ledgered_resources() {
    static PRIVATE: OnceLock<GpuContext> = OnceLock::new();
    let private: &'static GpuContext = PRIVATE.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("kernel tests need a hardware GPU adapter: {e}"))
    });
    let mut r = rig_on(private, W, H);
    r.flat();
    steady(&mut r, &flat_globals());
    r.kernel.resize(private, &r.scene, 128, 64).unwrap();
    let g = globals(128, 64, 1, 32.0, 0);
    let c = steady(&mut r, &g);
    assert_steady(c, u32::from(!private.caps.int64_atomics));
    let live = private.ledger.live_bytes();
    for _ in 0..3 {
        r.frame(RasterMode::Fast, &g);
    }
    assert_eq!(private.ledger.live_bytes(), live);
    assert_eq!(r.kernel.read_pixels(private).unwrap().len(), 128 * 64 * 4);
}

#[test]
fn cold_first_frame_and_steady_frame_render_the_same_bytes() {
    let g = flat_globals();
    let mut r = rig_on(ctx(), W, H);
    r.flat();
    r.frame(RasterMode::Fast, &g);
    let cold = r.pixels();
    check_flat(&cold, &r.depth(), rect(W, H, T0, 1.0), COL_A, 3.0, "cold");
    for _ in 0..WARM {
        r.frame(RasterMode::Fast, &g);
    }
    assert!(
        cold == r.pixels(),
        "steady frame differs from the cold frame"
    );
    let timed = r.kernel.profiler().enabled();
    r.kernel.profiler().set_active(timed);
    r.frame(RasterMode::Fast, &g);
    assert!(cold == r.pixels(), "profiled frame differs");
    let _ = r.kernel.profiler().drain(ctx());
}
