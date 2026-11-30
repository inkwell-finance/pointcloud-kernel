//! Frame cadence: an even grid, no catch-up bursts, no limit when disabled.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::time::{Duration, Instant};

use pck_engine::pace::Cadence;

#[test]
fn unlimited_cadence_never_waits() {
    for fps in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let mut c = Cadence::new(fps);
        assert!(c.interval().is_none(), "max_fps {fps}");
        let start = Instant::now();
        for _ in 0..10_000 {
            c.wait();
        }
        assert!(start.elapsed() < Duration::from_millis(50), "max_fps {fps}");
    }
}

#[test]
fn frames_start_on_the_grid() {
    let mut c = Cadence::new(200.0);
    assert_eq!(c.interval(), Some(Duration::from_secs_f64(1.0 / 200.0)));
    c.wait(); // The first wait starts the grid and returns at once.
    let start = Instant::now();
    let frames = 60;
    for _ in 0..frames {
        c.wait();
    }
    let elapsed = start.elapsed().as_secs_f64();
    let expected = f64::from(frames) / 200.0;
    // Sleeping may overshoot a little per frame but the grid does not drift: the total is
    // the grid length within a couple of intervals, never shorter than it by an interval.
    assert!(
        elapsed >= expected - 0.005 && elapsed <= expected + 0.03,
        "{frames} frames at 200 per second took {elapsed:.4} s, expected about {expected:.4} s"
    );
}

#[test]
fn a_stall_is_not_followed_by_a_burst() {
    let mut c = Cadence::new(100.0);
    c.wait();
    c.wait();
    // Miss several grid points.
    std::thread::sleep(Duration::from_millis(60));
    let resumed = Instant::now();
    c.wait(); // Late by more than one interval: the grid restarts here, without sleeping.
    assert!(resumed.elapsed() < Duration::from_millis(5));
    let start = Instant::now();
    for _ in 0..5 {
        c.wait();
    }
    // Five frames after the restart take five intervals, not zero (no catch-up burst).
    let elapsed = start.elapsed().as_secs_f64();
    assert!(
        elapsed >= 0.045,
        "five paced frames took only {elapsed:.4} s"
    );
}

#[test]
fn reset_starts_a_new_grid() {
    let mut c = Cadence::new(50.0);
    c.wait();
    c.reset();
    let start = Instant::now();
    c.wait();
    assert!(start.elapsed() < Duration::from_millis(5));
}

#[test]
fn frames_that_cannot_keep_the_grid_move_to_the_next_multiple_and_back() {
    // 100 per second (10 ms grid); slower after 2 late frames, faster after 5 calm frames.
    let mut c = Cadence::with_policy(100.0, 2, 5);
    c.wait();
    assert_eq!(c.multiple(), 1);
    // Frames that take 14 ms cannot keep a 10 ms grid: after two late arrivals the cadence
    // doubles its interval, and 14 ms frames then arrive on time on the 20 ms grid.
    let mut starts = Vec::new();
    for _ in 0..12 {
        std::thread::sleep(Duration::from_millis(14));
        c.wait();
        starts.push(Instant::now());
    }
    assert_eq!(c.multiple(), 2, "14 ms frames settle on the 20 ms grid");
    let tail: Vec<f64> = starts[6..]
        .windows(2)
        .map(|w| (w[1] - w[0]).as_secs_f64() * 1000.0)
        .collect();
    for interval in &tail {
        assert!(
            (interval - 20.0).abs() <= 4.0,
            "paced intervals {tail:?} should be about 20 ms"
        );
    }
    // 14 ms of work does not fit 0.7 x 10 ms, so the cadence stays on the 20 ms grid.
    assert_eq!(c.multiple(), 2);
    // Light frames (2 ms) fit the faster grid: after five calm frames it moves back.
    for _ in 0..8 {
        std::thread::sleep(Duration::from_millis(2));
        c.wait();
    }
    assert_eq!(c.multiple(), 1, "light frames return to the base grid");
}

#[test]
fn cadence_250hz_median_interval_is_near_4ms_without_15ms_quantization() {
    let mut c = Cadence::new(250.0);
    c.wait();
    let mut intervals = Vec::with_capacity(80);
    let mut prev = Instant::now();
    for _ in 0..80 {
        c.wait();
        let now = Instant::now();
        intervals.push(now.duration_since(prev).as_secs_f64() * 1000.0);
        prev = now;
    }
    intervals.sort_by(f64::total_cmp);
    let p50 = intervals[intervals.len() / 2];
    let p99 = intervals[(intervals.len() * 99) / 100];
    assert!(
        (3.7..=4.5).contains(&p50),
        "250 Hz p50={p50:.3} ms (expected ~4.0 ms)"
    );
    assert!(
        p99 / p50.max(1e-6) <= 2.0,
        "250 Hz jitter p99/p50={:.2} (p50={p50:.3} ms, p99={p99:.3} ms)",
        p99 / p50
    );
    assert_eq!(c.multiple(), 1);
}

#[test]
fn cadence_sleeper_handles_past_due_after_stall() {
    let mut c = Cadence::new(250.0);
    c.wait();
    c.wait();
    std::thread::sleep(Duration::from_millis(25));
    let t0 = Instant::now();
    c.wait();
    let past_due_wait = t0.elapsed();
    assert!(
        past_due_wait < Duration::from_millis(2),
        "past-due wait took {past_due_wait:?}, expected immediate return"
    );
    let start = Instant::now();
    for _ in 0..10 {
        c.wait();
    }
    let elapsed = start.elapsed().as_secs_f64();
    assert!(
        (0.036..=0.06).contains(&elapsed),
        "10 frames after stall took {elapsed:.4} s, expected ~0.040 s"
    );
    assert_eq!(c.multiple(), 1);
}

#[test]
fn cadence_is_copy_and_reset_works() {
    fn assert_copy<T: Copy>(v: T) -> T {
        v
    }
    let mut c = Cadence::new(250.0);
    c.wait();
    let mut copied = assert_copy(c);
    copied.reset();
    let t0 = Instant::now();
    copied.wait();
    assert!(t0.elapsed() < Duration::from_millis(2));
}

#[test]
fn tiny_and_huge_positive_max_fps_never_panic() {
    for fps in [1e-25_f32, f32::MIN_POSITIVE, 5.42e-20, f32::MAX] {
        let mut scene = pck_engine::scene::SceneDesc::default();
        scene.render.max_fps = fps;
        assert!(
            scene.validate().is_ok(),
            "validate failed for max_fps={fps}"
        );
        let mut c = Cadence::new(scene.render.max_fps);
        c.wait();
        c.wait();
    }
    for fps in [1e-12_f32, 1e-16_f32, 1e-19_f32] {
        let mut scene = pck_engine::scene::SceneDesc::default();
        scene.render.max_fps = fps;
        assert!(
            scene.validate().is_ok(),
            "validate failed for max_fps={fps}"
        );
        let mut c = Cadence::new(scene.render.max_fps);
        // First wait starts the grid without sleeping and exercises saturating/checked Duration math.
        c.wait();
    }
    assert!(Cadence::new(1e-25).interval().is_none());
    assert!(Cadence::new(f32::MIN_POSITIVE).interval().is_none());
}
