//! Benchmark machinery on a real GPU at a small size: distribution ranks, paced timing, the
//! in-flight bound, workload R reports, the address oracle and a two-point sweep.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_bench::bench::address::address_rows;
use pck_bench::bench::r::{self, r_scene, ready_engine, RArgs};
use pck_bench::bench::sweep::{self, SweepArgs};
use pck_bench::bench::timing::{time_runs, Dist, TimingOptions};
use pck_engine::pace::FramePacer;
use pck_engine::scene::ExecDesc;
use pck_verify::suite::{SuiteOptions, SuiteReport};

fn options(tag: &str) -> SuiteOptions {
    SuiteOptions {
        width: 320,
        height: 180,
        quick: true,
        write_images: false,
        ..SuiteOptions::new(std::env::temp_dir().join(format!("pck_bench_r_{tag}")))
    }
}

fn short() -> TimingOptions {
    TimingOptions {
        warmup_frames: 16,
        runs: 2,
        min_frames: 48,
        min_seconds: 0.2,
        cycle_frames: 24,
        max_fps: Some(0.0),
        ..TimingOptions::default()
    }
}

fn row<'a>(report: &'a SuiteReport, metric: &str) -> Vec<&'a pck_verify::suite::Row> {
    let rows: Vec<_> = report
        .rows
        .iter()
        .filter(|r| r.metric.starts_with(metric))
        .collect();
    assert!(!rows.is_empty(), "no row `{metric}`");
    rows
}

#[test]
fn dist_uses_the_ceiling_rank() {
    let d = Dist::from_samples(&[5.0]);
    assert_eq!(
        (d.n, d.mean, d.p50, d.p90, d.p99, d.max),
        (1, 5.0, 5.0, 5.0, 5.0, 5.0)
    );
    let d = Dist::from_samples(&[2.0, 1.0]);
    assert_eq!(
        (d.p50, d.p90, d.p99, d.max, d.mean),
        (1.0, 2.0, 2.0, 2.0, 1.5)
    );
    let hundred: Vec<f64> = (1..=100).rev().map(f64::from).collect();
    let d = Dist::from_samples(&hundred);
    assert_eq!((d.p50, d.p90, d.p99, d.max), (50.0, 90.0, 99.0, 100.0));
    let more: Vec<f64> = (1..=101).map(f64::from).collect();
    let d = Dist::from_samples(&more);
    assert_eq!((d.p50, d.p90, d.p99, d.max), (51.0, 91.0, 100.0, 101.0));
    assert_eq!(Dist::from_samples(&[]), Dist::default());
}

#[test]
fn time_runs_reports_paced_frames() {
    let opts = options("timing");
    let scene = r_scene(&opts, ExecDesc::Jit, 22).unwrap();
    let mut engine = ready_engine(scene, &opts).unwrap();
    let timing = short();
    let runs = time_runs(&mut engine, &timing, &mut |_, _| Ok(())).unwrap();
    assert_eq!(runs.len(), 2);
    let timestamps = engine.ctx().caps.timestamp_query;
    for run in &runs {
        assert!(
            run.frames >= 48 && run.frames.is_multiple_of(24),
            "frames {}",
            run.frames
        );
        assert_eq!(run.raw_completion_ms.len(), run.frames as usize - 1);
        assert!(run.raw_completion_ms.iter().all(|v| *v > 0.0));
        assert!(run.fps > 0.0 && run.wall_seconds > 0.0);
        assert_eq!(run.raw_cpu_frame_ms.len(), run.frames as usize);
        if timestamps {
            assert!(run.gpu_timed_frames > 0, "no GPU timings");
            assert!(run.gpu_frame_ms.p50 > 0.0 && run.gpu_raster_ms.p50 > 0.0);
        }
    }
}

#[test]
fn the_pacer_keeps_two_frames_in_flight_at_most() {
    let opts = options("pacer");
    let scene = r_scene(&opts, ExecDesc::Jit, 22).unwrap();
    let mut engine = ready_engine(scene, &opts).unwrap();
    let mut pacer = FramePacer::new(2);
    for f in 0..40u64 {
        engine.step(1.0 / 120.0).unwrap();
        pacer.wait_for_slot(engine.ctx()).unwrap();
        assert!(pacer.outstanding() < 2, "slot not free at frame {f}");
        engine.render().unwrap();
        let index = engine.last_submission().cloned().unwrap();
        pacer.submitted(engine.ctx(), f, index);
        assert!(
            pacer.outstanding() <= 2,
            "{} in flight",
            pacer.outstanding()
        );
    }
    pacer.drain(engine.ctx()).unwrap();
    assert_eq!(pacer.outstanding(), 0);
}

#[test]
fn r_reports_pass_for_jit_and_vm() {
    for (exec, probes) in [(ExecDesc::Jit, true), (ExecDesc::Vm, false)] {
        let opts = options(r::exec_name(exec));
        let report = r::run(
            &RArgs {
                exec,
                q: 22,
                timing: short(),
                probes,
            },
            &opts,
        )
        .unwrap();
        for metric in [
            "min issued / B",
            "max issued / B",
            "min visible / pixels",
            "total overflow",
            "total proxy",
            "duplicates",
            "distinct / B",
            "distinct <= issued",
            "requested backend actually ran",
        ] {
            for r in row(&report, metric) {
                assert!(r.passed(), "{exec:?}: {r:?}");
            }
        }
        assert!(!report.artifacts.is_empty());
    }
}

#[test]
fn address_oracle_passes_through_q_31() {
    for q in [22, 31] {
        let opts = options("address");
        let scene = r_scene(&opts, ExecDesc::Jit, q).unwrap();
        let mut engine = ready_engine(scene, &opts).unwrap();
        let rows = address_rows(&mut engine, "surface", &format!("R q={q}"), 2048).unwrap();
        for r in &rows {
            assert!(r.passed(), "q={q}: {r:?}");
        }
    }
}

#[test]
fn a_two_point_sweep_has_no_ledger_spread() {
    let opts = options("sweep");
    let args = SweepArgs {
        exec: ExecDesc::Jit,
        qs: vec![10, 28],
        timing: short(),
        addresses: 256,
        phase_stride: 24,
    };
    let report = sweep::run(&args, &opts).unwrap();
    for r in row(&report, "ledger live bytes spread") {
        assert!(r.passed(), "{r:?}");
    }
    for r in row(&report, "integer mismatches") {
        assert!(r.passed(), "{r:?}");
    }
    for r in row(&report, "GPU frame") {
        assert!(r.passed(), "{r:?}");
    }
}

#[test]
fn the_cadence_sets_the_completion_interval() {
    let opts = options("cadence");
    let scene = r_scene(&opts, ExecDesc::Jit, 22).unwrap();
    let mut engine = ready_engine(scene, &opts).unwrap();
    // A slow grid (20 per second) so the check holds on a loaded machine: other tests of this
    // binary bake large assets on every core while this one runs.
    let paced = TimingOptions {
        max_fps: Some(20.0),
        min_frames: 24,
        ..short()
    };
    let mut paced_p50 = 0.0;
    for run in time_runs(&mut engine, &paced, &mut |_, _| Ok(())).unwrap() {
        assert_eq!(run.frames, 24);
        assert!((run.pacing_interval_ms - 50.0).abs() < 1e-9);
        assert!(
            (run.completion_ms.p50 - 50.0).abs() <= 7.5,
            "p50 {}",
            run.completion_ms.p50
        );
        // The wait for the grid is not CPU frame time.
        assert!(
            run.cpu_frame_ms.p50 < 25.0,
            "cpu p50 {}",
            run.cpu_frame_ms.p50
        );
        assert!(run.paced_sleep_ms.p50 > 0.0);
        paced_p50 = run.completion_ms.p50;
    }
    let free = TimingOptions {
        max_fps: Some(0.0),
        ..short()
    };
    for run in time_runs(&mut engine, &free, &mut |_, _| Ok(())).unwrap() {
        assert_eq!(run.pacing_interval_ms, 0.0);
        assert!(
            run.completion_ms.p50 < 0.5 * paced_p50,
            "free-running p50 {} against paced {paced_p50}",
            run.completion_ms.p50
        );
    }
}
