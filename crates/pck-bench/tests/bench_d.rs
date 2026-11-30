//! Workload D benchmark and the work-item overflow probe on a real GPU at 640x360.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use pck_bench::bench::d::{self, cell_rect, grid, DArgs, Rect};
use pck_bench::bench::overflow::{self, OverflowArgs};
use pck_bench::bench::timing::TimingOptions;
use pck_verify::suite::{Row, SuiteOptions, SuiteReport};

/// A fresh scratch directory unique to this test.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pck-bench-d-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn options(name: &str) -> SuiteOptions {
    SuiteOptions {
        width: 640,
        height: 360,
        write_images: false,
        ..SuiteOptions::new(scratch(name))
    }
}

fn row<'a>(report: &'a SuiteReport, metric: &str) -> &'a Row {
    report
        .rows
        .iter()
        .find(|r| r.metric == metric)
        .unwrap_or_else(|| panic!("no row `{metric}` in\n{}", report.to_text()))
}

fn short_timing(k: u32) -> TimingOptions {
    let cycle = 24u32;
    let dt = TimingOptions::default().dt;
    let loop_frames = (d::longest_loop_seconds(k) / f64::from(dt)).ceil() as u32 + 1;
    TimingOptions {
        warmup_frames: 16,
        runs: 1,
        min_frames: loop_frames.div_ceil(cycle) * cycle,
        min_seconds: 0.2,
        cycle_frames: cycle,
        max_fps: Some(0.0),
        ..TimingOptions::default()
    }
}

#[test]
fn cell_layout_matches_hand_computed_grids() {
    assert_eq!(grid(64, 1920, 1080), (11, 6));
    assert_eq!(grid(1000, 1920, 1080), (43, 24));
    let first = cell_rect(0, 64, 1920, 1080);
    assert_eq!(
        first,
        Rect {
            x0: 0,
            y0: 0,
            x1: 175,
            y1: 180
        }
    );
    // Cell 12 is column 1 of row 1.
    let second_row = cell_rect(12, 64, 1920, 1080);
    assert_eq!((second_row.x0, second_row.y0), (174, 180));
    // Cell 63 is column 8 of the last row: x1 = ceil(9 * 1920 / 11) = 1571.
    let last = cell_rect(63, 64, 1920, 1080);
    assert_eq!((last.x1, last.y1), (1571, 1080));
    // Cell 999 is column 10 of row 23: x1 = ceil(11 * 1920 / 43) = 492.
    let large = cell_rect(999, 1000, 1920, 1080);
    assert_eq!((large.x1, large.y1), (492, 1080));
    assert!(large.x0 < large.x1 && large.y0 < large.y1);
}

fn run_d(k: u32, name: &str) -> SuiteReport {
    let args = DArgs {
        k,
        exec: None,
        level: None,
        timing: short_timing(k),
    };
    let opts = options(name);
    let report = d::run(&args, &opts).unwrap();
    println!("{}", report.to_text());
    let level = row(&report, "chosen hierarchy level").value;
    assert!((0.0..=9.0).contains(&level), "level {level}");
    let backend = row(&report, "chosen backend (0 vm, 1 jit, 2 auto)").value;
    assert!(backend == 0.0 || backend == 1.0, "backend {backend}");
    assert!(report.notes.iter().any(|n| n.starts_with("selection")));
    assert_eq!(
        row(&report, "objects missing a depth hit (worst capture)").value,
        0.0
    );
    assert!(row(&report, "combined hit mask fraction (worst capture)").passed());
    assert!(row(&report, "changed pixels inside the probed object's cell").passed());
    assert!(row(&report, "changed pixels outside the probed object's cell").passed());
    assert!(row(&report, "distinct script source texts").passed());
    assert!(row(&report, "run script seconds (shortest run) vs longest loop").passed());
    assert!(opts
        .out_dir
        .join(format!("bench_d{k}_640x360_raw.json"))
        .is_file());
    report
}

#[test]
fn d16_selects_and_validates() {
    run_d(16, "d16");
}

#[test]
fn d16_paced_run_follows_the_cadence() {
    let args = DArgs {
        k: 16,
        exec: None,
        level: None,
        timing: TimingOptions {
            // A slow grid so the check also holds while other tests load the machine.
            max_fps: Some(25.0),
            ..short_timing(16)
        },
    };
    let report = d::run(&args, &options("d16-paced")).unwrap();
    println!("{}", report.to_text());
    let p50 = row(&report, "completion p50 ms (worst run)").value;
    assert!((p50 - 40.0).abs() <= 6.0, "paced completion p50 {p50} ms");
    assert!((row(&report, "pacing interval ms").value - 40.0).abs() < 0.01);
    row(&report, "paced sleep p50 ms");
    row(&report, "GPU frame p50 / effective pacing interval");
    row(&report, "frames later than their grid point (fraction)");
    row(&report, "unpaced fps (median over runs)");
}

#[test]
fn d64_selects_and_validates() {
    run_d(64, "d64");
}

#[test]
fn overflow_drops_items_without_exceeding_the_budget() {
    let report = overflow::run(
        &OverflowArgs {
            frames: 24,
            divisor: 8,
        },
        &options("overflow"),
    )
    .unwrap();
    println!("{}", report.to_text());
    assert!(row(&report, "dropped work items > 0").passed());
    assert!(row(&report, "max issued / B").passed());
    assert!(row(&report, "device errors == 0").passed());
    assert!(row(
        &report,
        "bytes differing from the clean run at the same phase after restoring"
    )
    .passed());
    assert!(row(&report, "guard words read").passed());
    assert!(row(&report, "guard words changed == 0").passed());
}
