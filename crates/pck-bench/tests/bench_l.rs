//! Workload L bench on a small fixture: oracle rows, the typed budget refusal, bake
//! determinism across thread counts and the resource monitor.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;
use std::time::Duration;

use pck_bake::bake_asset;
use pck_bench::bench::l::{bake_options, ensure_files, import_and_bake, run, LArgs};
use pck_bench::bench::memory::refusal_case;
use pck_bench::bench::sysmon::Monitor;
use pck_gpu::ContextOptions;
use pck_verify::suite::{SuiteOptions, SuiteReport};

const TRIANGLES: u64 = 20_000;
const POINTS: u64 = 50_000;

fn scratch(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("pck-bench-l-{}-{name}", std::process::id()))
}

fn options(dir: PathBuf) -> SuiteOptions {
    SuiteOptions {
        width: 320,
        height: 180,
        quick: true,
        write_images: false,
        ..SuiteOptions::new(dir)
    }
}

fn args() -> LArgs {
    LArgs {
        triangles_m: 0.02,
        points_m: 0.05,
        ..LArgs::default()
    }
}

fn row_passes(report: &SuiteReport, metric: &str) -> usize {
    let rows: Vec<_> = report
        .rows
        .iter()
        .filter(|r| r.metric.contains(metric))
        .collect();
    assert!(!rows.is_empty(), "no row matches `{metric}`");
    for r in &rows {
        assert!(r.passed(), "row failed: {r:?}");
    }
    rows.len()
}

#[test]
fn counts_bounds_coverage_and_strip_rows_pass() {
    let opts = options(scratch("run"));
    let report = run(&args(), &opts).unwrap();
    for metric in [
        "triangles imported",
        "vertices imported",
        "points imported",
        "imported bounds max abs diff",
        "baked bounds max abs diff",
        "baked area relative diff",
        "baked geometry prims",
        "baked prims below max_prims",
        "input ids not represented",
        "baked prims decoding to no input id",
        "baked prims in no leaf fragment",
        "resolved depth on covered pixels",
        "projected height abs error",
        "projected centre x abs error",
        "projected centre y abs error",
        "decoded mask height abs error",
        "pixels with depth",
        "ledger peak",
    ] {
        row_passes(&report, metric);
    }
    assert_eq!(row_passes(&report, "import seconds"), 2);
    assert_eq!(row_passes(&report, "bake seconds"), 2);
    assert_eq!(row_passes(&report, "resolved depth on covered pixels"), 3);
    // Only the process-CPU utilisation rows may miss their threshold on a bake this short.
    for r in report.failures() {
        assert!(
            r.metric.contains("process CPU time"),
            "unexpected failure: {r:?}"
        );
    }
}

#[test]
fn budget_refusal_is_typed_and_never_exceeds_the_budget() {
    let dir = scratch("refusal");
    let (mesh, _) = ensure_files(&dir, TRIANGLES, POINTS).unwrap();
    let atlas = import_and_bake(&mesh, 14, 0).unwrap().atlas;
    let ctx = ContextOptions::default();
    let mut report = SuiteReport::new("refusal");
    refusal_case(&mut report, &ctx, "L-mesh", &atlas).unwrap();
    assert_eq!(row_passes(&report, "typed budget error returned"), 1);
    assert_eq!(row_passes(&report, "ledger peak GiB <= budget"), 1);
    let typed = report
        .rows
        .iter()
        .find(|r| r.metric == "typed budget error returned")
        .unwrap();
    assert_eq!(typed.value, 1.0);
}

#[test]
fn bake_is_byte_identical_for_one_and_all_workers() {
    let dir = scratch("determinism");
    let (mesh, points) = ensure_files(&dir, TRIANGLES, POINTS).unwrap();
    for path in [mesh, points] {
        let scene = import_and_bake(&path, 14, 0).unwrap().scene;
        let one = bake_asset(&scene, &bake_options(14, 1)).unwrap();
        let all = bake_asset(&scene, &bake_options(14, 0)).unwrap();
        assert_eq!(one.content_hash, all.content_hash);
        assert_eq!(one.prims.len(), all.prims.len());
        assert_eq!(one.fragments.len(), all.fragments.len());
        assert_eq!(one.atoms.len(), all.atoms.len());
        assert_eq!(one.total_area.to_bits(), all.total_area.to_bits());
        assert_eq!(format!("{:?}", one.bounds), format!("{:?}", all.bounds));
        assert_eq!(
            pck_bake::bake::content_hash(&one),
            pck_bake::bake::content_hash(&all)
        );
    }
}

#[test]
fn monitor_reports_a_working_set() {
    let monitor = Monitor::start(false);
    let ballast = vec![1u8; 16 << 20];
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(ballast.iter().map(|&b| u64::from(b)).sum::<u64>(), 16 << 20);
    let peaks = monitor.stop().unwrap();
    assert!(peaks.peak_working_set_bytes > 0);
    assert!(peaks.samples >= 2);
    assert!(!peaks.cpu_peak_percent.is_empty());
}
