//! Real-GPU test of the independent ceilings of workload R: the kernels reproduce the product's
//! own destination, the throughputs are finite and positive, and the raw atomic is at least as
//! fast as the direct kernel.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use pck_bench::ceiling::{measure, run, CeilingArgs};
use pck_engine::scene::ExecDesc;
use pck_engine::{Engine, EngineOptions};
use pck_gpu::{ContextOptions, GpuContext};
use pck_verify::suite::SuiteOptions;
use pck_verify::workloads::workload_r;

const W: u32 = 320;
const H: u32 = 180;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pck-ceiling-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn row_value(rows: &[pck_verify::suite::Row], metric: &str) -> f64 {
    rows.iter()
        .find(|r| r.metric == metric)
        .unwrap_or_else(|| panic!("no row `{metric}`"))
        .value
}

#[test]
fn ceilings_validate_against_the_product_frame() {
    let dir = scratch("measure");
    let mut workload = workload_r(&dir, W, H, 22).unwrap();
    workload.scene.render.exec = ExecDesc::Jit;
    let ctx = GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("the ceiling test needs a hardware GPU adapter: {e}"));
    let mut engine = Engine::new(ctx, workload.scene, EngineOptions::default()).unwrap();
    assert!(engine.settle(2_000_000).unwrap(), "workload R settles");

    let args = CeilingArgs {
        q: 22,
        frame: 60,
        repeats: 1,
        prior_ceiling: None,
    };
    let (c, rows) = measure(&mut engine, &args).unwrap();
    for row in &rows {
        assert!(row.passed(), "row fails: {row:?}");
    }
    for metric in [
        "direct kernel samples whose address is missing from the product capture",
        "product samples missing from the direct kernel",
        "direct kernel samples whose depth differs by more than 1e-5 relative",
        "direct kernel samples whose packed colour differs by more than 1 code (same pixel)",
        "atomic kernel pixels differing from the direct kernel",
    ] {
        assert_eq!(row_value(&rows, metric), 0.0, "{metric}");
    }
    assert!(c.valid_samples > 0 && u64::from(c.valid_samples) <= u64::from(W) * u64::from(H));
    for v in [c.atomic_per_s, c.direct_per_s] {
        assert!(v.is_finite() && v > 0.0, "throughput {v}");
    }
    assert!(
        c.atomic_per_s >= c.direct_per_s,
        "raw atomic {} must not be slower than the direct kernel {}",
        c.atomic_per_s,
        c.direct_per_s
    );
    assert!([64, 128, 256].contains(&c.best_workgroup));
    assert!([1, 4, 8].contains(&c.best_lanes));
    assert!(engine.ctx().take_device_error().is_none());
}

#[test]
fn ceiling_suite_reports_product_ratios_and_raw_runs() {
    let out = scratch("suite");
    let mut opts = SuiteOptions::new(out.clone());
    opts.width = W;
    opts.height = H;
    opts.write_images = false;
    let args = CeilingArgs {
        q: 22,
        frame: 60,
        repeats: 1,
        prior_ceiling: None,
    };
    let report = run(&args, &opts).unwrap();
    let t_j = row_value(&report.rows, "T_j samples/s");
    let t_v = row_value(&report.rows, "T_v samples/s");
    let c = row_value(&report.rows, "C used samples/s");
    for v in [t_j, t_v, c] {
        assert!(v.is_finite() && v > 0.0, "throughput {v}");
    }
    assert!(
        c >= row_value(
            &report.rows,
            "C_direct samples/s (best eligible direct cell)"
        )
    );
    assert!(c >= t_j);
    assert!(row_value(&report.rows, "T_j / C >= 0.50") <= 1.0 + 1e-12);
    let json = out.join(format!("ceiling_{W}x{H}_raw.json"));
    let text = std::fs::read_to_string(&json).unwrap();
    assert!(text.contains("run_pass_seconds") && text.contains("jit_raster_ms"));
}

#[test]
fn ceiling_policy_is_the_maximum_with_and_without_a_prior() {
    use pck_bench::ceiling::choose_ceiling;
    assert_eq!(choose_ceiling(2.0e9, 1.0e9, None), 2.0e9);
    assert_eq!(choose_ceiling(2.0e9, 3.0e9, None), 3.0e9);
    assert_eq!(choose_ceiling(2.0e9, 3.0e9, Some(4.29489e9)), 4.29489e9);
    assert_eq!(choose_ceiling(2.0e9, 3.0e9, Some(1.0e9)), 3.0e9);
    assert_eq!(choose_ceiling(2.0e9, 1.0e9, Some(f64::NAN)), 2.0e9);
}
