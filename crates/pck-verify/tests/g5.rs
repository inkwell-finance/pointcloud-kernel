//! Gate G5 on a real GPU in quick mode: schedules, pause window, load overlap and deterministic replay.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_verify::suite::{g5, SuiteOptions};

/// Metrics that are timing dependent in a debug build; printed, not asserted.
const TIMING_ROWS: [&str; 2] = [
    "p99 interval during load / unloaded p99",
    "max interval during load / unloaded p99",
];

#[test]
fn quick_gate_g5() {
    let dir = std::env::temp_dir().join("pck_g5_suite");
    let mut opts = SuiteOptions::new(dir);
    opts.width = 640;
    opts.height = 360;
    opts.quick = true;
    opts.write_images = false;
    let report = g5::run(&opts).unwrap();
    println!("{}", report.to_text());
    let failures: Vec<String> = report
        .failures()
        .iter()
        .filter(|r| !TIMING_ROWS.contains(&r.metric.as_str()))
        .map(|r| {
            format!(
                "{} / {}: {} (threshold {})",
                r.case, r.metric, r.value, r.threshold
            )
        })
        .collect();
    assert!(
        failures.is_empty(),
        "failing rows:\n{}",
        failures.join("\n")
    );
    for metric in TIMING_ROWS {
        assert!(
            report.rows.iter().any(|r| r.metric == metric),
            "missing row `{metric}`"
        );
    }
    for metric in [
        "pacing interval ms",
        "unloaded completion p50 ms",
        "unloaded completion p99 ms",
        "loaded completion p99 ms",
        "loaded completion max ms",
    ] {
        assert!(
            report.rows.iter().any(|r| r.metric == metric),
            "missing info row `{metric}`"
        );
    }
    assert!(
        report
            .rows
            .iter()
            .any(|r| r.case == "UNPACED (information)"),
        "missing the UNPACED information rows in quick mode"
    );
    let pacing = report
        .rows
        .iter()
        .find(|r| r.metric == "pacing interval ms")
        .unwrap();
    assert!(
        (pacing.value - 1000.0 / 250.0).abs() < 1e-6,
        "pacing {}",
        pacing.value
    );
}
