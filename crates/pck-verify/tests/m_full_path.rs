//! The non-quick M code path (all-pairs probe, endpoint comparisons, relabel holdout) for one
//! ordered pair at P = 8, q = 4, so the full run cannot break unseen.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_verify::suite::{m, SuiteOptions};

#[test]
fn full_path_one_pair_small_size() {
    let mut opts = SuiteOptions::new(std::env::temp_dir().join("pck_m_full_path"));
    opts.width = 320;
    opts.height = 180;
    opts.write_images = false;
    let report = m::full_pair(&opts, "cube", "torus").unwrap();
    println!("{}", report.to_text());
    for metric in [
        "pre-completion probe: invalid points",
        "pre-completion pinned t=0 field probe, transported addresses",
        "pre-completion pinned t=1-2^-24 (largest pinned) field probe",
        "union height error vs 0.8 H, projected original vertices (px)",
        "union height error vs 0.8 H, decoded endpoint masks (px)",
        "completed vs target-only",
        "completed vs first settled frame",
        "completed field probe at target addresses (identity map applied)",
        "matched-identity samples differing",
    ] {
        assert!(
            report
                .rows
                .iter()
                .any(|r| r.metric.contains(metric) || r.case.contains(metric)),
            "missing row containing `{metric}`"
        );
    }
    // At P=8, q=4 (4096 points) the decoded-mask height is information; the projected-vertex
    // height rows are gated.
    let kind = |m: &str| -> Vec<pck_verify::suite::Compare> {
        report
            .rows
            .iter()
            .filter(|r| r.metric == m)
            .map(|r| r.compare)
            .collect()
    };
    let mask = kind("union height error vs 0.8 H, decoded endpoint masks (px)");
    assert_eq!(mask.len(), 2);
    assert!(mask.iter().all(|c| *c == pck_verify::suite::Compare::Info));
    let verts = kind("union height error vs 0.8 H, projected original vertices (px)");
    assert_eq!(verts.len(), 2);
    assert!(verts
        .iter()
        .all(|c| *c == pck_verify::suite::Compare::AtMost));
    assert!(report.failures().is_empty(), "{}", report.to_text());
}
