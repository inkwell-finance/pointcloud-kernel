//! Real-GPU fidelity measurements of workload V, the sRGB patches and convergence (quick lists).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_verify::suite::{convergence, patches, v, SuiteOptions, SuiteReport};

/// The rubric thresholds are defined at 1920x1080: the V test renders at that size.
const V_SIZE: (u32, u32) = (1920, 1080);
/// Patches and convergence are resolution independent in what they measure; half size is faster.
const SMALL_SIZE: (u32, u32) = (960, 540);

fn options(name: &str, size: (u32, u32)) -> SuiteOptions {
    SuiteOptions {
        width: size.0,
        height: size.1,
        quick: true,
        ..SuiteOptions::new(std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(name))
    }
}

fn row<'a>(report: &'a SuiteReport, case: &str, metric: &str) -> &'a pck_verify::suite::Row {
    report
        .rows
        .iter()
        .find(|r| r.case == case && r.metric.starts_with(metric))
        .unwrap_or_else(|| panic!("missing row `{case}` / `{metric}`\n{}", report.to_text()))
}

fn assert_sane(report: &SuiteReport) {
    println!("{}", report.to_text());
    assert!(!report.rows.is_empty());
    assert!(report.rows.iter().all(|r| !r.value.is_nan()), "NaN row");
}

#[test]
fn v_quick_cube_and_occluder() {
    let report = v::run(&options("fidelity_v", V_SIZE)).unwrap();
    assert_sane(&report);
    for case in ["V-cube yaw 17", "V-occluder yaw 17"] {
        assert!(
            row(&report, case, "reference G pixels").value > 0.0,
            "{case}: G empty"
        );
        for metric in [
            "hole fraction h",
            "silhouette IoU I",
            "shaded PSNR Q",
            "raw pre-fill coverage",
            "issued samples (cap",
            "logical points log2",
        ] {
            row(&report, case, metric);
        }
    }
    let occ = "V-occluder yaw 17";
    row(&report, occ, "depth agreement");
    row(&report, occ, "back-layer leakage pixels");
    row(&report, occ, "EDL darkening");
    assert_eq!(
        row(&report, occ, "bytes differing after toggling EDL back").value,
        0.0
    );
    assert!(report.failures().is_empty(), "{}", report.to_text());
}

#[test]
fn patches_flat_codes_and_linear_mix() {
    let report = patches::run(&options("fidelity_patches", SMALL_SIZE)).unwrap();
    assert_sane(&report);
    for code in [0, 10, 11, 32, 64, 128, 200, 255] {
        row(
            &report,
            &format!("sRGB patch {code}"),
            "max channel code error",
        );
    }
    for case in [
        "50:50 mix (a) vertex interpolation",
        "50:50 mix (b) texture filtering",
    ] {
        row(&report, case, "max channel code error vs 188");
    }
    assert!(report.passed(), "{}", report.to_text());
}

#[test]
fn convergence_quick_cube() {
    // Quick mode reduces the run to the cube, 4 seeds and frame counts up to 16 (see report notes).
    let report = convergence::run(&options("fidelity_convergence", SMALL_SIZE)).unwrap();
    assert_sane(&report);
    let case = "V-cube yaw 17";
    for f in [1, 2, 4, 8, 16] {
        row(&report, case, &format!("PSNR at f={f} "));
    }
    row(&report, case, "doublings where mean MSE increased");
    row(&report, case, "accumulated frames identical");
    row(&report, case, "frames whose sample address set repeats");
    assert!(
        report
            .rows
            .iter()
            .any(|r| r.metric.starts_with("PSNR(f=16)") || r.metric.starts_with("all PSNR")),
        "no improvement row"
    );
    assert!(report.failures().is_empty(), "{}", report.to_text());
}
