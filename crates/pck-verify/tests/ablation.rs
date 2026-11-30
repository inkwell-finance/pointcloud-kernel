//! The ablation suite on a real GPU in `quick` mode (C1 on the sphere, C2 on one pair).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_verify::suite::ablation;
use pck_verify::suite::{SuiteOptions, SuiteReport};

fn options() -> SuiteOptions {
    SuiteOptions {
        width: 640,
        height: 360,
        quick: true,
        write_images: false,
        ..SuiteOptions::new(std::env::temp_dir().join("pck_ablation_suite_test"))
    }
}

fn count(report: &SuiteReport, case: &str, prefix: &str) -> usize {
    report
        .rows
        .iter()
        .filter(|r| r.case.starts_with(case) && r.metric.starts_with(prefix))
        .count()
}

#[test]
fn quick_ablation_registers_first_and_c1_c2_benefits_pass() {
    let opts = options();
    let report = ablation::run(&opts).unwrap();
    eprintln!("{}", report.to_text());

    // Registration: one note per contribution that ran, written before any measurement.
    for tag in [
        "C1 registered before measuring",
        "C2 registered before measuring",
        "C7 registered before measuring",
    ] {
        assert!(
            report.notes.iter().any(|n| n.starts_with(tag)),
            "missing registration note `{tag}`"
        );
    }
    assert!(!report
        .notes
        .iter()
        .any(|n| n.starts_with("C3") || n.starts_with("C4") || n.starts_with("C5")));
    let registered =
        std::fs::read_to_string(opts.out_dir.join("ablation_registration.txt")).unwrap();
    assert!(
        report.notes.join("\n").starts_with(&registered),
        "registration file must be the notes written before measuring"
    );
    assert!(report.notes.iter().any(|n| n.starts_with("input hash C1")));
    assert_eq!(
        report.artifacts.first().map(String::as_str),
        Some("ablation_registration.txt")
    );

    // Every pair has three candidate values, three baseline values and three benefit rows.
    for (case, metric) in [
        ("C1 ", "raw hole fraction"),
        ("C2 ", "transport cost D"),
        ("C7 ", "shaded PSNR dB"),
    ] {
        assert_eq!(
            count(&report, case, &format!("candidate {metric}")),
            3,
            "{case}"
        );
        assert_eq!(
            count(&report, case, &format!("baseline {metric}")),
            3,
            "{case}"
        );
        assert_eq!(
            count(&report, case, &format!("benefit {metric}")),
            3,
            "{case}"
        );
    }

    // The benefit rows pass: at least 10% relative improvement in every paired run.
    let benefit: Vec<_> = report
        .rows
        .iter()
        .filter(|r| r.metric.starts_with("benefit"))
        .collect();
    assert_eq!(benefit.len(), 9);
    for row in benefit {
        assert!(row.passed(), "{} / {}: {}", row.case, row.metric, row.value);
        assert!(row.value.is_finite());
    }
    assert!(report.passed(), "{}", report.to_text());
}
