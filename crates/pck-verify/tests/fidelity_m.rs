//! Workload M fidelity suite on a real GPU, plus the independent assignment solver against brute force.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_verify::suite::m::assign::{solve, SplitMix64};
use pck_verify::suite::{m, SuiteOptions};

/// Minimum over all permutations by recursion.
fn brute(cost: &[f64], n: usize) -> f64 {
    fn go(cost: &[f64], n: usize, row: usize, used: &mut [bool], sum: f64, best: &mut f64) {
        if row == n {
            *best = best.min(sum);
            return;
        }
        for col in 0..n {
            if !used[col] {
                used[col] = true;
                go(cost, n, row + 1, used, sum + cost[row * n + col], best);
                used[col] = false;
            }
        }
    }
    let mut best = f64::INFINITY;
    go(cost, n, 0, &mut vec![false; n], 0.0, &mut best);
    best
}

#[test]
fn solver_matches_brute_force() {
    let hand = [4.0, 1.0, 3.0, 2.0, 0.0, 5.0, 3.0, 2.0, 2.0];
    let (assignment, total) = solve(&hand, 3);
    assert_eq!(total, 5.0);
    assert_eq!(assignment, vec![1, 0, 2]);

    let mut rng = SplitMix64::new(17);
    for n in [6usize, 7] {
        for trial in 0..20 {
            let cost: Vec<f64> = (0..n * n)
                .map(|_| (rng.next_u64() % 10_000) as f64 / 100.0)
                .collect();
            let (assignment, total) = solve(&cost, n);
            let mut seen = vec![false; n];
            for &c in &assignment {
                assert!(!seen[c], "column used twice");
                seen[c] = true;
            }
            let recomputed: f64 = assignment
                .iter()
                .enumerate()
                .map(|(i, &c)| cost[i * n + c])
                .sum();
            assert!((recomputed - total).abs() < 1e-9);
            let best = brute(&cost, n);
            assert!(
                (total - best).abs() < 1e-9,
                "n = {n} trial {trial}: {total} vs {best}"
            );
        }
    }
}

#[test]
fn quick_suite_passes() {
    let dir = std::env::temp_dir().join("pck_fidelity_m_suite");
    let mut opts = SuiteOptions::new(dir);
    opts.width = 640;
    opts.height = 360;
    opts.quick = true;
    opts.write_images = false;
    let report = m::run(&opts).unwrap();
    println!("{}", report.to_text());
    let failures: Vec<String> = report
        .failures()
        .iter()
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
}
