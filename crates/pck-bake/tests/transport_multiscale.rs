//! Multiscale exact-block transport: bijection, quality, monotone sweeps, determinism.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use glam::Mat4;
use pck_bake::exact::solve_assignment as try_solve;
use pck_bake::transport::{
    match_points, mean_sq_cost as try_cost, multiscale_match as try_multi,
    solve_points_exact as try_points,
};
use pck_bake::{compute_transport, TransportOptions};
use pck_core::hash::{pcg3d, unit_f32};
use pck_core::testing::grid_atlas;

fn solve_assignment(c: &[f64], n: usize) -> Vec<u32> {
    try_solve(c, n).unwrap()
}

fn mean_sq_cost(a: &[[f32; 3]], b: &[[f32; 3]], p: &[u32]) -> f64 {
    try_cost(a, b, p).unwrap()
}

fn multiscale_match(a: &[[f32; 3]], b: &[[f32; 3]], bl: u32, s: u32) -> Vec<u32> {
    try_multi(a, b, bl, s).unwrap()
}

fn solve_points_exact(a: &[[f64; 3]], b: &[[f64; 3]]) -> Vec<u32> {
    try_points(a, b).unwrap()
}

type P3 = [f32; 3];

fn u(seed: u32, i: usize, k: u32) -> f32 {
    unit_f32(pcg3d([seed, i as u32, k])[0])
}

fn cube_surface(seed: u32, n: usize) -> Vec<P3> {
    (0..n)
        .map(|i| {
            let mut p = [0, 1, 2].map(|k| u(seed, i, k) * 2.0 - 1.0);
            let face = (u(seed, i, 7) * 3.0) as usize % 3;
            p[face] = if u(seed, i, 8) < 0.5 { -1.0 } else { 1.0 };
            p
        })
        .collect()
}

fn sphere(seed: u32, n: usize) -> Vec<P3> {
    (0..n)
        .map(|i| {
            let z = u(seed, i, 0) * 2.0 - 1.0;
            let phi = u(seed, i, 1) * std::f32::consts::TAU;
            let r = (1.0 - z * z).sqrt();
            [r * phi.cos(), r * phi.sin(), z]
        })
        .collect()
}

fn cube(seed: u32, n: usize) -> Vec<P3> {
    (0..n)
        .map(|i| [0, 1, 2].map(|k| u(seed, i, k) * 2.0 - 1.0))
        .collect()
}

fn is_perm(p: &[u32]) -> bool {
    let mut seen = vec![false; p.len()];
    p.iter().all(|&x| {
        let ok = (x as usize) < p.len() && !seen[x as usize];
        if ok {
            seen[x as usize] = true;
        }
        ok
    })
}

fn small_exact(exact_max: u32) -> TransportOptions {
    TransportOptions {
        exact_max,
        ..TransportOptions::default()
    }
}

#[test]
fn bijection_on_two_shapes() {
    for p in [12u32, 13] {
        let n = 1usize << p;
        for (a, b) in [
            (cube_surface(1, n), sphere(2, n)),
            (cube(3, n), sphere(4, n)),
        ] {
            let perm = match_points(&a, &b, &small_exact(256)).unwrap();
            assert_eq!(perm.len(), n);
            assert!(is_perm(&perm), "P={p}");
        }
    }
}

#[test]
fn quality_close_to_exact() {
    let n = 1024;
    let a = cube_surface(5, n);
    let b = sphere(6, n);
    let exact = match_points(&a, &b, &TransportOptions::default()).unwrap();
    let multi = match_points(&a, &b, &small_exact(128)).unwrap();
    let (ce, cm) = (mean_sq_cost(&a, &b, &exact), mean_sq_cost(&a, &b, &multi));
    assert!(is_perm(&multi));
    assert!(cm >= ce * (1.0 - 1e-9), "multiscale {cm} below exact {ce}");
    assert!(cm <= 1.15 * ce, "multiscale {cm} vs exact {ce}");
}

#[test]
fn sweeps_are_monotone() {
    let a = cube_surface(7, 4096);
    let b = sphere(8, 4096);
    let mut prev = f64::INFINITY;
    for sweeps in [0u32, 1, 2, 4, 6] {
        let perm = multiscale_match(&a, &b, 6, sweeps);
        assert!(is_perm(&perm));
        let c = mean_sq_cost(&a, &b, &perm);
        assert!(c <= prev + 1e-12, "sweeps={sweeps}: {c} > {prev}");
        prev = c;
    }
}

#[test]
fn beats_identity_pairing() {
    let a = cube_surface(9, 2048);
    let b = sphere(10, 2048);
    let perm = match_points(&a, &b, &small_exact(256)).unwrap();
    let ident: Vec<u32> = (0..2048).collect();
    assert!(mean_sq_cost(&a, &b, &perm) < 0.5 * mean_sq_cost(&a, &b, &ident));
}

#[test]
fn deterministic_across_pools() {
    let a = cube_surface(11, 4096);
    let b = sphere(12, 4096);
    let o = small_exact(256);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| match_points(&a, &b, &o).unwrap())
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn atlas_to_itself_is_identity() {
    let a = grid_atlas(12, 1);
    let t = compute_transport(&a, Mat4::IDENTITY, &a, Mat4::IDENTITY, &small_exact(256)).unwrap();
    assert_eq!(t.perm, (0..4096u32).collect::<Vec<_>>());
    assert!(t.mean_sq_cost.abs() < 1e-12);
}

fn to_f64(p: &[P3]) -> Vec<[f64; 3]> {
    p.iter().map(|q| q.map(f64::from)).collect()
}

fn dense_cost(a: &[[f64; 3]], b: &[[f64; 3]]) -> Vec<f64> {
    let mut c = Vec::new();
    for p in a {
        for q in b {
            c.push((0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>());
        }
    }
    c
}

#[test]
fn block_solver_matches_reference() {
    for n in [64usize, 256] {
        let cases = [
            (cube(20, n), cube(21, n)),
            (cube_surface(22, n), sphere(23, n)),
            (sphere(24, n), cube_surface(25, n)),
        ];
        for (a, b) in cases {
            let (a, b) = (to_f64(&a), to_f64(&b));
            let c = dense_cost(&a, &b);
            let want: f64 = solve_assignment(&c, n)
                .iter()
                .enumerate()
                .map(|(i, &j)| c[i * n + j as usize])
                .sum();
            let got_perm = solve_points_exact(&a, &b);
            assert!(is_perm(&got_perm));
            let got: f64 = got_perm
                .iter()
                .enumerate()
                .map(|(i, &j)| c[i * n + j as usize])
                .sum();
            assert!(
                (got - want).abs() <= 1e-9 * want.max(1e-300),
                "n={n}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn smaller_blocks_cost_at_most_ten_percent_more() {
    let n = 4096;
    for (a, b) in [
        (cube_surface(30, n), sphere(31, n)),
        (cube(32, n), cube_surface(33, n)),
    ] {
        let small = multiscale_match(&a, &b, 6, 6);
        let big = multiscale_match(&a, &b, 8, 6);
        assert!(is_perm(&small) && is_perm(&big));
        let (cs, cb) = (mean_sq_cost(&a, &b, &small), mean_sq_cost(&a, &b, &big));
        assert!(cs <= 1.10 * cb, "block 64 {cs} vs block 256 {cb}");
    }
}

#[test]
fn multiscale_apis_reject_malformed_input() {
    let a = cube(1, 8);
    assert!(matches!(
        try_multi(&a, &a[..4], 6, 6),
        Err(pck_bake::BakeError::Transport(_))
    ));
    assert!(matches!(
        try_multi(&[], &[], 6, 6),
        Err(pck_bake::BakeError::Transport(_))
    ));
    assert!(matches!(
        try_points(&[[0.0; 3]], &[[0.0; 3], [1.0; 3]]),
        Err(pck_bake::BakeError::Transport(_))
    ));
    assert!(matches!(
        try_points(&[[f64::NAN; 3]], &[[0.0; 3]]),
        Err(pck_bake::BakeError::Transport(_))
    ));
    assert!(matches!(
        try_points(
            &[[1.0e200, 0.0, 0.0], [0.0; 3]],
            &[[-1.0e200, 0.0, 0.0], [1.0; 3]]
        ),
        Err(pck_bake::BakeError::Transport(_))
    ));
    assert!(matches!(
        try_cost(&[[f32::NAN, 0.0, 0.0]], &[[0.0; 3]], &[0]),
        Err(pck_bake::BakeError::Transport(_))
    ));
    assert!(matches!(
        try_cost(&[[0.0; 3]], &[[f32::INFINITY, 0.0, 0.0]], &[0]),
        Err(pck_bake::BakeError::Transport(_))
    ));
}

#[test]
fn solve_points_exact_avoids_inf_tiebreak_overflow() {
    let a = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.3e154, 0.0, 0.0],
        [1.3e154, 0.0, 0.0],
    ];
    let b = [
        [1.3e154, 0.0, 0.0],
        [1.3e154, 0.0, 0.0],
        [1.1e154, 0.0, 0.0],
        [1.1e154, 0.0, 0.0],
    ];
    let perm = solve_points_exact(&a, &b);
    assert!(is_perm(&perm));
    assert_ne!(perm, vec![0, 1, 2, 3]);
    assert!(perm[0] >= 2 && perm[1] >= 2 && perm[2] < 2 && perm[3] < 2);
}
