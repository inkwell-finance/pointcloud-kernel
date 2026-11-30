//! Transport oracles: exact assignment, approximate matching quality, determinism.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use glam::{Mat4, Vec3};
use pck_bake::exact::solve_assignment as try_solve;
use pck_bake::transport::{bisection_match as try_bisect, match_points, mean_sq_cost as try_cost};
use pck_bake::types::TransportMode;
use pck_bake::{compute_transport, BakeError, TransportOptions};
use pck_core::hash::{pcg3d, unit_f32};
use pck_core::testing::grid_atlas;

type P3 = [f32; 3];

fn solve_assignment(c: &[f64], n: usize) -> Vec<u32> {
    try_solve(c, n).unwrap()
}

fn mean_sq_cost(a: &[[f32; 3]], b: &[[f32; 3]], p: &[u32]) -> f64 {
    try_cost(a, b, p).unwrap()
}

fn bisection_match(a: &[[f32; 3]], b: &[[f32; 3]]) -> Vec<u32> {
    try_bisect(a, b).unwrap()
}

fn u(seed: u32, i: usize, k: u32) -> f32 {
    unit_f32(pcg3d([seed, i as u32, k])[0])
}

fn cube(seed: u32, n: usize) -> Vec<P3> {
    (0..n)
        .map(|i| [0, 1, 2].map(|k| u(seed, i, k) * 2.0 - 1.0))
        .collect()
}

fn cube_surface(seed: u32, n: usize) -> Vec<P3> {
    cube(seed, n)
        .into_iter()
        .enumerate()
        .map(|(i, mut p)| {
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

fn shuffle(p: &[P3]) -> Vec<P3> {
    let n = p.len();
    (0..n).map(|i| p[(i * 37 + 11) % n]).collect()
}

fn dense(a: &[P3], b: &[P3]) -> Vec<f64> {
    let mut c = Vec::new();
    for p in a {
        for q in b {
            c.push((0..3).map(|k| f64::from(p[k] - q[k]).powi(2)).sum::<f64>());
        }
    }
    c
}

fn optimal(a: &[P3], b: &[P3]) -> f64 {
    let perm = solve_assignment(&dense(a, b), a.len());
    mean_sq_cost(a, b, &perm)
}

fn approx_opts() -> TransportOptions {
    TransportOptions {
        exact_max: 0,
        ..TransportOptions::default()
    }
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

fn mat_cost(c: &[f64], n: usize, p: &[u32]) -> f64 {
    p.iter()
        .enumerate()
        .map(|(i, &j)| c[i * n + j as usize])
        .sum()
}

#[test]
fn hand_matrix() {
    let c = [4.0, 1.0, 3.0, 2.0, 0.0, 5.0, 3.0, 2.0, 2.0];
    // Unique optimum: 0->1 (1), 1->0 (2), 2->2 (2) = 5.
    assert_eq!(solve_assignment(&c, 3), vec![1, 0, 2]);
}

#[test]
fn small_matches_brute_force() {
    fn perms(cur: &mut Vec<u32>, rest: &mut Vec<u32>, out: &mut Vec<Vec<u32>>) {
        if rest.is_empty() {
            out.push(cur.clone());
            return;
        }
        for i in 0..rest.len() {
            let x = rest.remove(i);
            cur.push(x);
            perms(cur, rest, out);
            cur.pop();
            rest.insert(i, x);
        }
    }
    let mut all = Vec::new();
    perms(&mut Vec::new(), &mut (0..6).collect(), &mut all);
    assert_eq!(all.len(), 720);
    for s in 0..50u32 {
        let c: Vec<f64> = (0..36)
            .map(|i| f64::from(u(s + 100, i, 0)) * 10.0)
            .collect();
        let brute = all
            .iter()
            .map(|p| mat_cost(&c, 6, p))
            .fold(f64::INFINITY, f64::min);
        let got = solve_assignment(&c, 6);
        assert!(is_perm(&got));
        assert!((mat_cost(&c, 6, &got) - brute).abs() < 1e-9);
    }
}

#[test]
fn large_matrix_beats_random() {
    let n = 200;
    let c: Vec<f64> = (0..n * n).map(|i| f64::from(u(5, i, 0))).collect();
    let got = solve_assignment(&c, n);
    assert!(is_perm(&got));
    let cost = mat_cost(&c, n, &got);
    let ident: Vec<u32> = (0..n as u32).collect();
    assert!(cost <= mat_cost(&c, n, &ident));
    for t in 0..1000usize {
        let mut p = ident.clone();
        for i in (1..n).rev() {
            let j = (pcg3d([t as u32, i as u32, 9])[0] as usize) % (i + 1);
            p.swap(i, j);
        }
        assert!(cost <= mat_cost(&c, n, &p));
    }
}

#[test]
fn default_path_is_exact() {
    let a = cube(1, 256);
    let b = sphere(2, 256);
    let perm = match_points(&a, &b, &TransportOptions::default()).unwrap();
    assert!(is_perm(&perm));
    let got = mean_sq_cost(&a, &b, &perm);
    let want = optimal(&a, &b);
    assert!((got - want).abs() <= 1e-9 * want);
}

fn pairs(n: usize) -> Vec<(Vec<P3>, Vec<P3>)> {
    let s = cube(30, n);
    let (sn, cs) = (31.0f32.to_radians().sin(), 31.0f32.to_radians().cos());
    let moved: Vec<P3> = s
        .iter()
        .map(|p| {
            let (x, y) = (p[0] * 0.65, p[1]);
            [x * cs - y * sn, x * sn + y * cs, p[2]]
        })
        .collect();
    vec![
        (cube(10, n), cube(11, n)),
        (cube_surface(12, n), sphere(13, n)),
        (s, shuffle(&moved)),
    ]
}

#[test]
fn approximate_quality() {
    for n in [256usize, 512] {
        for (a, b) in pairs(n) {
            let perm = match_points(&a, &b, &approx_opts()).unwrap();
            assert!(is_perm(&perm));
            let got = mean_sq_cost(&a, &b, &perm);
            let opt = optimal(&a, &b);
            let bis = mean_sq_cost(&a, &b, &bisection_match(&a, &b));
            assert!(got <= 1.15 * opt, "n={n}: {got} vs optimal {opt}");
            assert!(got <= bis + 1e-12, "n={n}: {got} vs bisection {bis}");
        }
    }
}

#[test]
fn translation_recovered() {
    let a = cube(40, 256);
    let b = shuffle(
        &a.iter()
            .map(|p| [p[0] + 0.3, p[1], p[2]])
            .collect::<Vec<_>>(),
    );
    for opts in [TransportOptions::default(), approx_opts()] {
        let perm = match_points(&a, &b, &opts).unwrap();
        assert!(is_perm(&perm));
        assert!((mean_sq_cost(&a, &b, &perm) - 0.09).abs() < 1e-6);
    }
}

#[test]
fn identity_input() {
    let a = cube(50, 256);
    for opts in [TransportOptions::default(), approx_opts()] {
        let perm = match_points(&a, &a, &opts).unwrap();
        assert_eq!(perm, (0..256u32).collect::<Vec<_>>());
        assert!(mean_sq_cost(&a, &a, &perm).abs() < 1e-12);
    }
}

#[test]
fn optimal_is_not_identity() {
    let a = cube_surface(60, 256);
    let b = sphere(61, 256);
    let perm = match_points(&a, &b, &TransportOptions::default()).unwrap();
    let ident: Vec<u32> = (0..256).collect();
    assert!(mean_sq_cost(&a, &b, &perm) <= 0.8 * mean_sq_cost(&a, &b, &ident));
}

#[test]
fn identity_modes() {
    let a = cube(70, 64);
    let b = sphere(71, 64);
    for mode in [TransportMode::Hilbert, TransportMode::Index] {
        let o = TransportOptions {
            mode,
            ..TransportOptions::default()
        };
        assert_eq!(
            match_points(&a, &b, &o).unwrap(),
            (0..64u32).collect::<Vec<_>>()
        );
    }
}

#[test]
fn errors_on_bad_input() {
    let o = TransportOptions::default();
    assert!(matches!(
        match_points(&cube(1, 4), &cube(1, 5), &o),
        Err(BakeError::Transport(_))
    ));
    assert!(matches!(
        match_points(&[], &[], &o),
        Err(BakeError::Transport(_))
    ));
}

#[test]
fn deterministic_across_threads() {
    let a = cube_surface(80, 512);
    let b = sphere(81, 512);
    let o = approx_opts();
    let p1 = match_points(&a, &b, &o).unwrap();
    assert_eq!(p1, match_points(&a, &b, &o).unwrap());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    assert_eq!(p1, pool.install(|| match_points(&a, &b, &o).unwrap()));
}

#[test]
fn atlas_transport() {
    let a = grid_atlas(4, 1);
    let b = grid_atlas(4, 1);
    let shift = Vec3::new(1.0, 2.0, 2.0);
    let t = compute_transport(
        &a,
        Mat4::IDENTITY,
        &b,
        Mat4::from_translation(shift),
        &TransportOptions::default(),
    )
    .unwrap();
    t.validate().unwrap();
    assert!((t.mean_sq_cost - 9.0).abs() < 1e-6);
    assert!((t.identity_mean_sq_cost - 9.0).abs() < 1e-6);
    let c = grid_atlas(3, 1);
    let e = compute_transport(
        &a,
        Mat4::IDENTITY,
        &c,
        Mat4::IDENTITY,
        &TransportOptions::default(),
    );
    assert!(matches!(e, Err(BakeError::Transport(_))));
}

#[test]
fn solve_assignment_rejects_malformed_matrices() {
    // Short matrix: 1 cost for a 2x2 problem.
    let e = try_solve(&[1.0], 2).unwrap_err();
    assert!(matches!(&e, BakeError::Transport(m) if m.contains('4') && m.contains('1')));
    // Non-square length.
    assert!(matches!(
        try_solve(&[0.0; 6], 2),
        Err(BakeError::Transport(_))
    ));
    assert!(matches!(
        try_solve(&[0.0; 6], 3),
        Err(BakeError::Transport(_))
    ));
    // Non-finite costs.
    assert!(matches!(
        try_solve(&[0.0, f64::NAN, 1.0, 2.0], 2),
        Err(BakeError::Transport(_))
    ));
    assert!(matches!(
        try_solve(&[0.0, f64::INFINITY, 1.0, 2.0], 2),
        Err(BakeError::Transport(_))
    ));
}

#[test]
fn solve_assignment_valid_trivial_sizes() {
    assert_eq!(try_solve(&[], 0).unwrap(), Vec::<u32>::new());
    assert_eq!(try_solve(&[7.5], 1).unwrap(), vec![0]);
}

#[test]
fn point_api_rejects_malformed_input() {
    let a = cube(1, 4);
    let b = cube(2, 4);
    assert!(matches!(
        try_cost(&a, &b, &[0, 1, 2]),
        Err(BakeError::Transport(_))
    ));
    assert!(matches!(
        try_cost(&a, &b, &[0, 1, 2, 9]),
        Err(BakeError::Transport(_))
    ));
    assert_eq!(try_cost(&[], &[], &[]).unwrap(), 0.0);
    assert!(matches!(
        try_bisect(&a, &b[..3]),
        Err(BakeError::Transport(_))
    ));
    assert!(matches!(try_bisect(&[], &[]), Err(BakeError::Transport(_))));
    let mut bad = a.clone();
    bad[1][2] = f32::NAN;
    assert!(matches!(try_bisect(&bad, &b), Err(BakeError::Transport(_))));
    assert!(matches!(
        match_points(&bad, &b, &TransportOptions::default()),
        Err(BakeError::Transport(_))
    ));
}
