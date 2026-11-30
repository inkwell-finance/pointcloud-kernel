//! `leaf_uv`: the Morton-coded position of a logical point inside its leaf.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashSet;

use pck_core::hash::{pcg3d, point_seed};
use pck_core::sample::{leaf_uv, select_logical};

/// Cell of `(u, v)` in a `nu x nv` grid.
fn cell(uv: (f32, f32), nu: u32, nv: u32) -> (u32, u32) {
    ((uv.0 * nu as f32) as u32, (uv.1 * nv as f32) as u32)
}

#[test]
fn every_index_gets_its_own_cell() {
    for (q, nu, nv) in [(8u32, 16u32, 16u32), (5, 8, 4), (1, 2, 1), (0, 1, 1)] {
        let mut seen = HashSet::new();
        for j in 0..(1u32 << q) {
            let seed = point_seed(7, j, 3);
            let (cu, cv) = cell(leaf_uv(j, q, &seed), nu, nv);
            assert!(cu < nu && cv < nv, "q {q} j {j}: cell ({cu}, {cv})");
            assert!(seen.insert((cu, cv)), "q {q}: cell ({cu}, {cv}) hit twice");
        }
        assert_eq!(seen.len() as u32, nu * nv, "q {q}");
    }
}

#[test]
fn coarse_prefixes_are_jittered_grids() {
    let q = 10u32;
    for b in (0..=q).step_by(2) {
        let n = 1u32 << (b / 2);
        let low = (1u32 << (q - b)) - 1;
        for noisy in [false, true] {
            let mut seen = HashSet::new();
            for i in 0..(1u32 << b) {
                let mut j = i << (q - b);
                if noisy {
                    j |= pcg3d([i, b, 0x77])[0] & low;
                }
                let seed = point_seed(1, j, 5);
                seen.insert(cell(leaf_uv(j, q, &seed), n, n));
            }
            assert_eq!(
                seen.len() as u32,
                n * n,
                "b {b} noisy {noisy}: not one point per cell"
            );
        }
    }
}

#[test]
fn ordinal_prefixes_put_one_point_in_each_cell() {
    let q = 12;
    for scramble in [0u32, 1, 17, 0xDEAD_BEEF] {
        for b in [2u32, 4, 6, 8] {
            let n = 1u32 << (b / 2);
            let mut seen = HashSet::new();
            for k in 0..(1u32 << b) {
                let (leaf_rel, j) = select_logical(k, 0, q, scramble);
                assert_eq!(leaf_rel, 0);
                let seed = point_seed(0, j, scramble);
                seen.insert(cell(leaf_uv(j, q, &seed), n, n));
            }
            assert_eq!(
                seen.len() as u32,
                n * n,
                "scramble {scramble:#x} b {b}: not one point per cell"
            );
        }
    }
}

#[test]
fn coordinates_stay_in_the_half_open_unit_square() {
    for i in 0..100_000u32 {
        let h = pcg3d([i, 0xA5A5, 11]);
        let q = match i % 8 {
            0 => 0,
            1 => 1,
            2 => 31,
            _ => h[2] % 32,
        };
        let seed = point_seed(h[0], h[1], i);
        let (u, v) = leaf_uv(h[1], q, &seed);
        assert!((0.0..1.0).contains(&u), "u {u} q {q}");
        assert!((0.0..1.0).contains(&v), "v {v} q {q}");
    }
}

#[test]
fn extreme_jitter_is_clamped_below_one() {
    let mut seed = point_seed(0, 0, 0);
    seed.r2 = 0.999_999_94;
    seed.r3 = 0.999_999_94;
    let top = u32::MAX >> 1;
    for (j, q) in [(top, 31u32), (1, 1), (0, 0), (u32::MAX, 32)] {
        let (u, v) = leaf_uv(j, q, &seed);
        assert!(u < 1.0 && v < 1.0, "q {q}: ({u}, {v})");
    }
}
