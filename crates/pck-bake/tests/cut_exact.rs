//! Exactness of the equal-mass leaf cut: whole prims for equal masses, rational cuts otherwise.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_bake::atoms::cut_leaves;
use pck_bake::types::PointMass;
use pck_bake::{bake_asset, BakeOptions};
use pck_core::abi::{GpuFragment, PRIM_SURFEL};
use pck_core::asset::{PointData, SceneAsset};
use pck_core::hash::{pcg3d, unit_f32};

fn fragments_of(l: &pck_bake::atoms::Leaves, k: usize) -> &[GpuFragment] {
    let (s, c) = l.ranges[k];
    &l.fragments[s as usize..(s + c) as usize]
}

#[test]
fn equal_point_surfels_get_one_whole_point_per_leaf() {
    for p in [8u32, 10, 14] {
        let n = 1usize << p;
        let positions: Vec<[f32; 3]> = (0..n as u32)
            .map(|i| {
                let h = pcg3d([i, p, 77]);
                [unit_f32(h[0]), unit_f32(h[1]), unit_f32(h[2])]
            })
            .collect();
        let asset = SceneAsset::single_points(PointData {
            positions,
            ..PointData::default()
        });
        let opts = BakeOptions {
            atoms_log2: p,
            point_mass: PointMass::Equal,
            ..BakeOptions::default()
        };
        let atlas = bake_asset(&asset, &opts).unwrap();
        let mut seen = vec![false; n];
        for a in &atlas.atoms[..n] {
            assert_eq!(a.frag_count, 1);
            let f = atlas.fragments[a.frag_start as usize];
            assert_eq!((f.s0, f.s1), (0.0, 1.0));
            let prim = (f.prim & !PRIM_SURFEL) as usize;
            assert!(!seen[prim], "prim {prim} used twice at P={p}");
            seen[prim] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }
}

#[test]
fn three_prims_per_leaf_are_whole() {
    for p in [4u32, 9] {
        let m = 1usize << p;
        let l = cut_leaves(&vec![0.37; 3 * m], p).unwrap();
        for k in 0..m {
            let fr = fragments_of(&l, k);
            assert_eq!(fr.len(), 3);
            for (i, f) in fr.iter().enumerate() {
                assert_eq!((f.prim as usize, f.s0, f.s1), (3 * k + i, 0.0, 1.0));
            }
        }
    }
}

#[test]
fn fewer_prims_than_leaves_match_the_rational_reference() {
    let p = 10u32;
    let m = 1u128 << p;
    let n = m - 37;
    let l = cut_leaves(&vec![2.5; n as usize], p).unwrap();
    for k in 0..m {
        let (start, end) = (k * n, (k + 1) * n);
        let mut expect = Vec::new();
        let mut prim = start / m;
        while prim * m < end {
            let (a, b) = (start.max(prim * m), end.min((prim + 1) * m));
            expect.push((
                prim as u32,
                (a - prim * m) as f64 / m as f64,
                (b - prim * m) as f64 / m as f64,
            ));
            prim += 1;
        }
        let fr = fragments_of(&l, k as usize);
        assert_eq!(fr.len(), expect.len(), "leaf {k}");
        let mut mass = 0.0f64;
        for (f, e) in fr.iter().zip(&expect) {
            assert_eq!(f.prim, e.0);
            assert!((f64::from(f.s0) - e.1).abs() < 1e-7 && (f64::from(f.s1) - e.2).abs() < 1e-7);
            mass += 2.5 * f64::from(f.s1 - f.s0);
        }
        let want = 2.5 * n as f64 / m as f64;
        // fragment extents are f32, so mass agrees to f32 precision
        assert!(
            (mass - want).abs() <= 1e-6 * want,
            "leaf {k}: {mass} vs {want}"
        );
    }
}

fn random_masses(n: usize) -> Vec<f64> {
    (0..n as u32)
        .map(|i| {
            let h = pcg3d([i, 5, 123]);
            10f64.powf(f64::from(unit_f32(h[0])) * 4.0 - 3.0)
        })
        .collect()
}

#[test]
fn unequal_masses_have_no_slivers_and_equal_leaf_mass() {
    let p = 8u32;
    let mass = random_masses(3000);
    let l = cut_leaves(&mass, p).unwrap();
    let total: f64 = mass.iter().sum();
    let want = total / 256.0;
    for k in 0..256 {
        let mut got = 0.0f64;
        for f in fragments_of(&l, k) {
            let frac = f64::from(f.s1) - f64::from(f.s0);
            assert!(
                frac >= 1e-9 && (frac >= 1e-7 || (f.s0 == 0.0 && f.s1 == 1.0)),
                "{f:?}"
            );
            got += mass[f.prim as usize] * f64::from(f.s1 - f.s0);
        }
        assert!(
            (got - want).abs() <= 1e-4 * want,
            "leaf {k}: {got} vs {want}"
        );
    }
}

#[test]
fn cut_is_identical_for_one_and_four_threads() {
    let mass = random_masses(20_000);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| cut_leaves(&mass, 11).unwrap())
    };
    let (a, b) = (run(1), run(4));
    assert_eq!(a.ranges, b.ranges);
    assert_eq!(
        bytemuck::cast_slice::<GpuFragment, u8>(&a.fragments),
        bytemuck::cast_slice::<GpuFragment, u8>(&b.fragments)
    );
}
