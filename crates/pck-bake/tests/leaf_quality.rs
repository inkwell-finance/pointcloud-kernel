//! Leaf compactness of baked atlases: bounding-sphere radius against the leaf's own area.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_bake::{bake_asset, BakeOptions};
use pck_core::asset::{MeshData, SceneAsset};

/// `n x n` quads (2 n^2 triangles) over a gently curved height field.
fn grid_surface(n: usize) -> SceneAsset {
    let mut positions = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let (x, y) = (i as f32 / n as f32, j as f32 / n as f32);
            positions.push([x, y, 0.05 * (6.0 * x).sin() * (5.0 * y).cos()]);
        }
    }
    let mut indices = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let a = (j * (n + 1) + i) as u32;
            let (b, c, d) = (a + 1, a + n as u32 + 1, a + n as u32 + 2);
            indices.extend([a, b, d, a, d, c]);
        }
    }
    SceneAsset::single_mesh(MeshData {
        positions,
        indices,
        ..MeshData::default()
    })
}

fn uv_sphere(stacks: usize, slices: usize) -> SceneAsset {
    let mut positions = vec![[0.0, 1.0, 0.0]];
    for s in 1..stacks {
        let th = std::f32::consts::PI * s as f32 / stacks as f32;
        for l in 0..slices {
            let ph = std::f32::consts::TAU * l as f32 / slices as f32;
            positions.push([th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()]);
        }
    }
    positions.push([0.0, -1.0, 0.0]);
    let ring = |s: usize, l: usize| (1 + (s - 1) * slices + l % slices) as u32;
    let south = (positions.len() - 1) as u32;
    let mut indices = Vec::new();
    for l in 0..slices {
        indices.extend([0, ring(1, l + 1), ring(1, l)]);
        indices.extend([south, ring(stacks - 1, l), ring(stacks - 1, l + 1)]);
    }
    for s in 1..stacks - 1 {
        for l in 0..slices {
            let (a, b, c, d) = (
                ring(s, l),
                ring(s, l + 1),
                ring(s + 1, l),
                ring(s + 1, l + 1),
            );
            indices.extend([a, b, d, a, d, c]);
        }
    }
    SceneAsset::single_mesh(MeshData {
        positions,
        indices,
        ..MeshData::default()
    })
}

/// Leaf statistics of one bake: bounding-sphere radius over the radius of a disc of the leaf's
/// area (sorted ascending), and fragments per leaf.
struct Stats {
    ratios: Vec<f64>,
    frags_mean: f64,
    frags_max: u32,
}

impl Stats {
    fn mean(&self) -> f64 {
        self.ratios.iter().sum::<f64>() / self.ratios.len() as f64
    }

    /// Value at 1-based rank `ceil(x n / 100)`.
    fn percentile(&self, x: f64) -> f64 {
        let rank = (x * self.ratios.len() as f64 / 100.0).ceil().max(1.0) as usize;
        self.ratios[rank - 1]
    }
}

fn measure(asset: &SceneAsset, p: u32, ppl: f32) -> Stats {
    let opts = BakeOptions {
        atoms_log2: p,
        prims_per_leaf: ppl,
        ..BakeOptions::default()
    };
    let atlas = bake_asset(asset, &opts).unwrap();
    let m = atlas.leaf_count() as usize;
    let disc = (atlas.total_area / m as f64 / std::f64::consts::PI).sqrt();
    let leaves = &atlas.atoms[..m];
    let mut ratios: Vec<f64> = leaves.iter().map(|a| f64::from(a.radius) / disc).collect();
    ratios.sort_by(f64::total_cmp);
    Stats {
        ratios,
        frags_mean: leaves.iter().map(|a| f64::from(a.frag_count)).sum::<f64>() / m as f64,
        frags_max: leaves.iter().map(|a| a.frag_count).max().unwrap(),
    }
}

/// Bakes a coarse input (far fewer triangles than leaves, so the subdivision rule decides the
/// prim size) and checks the leaves the default rule produces.
fn check(name: &str, asset: &SceneAsset) {
    let one = measure(asset, 12, 1.0);
    let four = measure(asset, 12, 4.0);
    for (ppl, s) in [(1, &one), (4, &four)] {
        println!(
            "{name} prims_per_leaf {ppl}: ratio mean {:.3} p50 {:.3} p95 {:.3} p99 {:.3} max {:.3}; \
             fragments mean {:.2} max {}",
            s.mean(),
            s.percentile(50.0),
            s.percentile(95.0),
            s.percentile(99.0),
            s.percentile(100.0),
            s.frags_mean,
            s.frags_max
        );
    }
    // A leaf that is one right-triangle piece has ratio sqrt(pi) = 1.77; a leaf cut from two
    // or three neighbouring pieces is larger (measured medians: 2.26 grid, 2.18 sphere). Hilbert
    // runs that jump across empty space give a few large outliers at any subdivision (the
    // maximum is the same for both rules), so the bounds are on the bulk, not the maximum.
    let (p50, p95) = (one.percentile(50.0), one.percentile(95.0));
    assert!(p50 <= 2.4, "{name}: median {p50}");
    assert!(p95 <= 4.5, "{name}: p95 {p95}");
    // One prim per leaf costs at most 15% compactness against four prims per leaf...
    assert!(
        one.mean() <= 1.15 * four.mean(),
        "{name}: mean {} vs {}",
        one.mean(),
        four.mean()
    );
    // ...and cuts a leaf from under three prims instead of about seven.
    assert!(
        one.frags_mean <= 3.0,
        "{name}: fragments per leaf {}",
        one.frags_mean
    );
    assert!(
        four.frags_mean >= 2.0 * one.frags_mean,
        "{name}: the finer rule must give at least twice the fragments"
    );
}

#[test]
fn grid_surface_leaves_are_compact() {
    check("grid", &grid_surface(16));
}

#[test]
fn uv_sphere_leaves_are_compact() {
    check("sphere", &uv_sphere(12, 24));
}

#[test]
fn leaf_mass_is_equal() {
    let atlas = bake_asset(
        &grid_surface(64),
        &BakeOptions {
            atoms_log2: 8,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    let per_leaf = atlas.total_area / 256.0;
    for a in &atlas.atoms[..256] {
        let frags = &atlas.fragments[a.frag_start as usize..(a.frag_start + a.frag_count) as usize];
        let mut mass = 0.0f64;
        for f in frags {
            let p = &atlas.prims[f.prim as usize];
            let (e1, e2) = (p.e1.map(f64::from), p.e2.map(f64::from));
            let c = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let area = 0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
            mass += area * f64::from(f.s1 - f.s0);
        }
        assert!(
            (mass - per_leaf).abs() <= 1e-4 * per_leaf,
            "{mass} vs {per_leaf}"
        );
    }
}
