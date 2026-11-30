//! Thread-count independence of the whole bake, the parallel content hash and the radix sort.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_bake::bake::content_hash;
use pck_bake::hilbert::{hilbert_index, hilbert_order};
use pck_bake::{bake_asset, BakeOptions};
use pck_core::asset::{MeshData, PointData, SceneAsset};
use pck_core::atlas::Atlas;
use pck_core::hash::{pcg3d, unit_f32};
use pck_core::math::Aabb;

fn rand_point(i: u32, salt: u32) -> [f32; 3] {
    let h = pcg3d([i, salt, 0xABCD]);
    [unit_f32(h[0]), unit_f32(h[1]), unit_f32(h[2])]
}

fn grid_mesh(n: usize) -> SceneAsset {
    let mut positions = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            positions.push([i as f32, j as f32, ((i * 7 + j * 3) % 11) as f32 * 0.1]);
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

fn bake(asset: &SceneAsset, threads: usize, p: u32) -> Atlas {
    let opts = BakeOptions {
        atoms_log2: p,
        threads,
        ..BakeOptions::default()
    };
    bake_asset(asset, &opts).unwrap()
}

fn bytes(a: &Atlas) -> [Vec<u8>; 4] {
    [
        bytemuck::cast_slice(&a.prims).to_vec(),
        bytemuck::cast_slice(&a.fragments).to_vec(),
        bytemuck::cast_slice(&a.atoms).to_vec(),
        a.content_hash.to_le_bytes().to_vec(),
    ]
}

#[test]
fn bake_is_identical_for_one_four_and_all_threads() {
    let cloud = SceneAsset::single_points(PointData {
        positions: (0..200_000).map(|i| rand_point(i, 21)).collect(),
        ..PointData::default()
    });
    for (name, asset) in [("points", cloud), ("mesh", grid_mesh(224))] {
        let one = bake(&asset, 1, 10);
        for threads in [4, 0] {
            let other = bake(&asset, threads, 10);
            assert_eq!(bytes(&one), bytes(&other), "{name} threads {threads}");
            assert_eq!(one.bounds, other.bounds);
            assert_eq!(one.total_area.to_bits(), other.total_area.to_bits());
        }
    }
}

#[test]
fn content_hash_is_deterministic_and_sensitive_to_one_prim() {
    let asset = grid_mesh(16);
    let a = bake(&asset, 1, 6);
    let b = bake(&asset, 4, 6);
    assert_eq!(content_hash(&a), content_hash(&b));
    assert_eq!(a.content_hash, content_hash(&a));
    let mut c = a.clone();
    c.prims[3].p0[1] += 1e-3;
    assert_ne!(content_hash(&a), content_hash(&c));
    let mut d = a.clone();
    d.fragments[0].s1 = 0.5;
    assert_ne!(content_hash(&a), content_hash(&d));
    let mut e = a.clone();
    e.atoms[0].radius += 1.0;
    assert_ne!(content_hash(&a), content_hash(&e));
}

#[test]
fn radix_sorted_hilbert_order_matches_comparison_sort() {
    let pts: Vec<[f32; 3]> = (0..300_000).map(|i| rand_point(i, 31)).collect();
    let b = Aabb::from_points(pts.iter().copied());
    let order = hilbert_order(&pts, &b);
    let mut expect: Vec<(u64, u32)> = pts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let cell = [0, 1, 2].map(|k| {
                ((p[k] - b.min[k]) * (65535.0 / (b.max[k] - b.min[k]))).clamp(0.0, 65535.0) as u32
            });
            (hilbert_index(cell, 16).unwrap(), i as u32)
        })
        .collect();
    expect.sort_unstable();
    assert!(order.iter().copied().eq(expect.iter().map(|e| e.1)));
}
