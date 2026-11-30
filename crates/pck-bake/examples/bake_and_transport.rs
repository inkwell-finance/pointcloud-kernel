//! Standalone pck-bake example: bake a cube and a sphere, then compute the morph transport.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_bake::transport::{match_points, mean_sq_cost};
use pck_bake::types::TransportOptions;
use pck_bake::{bake_asset, compute_transport, BakeOptions};
use pck_core::asset::{MeshData, SceneAsset};
use pck_core::glam::Mat4;

/// Axis-aligned cube of side 1 centred on the origin: 8 vertices, 12 triangles, area 6.
fn cube() -> SceneAsset {
    let mut positions = Vec::new();
    for i in 0..8u32 {
        let c = |bit: u32| if (i >> bit) & 1 == 1 { 0.5 } else { -0.5 };
        positions.push([c(0), c(1), c(2)]);
    }
    let quads: [[u32; 4]; 6] = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let indices = quads
        .iter()
        .flat_map(|q| [q[0], q[1], q[2], q[0], q[2], q[3]])
        .collect();
    SceneAsset::single_mesh(MeshData {
        name: "cube".into(),
        positions,
        indices,
        ..MeshData::default()
    })
}

/// UV sphere of radius 1 with `segments` x `rings` (two poles, shared seam vertices).
fn sphere(segments: u32, rings: u32) -> SceneAsset {
    let mut positions = vec![[0.0, 1.0, 0.0]];
    for r in 1..rings {
        let theta = std::f32::consts::PI * r as f32 / rings as f32;
        for s in 0..segments {
            let phi = std::f32::consts::TAU * s as f32 / segments as f32;
            positions.push([
                theta.sin() * phi.cos(),
                theta.cos(),
                theta.sin() * phi.sin(),
            ]);
        }
    }
    positions.push([0.0, -1.0, 0.0]);
    let south = positions.len() as u32 - 1;
    let ring = |r: u32, s: u32| 1 + (r - 1) * segments + s % segments;
    let mut indices = Vec::new();
    for s in 0..segments {
        indices.extend([0, ring(1, s + 1), ring(1, s)]);
        indices.extend([south, ring(rings - 1, s), ring(rings - 1, s + 1)]);
    }
    for r in 1..rings - 1 {
        for s in 0..segments {
            let (a, b) = (ring(r, s), ring(r, s + 1));
            let (c, d) = (ring(r + 1, s), ring(r + 1, s + 1));
            indices.extend([a, b, d, a, d, c]);
        }
    }
    SceneAsset::single_mesh(MeshData {
        name: "sphere".into(),
        positions,
        indices,
        ..MeshData::default()
    })
}

/// Calls `visit` with every permutation of `v[k..]` (Heap-free recursive swap enumeration).
fn permute(v: &mut [u32], k: usize, visit: &mut impl FnMut(&[u32])) {
    if k == v.len() {
        visit(v);
        return;
    }
    for i in k..v.len() {
        v.swap(k, i);
        permute(v, k + 1, visit);
        v.swap(k, i);
    }
}

fn main() {
    let opts = BakeOptions {
        atoms_log2: 6,
        ..BakeOptions::default()
    };
    let cube_atlas = bake_asset(&cube(), &opts).expect("bake cube");
    let sphere_atlas = bake_asset(&sphere(96, 48), &opts).expect("bake sphere");
    cube_atlas.validate().expect("cube atlas validates");
    sphere_atlas.validate().expect("sphere atlas validates");
    println!(
        "cube: {} leaves, {} prims, total area {:.6}",
        cube_atlas.leaf_count(),
        cube_atlas.prims.len(),
        cube_atlas.total_area
    );
    println!(
        "sphere: {} leaves, {} prims, total area {:.6} (4 pi = {:.6})",
        sphere_atlas.leaf_count(),
        sphere_atlas.prims.len(),
        sphere_atlas.total_area,
        4.0 * std::f64::consts::PI
    );
    assert!((cube_atlas.total_area - 6.0).abs() < 1e-4, "cube area");
    let four_pi = 4.0 * std::f64::consts::PI;
    let rel = (sphere_atlas.total_area - four_pi).abs() / four_pi;
    println!("sphere area relative error {rel:e}");
    assert!(rel < 0.01, "sphere area off by {rel}");

    let t = compute_transport(
        &cube_atlas,
        Mat4::IDENTITY,
        &sphere_atlas,
        Mat4::IDENTITY,
        &TransportOptions::default(),
    )
    .expect("transport");
    let mut seen = vec![false; t.perm.len()];
    for &p in &t.perm {
        assert!(
            !std::mem::replace(&mut seen[p as usize], true),
            "repeat {p}"
        );
    }
    assert_eq!(t.perm.len(), 64);
    assert!(seen.iter().all(|&s| s), "perm is not onto");
    println!(
        "transport: mean_sq_cost {:.6}, identity_mean_sq_cost {:.6}",
        t.mean_sq_cost, t.identity_mean_sq_cost
    );
    assert!(t.mean_sq_cost <= t.identity_mean_sq_cost);

    // Workload F mesh (quad + triangle): area 2 + 3 = 5 and 2^3 equal-mass leaves.
    let f = SceneAsset::single_mesh(MeshData {
        name: "f".into(),
        positions: vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
        ],
        indices: vec![0, 1, 2, 0, 2, 3, 0, 1, 4],
        ..MeshData::default()
    });
    let fa = bake_asset(
        &f,
        &BakeOptions {
            atoms_log2: 3,
            ..BakeOptions::default()
        },
    )
    .expect("bake F");
    fa.validate().expect("F atlas validates");
    println!(
        "F bake: {} leaves, total area {}",
        fa.leaf_count(),
        fa.total_area
    );
    assert_eq!(fa.leaf_count(), 8);
    assert!(
        (fa.total_area - 5.0).abs() < 1e-4,
        "F area {}",
        fa.total_area
    );

    // M-style pair assignment on 6 points against the brute-force optimum over all 720 orders.
    let pa: Vec<[f32; 3]> = (0..6)
        .map(|i| [i as f32 * 1.3, (i * i % 5) as f32, 0.0])
        .collect();
    let pb: Vec<[f32; 3]> = (0..6)
        .map(|i| [(5 - i) as f32 * 0.9, (i * 3 % 4) as f32, 1.0])
        .collect();
    let perm = match_points(&pa, &pb, &TransportOptions::default()).expect("match");
    let got = mean_sq_cost(&pa, &pb, &perm).expect("cost of the solved assignment");
    let mut best = f64::INFINITY;
    let mut idx: Vec<u32> = (0..6).collect();
    permute(&mut idx, 0, &mut |p| {
        best = best.min(mean_sq_cost(&pa, &pb, p).expect("cost of a permutation"))
    });
    println!("pair assignment cost {got:.6}, brute-force optimum {best:.6}");
    assert!((got - best).abs() <= 1e-9 * best.max(1.0), "not optimal");

    println!("bake_and_transport: all checks passed");
}
