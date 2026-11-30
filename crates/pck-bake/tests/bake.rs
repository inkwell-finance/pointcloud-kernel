//! Tests of leaf cutting, proxies, hierarchy and full baking.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_bake::atoms::{bounding_sphere, cut_leaves};
use pck_bake::bake::content_hash;
use pck_bake::proxy::symmetric_eigen;
use pck_bake::{bake_asset, bake_soup, BakeError, BakeOptions, Soup};
use pck_core::abi::GpuPrim;
use pck_core::asset::{MeshData, PointData, SceneAsset};
use pck_core::atlas::Atlas;
use pck_core::hash::{pcg3d, point_seed};
use pck_core::math::Aabb;
use pck_core::sample::logical_point;
use pck_core::testing::{rgb_colors, tri_prim};

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn soup_of(prims: Vec<GpuPrim>, mass: Vec<f64>) -> Soup {
    let mut bounds = Aabb::EMPTY;
    for p in &prims {
        for (e1, e2) in [([0.0; 3], [0.0; 3]), (p.e1, [0.0; 3]), ([0.0; 3], p.e2)] {
            bounds.expand([
                p.p0[0] + e1[0] + e2[0],
                p.p0[1] + e1[1] + e2[1],
                p.p0[2] + e1[2] + e2[2],
            ]);
        }
    }
    Soup {
        surfel: vec![false; prims.len()],
        prims,
        mass,
        bounds,
    }
}

fn square_soup() -> Soup {
    let c = rgb_colors();
    soup_of(
        vec![
            tri_prim([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], c),
            tri_prim([1.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], c),
        ],
        vec![0.5, 0.5],
    )
}

fn opts(atoms_log2: u32) -> BakeOptions {
    BakeOptions {
        atoms_log2,
        ..BakeOptions::default()
    }
}

fn sample_leaf_points(atlas: &Atlas, leaf: u32, count: u32, q: u32) -> Vec<[f32; 3]> {
    (0..count)
        .map(|j| {
            logical_point(atlas, leaf, j, q, &point_seed(leaf, j, 0))
                .expect("sample")
                .pos
        })
        .collect()
}

#[test]
fn cut_four_equal_masses() {
    let l = cut_leaves(&[1.0; 4], 1).unwrap();
    assert_eq!(l.ranges, vec![(0, 2), (2, 2)]);
    assert_eq!(l.fragments.len(), 4);
    for (i, f) in l.fragments.iter().enumerate() {
        assert_eq!(f.prim as usize, i);
        assert_eq!((f.s0, f.s1), (0.0, 1.0));
        assert_eq!(f.cdf_end, if i % 2 == 0 { 0.5 } else { 1.0 });
    }
}

#[test]
fn cut_straddling_prim() {
    let l = cut_leaves(&[3.0, 1.0], 1).unwrap();
    assert_eq!(l.ranges, vec![(0, 1), (1, 2)]);
    let f = &l.fragments;
    assert_eq!((f[0].prim, f[0].s0), (0, 0.0));
    assert!(close(f[0].s1, 2.0 / 3.0, 1e-6));
    assert_eq!(f[0].cdf_end, 1.0);
    assert_eq!(f[1].prim, 0);
    assert!(close(f[1].s0, 2.0 / 3.0, 1e-6));
    assert_eq!(f[1].s1, 1.0);
    assert_eq!(f[1].cdf_end, 0.5);
    assert_eq!(
        (f[2].prim, f[2].s0, f[2].s1, f[2].cdf_end),
        (1, 0.0, 1.0, 1.0)
    );
}

#[test]
fn cut_one_prim_into_eight() {
    let l = cut_leaves(&[5.0], 3).unwrap();
    assert_eq!(l.fragments.len(), 8);
    for (k, f) in l.fragments.iter().enumerate() {
        assert_eq!(f.prim, 0);
        assert!(close(f.s0, k as f32 / 8.0, 1e-7));
        assert!(close(f.s1, (k + 1) as f32 / 8.0, 1e-7));
        assert_eq!(f.cdf_end, 1.0);
        assert_eq!(l.ranges[k], (k as u32, 1));
    }
}

#[test]
fn cut_rejects_empty_mass() {
    assert!(matches!(cut_leaves(&[], 2), Err(BakeError::Empty)));
    assert!(matches!(cut_leaves(&[0.0, 0.0], 2), Err(BakeError::Empty)));
}

#[test]
fn every_leaf_has_equal_mass() {
    let mut prims = Vec::new();
    let mut mass = Vec::new();
    for i in 0..10u32 {
        let w = 1.0 + (i * i) as f32 * 0.37;
        prims.push(tri_prim(
            [0.0, 0.0, i as f32],
            [w, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            rgb_colors(),
        ));
        mass.push(f64::from(w) * 0.5);
    }
    let total: f64 = mass.iter().sum();
    let leaves = cut_leaves(&mass, 4).unwrap();
    assert_eq!(leaves.ranges.len(), 16);
    for &(start, count) in &leaves.ranges {
        let frags = &leaves.fragments[start as usize..(start + count) as usize];
        let sum: f64 = frags
            .iter()
            .map(|f| f64::from(f.s1 - f.s0) * mass[f.prim as usize])
            .sum();
        assert!(
            ((sum - total / 16.0) / (total / 16.0)).abs() < 1e-6,
            "{sum}"
        );
    }
    // And the same through a bake of the hand-built soup.
    let atlas = bake_soup(&soup_of(prims, mass), &opts(4)).unwrap();
    atlas.validate().unwrap();
    assert!((atlas.total_area - total).abs() < 1e-9);
}

#[test]
fn square_bake_structure_and_proxies() {
    let atlas = bake_soup(&square_soup(), &opts(3)).unwrap();
    atlas.validate().unwrap();
    assert_eq!(atlas.atoms.len(), 15);
    assert_eq!(atlas.prims.len(), 2 + 15);
    assert!((atlas.total_area - 1.0).abs() < 1e-12);
    let root = atlas.atoms[14];
    for c in [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ] {
        assert!(dist(root.center, c) <= root.radius, "corner {c:?}");
    }
    for (i, a) in atlas.atoms.iter().enumerate() {
        assert_eq!(a.proxy_prim as usize, 2 + i);
    }
    for (leaf, a) in atlas.atoms.iter().take(8).enumerate() {
        let proxy = &atlas.prims[a.proxy_prim as usize];
        let n = pck_core::math::oct_decode(proxy.n0);
        assert!(close(n[0], 0.0, 1e-3) && close(n[1], 0.0, 1e-3) && close(n[2], 1.0, 1e-3));
        assert!(dist(proxy.p0, a.center) <= a.radius, "leaf {leaf}");
        assert_ne!(a.cone, u32::MAX);
        assert_eq!(a.cone >> 24, 255, "flat leaf has cos 1");
    }
    let proxy = &atlas.prims[atlas.atoms[14].proxy_prim as usize];
    assert!(dist(proxy.p0, [0.5, 0.5, 0.0]) < 1e-3, "{:?}", proxy.p0);
    let want = 2.0 * (1.0f32 / 12.0).sqrt();
    let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    assert!((len(proxy.e1) / want - 1.0).abs() < 0.005, "{:?}", proxy.e1);
    assert!((len(proxy.e2) / want - 1.0).abs() < 0.005, "{:?}", proxy.e2);
}

#[test]
fn square_samples_stay_in_leaf_sphere_and_are_uniform() {
    let atlas = bake_soup(&square_soup(), &opts(3)).unwrap();
    let mut quad = [0u32; 4];
    let mut total = 0u32;
    for leaf in 0..8u32 {
        let a = atlas.atoms[leaf as usize];
        for p in sample_leaf_points(&atlas, leaf, 4096, 12) {
            assert!(dist(p, a.center) <= a.radius + 1e-4, "leaf {leaf} {p:?}");
            assert!(p[0] >= -1e-5 && p[0] <= 1.00001 && p[1] >= -1e-5 && p[1] <= 1.00001);
            assert!(p[2].abs() < 1e-6);
            quad[usize::from(p[0] > 0.5) + 2 * usize::from(p[1] > 0.5)] += 1;
            total += 1;
        }
    }
    for q in quad {
        let frac = f64::from(q) / f64::from(total);
        assert!((frac - 0.25).abs() < 0.01, "quadrant fraction {frac}");
    }
}

fn root_proxy(atlas: &Atlas) -> GpuPrim {
    atlas.prims[atlas.atoms.last().unwrap().proxy_prim as usize]
}

#[test]
fn square_root_covariance_is_exact() {
    for log2 in [1u32, 3, 5] {
        let atlas = bake_soup(&square_soup(), &opts(log2)).unwrap();
        let p = root_proxy(&atlas);
        // Half-axes are 2 sigma, so cov = (e1 e1^T + e2 e2^T) / 4.
        let want = [
            [1.0 / 12.0, 0.0, 0.0],
            [0.0, 1.0 / 12.0, 0.0],
            [0.0, 0.0, 0.0],
        ];
        for (i, row) in want.iter().enumerate() {
            for (j, w) in row.iter().enumerate() {
                let got = (f64::from(p.e1[i]) * f64::from(p.e1[j])
                    + f64::from(p.e2[i]) * f64::from(p.e2[j]))
                    / 4.0;
                assert!((got - w).abs() < 1e-6, "P={log2} ({i},{j}) {got}");
            }
        }
    }
}

#[test]
fn disc_proxy_half_axes_are_two_sigma() {
    let n = pck_core::math::oct_encode([0.0, 0.0, 1.0]);
    let disc = GpuPrim {
        p0: [0.0; 3],
        c0: 0xFFFF_FFFF,
        e1: [2.0, 0.0, 0.0],
        c1: 0xFFFF_FFFF,
        e2: [0.0, 2.0, 0.0],
        c2: 0xFFFF_FFFF,
        n0: n,
        n1: n,
        n2: n,
        flags: 0,
    };
    let soup = Soup {
        prims: vec![disc],
        surfel: vec![true],
        mass: vec![4.0 * std::f64::consts::PI],
        bounds: Aabb {
            min: [-2.0, -2.0, 0.0],
            max: [2.0, 2.0, 0.0],
        },
    };
    let atlas = bake_soup(&soup, &opts(2)).unwrap();
    atlas.validate().unwrap();
    let p = root_proxy(&atlas);
    let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    assert!((len(p.e1) - 2.0).abs() < 1e-4, "{:?}", p.e1);
    assert!((len(p.e2) - 2.0).abs() < 1e-4, "{:?}", p.e2);
    assert!(len(p.p0) < 1e-5);
}

#[test]
fn eigen_of_diagonal() {
    let (vals, vecs) = symmetric_eigen([3.0, 0.0, 0.0, 1.0, 0.0, 2.0]).unwrap();
    assert_eq!(vals, [3.0, 2.0, 1.0]);
    assert_eq!(vecs[0], [1.0, 0.0, 0.0]);
    assert_eq!(vecs[1], [0.0, 0.0, 1.0]);
    assert_eq!(vecs[2], [0.0, 1.0, 0.0]);
}

#[test]
fn eigen_reconstructs_rotated_matrix() {
    // A = R diag(5, 2, 0.5) R^T with R a rotation about (1, 2, 3).
    let axis = [1.0f64, 2.0, 3.0];
    let l = (14.0f64).sqrt();
    let (x, y, z) = (axis[0] / l, axis[1] / l, axis[2] / l);
    let (c, s) = (0.8f64.cos(), 0.8f64.sin());
    let t = 1.0 - c;
    let r = [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ];
    let d = [5.0, 2.0, 0.5];
    let mut a = [[0.0f64; 3]; 3];
    for (i, row) in a.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| r[i][k] * d[k] * r[j][k]).sum();
        }
    }
    let (vals, vecs) =
        symmetric_eigen([a[0][0], a[0][1], a[0][2], a[1][1], a[1][2], a[2][2]]).unwrap();
    for (v, w) in vals.iter().zip(d) {
        assert!((v - w).abs() < 1e-9, "{vals:?}");
    }
    for (i, row) in a.iter().enumerate() {
        for (j, want) in row.iter().enumerate() {
            let got: f64 = (0..3).map(|k| vals[k] * vecs[k][i] * vecs[k][j]).sum();
            assert!((got - want).abs() < 1e-9, "({i},{j}) {got} vs {want}");
        }
    }
    for v in vecs {
        let n: f64 = v.iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-12);
    }
}

#[test]
fn bounding_sphere_contains_random_sets() {
    for set in 0..100u32 {
        let n = 1 + (pcg3d([set, 0, 1])[0] % 60) as usize;
        let pts: Vec<[f32; 3]> = (0..n as u32)
            .map(|i| {
                let h = pcg3d([set, i, 7]);
                let f = |v: u32| (v as f32 / u32::MAX as f32 - 0.5) * 10.0;
                [f(h[0]), f(h[1]), f(h[2])]
            })
            .collect();
        let s = bounding_sphere(&pts).unwrap();
        for p in &pts {
            assert!(dist([s[0], s[1], s[2]], *p) <= s[3], "set {set}");
        }
        // Not absurdly loose: within the bounding box diagonal.
        assert!(s[3] <= 10.0 * 3f32.sqrt());
    }
}

fn unit_cube() -> SceneAsset {
    let positions: Vec<[f32; 3]> = (0..8u32)
        .map(|i| [(i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32])
        .collect();
    let quads: [[u32; 4]; 6] = [
        [0, 1, 3, 2],
        [4, 6, 7, 5],
        [0, 4, 5, 1],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 5, 7, 3],
    ];
    let mut indices = Vec::new();
    for q in quads {
        indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
    }
    SceneAsset::single_mesh(MeshData {
        name: "cube".into(),
        positions,
        indices,
        ..MeshData::default()
    })
}

#[test]
fn cube_bake() {
    let asset = unit_cube();
    let atlas = bake_asset(&asset, &opts(6)).unwrap();
    atlas.validate().unwrap();
    assert!(
        (atlas.total_area - 6.0).abs() < 1e-4,
        "{}",
        atlas.total_area
    );
    let leaves = atlas.leaf_count();
    assert_eq!(leaves, 64);
    let per_leaf = 313u32;
    let mut faces = [0u32; 6];
    for leaf in 0..leaves {
        for p in sample_leaf_points(&atlas, leaf, per_leaf, 9) {
            let d = [p[0] - 0.5, p[1] - 0.5, p[2] - 0.5];
            let axis = (0..3)
                .max_by(|&a, &b| d[a].abs().total_cmp(&d[b].abs()))
                .unwrap();
            faces[axis * 2 + usize::from(d[axis] > 0.0)] += 1;
        }
    }
    let total = f64::from(per_leaf * leaves);
    for (i, f) in faces.iter().enumerate() {
        let frac = f64::from(*f) / total;
        assert!((frac - 1.0 / 6.0).abs() < 0.015, "face {i}: {frac}");
    }
    // Deterministic across runs and thread counts.
    let again = bake_asset(&asset, &opts(6)).unwrap();
    assert_eq!(content_hash(&atlas), content_hash(&again));
    assert_eq!(atlas.content_hash, content_hash(&atlas));
    let single = bake_asset(
        &asset,
        &BakeOptions {
            threads: 1,
            ..opts(6)
        },
    )
    .unwrap();
    assert_eq!(content_hash(&atlas), content_hash(&single));
    let other = bake_asset(&asset, &opts(4)).unwrap();
    other.validate().unwrap();
    assert_ne!(content_hash(&atlas), content_hash(&other));
}

#[test]
fn sphere_cloud_bake() {
    let n = 500usize;
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
            let r = (1.0 - y * y).sqrt();
            let a = golden * i as f32;
            [r * a.cos(), y, r * a.sin()]
        })
        .collect();
    let asset = SceneAsset::single_points(PointData {
        name: "sphere".into(),
        positions,
        ..PointData::default()
    });
    let atlas = bake_asset(&asset, &opts(5)).unwrap();
    atlas.validate().unwrap();
    for leaf in 0..atlas.leaf_count() {
        for p in sample_leaf_points(&atlas, leaf, 256, 8) {
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((r - 1.0).abs() < 0.15, "radius {r}");
        }
    }
}

#[test]
fn invalid_options_are_rejected() {
    let asset = unit_cube();
    for bad in [0u32, 21] {
        assert!(matches!(
            bake_asset(&asset, &opts(bad)),
            Err(BakeError::InvalidOption(_))
        ));
    }
    let few = BakeOptions {
        surfel_k: 2,
        ..opts(3)
    };
    assert!(matches!(
        bake_asset(&asset, &few),
        Err(BakeError::InvalidOption(_))
    ));
}

#[test]
fn bounding_sphere_rejects_malformed_input() {
    assert!(matches!(bounding_sphere(&[]), Err(BakeError::Atlas(m)) if m.contains("got 0")));
    let bad = [[0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0]];
    assert!(matches!(bounding_sphere(&bad), Err(BakeError::Atlas(_))));
}

#[test]
fn symmetric_eigen_rejects_non_finite() {
    let a = [1.0, 0.0, f64::INFINITY, 1.0, 0.0, 1.0];
    assert!(matches!(symmetric_eigen(a), Err(BakeError::Atlas(_))));
    assert!(symmetric_eigen([f64::NAN, 0.0, 0.0, 1.0, 0.0, 1.0]).is_err());
}
