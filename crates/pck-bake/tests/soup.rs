//! Tests for the soup stage: Hilbert curve, subdivision, texture sampling, kNN, surfels, soup.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use glam::Mat4;
use pck_bake::hilbert::{hilbert_index, hilbert_order};
use pck_bake::subdivide::{sample_texture, subdivide, tri_area, Tri};
use pck_bake::surfel::{estimate_surfels, knn, tangent_frame};
use pck_bake::types::PointMass;
use pck_bake::{build_soup, BakeError, BakeOptions};
use pck_core::abi::{GpuPrim, NONE, PRIM_LINEAR_RGB9E5};
use pck_core::asset::{Geometry, Material, MeshData, Node, PointData, SceneAsset, Texture};
use pck_core::hash::{pcg3d, unit_f32};
use pck_core::math::{linear_to_srgb, unpack_prim_color, Aabb};

fn rand_point(i: u32, salt: u32) -> [f32; 3] {
    let h = pcg3d([i, salt, 0xABCD]);
    [unit_f32(h[0]), unit_f32(h[1]), unit_f32(h[2])]
}

fn tri(p: [[f32; 3]; 3], c: [[f32; 4]; 3]) -> Tri {
    Tri {
        p,
        n: [[0.0, 0.0, 1.0]; 3],
        uv: [[0.0; 2]; 3],
        c,
        tex: NONE,
        weight: 1.0,
    }
}

#[test]
fn hilbert_bits4_is_a_continuous_permutation() {
    let mut cells = vec![None; 4096];
    for x in 0..16u32 {
        for y in 0..16u32 {
            for z in 0..16u32 {
                let h = hilbert_index([x, y, z], 4).unwrap() as usize;
                assert!(h < 4096);
                assert!(cells[h].is_none(), "index {h} repeated");
                cells[h] = Some([x, y, z]);
            }
        }
    }
    for w in cells.windows(2) {
        let (a, b) = (w[0].unwrap(), w[1].unwrap());
        let diff: Vec<u32> = (0..3).map(|k| a[k].abs_diff(b[k])).collect();
        assert_eq!(diff.iter().sum::<u32>(), 1, "{a:?} -> {b:?}");
    }
}

#[test]
fn hilbert_bits1_visits_each_cell_once() {
    let mut seen = [false; 8];
    for c in 0..8u32 {
        let h = hilbert_index([c & 1, (c >> 1) & 1, (c >> 2) & 1], 1).unwrap() as usize;
        assert!(!seen[h]);
        seen[h] = true;
    }
    assert!(seen.iter().all(|&s| s));
}

#[test]
fn hilbert_order_is_a_sorting_permutation() {
    let pts: Vec<[f32; 3]> = (0..500).map(|i| rand_point(i, 1)).collect();
    let b = Aabb::from_points(pts.iter().copied());
    let order = hilbert_order(&pts, &b);
    let mut sorted = order.clone();
    sorted.sort_unstable();
    assert!(sorted.iter().copied().eq(0..500));
    // identical points keep index order
    let same = vec![[0.3, 0.3, 0.3]; 5];
    assert_eq!(
        hilbert_order(&same, &Aabb::from_points(same.iter().copied())),
        vec![0, 1, 2, 3, 4]
    );
}

#[test]
fn subdivide_respects_max_area_and_conserves_area() {
    let t = tri([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0; 4]; 3]);
    assert!((tri_area(&t) - 0.5).abs() < 1e-12);
    let out = subdivide(vec![t], 0.01, &[], None, 1_000_000);
    assert!(out.iter().all(|x| tri_area(x) <= 0.01));
    let sum: f64 = out.iter().map(tri_area).sum();
    assert!((sum - 0.5).abs() < 1e-6);
    assert!(out.len() >= 50);
}

#[test]
fn subdivide_midpoint_colour_is_linear_average() {
    let red = [1.0, 0.0, 0.0, 1.0];
    let blue = [0.0, 0.0, 1.0, 1.0];
    let t = tri(
        [[0.0; 3], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
        [red, blue, [0.0, 1.0, 0.0, 1.0]],
    );
    let out = subdivide(vec![t], 0.2, &[], None, 100);
    assert_eq!(out.len(), 2);
    let found = out.iter().any(|x| {
        x.p.iter().zip(&x.c).any(|(p, c)| {
            (p[0] - 0.5).abs() < 1e-6
                && p[1].abs() < 1e-6
                && (c[0] - 0.5).abs() < 1e-6
                && c[1].abs() < 1e-6
                && (c[2] - 0.5).abs() < 1e-6
                && (c[3] - 1.0).abs() < 1e-6
        })
    });
    assert!(found, "{out:?}");
}

#[test]
fn subdivide_stops_at_max_prims_without_dropping_area() {
    let t = tri([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0; 4]; 3]);
    let out = subdivide(vec![t], 0.01, &[], None, 10);
    assert!(out.len() <= 10 && out.len() > 1);
    let sum: f64 = out.iter().map(tri_area).sum();
    assert!((sum - 0.5).abs() < 1e-6);
}

#[test]
fn subdivide_texel_limit_splits_textured_quad() {
    let tex = Texture {
        width: 4,
        height: 4,
        rgba8: vec![255; 4 * 4 * 4],
    };
    let p = [[0.0; 3], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mk = |i: [usize; 3]| Tri {
        p: i.map(|k| p[k]),
        n: [[0.0, 0.0, 1.0]; 3],
        uv: i.map(|k| uv[k]),
        c: [[1.0; 4]; 3],
        tex: 0,
        weight: 1.0,
    };
    let quad = vec![mk([0, 1, 2]), mk([0, 2, 3])];
    let out = subdivide(
        quad.clone(),
        1e9,
        std::slice::from_ref(&tex),
        Some(8.0),
        1000,
    );
    assert!(out.len() >= 2);
    let out = subdivide(quad, 1e9, std::slice::from_ref(&tex), Some(2.0), 1000);
    assert!(out.len() >= 8, "{}", out.len());
    for t in &out {
        let a = 0.5
            * f64::from(
                (t.uv[1][0] - t.uv[0][0]) * (t.uv[2][1] - t.uv[0][1])
                    - (t.uv[1][1] - t.uv[0][1]) * (t.uv[2][0] - t.uv[0][0]),
            )
            .abs();
        assert!(a * 16.0 <= 2.0 + 1e-6);
    }
}

#[test]
fn sample_texture_bilinear_clamped() {
    let tex = Texture {
        width: 2,
        height: 2,
        rgba8: vec![
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 128,
        ],
    };
    let close = |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
    assert!(close(
        sample_texture(&tex, [0.25, 0.25]),
        [1.0, 0.0, 0.0, 1.0]
    ));
    assert!(close(
        sample_texture(&tex, [0.75, 0.25]),
        [0.0, 1.0, 0.0, 1.0]
    ));
    assert!(close(
        sample_texture(&tex, [0.25, 0.75]),
        [0.0, 0.0, 1.0, 1.0]
    ));
    let a = 128.0 / 255.0;
    assert!(close(
        sample_texture(&tex, [0.75, 0.75]),
        [1.0, 1.0, 1.0, a]
    ));
    assert!(close(
        sample_texture(&tex, [0.5, 0.5]),
        [0.5, 0.5, 0.5, (3.0 + a) / 4.0]
    ));
    // clamp to edge
    assert!(close(
        sample_texture(&tex, [-3.0, -3.0]),
        [1.0, 0.0, 0.0, 1.0]
    ));
    assert!(close(sample_texture(&tex, [9.0, 9.0]), [1.0, 1.0, 1.0, a]));
}

#[test]
fn knn_grid_interior_neighbours_are_axis_neighbours() {
    let pts: Vec<[f32; 3]> = (0..100)
        .map(|i| [(i % 10) as f32, (i / 10) as f32, 0.0])
        .collect();
    let nb = knn(&pts, 4).unwrap();
    assert_eq!(nb.len(), 400);
    let mut got: Vec<u32> = nb[55 * 4..56 * 4].to_vec();
    got.sort_unstable();
    assert_eq!(got, vec![45, 54, 56, 65]);
}

#[test]
fn knn_matches_brute_force() {
    let pts: Vec<[f32; 3]> = (0..200).map(|i| rand_point(i, 7)).collect();
    let k = 8;
    let nb = knn(&pts, k).unwrap();
    let d2 = |a: [f32; 3], b: [f32; 3]| {
        let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    };
    for i in 0..pts.len() {
        let mut all: Vec<(f32, u32)> = (0..pts.len())
            .filter(|&j| j != i)
            .map(|j| (d2(pts[i], pts[j]), j as u32))
            .collect();
        all.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let expect: Vec<u32> = all.iter().take(k).map(|x| x.1).collect();
        assert_eq!(&nb[i * k..(i + 1) * k], expect.as_slice(), "point {i}");
    }
}

#[test]
fn tangent_frame_is_orthonormal() {
    for i in 0..50 {
        let v = rand_point(i, 3).map(|c| c * 2.0 - 1.0);
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let n = v.map(|c| c / l);
        let (a, b) = tangent_frame(n);
        let dot = |x: [f32; 3], y: [f32; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
        assert!(dot(a, n).abs() < 1e-5 && dot(b, n).abs() < 1e-5 && dot(a, b).abs() < 1e-5);
        assert!((dot(a, a) - 1.0).abs() < 1e-5 && (dot(b, b) - 1.0).abs() < 1e-5);
    }
    assert_eq!(
        tangent_frame([0.0, 1.0, 0.0]),
        tangent_frame([0.0, 1.0, 0.0])
    );
}

#[test]
fn surfels_on_planar_grid() {
    let pts: Vec<[f32; 3]> = (0..100)
        .map(|i| [(i % 10) as f32, 0.0, (i / 10) as f32])
        .collect();
    let s = estimate_surfels(&pts, None, None, 8).unwrap();
    for n in &s.normals {
        assert!(
            n[0].abs() < 1e-3 && n[2].abs() < 1e-3 && (n[1] - 1.0).abs() < 1e-3,
            "{n:?}"
        );
    }
    let expect = 2.0f32.sqrt() / 8.0f32.sqrt();
    for i in 0..100 {
        let (x, z) = (i % 10, i / 10);
        if (1..9).contains(&x) && (1..9).contains(&z) {
            assert!((s.radii[i] - expect).abs() < 1e-4, "{}", s.radii[i]);
        }
        assert!(s.radii[i] >= 0.25 * expect - 1e-6 && s.radii[i] <= 4.0 * expect + 1e-6);
    }
}

#[test]
fn surfels_on_sphere_point_outward() {
    let pts: Vec<[f32; 3]> = (0..2000u32)
        .map(|i| {
            let h = pcg3d([i, 5, 11]);
            let z = 2.0 * unit_f32(h[0]) - 1.0;
            let phi = std::f32::consts::TAU * unit_f32(h[1]);
            let r = (1.0 - z * z).max(0.0).sqrt();
            [r * phi.cos(), z, r * phi.sin()]
        })
        .collect();
    let s = estimate_surfels(&pts, None, None, 12).unwrap();
    let good = pts
        .iter()
        .zip(&s.normals)
        .filter(|(p, n)| p[0] * n[0] + p[1] * n[1] + p[2] * n[2] > 0.9)
        .count();
    assert!(good >= 1900, "{good}");
}

#[test]
fn surfel_single_point_radius_fallback() {
    let s = estimate_surfels(&[[0.0; 3]], None, None, 12).unwrap();
    assert!((s.radii[0] - 1e-3).abs() < 1e-9);
    let given = estimate_surfels(
        &[[0.0; 3], [1.0, 0.0, 0.0]],
        Some(&[[0.0, 0.0, 2.0]; 2]),
        Some(&[0.3, 0.4]),
        4,
    )
    .unwrap();
    assert_eq!(given.radii, vec![0.3, 0.4]);
    assert_eq!(given.normals[0], [0.0, 0.0, 1.0]);
}

fn cube(weight: f32) -> MeshData {
    let positions: Vec<[f32; 3]> = (0..8u32)
        .map(|i| {
            [
                (i & 1) as f32 - 0.5,
                ((i >> 1) & 1) as f32 - 0.5,
                ((i >> 2) & 1) as f32 - 0.5,
            ]
        })
        .collect();
    let indices = vec![
        0, 2, 3, 0, 3, 1, 4, 5, 7, 4, 7, 6, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 4, 6, 0, 6, 2,
        1, 3, 7, 1, 7, 5,
    ];
    MeshData {
        positions,
        indices,
        weight,
        ..MeshData::default()
    }
}

fn prim_area(p: &GpuPrim) -> f64 {
    let (a, b) = (p.e1.map(f64::from), p.e2.map(f64::from));
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
}

fn opts(p: u32) -> BakeOptions {
    BakeOptions {
        atoms_log2: p,
        ..BakeOptions::default()
    }
}

#[test]
fn soup_of_unit_cube() {
    let soup = build_soup(&SceneAsset::single_mesh(cube(1.0)), &opts(6)).unwrap();
    assert_eq!(soup.prims.len(), soup.mass.len());
    assert_eq!(soup.prims.len(), soup.surfel.len());
    let total: f64 = soup.mass.iter().sum();
    assert!((total - 6.0).abs() < 1e-5, "{total}");
    assert!(soup
        .prims
        .iter()
        .all(|p| prim_area(p) <= 6.0 / 64.0 * 1.0001));
    assert!(soup.surfel.iter().all(|&s| !s));
    for k in 0..3 {
        assert!((soup.bounds.min[k] + 0.5).abs() < 1e-6 && (soup.bounds.max[k] - 0.5).abs() < 1e-6);
    }
}

#[test]
fn soup_mass_scales_with_weight_and_transform() {
    let heavy = build_soup(&SceneAsset::single_mesh(cube(2.5)), &opts(6)).unwrap();
    assert!((heavy.mass.iter().sum::<f64>() - 15.0).abs() < 1e-5);
    let mut asset = SceneAsset::single_mesh(cube(1.0));
    asset.nodes = vec![Node {
        local: Mat4::from_scale(glam::Vec3::splat(2.0)),
        geometry: vec![Geometry::Mesh(0)],
        ..Node::default()
    }];
    let big = build_soup(&asset, &opts(6)).unwrap();
    assert!((big.mass.iter().sum::<f64>() - 24.0).abs() < 1e-4);
    assert!((big.bounds.max[0] - 1.0).abs() < 1e-6);
}

#[test]
fn soup_of_equal_mass_points() {
    let positions: Vec<[f32; 3]> = (0..100).map(|i| rand_point(i, 9)).collect();
    let asset = SceneAsset::single_points(PointData {
        positions,
        ..PointData::default()
    });
    let o = BakeOptions {
        point_mass: PointMass::Equal,
        ..opts(6)
    };
    let soup = build_soup(&asset, &o).unwrap();
    assert_eq!(soup.prims.len(), 100);
    assert!(soup.surfel.iter().all(|&s| s));
    assert!((soup.mass.iter().sum::<f64>() - 100.0).abs() < 1e-9);
    // area mass is the surfel area
    let area = build_soup(&asset, &opts(6)).unwrap();
    for ((p, m), _) in area.prims.iter().zip(&area.mass).zip(&area.surfel) {
        let r = f64::from(p.e1.iter().map(|v| v * v).sum::<f32>().sqrt());
        assert!((m - std::f64::consts::PI * r * r).abs() < 1e-5 * m);
    }
}

#[test]
fn soup_mixed_mesh_and_points() {
    let mut asset = SceneAsset::single_mesh(cube(1.0));
    asset.points.push(PointData {
        positions: (0..20).map(|i| rand_point(i, 2)).collect(),
        ..PointData::default()
    });
    let soup = build_soup(&asset, &opts(5)).unwrap();
    assert!(soup.surfel.iter().any(|&s| s) && soup.surfel.iter().any(|&s| !s));
    assert_eq!(soup.surfel.iter().filter(|&&s| s).count(), 20);
}

#[test]
fn soup_material_base_color_modulates_vertex_colour() {
    let mut mesh = cube(1.0);
    mesh.material = Some(0);
    let mut asset = SceneAsset::single_mesh(mesh);
    asset.materials.push(Material {
        base_color: [0.5, 1.0, 1.0, 1.0],
        ..Material::default()
    });
    let soup = build_soup(&asset, &opts(3)).unwrap();
    for p in &soup.prims {
        assert_ne!(p.flags & PRIM_LINEAR_RGB9E5, 0);
        for v in 0..3 {
            let lin = unpack_prim_color(p, v);
            assert!((lin[0] - 0.5).abs() < 1e-2, "{lin:?}");
            assert!((lin[1] - 1.0).abs() < 1e-4, "{lin:?}");
            assert!((lin[2] - 1.0).abs() < 1e-4, "{lin:?}");
            assert!((lin[3] - 1.0).abs() < 1e-4, "{lin:?}");
            let r_srgb = (linear_to_srgb(lin[0]) * 255.0).round() as u8;
            assert!(r_srgb.abs_diff(188) <= 1, "{r_srgb}");
        }
    }
}

#[test]
fn soup_errors() {
    assert!(matches!(
        build_soup(&SceneAsset::default(), &opts(6)),
        Err(BakeError::Empty)
    ));
    let o = BakeOptions {
        max_prims: 5,
        ..opts(6)
    };
    match build_soup(&SceneAsset::single_mesh(cube(1.0)), &o) {
        Err(BakeError::InvalidOption(m)) => assert!(m.contains("12") && m.contains('5'), "{m}"),
        other => panic!("expected InvalidOption, got {other:?}"),
    }
}

#[test]
fn soup_is_deterministic_bytes() {
    let mut asset = SceneAsset::single_mesh(cube(1.0));
    asset.points.push(PointData {
        positions: (0..300).map(|i| rand_point(i, 4)).collect(),
        ..PointData::default()
    });
    let a = build_soup(&asset, &opts(7)).unwrap();
    let b = build_soup(&asset, &opts(7)).unwrap();
    assert_eq!(
        bytemuck::cast_slice::<GpuPrim, u8>(&a.prims),
        bytemuck::cast_slice::<GpuPrim, u8>(&b.prims)
    );
    assert_eq!(a.mass, b.mass);
}

/// Each cube triangle has area 0.5 and longest-edge bisection halves the area, so the leaf
/// count per triangle is `2^k` with `k` the smallest integer such that
/// `0.5 / 2^k <= 6 / (prims_per_leaf * 2^P)`.
fn expected_cube_prims(p: u32, ppl: f64) -> usize {
    let bound = 6.0 / (ppl * f64::from(1u32 << p));
    let k = (0..40)
        .find(|&k| 0.5 / f64::from(1u32 << k.min(31)) <= bound)
        .unwrap();
    12 << k
}

#[test]
fn prims_per_leaf_sets_the_area_bound() {
    let asset = SceneAsset::single_mesh(cube(1.0));
    for ppl in [0.25f32, 1.0, 4.0, 16.0] {
        let o = BakeOptions {
            prims_per_leaf: ppl,
            ..opts(6)
        };
        let soup = build_soup(&asset, &o).unwrap();
        assert_eq!(
            soup.prims.len(),
            expected_cube_prims(6, f64::from(ppl)),
            "ppl {ppl}"
        );
        let bound = 6.0 / (f64::from(ppl) * 64.0) * 1.0001;
        assert!(soup.prims.iter().all(|p| prim_area(p) <= bound));
    }
    // The pre-existing rule (4 prims per leaf at P = 6): 12 triangles x 32 pieces.
    let old = BakeOptions {
        prims_per_leaf: 4.0,
        ..opts(6)
    };
    assert_eq!(build_soup(&asset, &old).unwrap().prims.len(), 384);
    assert_eq!(build_soup(&asset, &opts(6)).unwrap().prims.len(), 96);
}

#[test]
fn prims_per_leaf_out_of_range_is_typed_error() {
    let asset = SceneAsset::single_mesh(cube(1.0));
    for bad in [0.0f32, 0.2, 16.5, f32::NAN, -1.0, f32::INFINITY] {
        let o = BakeOptions {
            prims_per_leaf: bad,
            ..opts(6)
        };
        assert!(
            matches!(build_soup(&asset, &o), Err(BakeError::InvalidOption(_))),
            "{bad}"
        );
        assert!(
            matches!(
                pck_bake::bake_asset(&asset, &o),
                Err(BakeError::InvalidOption(_))
            ),
            "{bad}"
        );
    }
}

#[test]
fn soup_and_atlas_identical_for_one_and_four_threads() {
    let mut asset = SceneAsset::single_mesh(cube(1.0));
    asset.points.push(PointData {
        positions: (0..500).map(|i| rand_point(i, 6)).collect(),
        ..PointData::default()
    });
    let one = BakeOptions {
        threads: 1,
        ..opts(8)
    };
    let four = BakeOptions {
        threads: 4,
        ..opts(8)
    };
    let a = pck_bake::bake_asset(&asset, &one).unwrap();
    let b = pck_bake::bake_asset(&asset, &four).unwrap();
    assert_eq!(a.content_hash, b.content_hash);
    assert_eq!(a.fragments.len(), b.fragments.len());
}

#[test]
fn subdivide_cap_falls_back_to_largest_first() {
    // The unbounded refinement needs 2^k pieces; the cap must still be honoured exactly.
    let t = tri([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0; 4]; 3]);
    let out = subdivide(vec![t, t], 1e-3, &[], None, 40);
    assert_eq!(out.len(), 40);
    let sum: f64 = out.iter().map(tri_area).sum();
    assert!((sum - 1.0).abs() < 1e-6);
}
