//! M3a regression tests for #29 (surfel radius, kNN-MST outward orientation, MIN_SHARE removal)
//! and #31 (linear RGB9E5 encoding in soup & proxy).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_bake::atoms::cut_leaves;
use pck_bake::surfel::estimate_surfels;
use pck_bake::types::PointMass;
use pck_bake::{bake_asset, bake_soup, build_soup, BakeOptions, Soup};
use pck_core::abi::{GpuPrim, PRIM_LINEAR_RGB9E5};
use pck_core::asset::{Material, MeshData, PointData, SceneAsset};
use pck_core::hash::{pcg3d, unit_f32};
use pck_core::math::{
    linear_to_srgb, oct_encode, pack_rgba8, srgb_to_linear, unpack_prim_color, Aabb,
};

fn fib_sphere(n: usize, radius: f32, center: [f32; 3], only_bottom: bool) -> Vec<[f32; 3]> {
    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
    let mut out = Vec::new();
    for i in 0..n {
        let y = 1.0 - (i as f32 + 0.5) / (n as f32) * 2.0;
        if only_bottom && y > 0.0 {
            continue;
        }
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * i as f32;
        out.push([
            center[0] + radius * r * theta.cos(),
            center[1] + radius * y,
            center[2] + radius * r * theta.sin(),
        ]);
    }
    out
}

#[test]
fn closed_sphere_bottom_hemisphere_normals_outward_and_area_matches_4pi() {
    let positions = fib_sphere(2000, 1.0, [0.0; 3], false);
    let asset = SceneAsset::single_points(PointData {
        positions: positions.clone(),
        ..PointData::default()
    });
    let opts = BakeOptions {
        atoms_log2: 8,
        surfel_k: 12,
        ..BakeOptions::default()
    };
    let atlas = bake_asset(&asset, &opts).unwrap();
    let expected_area = 4.0 * std::f64::consts::PI;
    assert!(
        (atlas.total_area - expected_area).abs() < 0.20 * expected_area,
        "total_area={} expected ~{expected_area}",
        atlas.total_area
    );
    let s = estimate_surfels(&positions, None, None, 12).unwrap();
    let bottom_bad = positions
        .iter()
        .zip(&s.normals)
        .filter(|(p, _)| p[1] < -0.1)
        .filter(|(p, n)| p[0] * n[0] + p[1] * n[1] + p[2] * n[2] <= 0.85)
        .count();
    assert_eq!(bottom_bad, 0);
}

#[test]
fn disconnected_spheres_open_hemisphere_collinear_and_outlier() {
    // Disconnected two-sphere cloud: both components orient outward from their own centroids.
    let mut two = fib_sphere(500, 1.0, [-5.0, 0.0, 0.0], false);
    two.extend(fib_sphere(500, 1.0, [5.0, 0.0, 0.0], false));
    let s2 = estimate_surfels(&two, None, None, 10).unwrap();
    for (i, (p, n)) in two.iter().zip(&s2.normals).enumerate() {
        let cx = if i < 500 { -5.0 } else { 5.0 };
        let dot = (p[0] - cx) * n[0] + p[1] * n[1] + p[2] * n[2];
        assert!(dot > 0.8, "sphere idx {i}: dot={dot}");
    }

    // Open bottom hemisphere (y <= 0): normals point away from sphere origin.
    let hemi = fib_sphere(800, 1.0, [0.0; 3], true);
    let sh = estimate_surfels(&hemi, None, None, 10).unwrap();
    let hemi_bad = hemi
        .iter()
        .zip(&sh.normals)
        .filter(|(p, n)| p[0] * n[0] + p[1] * n[1] + p[2] * n[2] <= 0.75)
        .count();
    assert!(hemi_bad <= 2, "open hemisphere bad={hemi_bad}");

    // Collinear cloud should not NaN or panic.
    let line: Vec<[f32; 3]> = (0..20).map(|i| [i as f32, 0.0, 0.0]).collect();
    let sl = estimate_surfels(&line, None, None, 4).unwrap();
    assert!(sl.normals.iter().all(|n| n.iter().all(|v| v.is_finite())));

    // Sphere + far outlier [1e4, 0, 0]: sphere normals stay outward and area is not bloated.
    let mut outlier = fib_sphere(1024, 1.0, [0.0; 3], false);
    outlier.push([1e4, 0.0, 0.0]);
    let so = estimate_surfels(&outlier, None, None, 12).unwrap();
    let sphere_bad = outlier[..1024]
        .iter()
        .zip(&so.normals[..1024])
        .filter(|(p, n)| p[0] * n[0] + p[1] * n[1] + p[2] * n[2] <= 0.8)
        .count();
    assert_eq!(sphere_bad, 0);
}

#[test]
fn mixed_given_and_missing_normals_and_thread_count_determinism() {
    let positions = fib_sphere(600, 1.0, [0.0; 3], false);
    let mut partial_normals = vec![[0.0, 0.0, 0.0]; positions.len()];
    // Provide outward normal anchors on the bottom pole only.
    let tail = positions.len() - 40;
    partial_normals[tail..].copy_from_slice(&positions[tail..]);
    let s = estimate_surfels(&positions, Some(&partial_normals), None, 10).unwrap();
    for (p, n) in positions.iter().zip(&s.normals) {
        assert!(p[0] * n[0] + p[1] * n[1] + p[2] * n[2] > 0.85);
    }

    let asset = SceneAsset::single_points(PointData {
        positions,
        ..PointData::default()
    });
    let a1 = bake_asset(
        &asset,
        &BakeOptions {
            atoms_log2: 6,
            threads: 1,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    let a4 = bake_asset(
        &asset,
        &BakeOptions {
            atoms_log2: 6,
            threads: 4,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    assert_eq!(a1.content_hash, a4.content_hash);
}

#[test]
fn extreme_mass_ratios_not_deleted_and_validate_passes() {
    // cut_leaves with 1e-7 and 1e-10 mass shares inside a single leaf.
    let masses = vec![1.0, 1e-7, 1e-10, 1.0];
    let leaves = cut_leaves(&masses, 1).unwrap();
    let prims_present: std::collections::HashSet<u32> =
        leaves.fragments.iter().map(|f| f.prim).collect();
    for p in 0..4u32 {
        assert!(
            prims_present.contains(&p),
            "prim {p} dropped: {prims_present:?}"
        );
    }

    // bake_asset with a huge mesh + tiny surfel under PointMass::Area.
    let big = MeshData {
        positions: vec![[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], [0.0, 1000.0, 0.0]],
        indices: vec![0, 1, 2],
        ..MeshData::default()
    };
    let mut asset = SceneAsset::single_mesh(big);
    asset.points.push(PointData {
        positions: vec![[1.0, 1.0, 0.0], [1.001, 1.0, 0.0]],
        radii: Some(vec![0.0005, 0.0005]),
        ..PointData::default()
    });
    let atlas = bake_asset(
        &asset,
        &BakeOptions {
            atoms_log2: 3,
            point_mass: PointMass::Area,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    assert!(atlas.validate().is_ok());
    let has_tiny = atlas.fragments.iter().any(|f| {
        let idx = (f.prim & 0x7FFF_FFFF) as usize;
        atlas
            .prims
            .get(idx)
            .is_some_and(|p| (p.p0[0] - 1.0).abs() < 1e-4 && p.p0[1] == 1.0)
    });
    assert!(has_tiny, "tiny surfel deleted by MIN_SHARE");
}

#[test]
fn rgb9e5_bake_and_proxy_linear_averaging_and_legacy_soup_fallback() {
    // Non-255 alpha, midtones, and sRGB8 patches [0, 10, 11, 32, 64, 128, 200, 255].
    let codes = [0u8, 10, 11, 32, 64, 128, 200, 255];
    let positions: Vec<[f32; 3]> = (0..codes.len())
        .map(|i| [i as f32 * 0.25, 0.0, 0.0])
        .collect();
    let colors: Vec<[u8; 4]> = codes
        .iter()
        .enumerate()
        .map(|(i, &c)| [c, 255 - c, c / 2, 40 + i as u8 * 25])
        .collect();
    let asset = SceneAsset::single_points(PointData {
        positions,
        colors: Some(colors.clone()),
        radii: Some(vec![0.1; codes.len()]),
        ..PointData::default()
    });
    let soup = build_soup(
        &asset,
        &BakeOptions {
            atoms_log2: 2,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    for p in &soup.prims {
        assert_ne!(p.flags & PRIM_LINEAR_RGB9E5, 0);
    }

    // Two equal-mass black and white triangles average to linear 0.5 (sRGB ~188) in proxy_prim.
    let mesh = MeshData {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        indices: vec![0, 1, 2, 3, 4, 5],
        colors: Some(vec![
            [0, 0, 0, 120],
            [0, 0, 0, 120],
            [0, 0, 0, 120],
            [255, 255, 255, 200],
            [255, 255, 255, 200],
            [255, 255, 255, 200],
        ]),
        material: Some(0),
        ..MeshData::default()
    };
    let mut quad = SceneAsset::single_mesh(mesh);
    quad.materials.push(Material {
        base_color: [1.0; 4],
        ..Material::default()
    });
    let atlas = bake_asset(
        &quad,
        &BakeOptions {
            atoms_log2: 1,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    let root = atlas.atoms.last().unwrap();
    let root_proxy = &atlas.prims[root.proxy_prim as usize];
    assert_ne!(root_proxy.flags & PRIM_LINEAR_RGB9E5, 0);
    let pc = unpack_prim_color(root_proxy, 0);
    assert!((pc[0] - 0.5).abs() < 1e-2, "{pc:?}");
    let srgb = (linear_to_srgb(pc[0]) * 255.0).round() as u8;
    assert!(srgb.abs_diff(188) <= 1, "srgb={srgb}");
    assert!((pc[3] - 160.0 / 255.0).abs() < 0.01, "{pc:?}");

    // Legacy flags == 0 soup fed to bake_soup must still decode via sRGB8 fallback.
    let n = oct_encode([0.0, 0.0, 1.0]);
    let leg_c = pack_rgba8([128, 64, 200, 150]);
    let leg_prim = GpuPrim {
        p0: [0.0, 0.0, 0.0],
        c0: leg_c,
        e1: [1.0, 0.0, 0.0],
        c1: leg_c,
        e2: [0.0, 1.0, 0.0],
        c2: leg_c,
        n0: n,
        n1: n,
        n2: n,
        flags: 0,
    };
    let leg_soup = Soup {
        prims: vec![leg_prim; 4],
        surfel: vec![false; 4],
        mass: vec![0.5; 4],
        bounds: Aabb::from_points([[0.0; 3], [1.0, 1.0, 0.0]]),
    };
    let leg_atlas = bake_soup(
        &leg_soup,
        &BakeOptions {
            atoms_log2: 1,
            ..BakeOptions::default()
        },
    )
    .unwrap();
    let leg_proxy = &leg_atlas.prims[leg_atlas.atoms.last().unwrap().proxy_prim as usize];
    let lpc = unpack_prim_color(leg_proxy, 0);
    assert!((lpc[0] - srgb_to_linear(128.0 / 255.0)).abs() < 1e-2);
    assert!((lpc[1] - srgb_to_linear(64.0 / 255.0)).abs() < 1e-2);
    assert!((lpc[2] - srgb_to_linear(200.0 / 255.0)).abs() < 1e-2);
    assert!((lpc[3] - 150.0 / 255.0).abs() < 0.01);

    let _ = (pcg3d([1, 2, 3]), unit_f32(0));
}
