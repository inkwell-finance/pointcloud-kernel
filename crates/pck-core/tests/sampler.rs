//! Reference sampler, atlas and transport tests.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashSet;

use pck_core::abi::PRIM_SURFEL;
use pck_core::atlas::Atlas;
use pck_core::hash::{pcg3d, point_seed, unit_f32};
use pck_core::math::{oct_encode, TAU};
use pck_core::sample::{
    leaf_uv, logical_point, sample_leaf, sample_prim, select_hashed, select_logical,
};
use pck_core::testing::{
    build_atlas, grid_atlas, rgb_colors as rgb, square_atlas, tri_prim as tri, triangle_atlas,
};
use pck_core::transport::Transport;

const F: f32 = std::f32::consts::FRAC_1_SQRT_2;
const SCRAMBLES: [u32; 4] = [0, 1, 17, 0xDEAD_BEEF];
const SHAPES: [(u32, u32); 8] = [
    (0, 1),
    (1, 0),
    (0, 6),
    (3, 5),
    (4, 0),
    (2, 10),
    (4, 4),
    (8, 8),
];

fn rand3(i: u32) -> [f32; 3] {
    let h = pcg3d([i, 0xABCD, 77]);
    [unit_f32(h[0]), unit_f32(h[1]), unit_f32(h[2])]
}

fn near(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

/// Index of `(leaf_rel, j)` in the node's logical index space.
fn index(leaf_rel: u32, j: u32, q: u32) -> u64 {
    (u64::from(leaf_rel) << q) | u64::from(j)
}

#[test]
fn select_logical_is_a_bijection() {
    for &(level, q) in &SHAPES {
        for scramble in SCRAMBLES {
            let n = 1u32 << (level + q);
            let mut seen = HashSet::new();
            for k in 0..n {
                let (leaf_rel, j) = select_logical(k, level, q, scramble);
                assert!(leaf_rel < (1 << level), "leaf_rel {leaf_rel} level {level}");
                assert!(u64::from(j) < (1u64 << q), "j {j} q {q}");
                seen.insert((leaf_rel, j));
            }
            assert_eq!(
                seen.len() as u32,
                n,
                "level {level} q {q} scramble {scramble:#x}"
            );
        }
    }
}

#[test]
fn select_logical_prefixes_are_stratified() {
    for &(level, q) in &SHAPES {
        for scramble in SCRAMBLES {
            let n = level + q;
            for b in 0..=n {
                let mut seen = HashSet::new();
                for k in 0..(1u32 << b) {
                    let (leaf_rel, j) = select_logical(k, level, q, scramble);
                    seen.insert(index(leaf_rel, j, q) >> (n - b));
                }
                assert_eq!(
                    seen.len() as u64,
                    1u64 << b,
                    "level {level} q {q} scramble {scramble:#x} b {b}"
                );
            }
        }
    }
}

#[test]
fn select_logical_prefixes_are_stratified_at_q30() {
    let (level, q) = (8u32, 30u32);
    let n = level + q;
    for scramble in SCRAMBLES {
        for b in 0..=16u32 {
            let mut seen = HashSet::new();
            for k in 0..(1u32 << b) {
                let (leaf_rel, j) = select_logical(k, level, q, scramble);
                assert!(leaf_rel < 256 && u64::from(j) < (1u64 << q));
                seen.insert(index(leaf_rel, j, q) >> (n - b));
            }
            assert_eq!(seen.len() as u64, 1u64 << b, "scramble {scramble:#x} b {b}");
        }
    }
}

#[test]
fn select_logical_large_q_stays_in_range_and_spreads() {
    let (level, q) = (10u32, 31u32);
    let mut seen = HashSet::new();
    for k in 0..10_000u32 {
        let (leaf_rel, j) = select_logical(k, level, q, 0x1234_5678);
        assert!(leaf_rel < 1024);
        assert!(j < (1u32 << 31));
        seen.insert((leaf_rel, j));
    }
    assert!(seen.len() >= 9_990, "only {} distinct", seen.len());
}

/// Pooled bin counts must each be within 3% of the expected count.
fn assert_flat(bins: &[u64], what: &str) {
    let total: u64 = bins.iter().sum();
    let expect = total as f64 / bins.len() as f64;
    for (i, &c) in bins.iter().enumerate() {
        let dev = (c as f64 - expect).abs() / expect;
        assert!(
            dev < 0.03,
            "{what}: bin {i} has {c}, expected {expect} (dev {dev})"
        );
    }
}

fn scramble_of(s: u32) -> u32 {
    pcg3d([s, 99, 7])[0]
}

#[test]
fn select_logical_low_bits_are_uniform_across_scrambles() {
    let mut bins = [0u64; 16];
    for s in 0..256u32 {
        let scramble = scramble_of(s);
        for k in 0..4096u32 {
            let (_, j) = select_logical(k, 0, 20, scramble);
            bins[(j & 15) as usize] += 1;
        }
    }
    assert_flat(&bins, "low 4 bits of j");
}

fn quartile(v: f32) -> usize {
    ((v * 4.0) as usize).min(3)
}

#[test]
fn scrambled_ordinals_give_area_uniform_prim_samples() {
    let triangle = tri([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rgb());
    let disc = tri([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rgb());
    // Quartile bins of: triangle s, triangle r2, surfel s, surfel r2.
    let mut bins = [[0u64; 4]; 4];
    for s in 0..256u32 {
        let scramble = scramble_of(s);
        for k in 0..4096u32 {
            let (_, j) = select_logical(k, 0, 20, scramble);
            let sv = (j as f32 + 0.5) / (1u32 << 20) as f32;
            let r2 = point_seed(0, j, scramble).r2;
            let t = sample_prim(&triangle, false, sv, r2).pos;
            let su = t[0] + t[1];
            bins[0][quartile(su * su)] += 1;
            bins[1][quartile(t[1] / su)] += 1;
            let d = sample_prim(&disc, true, sv, r2).pos;
            let r = (d[0] * d[0] + d[1] * d[1]).sqrt();
            bins[2][quartile(r * r)] += 1;
            let mut th = d[1].atan2(d[0]);
            if th < 0.0 {
                th += TAU;
            }
            bins[3][quartile(th / TAU)] += 1;
        }
    }
    for (b, name) in bins
        .iter()
        .zip(["triangle s", "triangle r2", "surfel s", "surfel r2"])
    {
        assert_flat(b, name);
    }
}

#[test]
fn sample_prim_triangle_corners() {
    let prim = tri([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.5], rgb());
    let a = sample_prim(&prim, false, 0.0, 0.3);
    assert_eq!(a.pos, [1.0, 2.0, 3.0]);
    let b = sample_prim(&prim, false, 1.0, 0.0);
    assert_eq!(b.pos, [2.0, 2.0, 3.0]);
    let c = sample_prim(&prim, false, 1.0, 1.0);
    assert_eq!(c.pos, [1.0, 3.0, 3.5]);
}

#[test]
fn sample_prim_triangle_is_uniform_and_inside() {
    let prim = tri([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rgb());
    let n = 20_000u32;
    let (mut cx, mut cy) = (0.0f64, 0.0f64);
    for i in 0..n {
        let r = rand3(i);
        let p = sample_prim(&prim, false, r[0], r[1]).pos;
        assert!(
            p[0] >= 0.0 && p[1] >= 0.0 && p[0] + p[1] <= 1.0 + 1e-5,
            "{p:?}"
        );
        assert_eq!(p[2], 0.0);
        cx += f64::from(p[0]);
        cy += f64::from(p[1]);
    }
    assert!((cx / f64::from(n) - 1.0 / 3.0).abs() < 0.01);
    assert!((cy / f64::from(n) - 1.0 / 3.0).abs() < 0.01);
}

#[test]
fn sample_prim_surfel_stays_in_ellipse_and_centred() {
    let mut prim = tri([1.0, 2.0, 3.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.5], rgb());
    prim.n0 = oct_encode([0.0, 1.0, 0.0]);
    let n = 20_000u32;
    let mut mean = [0.0f64; 3];
    for i in 0..n {
        let r = rand3(i);
        let sp = sample_prim(&prim, true, r[0], r[1]);
        let d = [sp.pos[0] - 1.0, sp.pos[1] - 2.0, sp.pos[2] - 3.0];
        assert_eq!(d[1], 0.0);
        let ellipse = (d[0] / 2.0).powi(2) + (d[2] / 0.5).powi(2);
        assert!(ellipse <= 1.0 + 1e-5, "outside ellipse: {ellipse}");
        assert!(near(sp.normal[1], 1.0, 1e-3));
        for (m, v) in mean.iter_mut().zip(sp.pos) {
            *m += f64::from(v);
        }
    }
    let nf = f64::from(n);
    assert!((mean[0] / nf - 1.0).abs() < 0.01);
    assert!((mean[1] / nf - 2.0).abs() < 0.01);
    assert!((mean[2] / nf - 3.0).abs() < 0.01);
}

#[test]
fn sample_prim_color_and_normal_at_vertices() {
    let prim = tri([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rgb());
    let red = sample_prim(&prim, false, 0.0, 0.5);
    assert_eq!(red.color, [1.0, 0.0, 0.0, 1.0]);
    assert!(near(red.normal[2], 1.0, 1e-3));
    let green = sample_prim(&prim, false, 1.0, 0.0);
    assert!(near(green.color[1], 1.0, 1e-6) && near(green.color[0], 0.0, 1e-6));
    let blue = sample_prim(&prim, false, 1.0, 1.0);
    assert!(near(blue.color[2], 1.0, 1e-6) && near(blue.color[1], 0.0, 1e-6));
}

#[test]
fn sample_prim_zero_normals_fall_back_to_face_normal() {
    let mut prim = tri([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rgb());
    // Opposite normals cancel exactly at s = 0.25, r2 = 0.5 (b = 0.5, 0.25, 0.25).
    prim.n0 = oct_encode([0.0, 0.0, 1.0]);
    prim.n1 = oct_encode([0.0, 0.0, -1.0]);
    prim.n2 = oct_encode([0.0, 0.0, -1.0]);
    let sp = sample_prim(&prim, false, 0.25, 0.5);
    assert!(near(sp.normal[2], 1.0, 1e-3), "{:?}", sp.normal);
}

#[test]
fn sample_leaf_bands_and_centroids() {
    let atlas = triangle_atlas();
    atlas.validate().unwrap();
    let f = F; // sqrt(0.5): band boundary on x + y
    let c = 1.0f32 / 3.0;
    let expect0 = f * c;
    let expect1 = (2.0 - f) * c;
    let n = 20_000u32;
    for (leaf, expect) in [(0u32, expect0), (1, expect1)] {
        let (mut cx, mut cy) = (0.0f64, 0.0f64);
        for i in 0..n {
            let r = rand3(i);
            let p = sample_leaf(&atlas, leaf, r[0], r[1]).unwrap().pos;
            let sum = p[0] + p[1];
            if leaf == 0 {
                assert!(sum <= f + 1e-5, "leaf 0 point outside band: {p:?}");
            } else {
                assert!(
                    sum >= f - 1e-5 && sum <= 1.0 + 1e-5,
                    "leaf 1 point outside band: {p:?}"
                );
            }
            cx += f64::from(p[0]);
            cy += f64::from(p[1]);
        }
        assert!(
            (cx / f64::from(n) - f64::from(expect)).abs() < 0.01,
            "leaf {leaf} cx"
        );
        assert!(
            (cy / f64::from(n) - f64::from(expect)).abs() < 0.01,
            "leaf {leaf} cy"
        );
    }
}

#[test]
fn sample_leaf_out_of_range_is_none() {
    let atlas = triangle_atlas();
    assert!(sample_leaf(&atlas, 2, 0.5, 0.5).is_none());
    assert!(sample_leaf(&atlas, 3, 0.5, 0.5).is_none());
    let mut bad = triangle_atlas();
    bad.fragments[0].prim = 99;
    assert!(sample_leaf(&bad, 0, 0.5, 0.5).is_none());
}

#[test]
fn sample_leaf_picks_fragment_by_cdf() {
    let atlas = square_atlas();
    atlas.validate().unwrap();
    // Leaf 1: u < 0.5 draws s in [0.5, 0.75], u >= 0.5 draws s in [0.75, 1].
    // At r2 = 0 the point is (su, 0) with su = sqrt(s).
    let lo = sample_leaf(&atlas, 1, 0.0, 0.0).unwrap().pos;
    assert!(near(lo[0], 0.5f32.sqrt(), 1e-6));
    let mid_hi = sample_leaf(&atlas, 1, 0.5, 0.0).unwrap().pos;
    assert!(near(mid_hi[0], 0.75f32.sqrt(), 1e-6));
    let end = sample_leaf(&atlas, 1, 0.999_999, 0.0).unwrap().pos;
    assert!(near(end[0], 1.0, 1e-3));
    // Leaf 2 lies on triangle B, which starts at (1,1).
    let b = sample_leaf(&atlas, 2, 0.0, 0.5).unwrap().pos;
    assert_eq!(b, [1.0, 1.0, 0.0]);
}

#[test]
fn logical_point_uses_the_morton_cell_of_its_index() {
    let atlas = triangle_atlas();
    let seed = point_seed(0, 3, 9);
    let q = 4;
    let lp = logical_point(&atlas, 0, 3, q, &seed).unwrap();
    // j = 0b0011 -> a bits (3, 1) = 0b01, b bits (2, 0) = 0b01 -> cells (1, 1) of a 4 x 4 grid.
    let (u, r2) = leaf_uv(3, q, &seed);
    assert_eq!(u, (1.0 + seed.r3) / 4.0);
    assert_eq!(r2, (1.0 + seed.r2) / 4.0);
    assert_eq!(lp, sample_leaf(&atlas, 0, u, r2).unwrap());
}

#[test]
fn surfel_fragment_flag_selects_surfel_sampling() {
    let mut surfel = tri([5.0, 5.0, 5.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rgb());
    surfel.n0 = oct_encode([1.0, 0.0, 0.0]);
    let atlas = build_atlas(vec![surfel], &[vec![(PRIM_SURFEL, 0.0, 1.0, 1.0)]]);
    atlas.validate().unwrap();
    let sp = sample_leaf(&atlas, 0, 0.0, 0.25).unwrap();
    assert_eq!(sp.pos, [5.0, 5.0, 5.0]);
    assert!(near(sp.normal[0], 1.0, 1e-3));
}

#[test]
fn atlas_accepts_hand_built_atlases() {
    assert!(triangle_atlas().validate().is_ok());
    assert!(square_atlas().validate().is_ok());
    assert_eq!(square_atlas().leaf_count(), 4);
    assert_eq!(square_atlas().atoms.len(), 7);
    assert_eq!(square_atlas().leaf_centers().len(), 4);
    assert!(square_atlas().node(2, 0).is_some());
    assert!(square_atlas().node(2, 1).is_none());
    assert!(square_atlas().node(3, 0).is_none());
}

#[test]
fn grid_atlases_validate_and_have_equal_mass_leaves() {
    for p in 1..=8u32 {
        for t in 0..=3u32 {
            let a = grid_atlas(p, t);
            a.validate().unwrap_or_else(|e| panic!("P={p} t={t}: {e}"));
            assert_eq!(a.atoms.len(), (2usize << p) - 1);
            assert_eq!(a.fragments.len(), 1usize << (p + t));
            assert!(
                (a.total_area - 1.0).abs() < 1e-6,
                "P={p} t={t} area {}",
                a.total_area
            );
            for leaf in 0..a.leaf_count() {
                assert_eq!(a.leaf(leaf).unwrap().frag_count, 1 << t);
            }
        }
    }
}

fn expect_invalid(atlas: &Atlas, needle: &str) {
    let err = atlas.validate().unwrap_err().to_string();
    assert!(
        err.contains(needle),
        "error {err:?} does not mention {needle:?}"
    );
}

#[test]
fn atlas_rejects_bad_cdf_end() {
    let mut a = triangle_atlas();
    a.fragments[1].cdf_end = 0.9;
    let err = a.validate().unwrap_err().to_string();
    assert!(err.contains("leaf atom 1") && err.contains("0.9"), "{err}");
}

#[test]
fn atlas_rejects_non_increasing_cdf() {
    let mut a = square_atlas();
    a.fragments[2].cdf_end = 0.5;
    expect_invalid(&a, "fragment 2");
}

#[test]
fn atlas_rejects_empty_s_range() {
    let mut a = triangle_atlas();
    a.fragments[0].s0 = 0.5;
    expect_invalid(&a, "fragment 0");
}

#[test]
fn atlas_rejects_prim_out_of_range() {
    let mut a = triangle_atlas();
    a.fragments[1].prim = 1000;
    expect_invalid(&a, "fragment 1");
    let mut b = triangle_atlas();
    b.atoms[2].proxy_prim = 1000;
    expect_invalid(&b, "atom 2");
}

#[test]
fn atlas_rejects_wrong_atom_count() {
    let mut a = square_atlas();
    a.atoms.pop();
    expect_invalid(&a, "atoms.len()");
}

#[test]
fn atlas_rejects_non_contiguous_fragments() {
    let mut a = square_atlas();
    a.atoms[2].frag_start += 1;
    expect_invalid(&a, "leaf atom 2");
}

#[test]
fn atlas_rejects_parent_sphere_not_containing_child() {
    let mut a = triangle_atlas();
    a.atoms[2].radius = 0.5;
    expect_invalid(&a, "node 2");
}

#[test]
fn transport_identity_validates() {
    let t = Transport::identity(8);
    assert_eq!(t.perm, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    t.validate().unwrap();
}

#[test]
fn transport_rejects_non_permutations() {
    let dup = Transport {
        perm: vec![0, 1, 1, 3],
        ..Transport::identity(4)
    };
    assert!(dup.validate().is_err());
    let oob = Transport {
        perm: vec![0, 1, 2, 9],
        ..Transport::identity(4)
    };
    assert!(oob.validate().is_err());
    let not_pow2 = Transport {
        perm: vec![0, 1, 2],
        ..Transport::identity(4)
    };
    assert!(not_pow2.validate().is_err());
    let valid = Transport {
        perm: vec![3, 2, 1, 0],
        ..Transport::identity(4)
    };
    assert!(valid.validate().is_ok());
}

#[test]
fn compose_ident_matches_hand_computation() {
    // ident'[perm[a]] = ident[a]
    let ident = [10, 11, 12, 13];
    let perm = [2, 0, 3, 1];
    // ident'[2]=10, ident'[0]=11, ident'[3]=12, ident'[1]=13
    assert_eq!(
        Transport::compose_ident(&ident, &perm),
        vec![11, 13, 10, 12]
    );
    let id = [0, 1, 2, 3];
    assert_eq!(Transport::compose_ident(&ident, &id), ident.to_vec());
    // Composing with a permutation then its inverse restores the map.
    let inverse = [1, 3, 0, 2];
    let once = Transport::compose_ident(&ident, &perm);
    assert_eq!(Transport::compose_ident(&once, &inverse), ident.to_vec());
}

#[test]
fn transport_apply() {
    let t = Transport {
        perm: vec![2, 0, 3, 1],
        ..Transport::identity(4)
    };
    assert_eq!(t.apply(1), 0);
    assert_eq!(t.apply(2), 3);
}

#[test]
fn sample_wgsl_validates() {
    for profile in [
        pck_core::isa::MathProfile::StrictDeterministic,
        pck_core::isa::MathProfile::FastGpu,
    ] {
        let src = format!(
            "{}\n{}\n{}\n{}\n",
            pck_core::abi::wgsl_prelude(),
            pck_core::abi::WGSL_SCENE_BINDINGS,
            pck_core::hash::WGSL,
            pck_core::sample::wgsl_for(profile)
        );
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("WGSL parse error: {}", e.emit_to_string(&src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL validation error: {e:?}"));
    }
    assert!(
        pck_core::sample::wgsl_for(pck_core::isa::MathProfile::FastGpu).contains("inverseSqrt")
    );
}

#[test]
fn select_hashed_stays_in_range_for_extreme_shapes() {
    for &(level, q) in &[(0, 0), (0, 32), (32, 0), (32, 32), (5, 40), (40, 5), (3, 5)] {
        for k in 0..64u32 {
            let (leaf_rel, j) = select_hashed(k, level, q, 9);
            assert!(
                level >= 32 || leaf_rel < (1 << level),
                "leaf_rel {leaf_rel} level {level}"
            );
            assert!(q >= 32 || j < (1 << q), "j {j} q {q}");
            if level == 0 {
                assert_eq!(leaf_rel, 0);
            }
            if q == 0 {
                assert_eq!(j, 0);
            }
        }
    }
}

#[test]
fn select_hashed_collides_where_select_logical_is_a_bijection() {
    let (level, q) = (3, 5);
    for scramble in SCRAMBLES {
        let hashed: HashSet<_> = (0..256u32)
            .map(|k| select_hashed(k, level, q, scramble))
            .collect();
        let owen: HashSet<_> = (0..256u32)
            .map(|k| select_logical(k, level, q, scramble))
            .collect();
        assert!(
            hashed.len() < 256,
            "hashed produced {} distinct pairs",
            hashed.len()
        );
        assert!(hashed.len() > 100, "hashed is degenerate: {}", hashed.len());
        assert_eq!(owen.len(), 256);
    }
}

#[test]
fn select_logical_short_circuit_matches_full_64bit_across_all_lv_and_qb() {
    for (lv, qb) in (0..=32u32).flat_map(|l| (0..=32u32).map(move |q| (l, q))) {
        for &k in &[0u32, 1, 7, 63, 1025, 0xDEAD_BEEF] {
            for &sc in &[0u32, 0x1234_5678] {
                let x_hi = pck_core::hash::owen_permute(k, sc).reverse_bits();
                let x_lo =
                    pck_core::hash::owen_permute(k ^ 0x51ED_270B, sc ^ 0x9E37_79B9).reverse_bits();
                let leaf_ref = if lv > 0 { x_hi >> ((32 - lv) & 31) } else { 0 };
                let hi = if lv < 32 { x_hi << (lv & 31) } else { 0 };
                let lo = if lv > 0 { x_lo >> ((32 - lv) & 31) } else { 0 };
                let j_ref = if qb > 0 {
                    (hi | lo) >> ((32 - qb) & 31)
                } else {
                    0
                };
                assert_eq!(
                    select_logical(k, lv, qb, sc),
                    (leaf_ref, j_ref),
                    "lv={lv} qb={qb}"
                );
            }
        }
    }
}
