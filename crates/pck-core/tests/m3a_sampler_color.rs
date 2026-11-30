//! M3a unit tests for Owen scrambler (#24), branchless q > 24 & high-q leaf_uv/u_point (#25),
//! and linear RGB9E5 packing/sampling (#31).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashSet;

use pck_core::abi::{GpuObject, GpuPrim, NONE, PRIM_LINEAR_RGB9E5, PRIM_SURFEL};
use pck_core::hash::{owen_permute, pcg3d, point_seed};
use pck_core::math::{
    linear_to_srgb, oct_encode, pack_prim_linear_flags, pack_rgb9e5, pack_rgba8, srgb_to_linear,
    unpack_color_linear, unpack_prim_color, unpack_rgb9e5,
};
use pck_core::reference::{eval_address, RefObject};
use pck_core::sample::{leaf_uv, sample_prim, select_logical};
use pck_core::testing::{build_atlas, grid_atlas};

#[test]
fn owen_permute_nested_bijection_1_to_16_and_non_cyclic_top_bits() {
    for seed in [0u32, 1, 7, 42, 0x9E37_79B9, 0xDEAD_BEEF] {
        for b in 1..=16u32 {
            let n = 1usize << b;
            let mask = (n as u32) - 1;
            let mut seen = vec![false; n];
            for k in 0..n as u32 {
                let v = (owen_permute(k, seed) & mask) as usize;
                assert!(!seen[v], "seed {seed:#x} b {b}: duplicate {v}");
                seen[v] = true;
            }
        }
    }

    // Verify top 2 bits (reverse_bits() >> 30) are not simply (k + seed) & 3 and include non-cyclic perms.
    let cyclic = [[0u32, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]];
    let mut non_cyclic_seen = false;
    let mut non_additive_seen = false;
    for seed in 0..32u32 {
        let p = [0u32, 1, 2, 3].map(|k| owen_permute(k, seed).reverse_bits() >> 30);
        let mut s = p;
        s.sort_unstable();
        assert_eq!(s, [0, 1, 2, 3]);
        if !cyclic.contains(&p) {
            non_cyclic_seen = true;
        }
        let add_low2 = [0u32, 1, 2, 3].map(|k| k.wrapping_add(seed) & 3);
        let raw_low2 = [0u32, 1, 2, 3].map(|k| owen_permute(k, seed) & 3);
        if raw_low2 != add_low2 {
            non_additive_seen = true;
        }
    }
    assert!(non_cyclic_seen);
    assert!(non_additive_seen);

    // Distinct seeds must not collapse to index shifts: seq(k, s=1) != seq(k+1, s=0).
    let a: Vec<u32> = (0..32u32).map(|k| owen_permute(k, 1)).collect();
    let b: Vec<u32> = (0..32u32).map(|k| owen_permute(k + 1, 0)).collect();
    assert_ne!(a, b);
}

#[test]
fn select_logical_c6_leaf_coherence_and_high_q_stratification() {
    for scramble in [0u32, 1, 17, 0xCAFE_BABE] {
        for level in [0u32, 1, 4, 8, 12, 20, 31, 32] {
            let modulus = if level >= 32 { 0 } else { 1u32 << level };
            for q in [0u32, 10, 22, 24, 25, 28, 31, 32] {
                for k in 0..64u32 {
                    let (leaf_rel, j) = select_logical(k, level, q, scramble);
                    if level < 32 {
                        assert!(leaf_rel < (1u32 << level));
                        let (leaf_rel2, _) = select_logical(k + modulus, level, q, scramble);
                        assert_eq!(leaf_rel, leaf_rel2, "C6 broken at level {level} q {q}");
                    }
                    if q < 32 {
                        assert!(j < (1u32 << q));
                    }
                }
            }
        }
        // Prefix stratification across q > 24 at level = 8, q = 30.
        let mut seen_leaves = HashSet::new();
        for k in 0..256u32 {
            let (leaf_rel, _) = select_logical(k, 8, 30, scramble);
            assert!(seen_leaves.insert(leaf_rel));
        }
        assert_eq!(seen_leaves.len(), 256);

        // High-q distinctness at level = 4, q = 31.
        let mut seen_pairs = HashSet::new();
        for k in 0..4096u32 {
            let pair = select_logical(k, 4, 31, scramble);
            assert!(seen_pairs.insert(pair));
        }
        assert_eq!(seen_pairs.len(), 4096);
    }
}

#[test]
fn leaf_uv_high_q_cell_containment_and_no_spillover_above_half() {
    let mut max_seed = point_seed(0, 0, 0);
    max_seed.r2 = 0.999_999_94;
    max_seed.r3 = 0.999_999_94;
    let mut zero_seed = max_seed;
    zero_seed.r2 = 0.0;
    zero_seed.r3 = 0.0;

    // j with a >= 32768 (e.g. bit 30 set at q = 31 -> a = 32768, b >= 32768).
    for q in [25u32, 28, 31, 32] {
        let qa = q.div_ceil(2);
        let qb = q / 2;
        let nu = 1u32 << qa;
        let nv = 1u32 << qb;
        for idx in 0..1024u32 {
            let j = if q == 32 {
                pcg3d([idx, q, 0x1234])[0]
            } else {
                let mask = (1u32 << q) - 1;
                let base = 1u32 << (q - 1); // sets MSB -> a >= nu/2 (>= 32768 when qa==16)
                base | (pcg3d([idx, q, 0x5678])[0] & mask)
            };
            let (u0, v0) = leaf_uv(j, q, &zero_seed);
            let (u1, v1) = leaf_uv(j, q, &max_seed);
            assert!((0.0..1.0).contains(&u0) && (0.0..1.0).contains(&v0));
            assert!((0.0..1.0).contains(&u1) && (0.0..1.0).contains(&v1));
            let cu0 = (f64::from(u0) * f64::from(nu)).floor() as u32;
            let cu1 = (f64::from(u1) * f64::from(nu)).floor() as u32;
            let cv0 = (f64::from(v0) * f64::from(nv)).floor() as u32;
            let cv1 = (f64::from(v1) * f64::from(nv)).floor() as u32;
            assert_eq!(cu0, cu1, "u spilled cell at q={q}, j={j:#x}: {u0} vs {u1}");
            assert_eq!(cv0, cv1, "v spilled cell at q={q}, j={j:#x}: {v0} vs {v1}");
            if qa < 16 {
                assert!(u1 > u0, "sub-cell jitter collapsed at q={q}, j={j:#x}");
            }
        }
    }

    // Verify sub-cell jitter sensitivity at q=31, a=32768 for r3 >= 0.005 (above f32 ULP at 0.5).
    let s_lo = zero_seed;
    let mut s_hi = zero_seed;
    s_hi.r3 = 0.01;
    let (u_lo, _) = leaf_uv(0x4000_0000, 31, &s_lo);
    let (u_hi, _) = leaf_uv(0x4000_0000, 31, &s_hi);
    assert!(u_hi > u_lo);
}

#[test]
fn u_point_strictly_below_one_at_q31_max_j() {
    let atlas = grid_atlas(2, 0);
    let obj = GpuObject {
        atlas_a: [0, 0, 0, 2],
        atlas_b: [0, 0, 0, 2],
        lod: [0, 0, 1, 31],
        ids: [NONE, 7, 0, 0],
        ..GpuObject::default()
    };
    let ro = RefObject {
        object: &obj,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &[],
    };
    // Run a tiny program copying r[7] (which holds u_point in lane 3) to r[2] (color).
    let mov_op = pck_core::isa::op_by_name("mov").unwrap();
    let mut prog = Vec::new();
    pck_core::isa::encode(mov_op, 2, &[7], &[], &mut prog);
    let mut obj_prog = obj;
    obj_prog.ids[2] = 0;
    obj_prog.ids[3] = prog.len() as u32;
    let ro_prog = RefObject {
        object: &obj_prog,
        words: &prog,
        ..ro
    };
    let ev = eval_address(&ro_prog, 0, (1u32 << 31) - 1, None).unwrap();
    assert!(
        ev.color[3] < 1.0 && ev.color[3] >= 0.999_999,
        "u_point={}",
        ev.color[3]
    );
}

#[test]
fn rgb9e5_all_srgb8_roundtrip_hdr_and_edge_cases() {
    // Every single sRGB8 code 0..=255 roundtrips with 0 code error through RGB9E5.
    for code in 0..=255u8 {
        let lin = srgb_to_linear(f32::from(code) / 255.0);
        let packed = pack_rgb9e5([lin, lin, lin]);
        let dec = unpack_rgb9e5(packed, code);
        let back = (linear_to_srgb(dec[0]) * 255.0).round() as u8;
        assert_eq!(back, code, "sRGB8 {code}: lin={lin} dec={}", dec[0]);
        assert!((dec[3] - f32::from(code) / 255.0).abs() < 1e-6);
    }

    // HDR values > 1.0 (shared exponent) and edge cases (negative, NaN, +inf).
    let hdr_mid = unpack_rgb9e5(pack_rgb9e5([4.0, 8.0, 15.5]), 200);
    assert!((hdr_mid[0] - 4.0).abs() < 0.05);
    assert!((hdr_mid[1] - 8.0).abs() < 0.05);
    assert!((hdr_mid[2] - 15.5).abs() < 0.05);
    assert!((hdr_mid[3] - 200.0 / 255.0).abs() < 1e-6);

    let hdr_hi = unpack_rgb9e5(pack_rgb9e5([65_408.0, 32_768.0, 128.0]), 255);
    assert!((hdr_hi[0] - 65_408.0).abs() < 128.0);
    assert!((hdr_hi[1] - 32_768.0).abs() < 128.0);
    assert!((hdr_hi[2] - 128.0).abs() < 128.0);

    assert_eq!(pack_rgb9e5([-1.0, f32::NAN, f32::NEG_INFINITY]), 0);
    assert_eq!(unpack_rgb9e5(0, 0), [0.0; 4]);
    let inf_dec = unpack_rgb9e5(pack_rgb9e5([f32::INFINITY, 0.0, 0.0]), 255);
    assert_eq!(inf_dec[0], 65_408.0);
    assert_eq!(inf_dec[1], 0.0);
}

#[test]
fn sample_prim_linear_rgb9e5_and_legacy_srgb8_fallback() {
    let n = oct_encode([0.0, 0.0, 1.0]);
    let linear_prim = GpuPrim {
        p0: [0.0, 0.0, 0.0],
        c0: pack_rgb9e5([0.5, 0.25, 0.0]),
        e1: [1.0, 0.0, 0.0],
        c1: pack_rgb9e5([0.5, 0.25, 0.0]),
        e2: [0.0, 1.0, 0.0],
        c2: pack_rgb9e5([0.5, 0.25, 0.0]),
        n0: n,
        n1: n,
        n2: n,
        flags: pack_prim_linear_flags([64, 128, 255]),
    };
    let sp_tri = sample_prim(&linear_prim, false, 0.0, 0.0);
    assert!((sp_tri.color[0] - 0.5).abs() < 1e-6);
    assert!((sp_tri.color[1] - 0.25).abs() < 1e-6);
    assert!((sp_tri.color[3] - 64.0 / 255.0).abs() < 1e-6);

    let sp_surfel = sample_prim(&linear_prim, true, 0.5, 0.25);
    assert_eq!(sp_surfel.color, unpack_prim_color(&linear_prim, 0));

    // Legacy flags == 0 sRGB8 prim must still decode identically via srgb_to_linear.
    let legacy_c = pack_rgba8([188, 64, 10, 128]);
    let legacy_prim = GpuPrim {
        p0: [0.0, 0.0, 0.0],
        c0: legacy_c,
        e1: [1.0, 0.0, 0.0],
        c1: legacy_c,
        e2: [0.0, 1.0, 0.0],
        c2: legacy_c,
        n0: n,
        n1: n,
        n2: n,
        flags: 0,
    };
    assert_eq!(
        sample_prim(&legacy_prim, true, 0.25, 0.5).color,
        unpack_color_linear(legacy_c)
    );
    assert_ne!(legacy_prim.flags & PRIM_LINEAR_RGB9E5, PRIM_LINEAR_RGB9E5);

    // Atlas integration check with surfel fragment.
    let atlas = build_atlas(vec![linear_prim], &[vec![(PRIM_SURFEL, 0.0, 1.0, 1.0)]]);
    assert!(atlas.validate().is_ok());
}
