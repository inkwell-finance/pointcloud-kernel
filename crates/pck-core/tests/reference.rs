//! CPU reference evaluation of points: sampling, model transforms, morph, identity, script.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::{GpuObject, NONE, OBJ_MORPHING};
use pck_core::error::CoreError;
use pck_core::hash::point_seed;
use pck_core::isa;
use pck_core::reference::{eval_address, eval_ordinal, RefObject};
use pck_core::sample::{logical_point, select_logical};
use pck_core::testing::{grid_atlas, square_atlas};

const OBJECT_SEED: u32 = 0xC0FFEE;
const Q: u32 = 4;

/// Object over a 4-leaf atlas at level 0 with `2^Q` points per leaf and an empty program.
fn base_object() -> GpuObject {
    let mut o = GpuObject::default();
    o.atlas_a[3] = 2;
    o.atlas_b[3] = 2;
    o.lod = [0, 0, 1, Q];
    o.ids = [NONE, OBJECT_SEED, 0, 0];
    o.shade[2] = 3.0;
    o
}

fn mix_program() -> Vec<u32> {
    let mut w = Vec::new();
    // r16 = r7.xxxx; r0 = mix(r0, r3, r16)
    isa::encode(isa::op_by_name("swizzle").unwrap(), 16, &[7], &[0], &mut w);
    isa::encode(isa::op_by_name("mix").unwrap(), 0, &[0, 3, 16], &[], &mut w);
    w
}

fn bits(p: [f32; 3]) -> [u32; 3] {
    p.map(f32::to_bits)
}

#[test]
fn empty_program_returns_logical_point() {
    let atlas = square_atlas();
    let o = base_object();
    let obj = RefObject {
        object: &o,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &[],
    };
    for leaf in 0..4u32 {
        for j in 0..(1u32 << Q) {
            let e = eval_address(&obj, leaf, j, None).unwrap();
            let seed = point_seed(leaf, j, OBJECT_SEED);
            let lp = logical_point(&atlas, leaf, j, Q, &seed).unwrap();
            assert_eq!(e.seed, seed);
            assert_eq!((e.leaf, e.j, e.ident_leaf, e.leaf_b), (leaf, j, leaf, leaf));
            assert_eq!(e.pos, lp.pos, "leaf {leaf} j {j}");
            assert_eq!(e.color, lp.color);
            assert_eq!(e.size, 3.0);
            for c in 0..3 {
                assert!((e.normal[c] - lp.normal[c]).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn translation_model_shifts_positions_exactly() {
    let atlas = square_atlas();
    let mut o = base_object();
    let t = [1.5f32, -2.0, 0.25];
    o.model_a[3] = [t[0], t[1], t[2], 1.0];
    let obj = RefObject {
        object: &o,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &[],
    };
    for leaf in 0..4u32 {
        for j in 0..(1u32 << Q) {
            let e = eval_address(&obj, leaf, j, None).unwrap();
            let seed = point_seed(leaf, j, OBJECT_SEED);
            let lp = logical_point(&atlas, leaf, j, Q, &seed).unwrap();
            let want = [lp.pos[0] + t[0], lp.pos[1] + t[1], lp.pos[2] + t[2]];
            assert_eq!(e.pos, want, "leaf {leaf} j {j}");
            // Translation leaves normals untouched.
            assert!((e.normal[2] - 1.0).abs() < 1e-3);
        }
    }
}

#[test]
fn morph_program_blends_between_a_and_b_through_the_permutation() {
    let a = square_atlas();
    let b = grid_atlas(2, 2);
    let perm = [3u32, 2, 1, 0];
    let program = mix_program();
    let mut words = vec![0xDEAD_BEEF; 5];
    let perm_base = words.len() as u32;
    words.extend_from_slice(&perm);
    let pc = words.len() as u32;
    words.extend_from_slice(&program);

    let mut o = base_object();
    o.mode[2] = OBJ_MORPHING;
    o.ids[0] = perm_base;
    o.ids[2] = pc;
    o.ids[3] = program.len() as u32;
    o.model_b[3] = [0.0, 0.0, 5.0, 1.0];

    for (t, from_b) in [(0.0f32, false), (1.0, true)] {
        o.anim[0] = t;
        let obj = RefObject {
            object: &o,
            atlas_a: &a,
            atlas_b: &b,
            words: &words,
        };
        for leaf in 0..4u32 {
            for j in 0..(1u32 << Q) {
                let e = eval_address(&obj, leaf, j, None).unwrap();
                let lb = perm[leaf as usize];
                assert_eq!(e.leaf_b, lb);
                let seed = point_seed(leaf, j, OBJECT_SEED);
                let want = if from_b {
                    let p = logical_point(&b, lb, j, Q, &seed).unwrap().pos;
                    [p[0], p[1], p[2] + 5.0]
                } else {
                    logical_point(&a, leaf, j, Q, &seed).unwrap().pos
                };
                assert_eq!(bits(e.pos), bits(want), "t {t} leaf {leaf} j {j}");
            }
        }
    }
}

#[test]
fn identity_map_changes_the_seed_and_follows_the_contract() {
    let atlas = square_atlas();
    let map = [3u32, 2, 1, 0];
    let base = base_object();
    let mut o = base_object();
    o.mode[3] = 0;
    let plain = RefObject {
        object: &base,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &[],
    };
    let mapped = RefObject {
        object: &o,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &map,
    };
    let mut w_differs = false;
    for leaf in 0..4u32 {
        for j in 0..(1u32 << Q) {
            let p = eval_address(&plain, leaf, j, None).unwrap();
            let m = eval_address(&mapped, leaf, j, None).unwrap();
            assert_eq!(m.ident_leaf, 3 - leaf);
            assert_eq!(m.leaf, leaf);
            assert_eq!(m.seed, point_seed(3 - leaf, j, OBJECT_SEED));
            w_differs |= m.seed.w != p.seed.w;
            // The surface position still comes from the same leaf, with the identity seed's r2.
            let lp = logical_point(&atlas, leaf, j, Q, &m.seed).unwrap();
            assert_eq!(m.pos, lp.pos);
        }
    }
    assert!(w_differs);
}

#[test]
fn proxy_evaluation_stays_inside_the_node_sphere() {
    let atlas = grid_atlas(4, 2);
    let mut o = base_object();
    o.atlas_a[3] = 4;
    o.atlas_b[3] = 4;
    o.lod = [0, 2, 1, 3];
    let obj = RefObject {
        object: &o,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &[],
    };
    for g in 0..4u32 {
        let n = atlas.node(2, g).unwrap();
        for k in 0..32u32 {
            let e = eval_ordinal(&obj, g, k, 0x1357, true).unwrap();
            let d = ((e.pos[0] - n.center[0]).powi(2)
                + (e.pos[1] - n.center[1]).powi(2)
                + (e.pos[2] - n.center[2]).powi(2))
            .sqrt();
            assert!(
                d <= n.radius * 1.0001 + 1e-6,
                "node {g} k {k}: {d} > {}",
                n.radius
            );
            assert_eq!(e.leaf >> 2, g);
            let plain = eval_ordinal(&obj, g, k, 0x1357, false).unwrap();
            let (leaf_rel, j) = select_logical(k, 2, 3, 0x1357);
            assert_eq!((plain.leaf, plain.j), ((g << 2) + leaf_rel, j));
        }
    }
}

#[test]
fn out_of_range_and_truncated_inputs_are_errors() {
    let atlas = square_atlas();
    let o = base_object();
    let obj = RefObject {
        object: &o,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &[],
    };
    assert!(matches!(
        eval_address(&obj, 4, 0, None),
        Err(CoreError::InvalidAtlas(_))
    ));
    assert!(eval_address(&obj, 0, 0, Some(99)).is_err());
    assert!(eval_ordinal(&obj, u32::MAX, 0, 0, false).is_err());

    // Program range beyond the heap.
    let program = mix_program();
    let mut p = base_object();
    p.ids[3] = program.len() as u32 + 10;
    let obj = RefObject {
        object: &p,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &program,
    };
    assert!(matches!(
        eval_address(&obj, 0, 0, None),
        Err(CoreError::InvalidProgram(_))
    ));

    // A program cut in the middle of its first instruction.
    let mut t = base_object();
    t.ids[3] = 1;
    let obj = RefObject {
        object: &t,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &program,
    };
    assert!(eval_address(&obj, 0, 0, None).is_err());

    // Transport permutation read beyond the heap.
    let mut m = base_object();
    m.mode[2] = OBJ_MORPHING;
    m.ids[0] = 100;
    let obj = RefObject {
        object: &m,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &program,
    };
    assert!(eval_address(&obj, 0, 0, None).is_err());
}

#[test]
fn unscripted_morph_blends_between_a_and_b() {
    let a = square_atlas();
    let b = grid_atlas(2, 2);
    let perm = [3u32, 2, 1, 0];
    let mut words = vec![0xDEAD_BEEF; 2];
    let perm_base = words.len() as u32;
    words.extend_from_slice(&perm);

    let mut o = base_object();
    o.mode[2] = OBJ_MORPHING;
    o.ids[0] = perm_base;
    o.model_b[3] = [0.0, 0.0, 4.0, 1.0];

    for t in [0.0f32, 0.5, 1.0] {
        o.anim[0] = t;
        let obj = RefObject {
            object: &o,
            atlas_a: &a,
            atlas_b: &b,
            words: &words,
        };
        for leaf in 0..4u32 {
            let e = eval_address(&obj, leaf, 3, None).unwrap();
            let lb = perm[leaf as usize];
            let seed = point_seed(leaf, 3, OBJECT_SEED);
            let pa = logical_point(&a, leaf, 3, Q, &seed).unwrap();
            let pb = logical_point(&b, lb, 3, Q, &seed).unwrap();
            let pb_pos = [pb.pos[0], pb.pos[1], pb.pos[2] + 4.0];
            for (k, &pbp) in pb_pos.iter().enumerate() {
                let want = pa.pos[k] + (pbp - pa.pos[k]) * t;
                assert!((e.pos[k] - want).abs() < 1e-6);
            }
            for ((&ep, &ap), &bp) in e.color.iter().zip(&pa.color).zip(&pb.color) {
                let want = ap + (bp - ap) * t;
                assert!((ep - want).abs() < 1e-6);
            }
        }
    }
}
