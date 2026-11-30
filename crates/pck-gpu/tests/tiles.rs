//! Pure-CPU proof that the tile enumeration covers every sample ordinal `k < m` of a node
//! exactly once and nothing else, and that a residue stays inside one tile column set.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "tiles/model.rs"]
mod model;

use model::{grid, item_count, tile_ordinals};

const LEVELS: [u32; 8] = [0, 1, 4, 6, 7, 8, 12, 31];
const COUNTS: [u32; 9] = [0, 1, 127, 128, 129, 1024, 2049, 5000, 70_000];

#[test]
fn every_ordinal_is_produced_exactly_once() {
    for level in LEVELS {
        for m in COUNTS {
            let items = item_count(m, level);
            assert_eq!(items == 0, m == 0, "L {level} m {m}");
            let mut seen = vec![0u8; m as usize];
            for tile in 0..items {
                for k in tile_ordinals(m, level, tile) {
                    assert!(k < m, "L {level} m {m}: ordinal {k} out of range");
                    seen[k as usize] += 1;
                }
            }
            let bad = seen.iter().position(|&c| c != 1);
            assert_eq!(
                bad, None,
                "L {level} m {m}: ordinal {bad:?} not produced once"
            );
        }
    }
}

#[test]
fn a_leaf_residue_is_visited_by_one_tile_when_the_node_is_shallow() {
    // With at most 16 * (128 >> min(L, 7)) iterations every residue sits in exactly one tile.
    for level in [0u32, 4, 7, 8, 12] {
        let leaves = 1u64 << level;
        let cols = u64::from(128u32 >> level.min(7));
        let m = (leaves * 16 * cols).min(1 << 20) as u32;
        let (_, ib) = grid(m, level);
        assert_eq!(ib, 1, "L {level} m {m}");
        let items = item_count(m, level);
        let mut tiles_of_residue = vec![0u32; (m as u64).min(leaves) as usize];
        for tile in 0..items {
            let mut residues: Vec<u32> = tile_ordinals(m, level, tile)
                .iter()
                .map(|k| (u64::from(*k) % leaves) as u32)
                .collect();
            residues.sort_unstable();
            residues.dedup();
            for c in residues {
                tiles_of_residue[c as usize] += 1;
            }
        }
        assert!(tiles_of_residue.iter().all(|&n| n == 1), "L {level}");
    }
}

#[test]
fn the_ordinal_baseline_produces_every_ordinal_exactly_once() {
    for m in COUNTS {
        let items = model::ordinal_item_count(m);
        assert_eq!(items, m.div_ceil(1024));
        let mut seen = vec![0u8; m as usize];
        for tile in 0..items {
            for k in model::ordinal_ordinals(m, tile) {
                seen[k as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "m {m}");
    }
}
