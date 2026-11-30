//! The leaf of a sample ordinal depends only on `k mod 2^level` (the property the tile
//! enumeration of the raster pass relies on); the hashed baseline sampler has no such structure.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::hash::pcg3d;
use pck_core::sample::{select_hashed, select_logical};

const LEVELS: [u32; 4] = [0, 1, 4, 8];

fn scrambles() -> Vec<u32> {
    let mut v = vec![0u32];
    v.extend((1..64u32).map(|i| pcg3d([i, 17, 5])[0]));
    v
}

#[test]
fn leaf_rel_depends_only_on_the_residue() {
    for level in LEVELS {
        let leaves = 1u32 << level;
        for scramble in scrambles() {
            let mut leaf_of_residue = Vec::new();
            for c in 0..leaves {
                leaf_of_residue.push(select_logical(c, level, 22, scramble).0);
            }
            for k in 0..(leaves << 4) {
                let leaf = select_logical(k, level, 22, scramble).0;
                assert_eq!(
                    leaf,
                    leaf_of_residue[(k % leaves) as usize],
                    "level {level} scramble {scramble:#x} k {k}"
                );
            }
            let mut sorted = leaf_of_residue.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(
                sorted.len(),
                leaves as usize,
                "level {level} scramble {scramble:#x}: residues must map to distinct leaves"
            );
        }
    }
}

#[test]
fn hashed_sampler_leaf_is_not_pinned_by_the_residue() {
    let level = 4;
    let leaves = 1u32 << level;
    let differs = (0..(leaves << 4))
        .any(|k| select_hashed(k, level, 22, 0).0 != select_hashed(k % leaves, level, 22, 0).0);
    assert!(
        differs,
        "the hashed sampler would not need per-sample leaf fetches"
    );
}
