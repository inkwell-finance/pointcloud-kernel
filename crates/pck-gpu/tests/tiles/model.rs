//! CPU model of the tile enumeration of a node's samples (ARCHITECTURE section 7.5), written
//! from the formulas of `budget.wgsl` (`tile_grid`) and `raster.wgsl` (the lane loop).
#![allow(dead_code)]

use pck_core::abi::{
    ITEM_SAMPLES_ORDINAL, SAMPLES_PER_THREAD, SAMPLES_PER_THREAD_ORDINAL, WORKGROUP_SIZE,
};

/// `(residue blocks RB, iteration blocks IB)` of a node with `m` samples at `level`.
pub fn grid(m: u32, level: u32) -> (u32, u32) {
    if m == 0 {
        return (0, 0);
    }
    let rl = level.min(7);
    let cols = WORKGROUP_SIZE >> rl;
    let (residues, iters) = if level < 32 {
        let leaves = 1u64 << level;
        (u64::from(m).min(leaves), (u64::from(m) - 1) / leaves + 1)
    } else {
        (u64::from(m), 1)
    };
    let rb = residues.div_ceil(1 << rl);
    let step = u64::from(SAMPLES_PER_THREAD * cols);
    (rb as u32, iters.div_ceil(step) as u32)
}

/// Work items of a node with `m` samples at `level`.
pub fn item_count(m: u32, level: u32) -> u32 {
    let (rb, ib) = grid(m, level);
    rb * ib
}

/// Every ordinal `k < m` the lanes of tile `tile` produce, in `(lid, step)` order.
pub fn tile_ordinals(m: u32, level: u32, tile: u32) -> Vec<u32> {
    let (rb_count, _) = grid(m, level);
    let rl = level.min(7);
    let r = 1u64 << rl;
    let cols = u64::from(WORKGROUP_SIZE >> rl);
    let (rb, ib) = (u64::from(tile % rb_count), u64::from(tile / rb_count));
    let (c0, i0) = (rb * r, ib * u64::from(SAMPLES_PER_THREAD) * cols);
    let mut out = Vec::new();
    for lid in 0..u64::from(WORKGROUP_SIZE) {
        for s in 0..u64::from(SAMPLES_PER_THREAD) {
            let c = c0 + (lid & (r - 1));
            let i = i0 + (lid >> rl) + s * cols;
            let k = u128::from(c) + (u128::from(i) << level);
            if (level >= 32 || c < (1u64 << level)) && k < u128::from(m) {
                out.push(k as u32);
            }
        }
    }
    out
}

/// Work items of the ordinal baseline (`GLOBAL_ORDINAL_ITEMS`) for a node with `m` samples.
pub fn ordinal_item_count(m: u32) -> u32 {
    m.div_ceil(ITEM_SAMPLES_ORDINAL)
}

/// Every ordinal `k < m` the lanes of ordinal-baseline item `tile` produce.
pub fn ordinal_ordinals(m: u32, tile: u32) -> Vec<u32> {
    let mut out = Vec::new();
    for lid in 0..WORKGROUP_SIZE {
        for s in 0..SAMPLES_PER_THREAD_ORDINAL {
            let k = tile * ITEM_SAMPLES_ORDINAL + s * WORKGROUP_SIZE + lid;
            if k < m {
                out.push(k);
            }
        }
    }
    out
}
