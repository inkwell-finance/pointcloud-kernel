//! Per-sample validation of the direct kernel against the product's capture stream.
//!
//! The sample address `(object, leaf, j)` of every descriptor follows from its prepass slot by
//! integer arithmetic (the tile decode of `ARCHITECTURE.md` section 7.6 and `select_logical`);
//! it is joined with `Engine::capture()` of the same frame. This is the rubric's oracle for a
//! ceiling (integer fields exact, floats within 1e-5), as for VM against JIT.

use std::collections::HashMap;

use pck_core::abi::{GpuWorkItem, SAMPLES_PER_THREAD, WORKGROUP_SIZE};
use pck_core::sample::select_logical;
use pck_gpu::passes::raster::CaptureRecord;

use super::kernels::Descriptors;

/// Relative depth tolerance of the per-sample oracle.
const DEPTH_TOLERANCE: f64 = 1e-5;

/// Counts of the per-sample comparison.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SampleCheck {
    /// Direct-kernel samples whose address the product did not produce.
    pub missing_in_product: u64,
    /// Product samples the direct kernel did not produce.
    pub missing_in_direct: u64,
    /// Matched samples whose depth differs by more than the tolerance (relative).
    pub depth_bad: u64,
    /// Matched samples that land in a different pixel.
    pub moved: u64,
    /// Matched samples in the same pixel that won it in the product and differ in colour by
    /// more than one code on a channel.
    pub colour_bad: u64,
    /// Pixels in which more than one direct-kernel sample carries the winning depth key.
    pub ties: u64,
    /// Matched samples.
    pub matched: u64,
}

/// `(level, q)` of every object.
pub(super) type Levels = Vec<(u32, u32)>;

/// Address `(object, leaf, j)` of prepass slot `slot`, or `None` past the tile's samples.
fn address(items: &[GpuWorkItem], levels: &Levels, slot: u32) -> Option<(u32, u32, u32)> {
    let (g, step) = (slot / SAMPLES_PER_THREAD, slot % SAMPLES_PER_THREAD);
    let item = items.get((g / WORKGROUP_SIZE) as usize)?;
    let lane = g % WORKGROUP_SIZE;
    let object = item.object & 0x7FFF_FFFF;
    let &(level, q) = levels.get(object as usize)?;
    if level >= 32 || item.m == 0 {
        return None;
    }
    let rl = level.min(7);
    let cols = u64::from(WORKGROUP_SIZE >> rl);
    let leaves = 1u64 << level;
    let rb = u64::from(item.m).min(leaves).div_ceil(1 << rl);
    let (tile, lane) = (u64::from(item.tile), u64::from(lane));
    let c = (tile % rb) * (1 << rl) + (lane & ((1 << rl) - 1));
    let i =
        (tile / rb) * u64::from(SAMPLES_PER_THREAD) * cols + (lane >> rl) + u64::from(step) * cols;
    let k = c + (i << level);
    let k = u32::try_from(k).ok()?;
    let (leaf_rel, j) = select_logical(k, level, q, 0);
    Some((object, (item.node << level) + leaf_rel, j))
}

fn depth_of(key: u32) -> f64 {
    f64::from(f32::from_bits(!key))
}

/// Joins the direct kernel's descriptors with the product's capture by sample address.
/// `vis` is the product's target (for the colour of a pixel's winner).
pub(super) fn join(
    items: &[GpuWorkItem],
    levels: &Levels,
    desc: &Descriptors,
    capture: &[CaptureRecord],
    vis: &[u64],
) -> SampleCheck {
    let product: HashMap<(u32, u32, u32), (u32, f64)> = capture
        .iter()
        .map(|r| {
            (
                (r.object, r.leaf, r.j),
                (r.pix, f64::from(f32::from_bits(r.depth_bits))),
            )
        })
        .collect();
    let mut out = SampleCheck::default();
    let mut winners: HashMap<u32, (u32, u32)> = HashMap::new();
    let (pix, inv, col) = &desc.host;
    for (n, slot) in desc.slots.iter().enumerate() {
        let Some(addr) = address(items, levels, *slot) else {
            out.missing_in_product += 1;
            continue;
        };
        let Some(&(p_pix, p_depth)) = product.get(&addr) else {
            out.missing_in_product += 1;
            continue;
        };
        out.matched += 1;
        let depth = depth_of(inv[n]);
        out.depth_bad += u64::from((depth - p_depth).abs() > DEPTH_TOLERANCE * p_depth);
        if pix[n] != p_pix {
            out.moved += 1;
            continue;
        }
        if let Some(word) = vis.get(pix[n] as usize) {
            if (*word >> 32) as u32 == inv[n] {
                // Samples carrying the pixel's winning depth key: the fast target keeps the
                // largest packed word among them.
                let e = winners.entry(pix[n]).or_insert((0u32, 0u32));
                e.0 += 1;
                e.1 = e.1.max(col[n]);
            }
        }
    }
    for (p, (count, best)) in winners {
        out.ties += u64::from(count > 1);
        let product_col = vis.get(p as usize).map_or(0, |w| *w as u32);
        let differs = (0..3)
            .any(|ch| ((best >> (8 * ch)) & 255).abs_diff((product_col >> (8 * ch)) & 255) > 1);
        out.colour_bad += u64::from(differs);
    }
    out.missing_in_direct = (capture.len() as u64).saturating_sub(out.matched);
    out
}
