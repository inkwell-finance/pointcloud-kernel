//! 3D Hilbert curve indexing and Hilbert ordering of point sets.

use crate::error::BakeError;
use pck_core::math::Aabb;
use rayon::prelude::*;

/// Index of `cell` along the 3D Hilbert curve of `bits` bits per axis (`bits <= 21`).
///
/// Skilling's transpose algorithm. Consecutive indices address face-adjacent cells.
/// Errors with [`BakeError::InvalidOption`] when `bits` is outside `1..=21` or a coordinate
/// does not fit in `bits` bits.
pub fn hilbert_index(cell: [u32; 3], bits: u32) -> Result<u64, BakeError> {
    if !(1..=21).contains(&bits) {
        return Err(BakeError::InvalidOption(format!(
            "hilbert bits must be in 1..=21, got {bits}"
        )));
    }
    if let Some(c) = cell.iter().find(|&&c| u64::from(c) >> bits != 0) {
        return Err(BakeError::InvalidOption(format!(
            "hilbert coordinate {c} does not fit in {bits} bits (max {})",
            (1u64 << bits) - 1
        )));
    }
    Ok(hilbert_raw(cell, bits))
}

/// Hilbert index for `bits` in `1..=21` and coordinates already below `2^bits`.
#[allow(clippy::needless_range_loop)]
fn hilbert_raw(cell: [u32; 3], bits: u32) -> u64 {
    let mask = (1u32 << bits) - 1;
    let mut x = cell.map(|c| c & mask);
    let m = 1u32 << (bits - 1);
    // Inverse undo excess work.
    let mut q = m;
    while q > 1 {
        let p = q - 1;
        for i in 0..3 {
            if x[i] & q != 0 {
                x[0] ^= p;
            } else {
                let t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
        q >>= 1;
    }
    // Gray encode.
    x[1] ^= x[0];
    x[2] ^= x[1];
    let mut t = 0u32;
    let mut q = m;
    while q > 1 {
        if x[2] & q != 0 {
            t ^= q - 1;
        }
        q >>= 1;
    }
    for v in &mut x {
        *v ^= t;
    }
    // Interleave the transposed bits, most significant first.
    let mut out = 0u64;
    for b in (0..bits).rev() {
        for v in &x {
            out = (out << 1) | u64::from((v >> b) & 1);
        }
    }
    out
}

/// Permutation sorting `points` along the Hilbert curve (16 bits per axis over `bounds`).
///
/// Ties are broken by index, so the result is independent of the thread count.
pub fn hilbert_order(points: &[[f32; 3]], bounds: &Aabb) -> Vec<u32> {
    hilbert_order_by(points.len(), bounds, |i| points[i])
}

/// Like [`hilbert_order`] for `n` points produced on demand by `point(i)`, so callers need
/// not materialise a coordinate array.
pub(crate) fn hilbert_order_by(
    n: usize,
    bounds: &Aabb,
    point: impl Fn(usize) -> [f32; 3] + Sync,
) -> Vec<u32> {
    let ext = bounds.extent();
    let scale = [0, 1, 2].map(|k| if ext[k] > 0.0 { 65535.0 / ext[k] } else { 0.0 });
    let keyed: Vec<(u64, u32)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let p = point(i);
            let cell =
                [0, 1, 2].map(|k| ((p[k] - bounds.min[k]) * scale[k]).clamp(0.0, 65535.0) as u32);
            (hilbert_raw(cell, 16), i as u32)
        })
        .collect();
    radix_sort_pairs(keyed, 48)
        .into_par_iter()
        .map(|(_, i)| i)
        .collect()
}

/// Elements per chunk of one radix pass (fixed, so results never depend on the thread count).
const RADIX_CHUNK: usize = 1 << 16;
/// Bits per radix digit.
const DIGIT_BITS: u32 = 12;
/// Buckets per radix digit.
const BUCKETS: usize = 1 << DIGIT_BITS;

/// Stable LSD radix sort of `(key, index)` pairs by the low `key_bits` bits of the key.
///
/// With the input in ascending index order this equals sorting by `(key, index)`; the result
/// is unique, hence independent of the thread count. Small inputs use a comparison sort.
pub(crate) fn radix_sort_pairs(mut v: Vec<(u64, u32)>, key_bits: u32) -> Vec<(u64, u32)> {
    if v.len() < 2 * RADIX_CHUNK {
        v.par_sort_unstable();
        return v;
    }
    let mut dst = vec![(0u64, 0u32); v.len()];
    for pass in 0..key_bits.div_ceil(DIGIT_BITS) {
        if radix_pass(&v, &mut dst, pass * DIGIT_BITS) {
            std::mem::swap(&mut v, &mut dst);
        }
    }
    v
}

/// One stable counting pass on the digit at `shift`; returns false (and writes nothing) when
/// every element has the same digit.
#[allow(clippy::needless_range_loop)]
fn radix_pass(src: &[(u64, u32)], dst: &mut [(u64, u32)], shift: u32) -> bool {
    let digit = |e: &(u64, u32)| ((e.0 >> shift) as usize) & (BUCKETS - 1);
    let hists: Vec<Vec<u32>> = src
        .par_chunks(RADIX_CHUNK)
        .map(|c| {
            let mut h = vec![0u32; BUCKETS];
            for e in c {
                h[digit(e)] += 1;
            }
            h
        })
        .collect();
    let mut totals = vec![0usize; BUCKETS];
    for h in &hists {
        for (t, &x) in totals.iter_mut().zip(h) {
            *t += x as usize;
        }
    }
    if totals.contains(&src.len()) {
        return false;
    }
    // Destination slices, bucket-major then chunk-minor, handed to the chunk that fills them.
    let mut per_chunk: Vec<Vec<&mut [(u64, u32)]>> = (0..hists.len())
        .map(|_| Vec::with_capacity(BUCKETS))
        .collect();
    let mut rest = dst;
    for b in 0..BUCKETS {
        for (c, h) in hists.iter().enumerate() {
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(h[b] as usize);
            per_chunk[c].push(head);
            rest = tail;
        }
    }
    src.par_chunks(RADIX_CHUNK)
        .zip(per_chunk.into_par_iter())
        .for_each(|(chunk, mut slices)| {
            let mut cursor = vec![0usize; BUCKETS];
            for e in chunk {
                let d = digit(e);
                slices[d][cursor[d]] = *e;
                cursor[d] += 1;
            }
        });
    true
}
