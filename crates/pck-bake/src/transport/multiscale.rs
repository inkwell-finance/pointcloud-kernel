//! Deterministic multiscale exact-block transport for power-of-two point counts.
//!
//! Top level: exact assignment of at most 256 node centroids. Each descent level matches the
//! children of every matched node pair exactly and is followed by refinement sweeps that
//! re-solve disjoint blocks of the current matching exactly (never increasing the cost).

use super::block::Scratch;
use crate::hilbert::hilbert_order;
use pck_core::math::Aabb;
use rayon::prelude::*;

type P3 = [f32; 3];
type D3 = [f64; 3];

/// Depth of the exactly solved top level.
const TOP_DEPTH: u32 = 8;

/// Centroids of the `2^depth` nodes (consecutive runs of leaves) of `pts`.
fn centroids(pts: &[P3], depth: u32, p: u32) -> Vec<D3> {
    let run = 1usize << (p - depth);
    pts.par_chunks(run)
        .map(|c| {
            let mut s = [0.0f64; 3];
            for q in c {
                for (a, &x) in s.iter_mut().zip(q) {
                    *a += f64::from(x);
                }
            }
            s.map(|x| x / run as f64)
        })
        .collect()
}

/// Matches `a` to `b` (equal power-of-two length `2^p`): `result[i]` is the target of `a[i]`.
pub(super) fn match_multiscale(a: &[P3], b: &[P3], block_log2: u32, sweeps: u32) -> Vec<u32> {
    let p = a.len().trailing_zeros();
    let d0 = p.min(TOP_DEPTH);
    let block_log2 = block_log2.clamp(1, 12);

    let mut sc = Scratch::with_points(centroids(a, d0, p), centroids(b, d0, p));
    let mut perm: Vec<u32> = sc.solve().to_vec();

    let mut depth = d0;
    while depth < p {
        let step = block_log2.min(p - depth);
        let ca = centroids(a, depth + step, p);
        let cb = centroids(b, depth + step, p);
        let s = 1usize << step;
        let mut next = vec![0u32; perm.len() << step];
        next.par_chunks_mut(s)
            .zip(perm.par_iter())
            .enumerate()
            .for_each_init(Scratch::default, |sc, (k, (out, &m))| {
                let m = m as usize;
                sc.pa.clear();
                sc.pa.extend_from_slice(&ca[k * s..(k + 1) * s]);
                sc.pb.clear();
                sc.pb.extend_from_slice(&cb[m * s..(m + 1) * s]);
                for (o, &j) in out.iter_mut().zip(sc.solve()) {
                    *o = (m * s) as u32 + j;
                }
            });
        perm = next;
        depth += step;
        refine(&ca, &cb, &mut perm, block_log2, sweeps);
    }
    perm
}

fn total_cost(a: &[D3], b: &[D3], perm: &[u32]) -> f64 {
    a.par_iter()
        .zip(perm.par_iter())
        .map(|(p, &j)| {
            let q = b[j as usize];
            (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>()
        })
        .collect::<Vec<f64>>()
        .iter()
        .sum()
}

/// Order-preserving map of an f32 to u32.
fn ord32(f: f32) -> u32 {
    let bits = f.to_bits();
    bits ^ ((((bits as i32) >> 31) as u32) | 0x8000_0000)
}

fn sorted_by_key(n: usize, key: impl Fn(usize) -> u32 + Sync) -> Vec<u32> {
    let mut keys: Vec<u64> = (0..n)
        .into_par_iter()
        .map(|i| (u64::from(key(i)) << 32) | i as u64)
        .collect();
    keys.par_sort_unstable();
    keys.into_iter().map(|k| (k & 0xFFFF_FFFF) as u32).collect()
}

fn hilbert_of(pts: &[P3]) -> Vec<u32> {
    hilbert_order(pts, &Aabb::from_points(pts.iter().copied()))
}

/// Leaf order defining the block partition of sweep `sweep`.
fn sweep_order(a: &[D3], b: &[D3], perm: &[u32], sweep: u32, block: usize) -> Vec<u32> {
    let n = a.len();
    let shifted = |shift: usize| -> Vec<u32> { (0..n).map(|i| ((i + shift) % n) as u32).collect() };
    if sweep == 0 {
        return shifted(block / 2);
    }
    let mids = || -> Vec<P3> {
        a.par_iter()
            .zip(perm.par_iter())
            .map(|(p, &j)| {
                let q = b[j as usize];
                [0, 1, 2].map(|k| (0.5 * (p[k] + q[k])) as f32)
            })
            .collect()
    };
    match (sweep - 1) % 6 {
        0 => hilbert_of(&mids()),
        1 => {
            let t: Vec<P3> = perm
                .par_iter()
                .map(|&j| b[j as usize].map(|x| x as f32))
                .collect();
            hilbert_of(&t)
        }
        2 => shifted(block / 4),
        k => {
            let m = mids();
            let axis = (k - 3) as usize;
            sorted_by_key(n, |i| ord32(m[i][axis]))
        }
    }
}

fn refine(a: &[D3], b: &[D3], perm: &mut [u32], block_log2: u32, sweeps: u32) {
    let n = a.len();
    let block = (1usize << block_log2).min(n);
    let mut cost = total_cost(a, b, perm);
    for sweep in 0..sweeps {
        let order = sweep_order(a, b, perm, sweep, block);
        let mut targets = vec![0u32; n];
        {
            let cur: &[u32] = perm;
            targets
                .par_chunks_mut(block)
                .zip(order.par_chunks(block))
                .for_each_init(Scratch::default, |sc, (out, rows)| {
                    sc.pa.clear();
                    sc.pa.extend(rows.iter().map(|&i| a[i as usize]));
                    sc.pb.clear();
                    sc.pb
                        .extend(rows.iter().map(|&i| b[cur[i as usize] as usize]));
                    for (o, &j) in out.iter_mut().zip(sc.solve()) {
                        *o = cur[rows[j as usize] as usize];
                    }
                });
        }
        for (&i, &t) in order.iter().zip(&targets) {
            perm[i as usize] = t;
        }
        let new_cost = total_cost(a, b, perm);
        let gain = cost - new_cost;
        cost = new_cost;
        if gain <= 1e-3 * (cost + gain) {
            break;
        }
    }
}
