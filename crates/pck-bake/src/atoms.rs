//! Equal-mass leaf cutting, fragment hull points and bounding spheres.

use crate::error::BakeError;
use crate::subdivide::par_concat;
use pck_core::abi::{GpuFragment, GpuPrim};
use rayon::prelude::*;

/// Minimum accepted `s1 - s0` of a fragment.
const MIN_SPAN: f64 = 2e-7;

/// The fragments of all leaves and the contiguous fragment range of each leaf.
#[derive(Clone, Debug)]
pub struct Leaves {
    /// Fragments grouped by leaf, leaves in order. `prim` carries no `PRIM_SURFEL` flag.
    pub fragments: Vec<GpuFragment>,
    /// `(frag_start, frag_count)` per leaf.
    pub ranges: Vec<(u32, u32)>,
}

#[derive(Clone, Copy)]
struct Raw {
    prim: u32,
    s0: f64,
    s1: f64,
    w: f64,
}

/// Cuts the cumulative `mass` (in prim order) into `2^atoms_log2` leaves of equal mass.
///
/// Sub-`MIN_SPAN` slivers (`s1 - s0 < 2e-7`, except full-prim `[0, 1]` fragments) are dropped and
/// the remaining non-zero-mass fragments of the leaf are renormalised, so a leaf is never empty
/// and no non-zero-mass primitive is silently deleted by mass-share thresholding.
pub fn cut_leaves(mass: &[f64], atoms_log2: u32) -> Result<Leaves, BakeError> {
    if atoms_log2 > 24 {
        return Err(BakeError::InvalidOption(format!(
            "atoms_log2 {atoms_log2} exceeds 24"
        )));
    }
    if mass.par_iter().any(|m| !m.is_finite() || *m < 0.0) {
        return Err(BakeError::InvalidOption(
            "masses must be finite and non-negative".into(),
        ));
    }
    if mass.first().is_some_and(|&m| m > 0.0)
        && mass.par_iter().all(|m| m.to_bits() == mass[0].to_bits())
    {
        return cut_equal(mass.len(), mass[0], atoms_log2);
    }
    let cum = prefix_sums(mass);
    let total = cum[mass.len()];
    if !(total.is_finite() && total > 0.0) {
        return Err(BakeError::Empty);
    }
    let count = 1usize << atoms_log2;
    let mf = count as f64;
    let per_leaf: Vec<Vec<GpuFragment>> = (0..count)
        .into_par_iter()
        .map(|k| {
            let lo = total * k as f64 / mf;
            let hi = if k + 1 == count {
                total
            } else {
                total * (k + 1) as f64 / mf
            };
            // First prim whose cumulative end exceeds `lo`.
            let mut j = cum[1..].partition_point(|&c| c <= lo).min(mass.len() - 1);
            let mut raw: Vec<Raw> = Vec::new();
            loop {
                let (cj, c1, m) = (cum[j], cum[j + 1], mass[j]);
                let (a, b) = (cj.max(lo), c1.min(hi));
                if b > a && m > 0.0 {
                    raw.push(Raw {
                        prim: j as u32,
                        s0: ((a - cj) / m).clamp(0.0, 1.0),
                        s1: ((b - cj) / m).clamp(0.0, 1.0),
                        w: b - a,
                    });
                }
                if c1 >= hi || j + 1 == mass.len() {
                    break;
                }
                j += 1;
            }
            let mut out = Vec::with_capacity(raw.len());
            emit_leaf(&raw, &mut out)?;
            Ok(out)
        })
        .collect::<Result<_, BakeError>>()?;
    Ok(flatten(per_leaf))
}

/// Exact cut of `n` bit-identical masses into `2^atoms_log2` leaves.
///
/// Leaf `j` covers the rational range `[j n / M, (j + 1) n / M)` in prim units, evaluated in
/// integer arithmetic, so prim boundaries are never off by a rounding error.
fn cut_equal(n: usize, mass: f64, atoms_log2: u32) -> Result<Leaves, BakeError> {
    let count = 1usize << atoms_log2;
    let (nn, mm) = (n as u128, count as u128);
    let per_leaf: Vec<Vec<GpuFragment>> = (0..count)
        .into_par_iter()
        .map(|j| {
            let (start, end) = (j as u128 * nn, (j as u128 + 1) * nn);
            let mut raw = Vec::new();
            let mut p = start / mm;
            while p * mm < end {
                let (a, b) = (start.max(p * mm), end.min((p + 1) * mm));
                if b > a {
                    raw.push(Raw {
                        prim: p as u32,
                        s0: (a - p * mm) as f64 / mm as f64,
                        s1: (b - p * mm) as f64 / mm as f64,
                        w: mass * (b - a) as f64 / mm as f64,
                    });
                }
                p += 1;
            }
            let mut out = Vec::with_capacity(raw.len());
            emit_leaf(&raw, &mut out)?;
            Ok(out)
        })
        .collect::<Result<_, BakeError>>()?;
    Ok(flatten(per_leaf))
}

fn flatten(per_leaf: Vec<Vec<GpuFragment>>) -> Leaves {
    let mut ranges = Vec::with_capacity(per_leaf.len());
    let mut at = 0usize;
    for leaf in &per_leaf {
        ranges.push((at as u32, leaf.len() as u32));
        at += leaf.len();
    }
    let fragments = par_concat(per_leaf, bytemuck::Zeroable::zeroed());
    Leaves { fragments, ranges }
}

/// Chunk size of the deterministic parallel prefix sum.
const SCAN_CHUNK: usize = 4096;

/// Error-free sum: `(s, e)` with `s + e == a + b` exactly and `s = fl(a + b)`.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// Double-double accumulator: `hi + lo` carries about 106 bits.
#[derive(Clone, Copy)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    fn add(self, x: f64) -> Dd {
        let (s, e) = two_sum(self.hi, x);
        let (hi, lo) = two_sum(s, self.lo + e);
        Dd { hi, lo }
    }

    fn add_dd(self, o: Dd) -> Dd {
        self.add(o.hi).add(o.lo)
    }
}

/// Prefix sums: `out[i]` is the sum of `mass[..i]` rounded once from a double-double
/// accumulation, `out[n]` the total. Within a prefix the summation is compensated, so the
/// rounding error does not grow with the number of prims; the order depends only on
/// `SCAN_CHUNK`, never on the thread count.
fn prefix_sums(mass: &[f64]) -> Vec<f64> {
    let zero = Dd { hi: 0.0, lo: 0.0 };
    let sums: Vec<Dd> = mass
        .par_chunks(SCAN_CHUNK)
        .map(|c| c.iter().fold(zero, |a, &x| a.add(x)))
        .collect();
    let mut offsets = Vec::with_capacity(sums.len());
    let mut acc = zero;
    for s in &sums {
        offsets.push(acc);
        acc = acc.add_dd(*s);
    }
    let mut out = vec![0.0f64; mass.len() + 1];
    out[..mass.len()]
        .par_chunks_mut(SCAN_CHUNK)
        .zip(mass.par_chunks(SCAN_CHUNK))
        .zip(offsets.par_iter())
        .for_each(|((o, m), &base)| {
            let mut run = base;
            for (dst, v) in o.iter_mut().zip(m) {
                *dst = run.hi;
                run = run.add(*v);
            }
        });
    out[mass.len()] = acc.hi;
    out
}

/// Fragment ends within this fraction of a prim boundary snap onto it (<= 1e-9 of a prim's mass).
const SNAP: f64 = 1e-9;

fn emit_leaf(raw: &[Raw], out: &mut Vec<GpuFragment>) -> Result<(), BakeError> {
    let snapped: Vec<Raw> = raw
        .iter()
        .map(|r| Raw {
            s0: if r.s0 < SNAP { 0.0 } else { r.s0 },
            s1: if r.s1 > 1.0 - SNAP { 1.0 } else { r.s1 },
            ..*r
        })
        .collect();
    let good = |r: &&Raw| {
        r.w > 0.0
            && (r.s0 as f32) < (r.s1 as f32)
            && (r.s1 - r.s0 >= MIN_SPAN || (r.s0 == 0.0 && r.s1 == 1.0))
    };
    let mut kept: Vec<&Raw> = snapped.iter().filter(good).collect();
    if kept.is_empty() {
        let best = snapped
            .iter()
            .filter(|r| (r.s0 as f32) < (r.s1 as f32))
            .max_by(|a, b| a.w.total_cmp(&b.w))
            .or_else(|| snapped.iter().max_by(|a, b| a.w.total_cmp(&b.w)))
            .ok_or_else(|| BakeError::Atlas("leaf received no mass".into()))?;
        kept.push(best);
    }
    let total_w: f64 = kept.iter().map(|r| r.w).sum();
    let last = kept.len() - 1;
    let mut cum = 0.0f64;
    let mut prev_cdf = 0.0f32;
    for (idx, r) in kept.iter().enumerate() {
        cum += r.w;
        let cdf_end = if idx == last {
            1.0
        } else {
            let rem = (last - idx) as u32;
            let min_cdf = if prev_cdf == 0.0 {
                f32::MIN_POSITIVE
            } else {
                f32::from_bits(prev_cdf.to_bits() + 1)
            };
            let max_cdf = f32::from_bits(1.0f32.to_bits() - rem).max(min_cdf);
            ((cum / total_w) as f32).clamp(min_cdf, max_cdf)
        };
        prev_cdf = cdf_end;
        let (s0, s1) = (r.s0 as f32, r.s1 as f32);
        if s0 >= s1 {
            return Err(BakeError::Atlas("degenerate fragment range".into()));
        }
        out.push(GpuFragment {
            prim: r.prim,
            s0,
            s1,
            cdf_end,
        });
    }
    Ok(())
}

fn at(p: &GpuPrim, a: [f32; 3], b: [f32; 3], x: f32, y: f32) -> [f32; 3] {
    [
        p.p0[0] + a[0] * x + b[0] * y,
        p.p0[1] + a[1] * x + b[1] * y,
        p.p0[2] + a[2] * x + b[2] * y,
    ]
}

/// Conservative hull points of the geometry a fragment covers.
///
/// Triangle: the four corners of the band between `sqrt(s0)` and `sqrt(s1)`. Surfel: the
/// corners of the square `|a|, |b| <= sqrt(s1)` in the half-axis frame, plus the centre.
pub(crate) fn fragment_points(prim: &GpuPrim, surfel: bool, frag: &GpuFragment) -> Vec<[f32; 3]> {
    if surfel {
        let r = frag.s1.max(0.0).sqrt();
        let mut pts = vec![prim.p0];
        for (x, y) in [(r, r), (r, -r), (-r, r), (-r, -r)] {
            pts.push(at(prim, prim.e1, prim.e2, x, y));
        }
        return pts;
    }
    let (u0, u1) = (frag.s0.max(0.0).sqrt(), frag.s1.max(0.0).sqrt());
    let zero = [0.0; 3];
    let mut pts = Vec::with_capacity(4);
    for u in [u0, u1] {
        pts.push(at(prim, prim.e1, zero, u, 0.0));
        pts.push(at(prim, zero, prim.e2, 0.0, u));
    }
    pts
}

fn dist(a: [f64; 3], p: [f32; 3]) -> f64 {
    let d = [
        a[0] - f64::from(p[0]),
        a[1] - f64::from(p[1]),
        a[2] - f64::from(p[2]),
    ];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

fn farthest(from: [f32; 3], points: &[[f32; 3]]) -> [f32; 3] {
    let f = [f64::from(from[0]), f64::from(from[1]), f64::from(from[2])];
    points
        .iter()
        .copied()
        .max_by(|a, b| dist(f, *a).total_cmp(&dist(f, *b)))
        .unwrap_or(from)
}

/// Ritter's bounding sphere `(x, y, z, r)`; the radius is finally set to the exact maximum
/// distance (plus a hair) so every input point is contained.
///
/// # Errors
/// [`BakeError::Atlas`] for an empty point set or a non-finite coordinate.
pub fn bounding_sphere(points: &[[f32; 3]]) -> Result<[f32; 4], BakeError> {
    let Some(&first) = points.first() else {
        return Err(BakeError::Atlas(
            "bounding sphere needs at least 1 point, got 0".into(),
        ));
    };
    if let Some((i, p)) = points
        .iter()
        .enumerate()
        .find(|(_, p)| p.iter().any(|v| !v.is_finite()))
    {
        return Err(BakeError::Atlas(format!(
            "bounding sphere: point {i} is not finite: {p:?}"
        )));
    }
    let x = farthest(first, points);
    let y = farthest(x, points);
    let mut c = [
        0.5 * (f64::from(x[0]) + f64::from(y[0])),
        0.5 * (f64::from(x[1]) + f64::from(y[1])),
        0.5 * (f64::from(x[2]) + f64::from(y[2])),
    ];
    let mut r = dist(c, x).max(dist(c, y));
    for &p in points {
        let d = dist(c, p);
        if d > r {
            let nr = 0.5 * (r + d);
            let k = (nr - r) / d;
            for (ci, pi) in c.iter_mut().zip(p) {
                *ci += (f64::from(pi) - *ci) * k;
            }
            r = nr;
        }
    }
    let center = [c[0] as f32, c[1] as f32, c[2] as f32];
    let cd = [
        f64::from(center[0]),
        f64::from(center[1]),
        f64::from(center[2]),
    ];
    let max_d = points.iter().map(|&p| dist(cd, p)).fold(0.0, f64::max);
    Ok([
        center[0],
        center[1],
        center[2],
        (max_d * (1.0 + 1e-6) + 1e-30) as f32,
    ])
}
