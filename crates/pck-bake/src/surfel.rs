//! Surfel estimation for point clouds: k-nearest neighbours, PCA normals, radii, tangent frames.

mod orient;

use crate::error::BakeError;
use crate::hilbert::radix_sort_pairs;
use pck_core::math::Aabb;
use rayon::prelude::*;

/// Estimated per-point surfel attributes.
pub struct Surfels {
    /// Unit normals.
    pub normals: Vec<[f32; 3]>,
    /// Surfel radii (positive).
    pub radii: Vec<f32>,
}

fn norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// Two unit vectors orthogonal to `n` and to each other (deterministic).
pub fn tangent_frame(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let l = norm(n);
    let n = if l > 0.0 {
        n.map(|v| v / l)
    } else {
        [0.0, 0.0, 1.0]
    };
    let a = n.map(f32::abs);
    let helper = if a[0] <= a[1] && a[0] <= a[2] {
        [1.0, 0.0, 0.0]
    } else if a[1] <= a[2] {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let cross = |u: [f32; 3], v: [f32; 3]| {
        [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]
    };
    let t1 = cross(n, helper);
    let l1 = norm(t1);
    let t1 = t1.map(|v| v / l1);
    let t2 = cross(n, t1);
    (t1, t2)
}

/// Bounding box of `points`, reduced in parallel (min/max are exact, so order is irrelevant).
pub(crate) fn par_bounds(points: &[[f32; 3]]) -> Aabb {
    points
        .par_iter()
        .fold(
            || Aabb::EMPTY,
            |mut b, p| {
                b.expand(*p);
                b
            },
        )
        .reduce(|| Aabb::EMPTY, |a, b| a.union(&b))
}

/// Uniform grid built by a stable radix sort of the cell ids.
struct Grid {
    min: [f32; 3],
    edge: f32,
    dims: [usize; 3],
    start: Vec<u32>,
    order: Vec<u32>,
}

impl Grid {
    fn cell_of(&self, p: [f32; 3]) -> [usize; 3] {
        [0, 1, 2]
            .map(|k| (((p[k] - self.min[k]) / self.edge).max(0.0) as usize).min(self.dims[k] - 1))
    }

    fn build(points: &[[f32; 3]]) -> Grid {
        let n = points.len();
        let b = par_bounds(points);
        let ext = b.extent();
        let max_ext = ext.iter().copied().fold(0.0f32, f32::max);
        let thick: Vec<f32> = ext
            .iter()
            .copied()
            .filter(|&e| e > 1e-4 * max_ext && e > 0.0)
            .collect();
        let mut edge = if thick.is_empty() {
            1.0
        } else {
            let vol: f64 = thick.iter().map(|&e| f64::from(e)).product();
            let d = thick.len() as f64;
            ((vol / n as f64).powf(1.0 / d) * 2.0) as f32
        };
        let floor = (max_ext * 1e-6).max(f32::MIN_POSITIVE * 1e6);
        edge = edge.max(floor);
        let cells_for =
            |edge: f32| -> [usize; 3] { ext.map(|e| ((e / edge) as usize + 1).min(1 << 21)) };
        let limit = 4 * n + 64;
        let mut dims = cells_for(edge);
        while dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]) > limit {
            edge *= 1.5;
            dims = cells_for(edge);
        }
        let mut g = Grid {
            min: b.min,
            edge,
            dims,
            start: Vec::new(),
            order: Vec::new(),
        };
        let cells = dims[0] * dims[1] * dims[2];
        let pairs: Vec<(u64, u32)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let c = g.cell_of(points[i]);
                (((c[2] * dims[1] + c[1]) * dims[0] + c[0]) as u64, i as u32)
            })
            .collect();
        let sorted = radix_sort_pairs(pairs, 64 - (cells as u64).leading_zeros());
        let ids: Vec<u32> = sorted.par_iter().map(|e| e.0 as u32).collect();
        let start: Vec<u32> = (0..=cells)
            .into_par_iter()
            .map(|c| ids.partition_point(|&x| (x as usize) < c) as u32)
            .collect();
        let order: Vec<u32> = sorted.par_iter().map(|e| e.1).collect();
        g.start = start;
        g.order = order;
        g
    }

    fn query(&self, points: &[[f32; 3]], qi: usize, out: &mut [u32], best: &mut Vec<(f32, u32)>) {
        let k = out.len();
        let q = points[qi];
        let c = self.cell_of(q);
        best.clear();
        let max_r = self.dims.iter().copied().max().unwrap_or(1);
        for r in 0..=max_r {
            let lo = [0, 1, 2].map(|a| c[a].saturating_sub(r));
            let hi = [0, 1, 2].map(|a| (c[a] + r).min(self.dims[a] - 1));
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    let on_edge = z.abs_diff(c[2]) == r || y.abs_diff(c[1]) == r;
                    let row = (z * self.dims[1] + y) * self.dims[0];
                    if on_edge {
                        for x in lo[0]..=hi[0] {
                            self.scan_cell(row + x, points, qi, k, best);
                        }
                    } else {
                        if c[0] >= r {
                            self.scan_cell(row + c[0] - r, points, qi, k, best);
                        }
                        if c[0] + r <= hi[0] {
                            self.scan_cell(row + c[0] + r, points, qi, k, best);
                        }
                    }
                }
            }
            if best.len() == k {
                let reach = r as f32 * self.edge * 0.999;
                if best[k - 1].0 <= reach * reach {
                    break;
                }
            }
        }
        for (o, b) in out.iter_mut().zip(best.iter()) {
            *o = b.1;
        }
    }

    fn scan_cell(
        &self,
        cell: usize,
        points: &[[f32; 3]],
        qi: usize,
        k: usize,
        best: &mut Vec<(f32, u32)>,
    ) {
        let (s, e) = (self.start[cell] as usize, self.start[cell + 1] as usize);
        for &j in &self.order[s..e] {
            if j as usize == qi {
                continue;
            }
            let cand = (dist2(points[qi], points[j as usize]), j);
            if best.len() == k && cand >= best[k - 1] {
                continue;
            }
            let pos = best.partition_point(|b| *b < cand);
            if best.len() == k {
                best.pop();
            }
            best.insert(pos, cand);
        }
    }
}

/// Flattened `n * k` neighbour indices (self excluded), nearest first, ties by index.
///
/// Errors with [`BakeError::InvalidOption`] unless `1 <= k < positions.len()`.
pub fn knn(positions: &[[f32; 3]], k: usize) -> Result<Vec<u32>, BakeError> {
    let n = positions.len();
    if k == 0 || k >= n {
        return Err(BakeError::InvalidOption(format!(
            "knn needs 1 <= k < point count, got k = {k} for {n} points"
        )));
    }
    let grid = Grid::build(positions);
    let mut out = vec![0u32; n * k];
    out.par_chunks_mut(k).enumerate().for_each_init(
        || Vec::with_capacity(k + 1),
        |best, (i, chunk)| grid.query(positions, i, chunk, best),
    );
    Ok(out)
}

/// Eigenvector of the smallest eigenvalue of a symmetric 3x3 matrix (cyclic Jacobi).
fn smallest_eigenvector(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        let diag = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
        if off <= 1e-15 * diag.max(f64::MIN_POSITIVE) {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < f64::MIN_POSITIVE {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut a {
                let (rp, rq) = (row[p], row[q]);
                row[p] = c * rp - s * rq;
                row[q] = s * rp + c * rq;
            }
            let (rp, rq) = (a[p], a[q]);
            a[p] = [0, 1, 2].map(|k| c * rp[k] - s * rq[k]);
            a[q] = [0, 1, 2].map(|k| s * rp[k] + c * rq[k]);
            for row in &mut v {
                let (rp, rq) = (row[p], row[q]);
                row[p] = c * rp - s * rq;
                row[q] = s * rp + c * rq;
            }
        }
    }
    let mut m = 0;
    for i in 1..3 {
        if a[i][i] < a[m][m] {
            m = i;
        }
    }
    [v[0][m], v[1][m], v[2][m]]
}

fn pca_normal(positions: &[[f32; 3]], i: usize, nbrs: &[u32]) -> [f32; 3] {
    let count = (nbrs.len() + 1) as f64;
    let pts = || {
        std::iter::once(i)
            .chain(nbrs.iter().map(|&j| j as usize))
            .map(|j| positions[j].map(f64::from))
    };
    let mut mean = [0.0f64; 3];
    for p in pts() {
        for (m, v) in mean.iter_mut().zip(p) {
            *m += v / count;
        }
    }
    let mut cov = [[0.0f64; 3]; 3];
    for p in pts() {
        let d = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]];
        for (r, row) in cov.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell += d[r] * d[c];
            }
        }
    }
    let e = smallest_eigenvector(cov);
    let l = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
    let mut n = if l > 0.0 {
        [e[0] / l, e[1] / l, e[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    };
    let flip = if n[1].abs() > 1e-6 {
        n[1] < 0.0
    } else if n[2].abs() > 1e-6 {
        n[2] < 0.0
    } else {
        n[0] < 0.0
    };
    if flip {
        n = n.map(|v| -v);
    }
    [n[0] as f32, n[1] as f32, n[2] as f32]
}

/// Surfel normals and radii for a point set.
///
/// Arrays that are present must have one entry per point, else [`BakeError::InvalidOption`].
/// Repaired per value: a zero or non-finite normal is re-estimated, a non-positive or
/// non-finite radius is re-estimated. Given normals and radii are otherwise kept (unit-normalised; non-positive radii are re-estimated).
/// Missing normals come from PCA of the `k` nearest neighbours followed by globally consistent
/// kNN-MST dipole orientation; missing radii are `d_k / sqrt(k)` (distance to the k-th
/// neighbour divided by `sqrt(k)`) clamped to `[0.25, 4]` times the median of that value.
pub fn estimate_surfels(
    positions: &[[f32; 3]],
    normals: Option<&[[f32; 3]]>,
    radii: Option<&[f32]>,
    k: usize,
) -> Result<Surfels, BakeError> {
    let n = positions.len();
    if let Some(v) = normals.filter(|v| v.len() != n) {
        return Err(BakeError::InvalidOption(format!(
            "normals has {} entries, expected {n}",
            v.len()
        )));
    }
    if let Some(v) = radii.filter(|v| v.len() != n) {
        return Err(BakeError::InvalidOption(format!(
            "radii has {} entries, expected {n}",
            v.len()
        )));
    }
    let bounds = par_bounds(positions);
    let ext = bounds.extent();
    let fallback = 1e-3 * ext.iter().copied().fold(1.0f32, f32::max);
    let given_n = |i: usize| -> Option<[f32; 3]> {
        let v = normals?.get(i).copied()?;
        let l = norm(v);
        (l.is_finite() && l > 0.0).then(|| v.map(|c| c / l))
    };
    let given_r = |i: usize| -> Option<f32> {
        let r = radii?.get(i).copied()?;
        (r.is_finite() && r > 0.0).then_some(r)
    };
    let need_n = (0..n).into_par_iter().any(|i| given_n(i).is_none());
    let need_r = (0..n).into_par_iter().any(|i| given_r(i).is_none());
    let kk = k.max(1).min(n.saturating_sub(1));
    let inv_sqrt_k = if kk > 0 {
        1.0 / (kk as f32).sqrt()
    } else {
        0.0
    };
    let (out_normals, est): (Vec<[f32; 3]>, Vec<f32>) = if need_n && kk > 0 {
        let grid = Grid::build(positions);
        let mut nbrs = vec![0u32; n * kk];
        let mut out_normals = vec![[0.0f32; 3]; n];
        let mut est = vec![0.0f32; n];
        let mut given_mask = vec![false; n];
        nbrs.par_chunks_mut(kk)
            .zip(out_normals.par_iter_mut())
            .zip(est.par_iter_mut())
            .zip(given_mask.par_iter_mut())
            .enumerate()
            .for_each_init(
                || Vec::with_capacity(kk + 1),
                |best, (i, (((nb, norm_out), e_out), gm))| {
                    grid.query(positions, i, nb, best);
                    if let Some(gn) = given_n(i) {
                        *norm_out = gn;
                        *gm = true;
                    } else {
                        *norm_out = pca_normal(positions, i, nb);
                        *gm = false;
                    }
                    *e_out =
                        dist2(positions[i], positions[nb[kk - 1] as usize]).sqrt() * inv_sqrt_k;
                },
            );
        orient::orient_normals(positions, &nbrs, kk, &given_mask, &mut out_normals);
        (out_normals, est)
    } else if need_r && kk > 0 {
        // All normals are provided: retain fused zero-n*k-allocation path for radii.
        let grid = Grid::build(positions);
        (0..n)
            .into_par_iter()
            .map_init(
                || (Vec::with_capacity(kk + 1), vec![0u32; kk]),
                |(best, nb), i| {
                    grid.query(positions, i, nb, best);
                    let normal = given_n(i).unwrap_or([0.0, 1.0, 0.0]);
                    let e = dist2(positions[i], positions[nb[kk - 1] as usize]).sqrt() * inv_sqrt_k;
                    (normal, e)
                },
            )
            .unzip()
    } else {
        (
            (0..n)
                .into_par_iter()
                .map(|i| given_n(i).unwrap_or([0.0, 1.0, 0.0]))
                .collect(),
            vec![0.0; n],
        )
    };
    let median = par_median(&est);
    let out_radii: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            given_r(i).unwrap_or(if median > 0.0 && median.is_finite() {
                est[i].clamp(0.25 * median, 4.0 * median)
            } else {
                fallback
            })
        })
        .collect();
    Ok(Surfels {
        normals: out_normals,
        radii: out_radii,
    })
}

/// Element `n / 2` of the sorted non-negative values, found by a parallel 4-pass radix
/// select on the float bits (integer histograms: exact and thread-count independent).
fn par_median(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut rank = values.len() / 2;
    let mut prefix = 0u32;
    for shift in [24u32, 16, 8, 0] {
        let hist = values
            .par_chunks(1 << 16)
            .map(|c| {
                let mut h = [0usize; 256];
                for v in c {
                    let bits = v.to_bits();
                    if shift == 24 || (bits >> (shift + 8)) == prefix {
                        h[((bits >> shift) & 255) as usize] += 1;
                    }
                }
                h
            })
            .reduce(
                || [0usize; 256],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        let mut digit = 0usize;
        while digit < 255 && rank >= hist[digit] {
            rank -= hist[digit];
            digit += 1;
        }
        prefix = (prefix << 8) | digit as u32;
    }
    f32::from_bits(prefix)
}
