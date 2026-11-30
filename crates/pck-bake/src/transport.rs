//! Morph transport: a leaf permutation minimising mean squared displacement.
//!
//! Small problems are solved exactly (Hungarian); larger ones by a deterministic multiscale
//! exact-block scheme (exact top level, exact descent per node pair, exact refinement sweeps).
//! All steps are independent of the thread count.

use crate::error::BakeError;
use crate::exact::solve_assignment;
use crate::types::{TransportMode, TransportOptions};
use glam::{Mat4, Vec3};
use pck_core::atlas::Atlas;
use pck_core::transport::Transport;

mod block;
mod multiscale;

type P3 = [f32; 3];

fn d2(a: P3, b: P3) -> f64 {
    let (x, y, z) = (
        f64::from(a[0]) - f64::from(b[0]),
        f64::from(a[1]) - f64::from(b[1]),
        f64::from(a[2]) - f64::from(b[2]),
    );
    x * x + y * y + z * z
}

/// Computes the transport between two atlases with model matrices applied to leaf centres.
pub fn compute_transport(
    a: &Atlas,
    xf_a: Mat4,
    b: &Atlas,
    xf_b: Mat4,
    opts: &TransportOptions,
) -> Result<Transport, BakeError> {
    if a.atoms_log2 != b.atoms_log2 {
        return Err(BakeError::Transport(format!(
            "atoms_log2 differ: {} vs {}",
            a.atoms_log2, b.atoms_log2
        )));
    }
    let tf = |m: Mat4, pts: Vec<P3>| -> Vec<P3> {
        pts.into_iter()
            .map(|p| m.transform_point3(Vec3::from(p)).to_array())
            .collect()
    };
    let pa = tf(xf_a, a.leaf_centers());
    let pb = tf(xf_b, b.leaf_centers());
    let perm = match_points(&pa, &pb, opts)?;
    let n_u32 = u32::try_from(pa.len())
        .map_err(|_| BakeError::Transport("point count overflows u32".into()))?;
    let identity: Vec<u32> = (0..n_u32).collect();
    let t = Transport {
        mean_sq_cost: mean_sq_cost(&pa, &pb, &perm)?,
        identity_mean_sq_cost: mean_sq_cost(&pa, &pb, &identity)?,
        perm,
    };
    t.validate()
        .map_err(|e| BakeError::Transport(e.to_string()))?;
    Ok(t)
}

/// Matches `a` to `b`: `perm[i]` is the index in `b` matched to `a[i]`.
pub fn match_points(a: &[P3], b: &[P3], opts: &TransportOptions) -> Result<Vec<u32>, BakeError> {
    check_points(a, b)?;
    let n = a.len();
    let n_u32 = u32::try_from(n)
        .map_err(|_| BakeError::Transport(format!("point count {n} overflows u32")))?;
    match opts.mode {
        TransportMode::Index | TransportMode::Hilbert => Ok((0..n_u32).collect()),
        TransportMode::Optimal => {
            if n <= opts.exact_max as usize {
                let cap = n.checked_mul(n).ok_or_else(|| {
                    BakeError::Transport(format!("assignment size {n} overflows matrix length"))
                })?;
                let mut cost = Vec::with_capacity(cap);
                for &pa in a {
                    cost.extend(b.iter().map(|&pb| d2(pa, pb)));
                }
                solve_assignment(&cost, n)
            } else {
                multiscale_match(a, b, opts.block_log2, opts.sweeps)
            }
        }
    }
}

/// Multiscale exact-block matching of two equal power-of-two point sets.
///
/// The top level (at most 256 nodes) is solved exactly; every descent step of `block_log2`
/// levels matches the children of each matched node pair exactly and is followed by up to
/// `sweeps` cost-never-increasing refinement sweeps over exactly solved blocks. Falls back to
/// [`bisection_match`] when the length is not a power of two.
///
/// # Errors
/// [`BakeError::Transport`] when the lengths differ, the input is empty or a coordinate is
/// not finite.
pub fn multiscale_match(
    a: &[P3],
    b: &[P3],
    block_log2: u32,
    sweeps: u32,
) -> Result<Vec<u32>, BakeError> {
    check_points(a, b)?;
    if !a.len().is_power_of_two() {
        return bisection_match(a, b);
    }
    Ok(multiscale::match_multiscale(a, b, block_log2, sweeps))
}

fn check_points(a: &[P3], b: &[P3]) -> Result<(), BakeError> {
    if a.len() != b.len() {
        return Err(BakeError::Transport(format!(
            "point counts differ: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    if a.is_empty() {
        return Err(BakeError::Transport("no points to match".into()));
    }
    if a.iter().chain(b).any(|p| p.iter().any(|c| !c.is_finite())) {
        return Err(BakeError::Transport(
            "point coordinate is not finite".into(),
        ));
    }
    Ok(())
}

/// Exact minimum-cost matching of two equal-length point sets by squared distance, using the
/// fast block solver of the multiscale transport (identity wins exact ties).
///
/// # Errors
/// [`BakeError::Transport`] when the lengths differ or a coordinate is not finite.
pub fn solve_points_exact(a: &[[f64; 3]], b: &[[f64; 3]]) -> Result<Vec<u32>, BakeError> {
    if a.len() != b.len() {
        return Err(BakeError::Transport(format!(
            "point counts differ: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    if a.iter().chain(b).any(|p| p.iter().any(|c| !c.is_finite())) {
        return Err(BakeError::Transport(
            "point coordinate is not finite".into(),
        ));
    }
    let mut sc = block::Scratch::with_points(a.to_vec(), b.to_vec());
    sc.try_solve().map(|s| s.to_vec())
}

/// Mean squared distance between `a[i]` and `b[perm[i]]`; `0.0` for the valid empty input.
///
/// # Errors
/// [`BakeError::Transport`] when `perm.len() != a.len()`, an entry of `perm` is outside
/// `0..b.len()`, or any coordinate is not finite.
pub fn mean_sq_cost(a: &[P3], b: &[P3], perm: &[u32]) -> Result<f64, BakeError> {
    if perm.len() != a.len() {
        return Err(BakeError::Transport(format!(
            "permutation length {} does not match {} points",
            perm.len(),
            a.len()
        )));
    }
    if a.iter().chain(b).any(|p| p.iter().any(|c| !c.is_finite())) {
        return Err(BakeError::Transport(
            "point coordinate is not finite".into(),
        ));
    }
    if a.is_empty() {
        return Ok(0.0);
    }
    let mut sum = 0.0;
    for (i, (&p, &j)) in a.iter().zip(perm).enumerate() {
        let q = b.get(j as usize).ok_or_else(|| {
            BakeError::Transport(format!("perm[{i}] = {j} is out of range 0..{}", b.len()))
        })?;
        sum += d2(p, *q);
    }
    let mean = sum / a.len() as f64;
    if !mean.is_finite() {
        return Err(BakeError::Transport(
            "mean squared cost overflows f64".into(),
        ));
    }
    Ok(mean)
}

/// Recursive equal-size bisection matching.
///
/// # Errors
/// [`BakeError::Transport`] when the lengths differ, the input is empty or a coordinate is
/// not finite.
pub fn bisection_match(a: &[P3], b: &[P3]) -> Result<Vec<u32>, BakeError> {
    check_points(a, b)?;
    let n = a.len();
    let n_u32 = u32::try_from(n)
        .map_err(|_| BakeError::Transport(format!("point count {n} overflows u32")))?;
    let mut ia: Vec<u32> = (0..n_u32).collect();
    let mut ib: Vec<u32> = (0..n_u32).collect();
    bisect(a, b, &mut ia, &mut ib);
    let mut perm = vec![0u32; n];
    for (&i, &j) in ia.iter().zip(&ib) {
        perm[i as usize] = j;
    }
    Ok(perm)
}

const PAR_MIN: usize = 4096;

fn bisect(a: &[P3], b: &[P3], ia: &mut [u32], ib: &mut [u32]) {
    let n = ia.len();
    if n <= 1 {
        return;
    }
    let mut sum = [0.0f64; 3];
    let mut sq = [0.0f64; 3];
    for &p in ia
        .iter()
        .map(|&i| &a[i as usize])
        .chain(ib.iter().map(|&j| &b[j as usize]))
    {
        for k in 0..3 {
            let c = f64::from(p[k]);
            sum[k] += c;
            sq[k] += c * c;
        }
    }
    let cnt = (2 * n) as f64;
    let mut axis = 0;
    let mut best = f64::NEG_INFINITY;
    for k in 0..3 {
        let var = sq[k] / cnt - (sum[k] / cnt) * (sum[k] / cnt);
        if var > best {
            best = var;
            axis = k;
        }
    }
    let key = |pts: &[P3], i: u32| pts[i as usize][axis];
    ia.sort_unstable_by(|&x, &y| key(a, x).total_cmp(&key(a, y)).then(x.cmp(&y)));
    ib.sort_unstable_by(|&x, &y| key(b, x).total_cmp(&key(b, y)).then(x.cmp(&y)));
    let h = n / 2;
    let (al, ah) = ia.split_at_mut(h);
    let (bl, bh) = ib.split_at_mut(h);
    if n >= PAR_MIN {
        rayon::join(|| bisect(a, b, al, bl), || bisect(a, b, ah, bh));
    } else {
        bisect(a, b, al, bl);
        bisect(a, b, ah, bh);
    }
}
