//! Exact minimum-cost perfect matching on a dense cost matrix (Hungarian algorithm).

use crate::error::BakeError;

/// Solves the assignment problem on a dense row-major `n * n` cost matrix.
///
/// Returns the column assigned to each row (empty for the valid `n = 0` problem). Uses the
/// O(n^3) shortest-augmenting-path formulation with row and column potentials in f64.
///
/// # Errors
/// [`BakeError::Transport`] naming the expected and actual lengths when
/// `cost.len() != n * n`, or when any cost is not finite.
pub fn solve_assignment(cost: &[f64], n: usize) -> Result<Vec<u32>, BakeError> {
    let expected = n.checked_mul(n).ok_or_else(|| {
        BakeError::Transport(format!("assignment size {n} overflows the matrix length"))
    })?;
    if cost.len() != expected {
        return Err(BakeError::Transport(format!(
            "cost matrix for n = {n} must have {expected} entries, got {}",
            cost.len()
        )));
    }
    if let Some(pos) = cost.iter().position(|c| !c.is_finite()) {
        return Err(BakeError::Transport(format!(
            "cost matrix entry {pos} is not finite"
        )));
    }
    if u32::try_from(n).is_err() {
        return Err(BakeError::Transport(format!(
            "assignment size {n} overflows u32"
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    Ok(hungarian(cost, n))
}

fn hungarian(cost: &[f64], n: usize) -> Vec<u32> {
    let inf = f64::INFINITY;
    // 1-indexed potentials; column 0 is the virtual start column.
    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![inf; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let row = &cost[(i0 - 1) * n..i0 * n];
            let mut delta = inf;
            let mut j1 = 0usize;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cur = row[j - 1] - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut out = vec![0u32; n];
    for (j, &row) in p.iter().enumerate().skip(1) {
        if let Some(slot) = out.get_mut(row.wrapping_sub(1)) {
            *slot = u32::try_from(j - 1).unwrap_or(u32::MAX);
        }
    }
    out
}
