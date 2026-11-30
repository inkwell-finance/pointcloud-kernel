//! Exact block assignment solver used by the multiscale transport.
//!
//! Jonker-Volgenant style: column reduction, greedy tight matching and two augmenting-row-
//! reduction passes give feasible duals and a mostly complete matching; shortest augmenting
//! paths (Dijkstra with potentials) finish the remaining rows. The result is an exact optimum
//! whatever the initialisation did, because matched edges are re-verified tight against the
//! final duals before the augmenting phase. All buffers live in the per-thread [`Scratch`].

use crate::error::BakeError;

type P3 = [f64; 3];

const NONE: usize = usize::MAX;

fn d2(a: P3, b: P3) -> f64 {
    let (x, y, z) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    x * x + y * y + z * z
}

/// Per-thread scratch: point buffers, cost matrix and solver work arrays.
///
/// Fill `pa` and `pb` (equal length `n`), then call [`Scratch::solve`].
#[derive(Default)]
pub(super) struct Scratch {
    /// Rows: source points of the block.
    pub pa: Vec<P3>,
    /// Columns: target points of the block.
    pub pb: Vec<P3>,
    cost: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    minv: Vec<f64>,
    x: Vec<usize>,
    y: Vec<usize>,
    free: Vec<usize>,
    p: Vec<usize>,
    way: Vec<usize>,
    used: Vec<bool>,
    out: Vec<u32>,
}

impl Scratch {
    /// A scratch pre-loaded with the given rows and columns.
    pub(super) fn with_points(pa: Vec<P3>, pb: Vec<P3>) -> Self {
        Self {
            pa,
            pb,
            ..Self::default()
        }
    }

    /// Solves the assignment between `pa` and `pb` exactly (squared distance).
    ///
    /// Returns the column per row. The identity pairing wins whenever its cost is within
    /// `1e-12` relative of the optimum, so ties and already-optimal blocks keep the input order.
    pub(super) fn try_solve(&mut self) -> Result<&[u32], BakeError> {
        if self.pa.len() != self.pb.len() {
            return Err(BakeError::Transport(format!(
                "point counts differ: {} vs {}",
                self.pa.len(),
                self.pb.len()
            )));
        }
        let n = self.pa.len();
        self.out.clear();
        if n == 0 {
            return Ok(&self.out);
        }
        let n_u32 = u32::try_from(n)
            .map_err(|_| BakeError::Transport(format!("assignment size {n} overflows u32")))?;
        let total = n.checked_mul(n).ok_or_else(|| {
            BakeError::Transport(format!("assignment size {n} overflows the matrix length"))
        })?;
        self.cost.clear();
        self.cost.resize(total, 0.0);
        for (row, &pa) in self.cost.chunks_exact_mut(n).zip(&self.pa) {
            for (c, &pb) in row.iter_mut().zip(&self.pb) {
                let d = d2(pa, pb);
                if !d.is_finite() {
                    return Err(BakeError::Transport(
                        "squared distance overflows f64".into(),
                    ));
                }
                *c = d;
            }
        }
        if n == 1 {
            self.out.push(0);
            return Ok(&self.out);
        }
        self.assign(n);
        let mut ident: f64 = (0..n).map(|i| self.cost[i * n + i]).sum();
        let mut sol: f64 = self
            .out
            .iter()
            .enumerate()
            .map(|(i, &j)| self.cost[i * n + j as usize])
            .sum();
        if !ident.is_finite() || !(sol * (1.0 + 1e-12)).is_finite() {
            let max_term = (0..n)
                .map(|i| self.cost[i * n + i].max(self.cost[i * n + self.out[i] as usize]))
                .fold(0.0_f64, f64::max);
            if max_term > 0.0 {
                ident = (0..n).map(|i| self.cost[i * n + i] / max_term).sum();
                sol = self
                    .out
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| self.cost[i * n + j as usize] / max_term)
                    .sum();
            }
        }
        if ident.is_finite() && sol.is_finite() && ident <= sol * (1.0 + 1e-12) {
            self.out.clear();
            self.out.extend(0..n_u32);
        }
        Ok(&self.out)
    }

    pub(super) fn solve(&mut self) -> &[u32] {
        let _ = self.try_solve();
        &self.out
    }

    #[allow(clippy::needless_range_loop)]
    fn assign(&mut self, n: usize) {
        let Self {
            cost,
            u,
            v,
            minv,
            x,
            y,
            free,
            p,
            way,
            used,
            out,
            ..
        } = self;
        let inf = f64::INFINITY;

        // Column reduction.
        v.clear();
        v.extend_from_slice(&cost[..n]);
        for row in cost.chunks_exact(n).skip(1) {
            for (vj, &c) in v.iter_mut().zip(row) {
                if c < *vj {
                    *vj = c;
                }
            }
        }
        x.clear();
        x.resize(n, NONE);
        y.clear();
        y.resize(n, NONE);

        // Greedy matching on tight edges.
        for (i, row) in cost.chunks_exact(n).enumerate() {
            let m = row
                .iter()
                .zip(v.iter())
                .map(|(&c, &vj)| c - vj)
                .fold(inf, f64::min);
            if let Some(j) = (0..n).find(|&j| y[j] == NONE && row[j] - v[j] == m) {
                x[i] = j;
                y[j] = i;
            }
        }

        // Augmenting row reduction.
        for _ in 0..2 {
            free.clear();
            free.extend((0..n).filter(|&i| x[i] == NONE));
            if free.is_empty() {
                break;
            }
            let (mut k, mut steps, cap) = (0usize, 0usize, 20 * n + 64);
            while k < free.len() && steps < cap {
                steps += 1;
                let i = free[k];
                k += 1;
                let row = &cost[i * n..(i + 1) * n];
                let (mut b1, mut j1, mut b2, mut j2) = (inf, 0usize, inf, 0usize);
                for (j, (&c, &vj)) in row.iter().zip(v.iter()).enumerate() {
                    let r = c - vj;
                    if r < b1 {
                        b2 = b1;
                        j2 = j1;
                        b1 = r;
                        j1 = j;
                    } else if r < b2 {
                        b2 = r;
                        j2 = j;
                    }
                }
                let strict = b1 < b2;
                let (mut j, mut owner) = (j1, y[j1]);
                if strict {
                    v[j1] -= b2 - b1;
                } else if owner != NONE {
                    j = j2;
                    owner = y[j2];
                }
                x[i] = j;
                y[j] = i;
                if owner != NONE {
                    x[owner] = NONE;
                    if strict {
                        k -= 1;
                        free[k] = owner;
                    } else {
                        free.push(owner);
                    }
                }
            }
        }

        // Row potentials; drop matched edges that are not tight.
        u.clear();
        u.resize(n, 0.0);
        for (i, row) in cost.chunks_exact(n).enumerate() {
            let m = row
                .iter()
                .zip(v.iter())
                .map(|(&c, &vj)| c - vj)
                .fold(inf, f64::min);
            u[i] = m;
            let j = x[i];
            if j != NONE && row[j] - v[j] != m {
                y[j] = NONE;
                x[i] = NONE;
            }
        }

        // Shortest augmenting paths for the remaining free rows (1-based potentials).
        u.insert(0, 0.0);
        v.insert(0, 0.0);
        p.clear();
        p.resize(n + 1, 0);
        for (j, &r) in y.iter().enumerate() {
            if r != NONE {
                p[j + 1] = r + 1;
            }
        }
        way.clear();
        way.resize(n + 1, 0);
        for i in 1..=n {
            if x[i - 1] != NONE {
                continue;
            }
            p[0] = i;
            let mut j0 = 0usize;
            minv.clear();
            minv.resize(n + 1, inf);
            used.clear();
            used.resize(n + 1, false);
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
        out.clear();
        out.resize(n, 0);
        for (j, &row) in p.iter().enumerate().skip(1) {
            if let Some(slot) = out.get_mut(row.wrapping_sub(1)) {
                *slot = (j - 1) as u32;
            }
        }
    }
}
