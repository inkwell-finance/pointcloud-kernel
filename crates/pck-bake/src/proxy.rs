//! Mass moments of an atom and the proxy surfel and normal cone derived from them.

use crate::error::BakeError;
use pck_core::abi::{GpuPrim, NONE};
use pck_core::math::{
    oct_decode, oct_encode, pack_prim_linear_flags, pack_rgb9e5, unpack_prim_color,
};

/// Mass-weighted moments of the points inside one hierarchy node.
///
/// `add` accumulates the sums only; `cos_min` (smallest cosine between a member normal and the
/// mean normal `sum_n / |sum_n|`) must be set by the caller once all samples are in, because it
/// depends on the final mean. [`Moments::merge`] combines it conservatively.
#[derive(Clone, Copy, Debug, Default)]
pub struct Moments {
    /// Total mass.
    pub mass: f64,
    /// `sum(mass * p)`.
    pub sum_p: [f64; 3],
    /// `sum(mass * p p^T)` as xx xy xz yy yz zz.
    pub sum_pp: [f64; 6],
    /// `sum(mass * n)`.
    pub sum_n: [f64; 3],
    /// `sum(mass * linear rgba)`.
    pub sum_c: [f64; 4],
    /// Lower bound of the cosine between any member normal and the mean normal.
    pub cos_min: f32,
}

fn v64(v: [f32; 3]) -> [f64; 3] {
    [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Unit mean direction of `sum_n`, or `None` when it (nearly) cancels.
fn mean_dir(sum_n: [f64; 3], mass: f64) -> Option<[f64; 3]> {
    let l = dot(sum_n, sum_n).sqrt();
    if l > 1e-6 * mass && l > 0.0 {
        Some([sum_n[0] / l, sum_n[1] / l, sum_n[2] / l])
    } else {
        None
    }
}

impl Moments {
    /// Adds one sample of `mass` at `p` with unit normal `n` and linear colour `c`.
    pub fn add(&mut self, mass: f64, p: [f32; 3], n: [f32; 3], c: [f32; 4]) {
        let q = v64(p);
        self.mass += mass;
        for (s, v) in self.sum_p.iter_mut().zip(q) {
            *s += mass * v;
        }
        let pp = [
            q[0] * q[0],
            q[0] * q[1],
            q[0] * q[2],
            q[1] * q[1],
            q[1] * q[2],
            q[2] * q[2],
        ];
        for (s, v) in self.sum_pp.iter_mut().zip(pp) {
            *s += mass * v;
        }
        for (s, v) in self.sum_n.iter_mut().zip(v64(n)) {
            *s += mass * v;
        }
        for (s, v) in self.sum_c.iter_mut().zip(c) {
            *s += mass * f64::from(v);
        }
    }

    /// Moments of the union of two disjoint sample sets. `cos_min` becomes the cosine of
    /// `max over children (child half-angle + angle between child and parent mean)`.
    pub fn merge(a: &Moments, b: &Moments) -> Moments {
        if a.mass <= 0.0 {
            return *b;
        }
        if b.mass <= 0.0 {
            return *a;
        }
        let mut m = Moments {
            mass: a.mass + b.mass,
            ..Moments::default()
        };
        let add3 = |x: [f64; 3], y: [f64; 3]| [x[0] + y[0], x[1] + y[1], x[2] + y[2]];
        m.sum_p = add3(a.sum_p, b.sum_p);
        m.sum_n = add3(a.sum_n, b.sum_n);
        for (o, (x, y)) in m.sum_pp.iter_mut().zip(a.sum_pp.iter().zip(&b.sum_pp)) {
            *o = x + y;
        }
        for (o, (x, y)) in m.sum_c.iter_mut().zip(a.sum_c.iter().zip(&b.sum_c)) {
            *o = x + y;
        }
        m.cos_min = match mean_dir(m.sum_n, m.mass) {
            None => -1.0,
            Some(np) => {
                let mut worst = 1.0f64;
                for c in [a, b] {
                    let cos_c = match mean_dir(c.sum_n, c.mass) {
                        None => -1.0,
                        Some(nc) => {
                            let theta = f64::from(c.cos_min).clamp(-1.0, 1.0).acos();
                            let phi = dot(nc, np).clamp(-1.0, 1.0).acos();
                            (theta + phi).min(std::f64::consts::PI).cos()
                        }
                    };
                    worst = worst.min(cos_c);
                }
                worst as f32
            }
        };
        m
    }
}

/// Eigen-decomposition of the symmetric matrix `[xx, xy, xz, yy, yz, zz]` by cyclic Jacobi.
///
/// Returns eigenvalues in descending order and the matching unit eigenvectors
/// (`vectors[i]` belongs to `values[i]`).
pub fn symmetric_eigen(a: [f64; 6]) -> Result<([f64; 3], [[f64; 3]; 3]), BakeError> {
    if let Some(bad) = a.iter().find(|x| !x.is_finite()) {
        return Err(BakeError::Atlas(format!(
            "symmetric_eigen needs finite entries, got {bad}"
        )));
    }
    let mut m = [[a[0], a[1], a[2]], [a[1], a[3], a[4]], [a[2], a[4], a[5]]];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..64 {
        let off = m[0][1] * m[0][1] + m[0][2] * m[0][2] + m[1][2] * m[1][2];
        let diag = m[0][0] * m[0][0] + m[1][1] * m[1][1] + m[2][2] * m[2][2];
        if off == 0.0 || off <= 1e-32 * (diag + off) {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = m[p][q];
            if apq == 0.0 {
                continue;
            }
            let theta = (m[q][q] - m[p][p]) / (2.0 * apq);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut m {
                let (kp, kq) = (row[p], row[q]);
                row[p] = c * kp - s * kq;
                row[q] = s * kp + c * kq;
            }
            let (rp, rq) = (m[p], m[q]);
            for (k, (x, y)) in rp.iter().zip(rq.iter()).enumerate() {
                m[p][k] = c * x - s * y;
                m[q][k] = s * x + c * y;
            }
            for row in &mut v {
                let (kp, kq) = (row[p], row[q]);
                row[p] = c * kp - s * kq;
                row[q] = s * kp + c * kq;
            }
        }
    }
    let vals = [m[0][0], m[1][1], m[2][2]];
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&x, &y| vals[y].total_cmp(&vals[x]));
    let values = idx.map(|i| vals[i]);
    let vectors = idx.map(|i| [v[0][i], v[1][i], v[2][i]]);
    Ok((values, vectors))
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn to_f32(v: [f64; 3]) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

fn encode_linear_color(sum_c: [f64; 4], mass: f64) -> (u32, u32) {
    let inv = 1.0 / mass;
    let rgb = [
        (sum_c[0] * inv) as f32,
        (sum_c[1] * inv) as f32,
        (sum_c[2] * inv) as f32,
    ];
    let a = (((sum_c[3] * inv) as f32).clamp(0.0, 1.0) * 255.0).round() as u8;
    (pack_rgb9e5(rgb), pack_prim_linear_flags([a, a, a]))
}

/// The proxy surfel of a node: centre at the mass centroid, half-axes `2 sigma` along the
/// two largest principal directions, mean normal and mean colour.
pub(crate) fn proxy_prim(m: &Moments) -> Result<GpuPrim, BakeError> {
    let inv = 1.0 / m.mass;
    let c = [m.sum_p[0] * inv, m.sum_p[1] * inv, m.sum_p[2] * inv];
    let cov = [
        m.sum_pp[0] * inv - c[0] * c[0],
        m.sum_pp[1] * inv - c[0] * c[1],
        m.sum_pp[2] * inv - c[0] * c[2],
        m.sum_pp[3] * inv - c[1] * c[1],
        m.sum_pp[4] * inv - c[1] * c[2],
        m.sum_pp[5] * inv - c[2] * c[2],
    ];
    let (vals, vecs) = symmetric_eigen(cov)?;
    let l = vals.map(|x| x.max(0.0));
    let floor = (2e-6 * (l[0] + l[1] + l[2]).sqrt()).max(1e-12);
    let len0 = (2.0 * l[0].sqrt()).max(floor);
    let len1 = (2.0 * l[1].sqrt()).max(floor);
    let e1 = vecs[0].map(|x| x * len0);
    let e2 = vecs[1].map(|x| x * len1);
    let n = mean_dir(m.sum_n, m.mass).unwrap_or_else(|| {
        let z = cross(vecs[0], vecs[1]);
        if dot(z, z) > 0.5 {
            z
        } else {
            vecs[2]
        }
    });
    let n = oct_encode(to_f32(n));
    let (col, flags) = encode_linear_color(m.sum_c, m.mass);
    Ok(GpuPrim {
        p0: to_f32(c),
        c0: col,
        e1: to_f32(e1),
        c1: col,
        e2: to_f32(e2),
        c2: col,
        n0: n,
        n1: n,
        n2: n,
        flags,
    })
}

/// Packs the normal cone of a node: oct mean normal at 12 + 12 bits in the low 24 bits and
/// `round(cos_min * 255)` in the top 8. `NONE` when the mean normal is degenerate or the
/// half angle exceeds 90 degrees.
pub(crate) fn cone(m: &Moments) -> u32 {
    let Some(n) = mean_dir(m.sum_n, m.mass) else {
        return NONE;
    };
    if m.mass <= 0.0 || m.cos_min < 0.0 {
        return NONE;
    }
    let e = oct_encode(to_f32(n));
    let q12 = |q: u32| ((f64::from(q & 0xFFFF) * 4095.0 / 65535.0).round() as u32).min(4095);
    let packed = q12(e) | q12(e >> 16) << 12;
    let mut cos8 = (m.cos_min.clamp(0.0, 1.0) * 255.0).round() as u32;
    if packed == 0x00FF_FFFF {
        cos8 = cos8.min(254);
    }
    packed | cos8 << 24
}

fn tri_moments(a: [f64; 3], b: [f64; 3], c: [f64; 3], mass: f64) -> ([f64; 3], [f64; 6]) {
    let t = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
    let sum_p = t.map(|x| mass * x / 3.0);
    let pair =
        |i: usize, j: usize| mass * (a[i] * a[j] + b[i] * b[j] + c[i] * c[j] + t[i] * t[j]) / 12.0;
    (
        sum_p,
        [
            pair(0, 0),
            pair(0, 1),
            pair(0, 2),
            pair(1, 1),
            pair(1, 2),
            pair(2, 2),
        ],
    )
}

/// Exact moments of the fragment `[s0, s1]` of a prim of total mass `mass`.
///
/// Triangle: the band between the similar triangles at `sqrt(s0)` and `sqrt(s1)`; normals and
/// colours use the band's exact mean barycentric weights. Surfel: the annulus of the ellipse,
/// uniform in `s = r^2`. `cos_min` is left at 0 for the caller to set.
pub(crate) fn fragment_moments(
    prim: &GpuPrim,
    surfel: bool,
    s0: f32,
    s1: f32,
    mass: f64,
) -> Moments {
    let (s0, s1) = (f64::from(s0), f64::from(s1));
    let m = (s1 - s0) * mass;
    let p0 = v64(prim.p0);
    let (e1, e2) = (v64(prim.e1), v64(prim.e2));
    let mut out = Moments {
        mass: m,
        ..Moments::default()
    };
    if m <= 0.0 {
        return Moments::default();
    }
    let (w0, w1, w2);
    if surfel {
        out.sum_p = p0.map(|x| m * x);
        let k = m * (s0 + s1) / 4.0;
        let pp = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
        for (o, (i, j)) in out.sum_pp.iter_mut().zip(pp) {
            *o = m * p0[i] * p0[j] + k * (e1[i] * e1[j] + e2[i] * e2[j]);
        }
        (w0, w1, w2) = (1.0, 0.0, 0.0);
    } else {
        let band = |s: f64| {
            let su = s.sqrt();
            let b = [p0[0] + su * e1[0], p0[1] + su * e1[1], p0[2] + su * e1[2]];
            let c = [p0[0] + su * e2[0], p0[1] + su * e2[1], p0[2] + su * e2[2]];
            tri_moments(p0, b, c, s * mass)
        };
        let (p_hi, pp_hi) = band(s1);
        let (p_lo, pp_lo) = band(s0);
        for (o, (h, l)) in out.sum_p.iter_mut().zip(p_hi.iter().zip(&p_lo)) {
            *o = h - l;
        }
        for (o, (h, l)) in out.sum_pp.iter_mut().zip(pp_hi.iter().zip(&pp_lo)) {
            *o = h - l;
        }
        let bar = (s1 * s1.sqrt() - s0 * s0.sqrt()) / (3.0 * (s1 - s0));
        (w0, w1, w2) = (1.0 - 2.0 * bar, bar, bar);
    }
    let nrm = |e: u32| v64(oct_decode(e));
    let (n0, n1, n2) = (nrm(prim.n0), nrm(prim.n1), nrm(prim.n2));
    for (o, ((a, b), c)) in out.sum_n.iter_mut().zip(n0.iter().zip(&n1).zip(&n2)) {
        *o = m * (w0 * a + w1 * b + w2 * c);
    }
    let (c0, c1, c2) = (
        unpack_prim_color(prim, 0),
        unpack_prim_color(prim, 1),
        unpack_prim_color(prim, 2),
    );
    for (o, ((a, b), c)) in out.sum_c.iter_mut().zip(c0.iter().zip(&c1).zip(&c2)) {
        *o = m * (w0 * f64::from(*a) + w1 * f64::from(*b) + w2 * f64::from(*c));
    }
    out
}
