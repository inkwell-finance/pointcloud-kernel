//! Double-single ("two-float") arithmetic built from error-free transformations, and the ISA ops
//! that need it because their result can cancel: `rotate`, `dot3` and `mix`.
//!
//! A double-single value is `(hi, lo)` with `hi = fl(hi + lo)`; it carries about 46 bits. Every
//! function has a line-for-line WGSL twin (`pck_two_sum`, `pck_ds_add`, ...) in `wgsl.rs`; all
//! fused multiply-adds are explicit and every intermediate is a separate binding so a compiler has
//! nothing to reassociate.
//!
//! Op classification (every op of the table):
//! * single correctly-rounded or monotone, no cancellation of finite operands: `const1`,
//!   `const4`, `ldc`, `mov`, `add`, `sub`, `mul`, `div`, `min`, `max`, `neg`, `abs`, `floor`,
//!   `ceil`, `round`, `fract` (`x - floor x` is exact), `sqrt`, `exp`, `log`, `pow`, `tanh`,
//!   `atan2`, `sign`, `step`, `lt`, `select`, `clamp`, `smoothstep` (exact subtractions, smooth
//!   result), `length3` and `normalize3` (sums of squares), `swizzle`, `combine`, `hash4`
//!   (integer), `noise3` and `curl3` (bounded sums of O(1) terms), `sin`/`cos` (absolute error
//!   2e-7 for every finite argument, see `trig`);
//! * compensated: `cross3` (Kahan difference of products), `mod` (fused residual), `dot3`
//!   (Ogita-Rump-Oishi Dot2), `mix` (exact `a(1-t) + b t` in double-single), `rotate` (axis
//!   normalisation, sine, cosine and the Rodrigues sum in double-single).

use super::trig::{mul_hi_lo, REDUCE_FROM, TWO_OVER_PI};

/// A double-single value `(hi, lo)`.
pub type Ds = (f32, f32);

/// Knuth's two-sum: `a + b = s + e` exactly.
pub fn two_sum(a: f32, b: f32) -> Ds {
    let s = a + b;
    let bb = s - a;
    let t1 = s - bb;
    let t2 = a - t1;
    let t3 = b - bb;
    (s, t2 + t3)
}

/// Dekker's fast two-sum, requires `|a| >= |b|` or `a == 0`.
pub fn quick_two_sum(a: f32, b: f32) -> Ds {
    let s = a + b;
    let t = s - a;
    (s, b - t)
}

/// Fused two-product: `a * b = p + e` exactly.
pub fn two_prod(a: f32, b: f32) -> Ds {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// Double-single sum.
pub fn ds_add(x: Ds, y: Ds) -> Ds {
    let s = two_sum(x.0, y.0);
    let t = two_sum(x.1, y.1);
    let e1 = s.1 + t.0;
    let u = quick_two_sum(s.0, e1);
    let e2 = u.1 + t.1;
    quick_two_sum(u.0, e2)
}

/// Double-single product.
pub fn ds_mul(x: Ds, y: Ds) -> Ds {
    let p = two_prod(x.0, y.0);
    let e1 = x.1.mul_add(y.0, p.1);
    let e2 = x.0.mul_add(y.1, e1);
    quick_two_sum(p.0, e2)
}

/// Double-single times f32.
pub fn ds_mul_f(x: Ds, f: f32) -> Ds {
    let p = two_prod(x.0, f);
    let e = x.1.mul_add(f, p.1);
    quick_two_sum(p.0, e)
}

fn ds_neg(x: Ds) -> Ds {
    (-x.0, -x.1)
}

/// Precomputed `-1/3!`, `1/5!`, `-1/7!` and `1/4!`, `-1/6!`, `1/8!` as exact `(hi, lo)` double-singles.
const SIN_C1: Ds = (f32::from_bits(0xbe2a_aaab), f32::from_bits(0x31aa_aaab));
const SIN_C2: Ds = (f32::from_bits(0x3c08_8889), f32::from_bits(0xafee_eeef));
const SIN_C3: Ds = (f32::from_bits(0xb950_0d01), f32::from_bits(0x2c3f_cbfd));
const COS_D4: Ds = (f32::from_bits(0x3d2a_aaab), f32::from_bits(0xb0aa_aaab));
const COS_D6: Ds = (f32::from_bits(0xbab6_0b61), f32::from_bits(0x2e13_e93f));
const COS_D8: Ds = (f32::from_bits(0x37d0_0d01), f32::from_bits(0xaabf_cbfd));

/// `pi/2 * 2^-32` as double-single (the f32 pi/2 and its residual, scaled by an exact power of two).
const PIO2_DS_SCALED: Ds = (
    std::f32::consts::FRAC_PI_2 / 4_294_967_296.0,
    -4.371_139e-8 / 4_294_967_296.0,
);

/// The 96 bits of the 2/pi stream starting at bit offset `o` (negative offsets read leading zeros).
fn window3(o: i32) -> (u32, u32, u32) {
    let t = |i: usize| TWO_OVER_PI.get(i).copied().unwrap_or(0);
    if o < 0 {
        let u = o.unsigned_abs();
        (
            t(0) >> u,
            (t(0) << (32 - u)) | (t(1) >> u),
            (t(1) << (32 - u)) | (t(2) >> u),
        )
    } else {
        let wi = (o >> 5) as usize;
        let sh = (o & 31) as u32;
        let (a, b, c, d) = (t(wi), t(wi + 1), t(wi + 2), t(wi + 3));
        if sh == 0 {
            (a, b, c)
        } else {
            (
                (a << sh) | (b >> (32 - sh)),
                (b << sh) | (c >> (32 - sh)),
                (c << sh) | (d >> (32 - sh)),
            )
        }
    }
}

/// Quadrant and double-single remainder (radians, `|r| <= pi/4`) of a finite `|x| >= pi/4`.
///
/// Same scheme as `trig::reduce` with a 96-bit window of 2/pi: the product `m * W` (120 bits,
/// value `Q / 2^94`) is kept modulo `2^96`, giving 64 fraction bits; the window tail changes the
/// value by less than `2^-70`.
fn reduce_ds(ax: u32) -> (u32, Ds) {
    let m = (ax & 0x007f_ffff) | 0x0080_0000;
    let o = (ax >> 23) as i32 - 152;
    let (w0, w1, w2) = window3(o);
    let (h2, l2) = mul_hi_lo(m, w2);
    let (h1, l1) = mul_hi_lo(m, w1);
    let l0 = m.wrapping_mul(w0);
    let r0 = l2;
    let r1 = h2.wrapping_add(l1);
    let c1 = u32::from(r1 < h2);
    let r2 = h1.wrapping_add(l0).wrapping_add(c1);
    let fh = ((r2 & 0x3fff_ffff) << 2) | (r1 >> 30);
    let fl = (r1 << 2) | (r0 >> 30);
    let q = ((r2 >> 30) + (fh >> 31)) & 3;
    let ih = fh as i32;
    let ihi = ih & -256;
    let ilo = ih & 255;
    let lo_sum = (ilo as f32) + (fl as f32) * (1.0 / 4_294_967_296.0);
    let fds = two_sum(ihi as f32, lo_sum);
    (q, ds_mul(fds, PIO2_DS_SCALED))
}

/// `(sin x, cos x)` as double-single values, absolute error below 1e-13 for every finite `x`;
/// NaN for NaN and infinities.
pub fn sincos_ds(x: f32) -> (Ds, Ds) {
    let bits = x.to_bits();
    let ax = bits & 0x7fff_ffff;
    if ax >= 0x7f80_0000 {
        let n = f32::from_bits(bits | 0x7fc0_0000);
        return ((n, n), (n, n));
    }
    let reduced = ax >= REDUCE_FROM;
    let (q, r) = if reduced {
        reduce_ds(ax)
    } else {
        (0, (x, 0.0))
    };
    let r2 = ds_mul(r, r);
    let rh = r.0;
    let r2h = r2.0;
    let r4 = r2h * r2h;
    // sin: r - r^3/3! + r^5/5! - r^7/7! in double-single, the r^9.. tail in f32.
    let mut p = ds_add(ds_mul(SIN_C3, r2), SIN_C2);
    p = ds_add(ds_mul(p, r2), SIN_C1);
    let t = ds_mul(ds_mul(r, r2), p);
    let mut sn = ds_add(r, t);
    let ts = r2h.mul_add(1.605_904_4e-10, -2.505_210_8e-8);
    let ts2 = r2h.mul_add(ts, 2.755_731_9e-6);
    sn = ds_add(sn, (rh * r4 * r4 * ts2, 0.0));
    // cos: 1 - r^2/2! + r^4/4! - r^6/6! + r^8/8! in double-single, the r^10.. tail in f32.
    let mut pc = ds_add(ds_mul(COS_D8, r2), COS_D6);
    pc = ds_add(ds_mul(pc, r2), COS_D4);
    pc = ds_add(ds_mul(pc, r2), (-0.5, 0.0));
    let mut cs = ds_add((1.0, 0.0), ds_mul(r2, pc));
    let tc = r2h.mul_add(-1.147_074_6e-11, 2.087_675_7e-9);
    let tc2 = r2h.mul_add(tc, f32::from_bits(0xb493_f27e)); // -2.755_731_9e-7
    cs = ds_add(cs, (r4 * r4 * r2h * tc2, 0.0));
    let (mut so, co) = match q {
        0 => (sn, cs),
        1 => (cs, ds_neg(sn)),
        2 => (ds_neg(sn), ds_neg(cs)),
        _ => (ds_neg(cs), sn),
    };
    if reduced && (bits >> 31) == 1 {
        so = ds_neg(so);
    }
    (so, co)
}

/// Unit axis in double-single: Newton-refined square root of the double-single squared length,
/// then a refined division per component. An axis that is already exactly unit is returned exactly.
/// Pre-scales by an exact power of two so `5e-20` avoids FTZ and `1e20` avoids overflow; non-finite
/// input yields `NaN`.
pub fn unit_axis(axis: [f32; 3]) -> [Ds; 3] {
    if !(axis[0].is_finite() && axis[1].is_finite() && axis[2].is_finite()) {
        return [(f32::NAN, f32::NAN); 3];
    }
    let m = axis[0].abs().max(axis[1].abs()).max(axis[2].abs());
    let em = (m.to_bits() >> 23) as i32;
    let fallback = |axis: [f32; 3]| {
        let len = (1e-20f32, 0.0);
        axis.map(|a| {
            let q0 = a / len.0;
            let rem = ds_add((a, 0.0), ds_neg(ds_mul_f(len, q0)));
            let q1 = rem.0 / len.0;
            quick_two_sum(q0, q1)
        })
    };
    if em == 0 {
        return fallback(axis);
    }
    let exp = (254 - em).clamp(1, 253) as u32;
    let scale = f32::from_bits(exp << 23);
    let inv_scale = f32::from_bits((254 - exp) << 23);
    let ax = axis.map(|a| a * scale);
    let a0 = two_prod(ax[0], ax[0]);
    let a1 = two_prod(ax[1], ax[1]);
    let a2 = two_prod(ax[2], ax[2]);
    let l2 = ds_add(ds_add(a0, a1), a2);
    let s0 = l2.0.sqrt();
    if s0 * inv_scale < 1e-20 {
        return fallback(axis);
    }
    let sq = two_prod(s0, s0);
    let e = ds_add(l2, ds_neg(sq));
    let corr = e.0 / (2.0 * s0);
    let len = quick_two_sum(s0, corr);
    ax.map(|a| {
        let q0 = a / len.0;
        let rem = ds_add((a, 0.0), ds_neg(ds_mul_f(len, q0)));
        let q1 = rem.0 / len.0;
        quick_two_sum(q0, q1)
    })
}

/// Rodrigues rotation evaluated entirely in double-single, rounded to f32 once at the end.
pub fn rotate_ds(v: [f32; 3], axis: [f32; 3], angle: f32) -> [f32; 3] {
    let k = unit_axis(axis);
    let (s, c) = sincos_ds(angle);
    let omc = ds_add((1.0, 0.0), ds_neg(c));
    let kv = ds_add(
        ds_add(ds_mul_f(k[0], v[0]), ds_mul_f(k[1], v[1])),
        ds_mul_f(k[2], v[2]),
    );
    let kd = ds_mul(kv, omc);
    let cx = ds_add(ds_mul_f(k[1], v[2]), ds_neg(ds_mul_f(k[2], v[1])));
    let cy = ds_add(ds_mul_f(k[2], v[0]), ds_neg(ds_mul_f(k[0], v[2])));
    let cz = ds_add(ds_mul_f(k[0], v[1]), ds_neg(ds_mul_f(k[1], v[0])));
    let out = |vi: f32, ci: Ds, ki: Ds| {
        let o = ds_add(ds_add(ds_mul_f(c, vi), ds_mul(ci, s)), ds_mul(ki, kd));
        o.0 + o.1
    };
    [
        out(v[0], cx, k[0]),
        out(v[1], cy, k[1]),
        out(v[2], cz, k[2]),
    ]
}

/// Ogita-Rump-Oishi Dot2 of two 3-vectors: as accurate as a dot product evaluated in twice the
/// working precision and rounded once.
pub fn dot3_c(a: [f32; 3], b: [f32; 3]) -> f32 {
    let p0 = two_prod(a[0], b[0]);
    let mut p = p0.0;
    let mut s = p0.1;
    let p1 = two_prod(a[1], b[1]);
    let t1 = two_sum(p, p1.0);
    p = t1.0;
    s += t1.1 + p1.1;
    let p2 = two_prod(a[2], b[2]);
    let t2 = two_sum(p, p2.0);
    p = t2.0;
    s += t2.1 + p2.1;
    p + s
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn rotate_f64(v: [f32; 3], axis: [f32; 3], angle: f32) -> [f64; 3] {
        let (v, a) = (v.map(f64::from), axis.map(f64::from));
        let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-20);
        let k = a.map(|x| x / len);
        let (s, c) = (f64::from(angle).sin(), f64::from(angle).cos());
        let cr = [
            k[1] * v[2] - k[2] * v[1],
            k[2] * v[0] - k[0] * v[2],
            k[0] * v[1] - k[1] * v[0],
        ];
        let kd = (k[0] * v[0] + k[1] * v[1] + k[2] * v[2]) * (1.0 - c);
        [0, 1, 2].map(|i| v[i] * c + cr[i] * s + k[i] * kd)
    }

    #[test]
    fn error_free_transformations_are_exact() {
        for (a, b) in [
            (1.0e6f32, 1.0e-3),
            (16777216.0, 1.0),
            (0.1, 0.3),
            (-3.0e5, 3.0e5),
        ] {
            let (s, e) = two_sum(a, b);
            assert_eq!(f64::from(s) + f64::from(e), f64::from(a) + f64::from(b));
            let (p, e) = two_prod(a, b);
            assert_eq!(f64::from(p) + f64::from(e), f64::from(a) * f64::from(b));
        }
    }

    #[test]
    fn rotate_reviewer_counterexample() {
        let angle = std::f32::consts::FRAC_PI_4;
        let r = rotate_ds([1.0e6, 1.0e6, 0.0], [0.0, 0.0, 1.0], angle);
        let want = rotate_f64([1.0e6, 1.0e6, 0.0], [0.0, 0.0, 1.0], angle);
        assert!((want[0] + 0.030_908_620_3).abs() < 1e-6, "{want:?}");
        for i in 0..3 {
            let tol = 1e-5 * want[i].abs().max(1.0);
            assert!(
                (f64::from(r[i]) - want[i]).abs() <= tol,
                "{i}: {} vs {}",
                r[i],
                want[i]
            );
        }
    }

    #[test]
    fn rotate_adversarial_cases_match_f64() {
        let cases: [([f32; 3], [f32; 3], f32); 10] = [
            ([1.0e6, 1.0e6, 0.0], [0.0, 0.0, 1.0], 7.068_583_5),
            ([1.0e6, -1.0e6, 5.0e5], [1.0, 1.0, 1.0], 2.094_395_1),
            (
                [3.0e5, -3.0e5, 1.0e6],
                [0.0, 1.0, 0.0],
                std::f32::consts::PI,
            ),
            ([1.0e6, 1.0e6, -1.0e6], [1.0, 2.0, 3.0], 1.0e5),
            (
                [1.0e6, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                std::f32::consts::FRAC_PI_2,
            ),
            ([1.0e6, 1.0e6, 0.0], [0.0, 0.0, 1.0], 1.0e6),
            ([1.0e6, -1.0e6, 1.0e6], [0.6, 0.8, 0.0], -3.0e5),
            ([1.0e6, 1.0e6, 1.0e6], [1.0, 2.0, 2.0], 1.0e-7),
            ([1.0e6, -2500.5, 1000.0], [0.0, 0.0, 1.0], 1_073_741_824.0),
            ([-1.0e6, 1.0e6, 1.0e6], [3.0, -4.0, 12.0], 8191.5),
        ];
        for (v, axis, angle) in cases {
            let got = rotate_ds(v, axis, angle);
            let want = rotate_f64(v, axis, angle);
            for i in 0..3 {
                let tol = 1e-5 * want[i].abs().max(1.0);
                assert!(
                    (f64::from(got[i]) - want[i]).abs() <= tol,
                    "{v:?} {axis:?} {angle}: {got:?} vs {want:?}"
                );
            }
        }
    }

    #[test]
    fn unit_axis_rotation_by_zero_is_exact() {
        let v = [0.1f32, -2500.5, 1.0e6];
        assert_eq!(rotate_ds(v, [0.0, 0.0, 1.0], 0.0), v);
    }

    #[test]
    fn sincos_ds_matches_f64() {
        let mut args = vec![
            0.0f32,
            1.0e-30,
            0.5,
            0.78,
            0.79,
            1.0,
            -1.0,
            31.5,
            -127.5,
            2500.5,
            8191.5,
            1.0e6,
            -3.0e5,
            1.0e9,
            1_073_741_824.0,
            1.0e20,
            f32::MAX,
        ];
        for k in 0..2000u32 {
            let h = crate::hash::pcg3d([k, 7, 11]);
            let u = crate::hash::unit_f32(h[0]);
            args.push((u * 2.0 - 1.0) * (2.0f32).powi((h[1] % 50) as i32 - 5));
        }
        for x in args {
            let (s, c) = sincos_ds(x);
            let (es, ec) = (f64::from(x).sin(), f64::from(x).cos());
            assert!(
                (f64::from(s.0) + f64::from(s.1) - es).abs() <= 2e-12,
                "sin({x})"
            );
            assert!(
                (f64::from(c.0) + f64::from(c.1) - ec).abs() <= 2e-12,
                "cos({x})"
            );
        }
        assert!(sincos_ds(f32::NAN).0 .0.is_nan());
    }

    #[test]
    fn dot3_is_exact_under_cancellation() {
        assert_eq!(dot3_c([1.0e6, 1.0, -1.0e6], [1.0e6, 1.0, 1.0e6]), 1.0);
        assert_eq!(
            dot3_c([16_777_216.0, 1.0, -16_777_216.0], [1.0, 1.0, 1.0]),
            1.0
        );
        let r = dot3_c(
            [1_048_576.0, 0.5, -1_048_576.0],
            [1_048_576.0, 0.25, 1_048_575.5],
        );
        let want = 1_048_576.0f64 * 1_048_576.0 + 0.125 - 1_048_576.0 * 1_048_575.5;
        assert_eq!(f64::from(r), want);
    }
}
