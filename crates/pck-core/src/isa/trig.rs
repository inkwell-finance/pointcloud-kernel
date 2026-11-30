//! Deterministic trigonometry and error-free products for the script ISA.
//!
//! Everything here has a line-for-line WGSL twin in `wgsl.rs` (`pck_sincos`, `pck_dop3`,
//! `pck_cross`). Range reduction is integer arithmetic (u32 only), so no compiler can
//! reassociate it; the polynomials and the products use explicit fused multiply-adds in a fixed
//! order.
//!
//! # Payne-Hanek reduction and the bits of 2/pi it needs
//!
//! Let `|x| = m * 2^n` with `m` the 24-bit significand (implicit bit included) and `n = e - 150`
//! (`e` the biased exponent). With `F = 2/pi = sum b_i 2^-i`, the product `x * F` splits into a
//! quadrant (integer part mod 4) and a fraction. A bit `b_i` with `i <= n - 2` contributes
//! `m * 2^(n-i)`, a multiple of 4, so only bits from `s = n - 1` on matter. The 64-bit window
//! `W` of bits `b_s .. b_(s+63)` gives `Q = m * W` (88 bits) with `x*F ~ Q / 2^62`: bits 62..63
//! of `Q` are the quadrant and bits 30..61 the top 32 fraction bits. Dropping the window tail
//! (less than 1 unit of `W`) changes the value by less than `m * 2^-62 = 2^-38`. For `|x| >= pi/4`
//! the biased exponent is at least 126, so `s - 1 >= -26`: up to 26 leading zero bits are
//! prepended to the stream. The largest finite f32 has `n = 104`, so bits up to
//! `103 + 64 = 167` are needed and six 32-bit words (192 bits) cover every finite argument.
//!
//! The fraction is rounded to the nearest quadrant (`t` = signed 32-bit fixed point in
//! `[-1/2, 1/2)`), converted to f32 and scaled by pi/2. Error budget for the reduced `r`
//! (`|r| <= pi/4`): conversion of `t` (half ulp), the constant `pi/2 * 2^-32` (half ulp) and the
//! product (half ulp) each contribute at most `2^-24 * 0.79 = 4.7e-8`, the window `2^-38 * pi/2`
//! is negligible, and the polynomials add at most `6e-8` (truncation below `2e-9`). The absolute
//! error of `sin` and `cos` is therefore at most `2e-7` for every finite f32 argument.

/// The first 192 bits of `2/pi = 0.A2F9836E 4E441529 FC2757D1 F534DDC0 DB629599 3C439041 ...`.
pub(super) const TWO_OVER_PI: [u32; 7] = [
    0xA2F9_836E,
    0x4E44_1529,
    0xFC27_57D1,
    0xF534_DDC0,
    0xDB62_9599,
    0x3C43_9041,
    0xFE51_63AB,
];

/// Smallest `|x|` bits that take the reduction path: the f32 nearest to pi/4.
pub(super) const REDUCE_FROM: u32 = 0x3f49_0fdb;

/// `pi/2 * 2^-32` as an f32 product of an f32 pi/2 and an exact power of two.
const PIO2_SCALED: f32 = std::f32::consts::FRAC_PI_2 / 4_294_967_296.0;

/// Full 32x32 -> 64 bit product as `(hi, lo)` using 16-bit limbs only.
pub(super) fn mul_hi_lo(a: u32, b: u32) -> (u32, u32) {
    let (a0, a1) = (a & 0xffff, a >> 16);
    let (b0, b1) = (b & 0xffff, b >> 16);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16) + (p01 & 0xffff) + (p10 & 0xffff);
    let lo = (p00 & 0xffff) | (mid << 16);
    let hi = p11 + (p01 >> 16) + (p10 >> 16) + (mid >> 16);
    (hi, lo)
}

fn table(i: usize) -> u32 {
    TWO_OVER_PI.get(i).copied().unwrap_or(0)
}

/// The 64 bits of the 2/pi stream starting at bit offset `o` (negative offsets read leading zeros).
fn window(o: i32) -> (u32, u32) {
    if o < 0 {
        let u = o.unsigned_abs();
        (table(0) >> u, (table(0) << (32 - u)) | (table(1) >> u))
    } else {
        let wi = (o >> 5) as usize;
        let sh = (o & 31) as u32;
        let (a, b, c) = (table(wi), table(wi + 1), table(wi + 2));
        if sh == 0 {
            (a, b)
        } else {
            ((a << sh) | (b >> (32 - sh)), (b << sh) | (c >> (32 - sh)))
        }
    }
}

/// Quadrant (0..=3) and signed fixed-point remainder (units of `2^-32` quadrants) of `ax * 2/pi`
/// for the absolute-value bits `ax` of a finite f32 with `|x| >= pi/4`.
fn reduce(ax: u32) -> (u32, i32) {
    let m = (ax & 0x007f_ffff) | 0x0080_0000;
    let o = (ax >> 23) as i32 - 152;
    let (w0, w1) = window(o);
    let (mh, ml) = mul_hi_lo(m, w1);
    let qhi = mh.wrapping_add(m.wrapping_mul(w0));
    let frac = ((qhi & 0x3fff_ffff) << 2) | (ml >> 30);
    let q = (qhi >> 30).wrapping_add(frac >> 31) & 3;
    (q, frac as i32)
}

/// Deterministic `(sin x, cos x)`; NaN for NaN and infinities.
pub fn sincos(x: f32) -> (f32, f32) {
    let bits = x.to_bits();
    let ax = bits & 0x7fff_ffff;
    if ax == 0 {
        return (x, 1.0);
    }
    if ax >= 0x7f80_0000 {
        let nan = f32::from_bits(bits | 0x7fc0_0000);
        return (nan, nan);
    }
    let reduced = ax >= REDUCE_FROM;
    let (q, r) = if reduced {
        let (q, t) = reduce(ax);
        (q, (t as f32) * PIO2_SCALED)
    } else {
        (0, x)
    };
    let r2 = r * r;
    let p = r2
        .mul_add(0.000_002_755_731_9, -0.000_198_412_7)
        .mul_add(r2, 0.008_333_333)
        .mul_add(r2, -0.166_666_67);
    let s = (r * r2).mul_add(p, r);
    let d = r2
        .mul_add(-0.000_000_275_573_2, 0.000_024_801_588)
        .mul_add(r2, -0.001_388_888_9)
        .mul_add(r2, 0.041_666_668)
        .mul_add(r2, -0.5);
    let c = r2.mul_add(d, 1.0);
    let (s, c) = match q {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    if reduced && (bits >> 31) == 1 {
        (-s, c)
    } else {
        (s, c)
    }
}

/// `mod`: Euclidean remainder `a - d * floor(a / d)` (`d = b`, or `+/-1e-20` preserving sign of `b < 0`
/// when `|b| < 1e-20`) computed via exact IEEE-754 24-bit integer significand bit-reduction so
/// large `|a / b|` (e.g. `1e8 / 0.3`) has zero quotient-quantization drift.
pub fn fmod(a: f32, b: f32) -> f32 {
    let ab = a.to_bits();
    let bb = b.to_bits();
    let ax = ab & 0x7fff_ffff;
    let bx = bb & 0x7fff_ffff;
    if ax >= 0x7f80_0000 || bx >= 0x7f80_0000 {
        return f32::NAN;
    }
    let d = if b.abs() < 1e-20 {
        if b < 0.0 {
            -1e-20
        } else {
            1e-20
        }
    } else {
        b
    };
    let ad = d.to_bits() & 0x7fff_ffff;
    let mut r = if ax < ad {
        if ax == 0 {
            0.0
        } else {
            a
        }
    } else {
        let ex = (ax >> 23) as i32;
        let ed = (ad >> 23) as i32;
        let mut mx = (ax & 0x007f_ffff) | 0x0080_0000;
        let md = (ad & 0x007f_ffff) | 0x0080_0000;
        for _ in 0..(ex - ed) {
            if mx >= md {
                mx -= md;
            }
            mx <<= 1;
        }
        if mx >= md {
            mx -= md;
        }
        if mx == 0 {
            0.0
        } else {
            let mag = (mx as f32) * f32::from_bits(((ed - 23) as u32) << 23);
            if (ab >> 31) != 0 {
                -mag
            } else {
                mag
            }
        }
    };
    if r != 0.0 && (r < 0.0) != (d < 0.0) {
        r += d;
    }
    if r.abs() >= d.abs() {
        r -= d;
    }
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

/// Kahan's difference of products `a*b - c*d`: exactly 0 when `(a, b) == (c, d)` whether or not
/// the fused multiply-add is truly fused, and accurate to about 1.5 ulp otherwise.
pub fn dop(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let w = c * d;
    let e = (-c).mul_add(d, w);
    let f = a.mul_add(b, -w);
    f + e
}

/// Cross product with Kahan's difference of products per component.
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        dop(a[1], b[2], a[2], b[1]),
        dop(a[2], b[0], a[0], b[2]),
        dop(a[0], b[1], a[1], b[0]),
    ]
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn mul_hi_lo_matches_u64() {
        for (a, b) in [
            (0u32, 5u32),
            (u32::MAX, u32::MAX),
            (0x8000_0000, 3),
            (0xdead_beef, 0x1234_5678),
            (65_535, 65_537),
        ] {
            let p = u64::from(a) * u64::from(b);
            assert_eq!(mul_hi_lo(a, b), ((p >> 32) as u32, p as u32));
        }
    }

    #[test]
    fn sincos_matches_f64_everywhere() {
        let mut args = vec![
            0.0f32,
            -0.0,
            1e-30,
            -1e-8,
            0.5,
            0.78,
            0.79,
            1.0,
            -1.0,
            std::f32::consts::FRAC_PI_2,
            std::f32::consts::PI,
            std::f32::consts::TAU,
            31.5,
            -31.5,
            127.5,
            -127.5,
            1000.0,
            -2500.5,
            8191.5,
            1.0e6,
            -3.0e5,
            1.0e9,
            1073741824.0,
            -1073741824.0,
            1.0e20,
            3.0e38,
            f32::MAX,
            f32::MIN_POSITIVE,
        ];
        for k in 0..4000u32 {
            let h = crate::hash::pcg3d([k, 1, 2]);
            let u = crate::hash::unit_f32(h[0]);
            let e = (h[1] % 60) as i32 - 10;
            args.push((u * 2.0 - 1.0) * (2.0f32).powi(e));
        }
        for x in args {
            let (s, c) = sincos(x);
            let (es, ec) = ((f64::from(x)).sin(), (f64::from(x)).cos());
            assert!(
                (f64::from(s) - es).abs() <= 2.5e-7,
                "sin({x}) = {s}, want {es}"
            );
            assert!(
                (f64::from(c) - ec).abs() <= 2.5e-7,
                "cos({x}) = {c}, want {ec}"
            );
        }
    }

    #[test]
    fn sincos_special_values() {
        assert_eq!(sincos(0.0), (0.0, 1.0));
        let (s, c) = sincos(-0.0);
        assert!(s == 0.0 && s.is_sign_negative() && c == 1.0);
        assert!(sincos(f32::NAN).0.is_nan() && sincos(f32::NAN).1.is_nan());
        assert!(sincos(f32::INFINITY).0.is_nan() && sincos(f32::NEG_INFINITY).1.is_nan());
    }

    #[test]
    fn cross_of_equal_vectors_is_exactly_zero() {
        for v in [
            [1.0e6, -2500.5, 8191.5],
            [0.1, 0.2, 0.3],
            [-3.0e5, 1000.0, 1.0e-3],
        ] {
            assert_eq!(cross(v, v), [0.0; 3]);
        }
        assert_eq!(cross([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]);
    }
}
