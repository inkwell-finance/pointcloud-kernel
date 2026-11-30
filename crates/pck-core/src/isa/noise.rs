//! CPU reference for the noise and vector helpers used by the script ISA.
//! Every function mirrors the WGSL helper of the same name in `wgsl.rs` step for step.

use crate::hash::{pcg3d, unit_f32};

/// Offsets of the second and third potential channels used by [`curl`].
const CURL_OFFSET_Y: [f32; 3] = [31.416, -47.853, 12.679];
/// Offset of the third potential channel used by [`curl`].
const CURL_OFFSET_Z: [f32; 3] = [-233.145, -113.408, 185.31];

/// Lattice value in `[-1, 1]` at the integer cell `c` (already reinterpreted as `u32`).
pub fn lattice(c: [u32; 3]) -> f32 {
    unit_f32(pcg3d(c)[0]) * 2.0 - 1.0
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Wraps an integer-valued `floor(x)` coordinate safely to `u32` (modular mod `2^32`),
/// matching WGSL `pck_lattice_coord` without `i32` overflow/UB for `|fl| >= 2^31` or non-finite.
pub fn lattice_coord(fl: f32) -> u32 {
    let bits = fl.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp >= 182 {
        return 0;
    }
    if exp < 158 {
        return fl as i32 as u32;
    }
    let m = (bits & 0x007f_ffff) | 0x0080_0000;
    let u = m << (exp - 150);
    if (bits >> 31) != 0 {
        u.wrapping_neg()
    } else {
        u
    }
}

/// Quintic-interpolated value noise in `[-1, 1]`.
pub fn value_noise(p: [f32; 3]) -> f32 {
    let fl = [p[0].floor(), p[1].floor(), p[2].floor()];
    let f = [p[0] - fl[0], p[1] - fl[1], p[2] - fl[2]];
    let i = [
        lattice_coord(fl[0]),
        lattice_coord(fl[1]),
        lattice_coord(fl[2]),
    ];
    let w = f.map(|f| f * f * f * (f * (f * 6.0 - 15.0) + 10.0));
    let c = |dx: u32, dy: u32, dz: u32| {
        lattice([
            i[0].wrapping_add(dx),
            i[1].wrapping_add(dy),
            i[2].wrapping_add(dz),
        ])
    };
    let x00 = lerp(c(0, 0, 0), c(1, 0, 0), w[0]);
    let x10 = lerp(c(0, 1, 0), c(1, 1, 0), w[0]);
    let x01 = lerp(c(0, 0, 1), c(1, 0, 1), w[0]);
    let x11 = lerp(c(0, 1, 1), c(1, 1, 1), w[0]);
    let y0 = lerp(x00, x10, w[1]);
    let y1 = lerp(x01, x11, w[1]);
    lerp(y0, y1, w[2])
}

/// Analytic gradient of [`value_noise`]: the fade weights are differentiated in closed form
/// (`w' = 30 f^2 (f-1)^2`) and the trilinear blend differentiated per axis.
pub fn noise_grad(p: [f32; 3]) -> [f32; 3] {
    let fl = [p[0].floor(), p[1].floor(), p[2].floor()];
    let f = [p[0] - fl[0], p[1] - fl[1], p[2] - fl[2]];
    let i = [
        lattice_coord(fl[0]),
        lattice_coord(fl[1]),
        lattice_coord(fl[2]),
    ];
    let w = f.map(|f| f * f * f * (f * (f * 6.0 - 15.0) + 10.0));
    let dw = f.map(|f| {
        let q = f * (f - 1.0);
        30.0 * q * q
    });
    let c = |dx: u32, dy: u32, dz: u32| {
        lattice([
            i[0].wrapping_add(dx),
            i[1].wrapping_add(dy),
            i[2].wrapping_add(dz),
        ])
    };
    let (c000, c100, c010, c110) = (c(0, 0, 0), c(1, 0, 0), c(0, 1, 0), c(1, 1, 0));
    let (c001, c101, c011, c111) = (c(0, 0, 1), c(1, 0, 1), c(0, 1, 1), c(1, 1, 1));
    let ax0 = lerp(c100 - c000, c110 - c010, w[1]);
    let ax1 = lerp(c101 - c001, c111 - c011, w[1]);
    let bx0 = lerp(c010 - c000, c110 - c100, w[0]);
    let bx1 = lerp(c011 - c001, c111 - c101, w[0]);
    let cz0 = lerp(c001 - c000, c101 - c100, w[0]);
    let cz1 = lerp(c011 - c010, c111 - c110, w[0]);
    [
        dw[0] * lerp(ax0, ax1, w[2]),
        dw[1] * lerp(bx0, bx1, w[2]),
        dw[2] * lerp(cz0, cz1, w[1]),
    ]
}

/// Divergence-free noise vector: analytic curl of the three-channel noise potential
/// `(N(p), N(p + OFFSET_Y), N(p + OFFSET_Z))`.
pub fn curl(p: [f32; 3]) -> [f32; 3] {
    let off = |o: [f32; 3]| [p[0] + o[0], p[1] + o[1], p[2] + o[2]];
    let g0 = noise_grad(p);
    let g1 = noise_grad(off(CURL_OFFSET_Y));
    let g2 = noise_grad(off(CURL_OFFSET_Z));
    [g2[1] - g1[2], g0[2] - g2[0], g1[0] - g0[1]]
}

/// Rodrigues rotation of `v` about `axis` (normalized with epsilon 1e-20) by `angle` radians,
/// evaluated in double-single so the result is accurate relative to itself under cancellation.
pub fn rotate(v: [f32; 3], axis: [f32; 3], angle: f32) -> [f32; 3] {
    super::ds::rotate_ds(v, axis, angle)
}

/// Four uniforms in `[0, 1)` derived from the bit patterns of `v`.
pub fn hash4(v: [f32; 3]) -> [f32; 4] {
    let h = pcg3d([v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]);
    let g = pcg3d(h);
    [
        unit_f32(h[0]),
        unit_f32(h[1]),
        unit_f32(h[2]),
        unit_f32(g[0]),
    ]
}
