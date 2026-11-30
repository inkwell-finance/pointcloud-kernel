//! Bounding boxes, sphere helpers, color and normal packing.

/// Full turn in radians.
pub const TAU: f32 = std::f32::consts::TAU;

/// Axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    /// Minimum corner.
    pub min: [f32; 3],
    /// Maximum corner.
    pub max: [f32; 3],
}

impl Aabb {
    /// The empty box (`min = +inf`, `max = -inf`); the identity of `union`.
    pub const EMPTY: Aabb = Aabb {
        min: [f32::INFINITY; 3],
        max: [f32::NEG_INFINITY; 3],
    };

    /// Smallest box containing all `points`.
    pub fn from_points(points: impl IntoIterator<Item = [f32; 3]>) -> Aabb {
        let mut b = Aabb::EMPTY;
        for p in points {
            b.expand(p);
        }
        b
    }

    /// Grows the box to contain `p`.
    pub fn expand(&mut self, p: [f32; 3]) {
        for (lo, v) in self.min.iter_mut().zip(p) {
            *lo = lo.min(v);
        }
        for (hi, v) in self.max.iter_mut().zip(p) {
            *hi = hi.max(v);
        }
    }

    /// Smallest box containing both boxes.
    pub fn union(&self, other: &Aabb) -> Aabb {
        let mut r = *self;
        for (lo, o) in r.min.iter_mut().zip(other.min) {
            *lo = lo.min(o);
        }
        for (hi, o) in r.max.iter_mut().zip(other.max) {
            *hi = hi.max(o);
        }
        r
    }

    /// Center of the box (zero for an empty box).
    pub fn center(&self) -> [f32; 3] {
        if self.is_empty() {
            return [0.0; 3];
        }
        [0, 1, 2].map(|k| 0.5 * (self.min[k] + self.max[k]))
    }

    /// Size along each axis (zero for an empty box).
    pub fn extent(&self) -> [f32; 3] {
        if self.is_empty() {
            return [0.0; 3];
        }
        [0, 1, 2].map(|k| self.max[k] - self.min[k])
    }

    /// Half of the box diagonal (zero for an empty box).
    pub fn radius(&self) -> f32 {
        let e = self.extent();
        0.5 * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt()
    }

    /// True when the box contains no point.
    pub fn is_empty(&self) -> bool {
        (0..3).any(|k| self.min[k] > self.max[k])
    }
}

/// Packs sRGB8 + alpha as `r | g<<8 | b<<16 | a<<24`.
pub fn pack_rgba8(c: [u8; 4]) -> u32 {
    u32::from(c[0]) | u32::from(c[1]) << 8 | u32::from(c[2]) << 16 | u32::from(c[3]) << 24
}

/// Inverse of [`pack_rgba8`].
pub fn unpack_rgba8(p: u32) -> [u8; 4] {
    p.to_le_bytes()
}

/// sRGB transfer function to linear; input clamped to `[0, 1]`.
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear to sRGB transfer function; input clamped to `[0, 1]`.
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Unpacks a packed color to linear rgb plus alpha in `[0, 1]`.
pub fn unpack_color_linear(p: u32) -> [f32; 4] {
    let c = unpack_rgba8(p);
    [
        srgb_to_linear(f32::from(c[0]) / 255.0),
        srgb_to_linear(f32::from(c[1]) / 255.0),
        srgb_to_linear(f32::from(c[2]) / 255.0),
        f32::from(c[3]) / 255.0,
    ]
}

/// Maximum representable value per channel in IEEE/Khronos `RGB9E5` (`511 * 2^7`).
const MAX_RGB9E5: f32 = 65_408.0;

/// Packs linear RGB into IEEE/Khronos shared-exponent `RGB9E5` (`9 + 9 + 9 + 5` bits).
///
/// Negative and `NaN` channels clamp to `0.0`; `+inf` and values above `65408.0` clamp to `65408.0`.
pub fn pack_rgb9e5(rgb: [f32; 3]) -> u32 {
    let clean = |v: f32| if v > 0.0 { v.min(MAX_RGB9E5) } else { 0.0 };
    let (r, g, b) = (clean(rgb[0]), clean(rgb[1]), clean(rgb[2]));
    let max_c = r.max(g).max(b);
    if max_c <= 0.0 {
        return 0;
    }
    let mut exp = (max_c.log2().floor() as i32 + 16).clamp(0, 31) as u32;
    let mut denom = f32::from_bits((103 + exp) << 23);
    if (max_c / denom).round() >= 512.0 && exp < 31 {
        exp += 1;
        denom = f32::from_bits((103 + exp) << 23);
    }
    let q = |v: f32| ((v / denom).round() as u32).min(511);
    q(r) | (q(g) << 9) | (q(b) << 18) | (exp << 27)
}

/// Unpacks `RGB9E5` linear RGB and a separate `u8` alpha into linear RGBA (`alpha` in `[0, 1]`).
pub fn unpack_rgb9e5(packed: u32, alpha: u8) -> [f32; 4] {
    let rm = (packed & 0x1FF) as f32;
    let gm = ((packed >> 9) & 0x1FF) as f32;
    let bm = ((packed >> 18) & 0x1FF) as f32;
    let exp = packed >> 27;
    let scale = f32::from_bits((103 + exp) << 23);
    [rm * scale, gm * scale, bm * scale, f32::from(alpha) / 255.0]
}

/// Packs vertex `u8` alphas `[a0, a1, a2]` together with `PRIM_LINEAR_RGB9E5` into `GpuPrim::flags`.
pub fn pack_prim_linear_flags(alphas: [u8; 3]) -> u32 {
    crate::abi::PRIM_LINEAR_RGB9E5
        | u32::from(alphas[0])
        | (u32::from(alphas[1]) << 8)
        | (u32::from(alphas[2]) << 16)
}

/// Decodes vertex `vertex` (`0`, `1`, or `2`) color of `prim` to linear RGBA, supporting both
/// `PRIM_LINEAR_RGB9E5` and legacy `flags == 0` sRGB8 prims.
pub fn unpack_prim_color(prim: &crate::abi::GpuPrim, vertex: usize) -> [f32; 4] {
    let (packed, shift) = match vertex {
        0 => (prim.c0, 0u32),
        1 => (prim.c1, 8u32),
        _ => (prim.c2, 16u32),
    };
    if (prim.flags & crate::abi::PRIM_LINEAR_RGB9E5) != 0 {
        let alpha = ((prim.flags >> shift) & 0xFF) as u8;
        unpack_rgb9e5(packed, alpha)
    } else {
        unpack_color_linear(packed)
    }
}

fn sign_pos(v: f32) -> f32 {
    if v < 0.0 {
        -1.0
    } else {
        1.0
    }
}

/// Octahedral-encodes a unit vector into 16 bits per axis (`x | y << 16`) on `[0, 65534]`,
/// placing `0.0` exactly at `32767` so cardinal axes decode with zero bias.
pub fn oct_encode(n: [f32; 3]) -> u32 {
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    let (mut x, mut y) = if l1 > 0.0 {
        (n[0] / l1, n[1] / l1)
    } else {
        (0.0, 0.0)
    };
    if n[2] < 0.0 {
        let (ox, oy) = (x, y);
        x = (1.0 - oy.abs()) * sign_pos(ox);
        y = (1.0 - ox.abs()) * sign_pos(oy);
    }
    let q = |v: f32| (v * 32_767.0 + 32_767.0).round().clamp(0.0, 65_534.0) as u32;
    q(x) | q(y) << 16
}

/// Decodes [`oct_encode`] output into a unit vector.
pub fn oct_decode(e: u32) -> [f32; 3] {
    let x = ((e & 0xFFFF) as f32 - 32_767.0) / 32_767.0;
    let y = ((e >> 16) as f32 - 32_767.0) / 32_767.0;
    let z = 1.0 - x.abs() - y.abs();
    let (mut nx, mut ny) = (x, y);
    if z < 0.0 {
        nx = (1.0 - y.abs()) * sign_pos(x);
        ny = (1.0 - x.abs()) * sign_pos(y);
    }
    let l = (nx * nx + ny * ny + z * z).sqrt();
    if l > 0.0 {
        [nx / l, ny / l, z / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Exact 3x3 normal matrix `(M^-1)^T` from the upper-left 3x3 of `m`, packed as three `vec4`
/// columns (`[col.x, col.y, col.z, 0.0]`). Falls back to identity if `m` is singular or
/// produces any non-finite entry.
pub fn normal_matrix_3x4(m: &glam::Mat4) -> [[f32; 4]; 3] {
    let id = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    let c0 = m.x_axis.truncate().as_dvec3();
    let c1 = m.y_axis.truncate().as_dvec3();
    let c2 = m.z_axis.truncate().as_dvec3();
    let cof0 = c1.cross(c2);
    let cof1 = c2.cross(c0);
    let cof2 = c0.cross(c1);
    let det = c0.dot(cof0);
    if !det.is_finite() || det == 0.0 {
        return id;
    }
    let cols = [cof0 / det, cof1 / det, cof2 / det];
    let out = [
        [cols[0].x as f32, cols[0].y as f32, cols[0].z as f32, 0.0],
        [cols[1].x as f32, cols[1].y as f32, cols[1].z as f32, 0.0],
        [cols[2].x as f32, cols[2].y as f32, cols[2].z as f32, 0.0],
    ];
    if out.iter().flatten().all(|v| v.is_finite()) {
        out
    } else {
        id
    }
}

/// Smallest sphere `(x, y, z, r)` containing both spheres.
pub fn sphere_merge(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if dist + b[3] <= a[3] {
        return a;
    }
    if dist + a[3] <= b[3] {
        return b;
    }
    let r = 0.5 * (dist + a[3] + b[3]);
    let t = (r - a[3]) / dist;
    [a[0] + d[0] * t, a[1] + d[1] * t, a[2] + d[2] * t, r]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::{pcg3d, unit_f32};

    #[test]
    fn color_pack_round_trip() {
        assert_eq!(pack_rgba8([1, 2, 3, 4]), 0x0403_0201);
        assert_eq!(unpack_rgba8(0xFF80_4020), [0x20, 0x40, 0x80, 0xFF]);
        for c in [[0, 0, 0, 0], [255, 255, 255, 255], [12, 200, 77, 130]] {
            assert_eq!(unpack_rgba8(pack_rgba8(c)), c);
        }
        let l = unpack_color_linear(pack_rgba8([255, 0, 255, 51]));
        assert!((l[0] - 1.0).abs() < 1e-6 && l[1] == 0.0 && (l[3] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn srgb_transfer() {
        assert!((srgb_to_linear(0.5) - 0.214_041_14).abs() < 1e-6);
        assert!((linear_to_srgb(srgb_to_linear(0.5)) - 0.5).abs() < 1e-6);
        assert_eq!(srgb_to_linear(-1.0), 0.0);
        assert_eq!(srgb_to_linear(2.0), 1.0);
        assert!((srgb_to_linear(0.02) - 0.02 / 12.92).abs() < 1e-9);
    }

    fn check_oct(n: [f32; 3]) {
        let d = oct_decode(oct_encode(n));
        for (a, b) in d.iter().zip(n) {
            assert!((a - b).abs() < 1e-3, "{n:?} -> {d:?}");
        }
    }

    #[test]
    fn oct_round_trip() {
        for n in [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ] {
            check_oct(n);
        }
        for i in 0..300u32 {
            let h = pcg3d([i, 99, 7]);
            let z = 2.0 * unit_f32(h[0]) - 1.0;
            let phi = TAU * unit_f32(h[1]);
            let r = (1.0 - z * z).max(0.0).sqrt();
            check_oct([r * phi.cos(), z, r * phi.sin()]);
        }
    }

    #[test]
    fn oct_known_encoding() {
        assert_eq!(oct_encode([0.0, 0.0, 1.0]), 32767 | 32767 << 16);
        assert_eq!(oct_encode([1.0, 0.0, 0.0]), 65534 | 32767 << 16);
        assert_eq!(oct_encode([0.0, 0.0, -1.0]), 65534 | 65534 << 16);
        for n in [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ] {
            assert_eq!(oct_decode(oct_encode(n)), n, "exact cardinal {n:?}");
        }
    }

    #[test]
    fn oct_axes_round_trip_unit_length() {
        let axes = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for n in axes {
            let d = oct_decode(oct_encode(n));
            for (a, b) in d.iter().zip(n) {
                assert!((a - b).abs() < 1e-4, "{n:?} -> {d:?}");
            }
            let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-4, "{n:?} length {l}");
        }
    }

    #[test]
    fn sphere_merge_cases() {
        assert_eq!(
            sphere_merge([0.0, 0.0, 0.0, 1.0], [4.0, 0.0, 0.0, 1.0]),
            [2.0, 0.0, 0.0, 3.0]
        );
        let big = [0.0, 0.0, 0.0, 5.0];
        let small = [1.0, 0.0, 0.0, 1.0];
        assert_eq!(sphere_merge(big, small), big);
        assert_eq!(sphere_merge(small, big), big);
        assert_eq!(
            sphere_merge([0.0; 4], [2.0, 0.0, 0.0, 0.0]),
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            sphere_merge([1.0, 2.0, 3.0, 0.0], [1.0, 2.0, 3.0, 0.0]),
            [1.0, 2.0, 3.0, 0.0]
        );
    }

    #[test]
    fn aabb_basics() {
        assert!(Aabb::EMPTY.is_empty());
        let b = Aabb::from_points([[0.0, 0.0, 0.0], [2.0, 4.0, 4.0]]);
        assert_eq!(b.center(), [1.0, 2.0, 2.0]);
        assert_eq!(b.extent(), [2.0, 4.0, 4.0]);
        assert_eq!(b.radius(), 3.0);
        assert_eq!(Aabb::EMPTY.union(&b), b);
        let c = b.union(&Aabb::from_points([[-1.0, 0.0, 9.0]]));
        assert_eq!(c.min, [-1.0, 0.0, 0.0]);
        assert_eq!(c.max, [2.0, 4.0, 9.0]);
    }
}
