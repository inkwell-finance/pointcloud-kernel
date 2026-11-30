//! Bit-exact CPU/GPU hashing (PCG3D) and per-point seeds.

use crate::math::TAU;

/// PCG3D hash (Jarzynski & Olano 2020) with wrapping arithmetic.
pub fn pcg3d(v: [u32; 3]) -> [u32; 3] {
    let mut x = v[0].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let mut y = v[1].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let mut z = v[2].wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    x = x.wrapping_add(y.wrapping_mul(z));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    x = x.wrapping_add(y.wrapping_mul(z));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    [x, y, z]
}

/// Maps a hash to a float in `[0, 1)` using its top 24 bits.
pub fn unit_f32(x: u32) -> f32 {
    (x >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// Deterministic random numbers attached to one logical point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointSeed {
    /// Uniformly distributed unit direction.
    pub dir: [f32; 3],
    /// Uniform in `[0, 1)`: selects the position inside the leaf's mass distribution.
    pub w: f32,
    /// Uniform in `[0, 1)`: first barycentric/disc coordinate.
    pub r2: f32,
    /// Uniform in `[0, 1)`: second barycentric/disc coordinate.
    pub r3: f32,
}

/// Seed of logical point `j` inside leaf `ident_leaf` of an object with `object_seed`.
pub fn point_seed(ident_leaf: u32, j: u32, object_seed: u32) -> PointSeed {
    let h = pcg3d([j, ident_leaf, object_seed]);
    let g = pcg3d([h[2], j ^ 0x9E37_79B9, ident_leaf]);
    let z = 2.0 * unit_f32(h[0]) - 1.0;
    let phi = TAU * unit_f32(h[1]);
    let r = (1.0 - z * z).max(0.0).sqrt();
    PointSeed {
        dir: [r * phi.cos(), z, r * phi.sin()],
        w: unit_f32(h[2]),
        r2: unit_f32(g[0]),
        r3: unit_f32(g[1]),
    }
}

/// Seeded lower-triangular Owen-style bijection: for every `b` in `1..=32`, the low `b` bits
/// over `k in 0..2^b` form a permutation of `0..2^b` while scrambling all bits non-cyclically
/// across seeds (preserving leaf coherence after `reverse_bits()` without index-shift collapse).
pub fn owen_permute(x: u32, seed: u32) -> u32 {
    let s = pcg3d([seed, 0x9E37_79B9, 0x85EB_CA6B]);
    let mut x = x ^ s[0];
    x = x.wrapping_mul(s[1] | 1);
    x ^= s[2];
    x ^= x.wrapping_mul(0x6c50_b47c);
    x = x.wrapping_mul(0x27d4_eb2d);
    x ^= x.wrapping_mul(0xb82f_1e52);
    x
}

/// WGSL twin of this module; arithmetic is identical.
pub const WGSL: &str = r#"
fn pcg3d(v_in: vec3<u32>) -> vec3<u32> {
    var v = v_in * 1664525u + vec3<u32>(1013904223u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

fn unit_f32(x: u32) -> f32 {
    return f32(x >> 8u) * (1.0 / 16777216.0);
}

struct PointSeed {
    dir: vec3<f32>,
    w: f32,
    r2: f32,
    r3: f32,
}

fn point_seed(ident_leaf: u32, j: u32, object_seed: u32) -> PointSeed {
    let h = pcg3d(vec3<u32>(j, ident_leaf, object_seed));
    let g = pcg3d(vec3<u32>(h.z, j ^ 0x9E3779B9u, ident_leaf));
    let z = 2.0 * unit_f32(h.x) - 1.0;
    let phi = 6.283185307179586 * unit_f32(h.y);
    let r = sqrt(max(0.0, 1.0 - z * z));
    return PointSeed(vec3<f32>(r * cos(phi), z, r * sin(phi)), unit_f32(h.z), unit_f32(g.x), unit_f32(g.y));
}

fn owen_permute(x_in: u32, seed: u32) -> u32 {
    let s = pcg3d(vec3<u32>(seed, 0x9E3779B9u, 0x85EBCA6Bu));
    var x = x_in ^ s.x;
    x = x * (s.y | 1u);
    x ^= s.z;
    x ^= x * 0x6c50b47cu;
    x = x * 0x27d4eb2du;
    x ^= x * 0xb82f1e52u;
    return x;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_f32_range() {
        assert_eq!(unit_f32(0), 0.0);
        let top = unit_f32(u32::MAX);
        assert!((0.0..1.0).contains(&top));
        assert_eq!(top, 16_777_215.0 / 16_777_216.0);
        let mut sum = 0.0f64;
        for i in 0..10_000u32 {
            let u = unit_f32(pcg3d([i, 1, 2])[0]);
            assert!((0.0..1.0).contains(&u));
            sum += f64::from(u);
        }
        assert!((sum / 10_000.0 - 0.5).abs() < 0.02);
    }

    #[test]
    fn pcg3d_avalanche() {
        let mut total = 0u32;
        let mut n = 0u32;
        for i in 0..64u32 {
            let base = [i, i * 7 + 1, i * 13 + 5];
            let h0 = pcg3d(base);
            for bit in 0..96usize {
                let mut v = base;
                v[bit / 32] ^= 1 << (bit % 32);
                let h1 = pcg3d(v);
                total += (0..3).map(|k| (h0[k] ^ h1[k]).count_ones()).sum::<u32>();
                n += 1;
            }
        }
        assert!(total as f32 / n as f32 >= 8.0);
    }

    #[test]
    fn pcg3d_is_deterministic_and_nonzero() {
        assert_eq!(pcg3d([1, 2, 3]), pcg3d([1, 2, 3]));
        assert_ne!(pcg3d([1, 2, 3]), pcg3d([3, 2, 1]));
    }

    #[test]
    fn owen_permute_nested_permutation() {
        for seed in [0u32, 1, 17, 0xDEAD_BEEF] {
            for b in 1..=16u32 {
                let n = 1usize << b;
                let mask = (n as u32) - 1;
                let mut seen = vec![false; n];
                for k in 0..n as u32 {
                    let v = (owen_permute(k, seed) & mask) as usize;
                    assert!(!seen[v], "seed {seed} b {b}: duplicate {v}");
                    seen[v] = true;
                }
            }
        }
    }

    #[test]
    fn owen_permute_injective_on_65536() {
        let mut seen = std::collections::HashSet::new();
        for k in 0..65_536u32 {
            assert!(seen.insert(owen_permute(k, 5)));
        }
    }

    #[test]
    fn owen_permute_scrambles_top_bits_non_cyclically_without_shift_collapse() {
        let mut top2_perms = std::collections::HashSet::new();
        let mut has_non_cyclic = false;
        let cyclic = [[0u32, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]];
        for seed in 0..32u32 {
            let p = [0u32, 1, 2, 3].map(|k| owen_permute(k, seed).reverse_bits() >> 30);
            let mut sorted = p;
            sorted.sort_unstable();
            assert_eq!(sorted, [0, 1, 2, 3], "seed {seed}: not a permutation");
            top2_perms.insert(p);
            if !cyclic.contains(&p) {
                has_non_cyclic = true;
            }
        }
        assert!(has_non_cyclic, "top 2 bits only produced cyclic shifts");
        assert!(
            top2_perms.len() > 4,
            "too few top-2-bit permutations across seeds: {}",
            top2_perms.len()
        );
        // Distinct seeds must not collapse to index shifts: seq(k, s=1) != seq(k+1, s=0).
        let seq_s1: Vec<u32> = (0..16u32).map(|k| owen_permute(k, 1)).collect();
        let seq_s0_shifted: Vec<u32> = (0..16u32).map(|k| owen_permute(k + 1, 0)).collect();
        assert_ne!(seq_s1, seq_s0_shifted);
    }

    #[test]
    fn point_seed_direction_is_unit() {
        for j in 0..2000u32 {
            let s = point_seed(j % 17, j, 0xABCD);
            let l = (s.dir[0] * s.dir[0] + s.dir[1] * s.dir[1] + s.dir[2] * s.dir[2]).sqrt();
            assert!((l - 1.0).abs() < 1e-5, "length {l}");
            for v in [s.w, s.r2, s.r3] {
                assert!((0.0..1.0).contains(&v));
            }
        }
        assert_eq!(point_seed(3, 4, 5), point_seed(3, 4, 5));
        assert_ne!(point_seed(3, 4, 5), point_seed(3, 5, 5));
    }
}
