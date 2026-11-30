//! Reference sampler: the definition of a logical point, on the CPU and (as `WGSL`) on the GPU.

use crate::abi::{GpuPrim, PRIM_SURFEL};
use crate::atlas::Atlas;
use crate::hash::{owen_permute, pcg3d, PointSeed};
use crate::isa::MathProfile;
use crate::math::{oct_decode, unpack_prim_color, TAU};

/// A point on a surface: position, unit normal and linear RGBA colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfacePoint {
    /// Position in atlas-local space.
    pub pos: [f32; 3],
    /// Unit normal.
    pub normal: [f32; 3],
    /// Linear rgb plus alpha in `[0, 1]`.
    pub color: [f32; 4],
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `n / |n|`, or `fallback` when `|n| <= 1e-4`. The threshold sits above the ~1e-5 residue
/// that 16-bit octahedral quantization leaves when opposite normals cancel.
fn normalize_or(n: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l2 = dot(n, n);
    if l2 > 1e-8 {
        let l = l2.sqrt();
        [n[0] / l, n[1] / l, n[2] / l]
    } else {
        fallback
    }
}

/// Samples one prim. Triangle: `s` is the area fraction, `r2` the barycentric split.
/// Surfel: `s` is the radial area fraction, `r2` the angle fraction.
pub fn sample_prim(prim: &GpuPrim, surfel: bool, s: f32, r2: f32) -> SurfacePoint {
    if surfel {
        let rr = s.sqrt();
        let th = TAU * r2;
        let (a, b) = (rr * th.cos(), rr * th.sin());
        let pos = [
            prim.p0[0] + prim.e1[0] * a + prim.e2[0] * b,
            prim.p0[1] + prim.e1[1] * a + prim.e2[1] * b,
            prim.p0[2] + prim.e1[2] * a + prim.e2[2] * b,
        ];
        return SurfacePoint {
            pos,
            normal: oct_decode(prim.n0),
            color: unpack_prim_color(prim, 0),
        };
    }
    let su = s.sqrt();
    let b1 = su * (1.0 - r2);
    let b2 = su * r2;
    let b0 = 1.0 - su;
    let pos = [
        prim.p0[0] + prim.e1[0] * b1 + prim.e2[0] * b2,
        prim.p0[1] + prim.e1[1] * b1 + prim.e2[1] * b2,
        prim.p0[2] + prim.e1[2] * b1 + prim.e2[2] * b2,
    ];
    let (l0, l1, l2) = (
        unpack_prim_color(prim, 0),
        unpack_prim_color(prim, 1),
        unpack_prim_color(prim, 2),
    );
    let color = [
        l0[0] * b0 + l1[0] * b1 + l2[0] * b2,
        l0[1] * b0 + l1[1] * b1 + l2[1] * b2,
        l0[2] * b0 + l1[2] * b1 + l2[2] * b2,
        l0[3] * b0 + l1[3] * b1 + l2[3] * b2,
    ];
    let (d0, d1, d2) = (
        oct_decode(prim.n0),
        oct_decode(prim.n1),
        oct_decode(prim.n2),
    );
    let n = [
        d0[0] * b0 + d1[0] * b1 + d2[0] * b2,
        d0[1] * b0 + d1[1] * b1 + d2[1] * b2,
        d0[2] * b0 + d1[2] * b1 + d2[2] * b2,
    ];
    let l2_n = dot(n, n);
    let normal = if l2_n > 1e-8 {
        let l = l2_n.sqrt();
        [n[0] / l, n[1] / l, n[2] / l]
    } else {
        normalize_or(cross(prim.e1, prim.e2), [0.0, 1.0, 0.0])
    };
    SurfacePoint { pos, normal, color }
}

/// Samples leaf atom `leaf` at mass coordinate `u` in `[0, 1)`; `None` if the leaf, its
/// fragments or the referenced prim are out of range.
pub fn sample_leaf(atlas: &Atlas, leaf: u32, u: f32, r2: f32) -> Option<SurfacePoint> {
    let atom = atlas.leaf(leaf)?;
    let start = atom.frag_start as usize;
    let count = atom.frag_count as usize;
    let end = start.checked_add(count)?;
    let frags = atlas.fragments.get(start..end)?;
    if frags.is_empty() {
        return None;
    }
    // First index with cdf_end > u, clamped to the last fragment.
    let (mut lo, mut hi) = (0usize, count - 1);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if frags[mid].cdf_end > u {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let i = lo;
    let frag = &frags[i];
    let base = if i == 0 { 0.0 } else { frags[i - 1].cdf_end };
    let v = ((u - base) / (frag.cdf_end - base).max(1e-20)).clamp(0.0, 1.0);
    let s = frag.s0 + (frag.s1 - frag.s0) * v;
    let prim = atlas.prims.get((frag.prim & !PRIM_SURFEL) as usize)?;
    Some(sample_prim(prim, frag.prim >> 31 == 1, s, r2))
}

/// The logical point `(leaf, j)` at `2^q` points per atom; `None` as for [`sample_leaf`].
pub fn logical_point(
    atlas: &Atlas,
    leaf: u32,
    j: u32,
    q: u32,
    seed: &PointSeed,
) -> Option<SurfacePoint> {
    let (u, r2) = leaf_uv(j, q, seed);
    sample_leaf(atlas, leaf, u, r2)
}

/// Gathers every second bit of `x` (bits 0, 2, 4, ..) into the low 16 bits.
fn compact1by1(x: u32) -> u32 {
    let x = x & 0x5555_5555;
    let x = (x ^ (x >> 1)) & 0x3333_3333;
    let x = (x ^ (x >> 2)) & 0x0F0F_0F0F;
    let x = (x ^ (x >> 4)) & 0x00FF_00FF;
    (x ^ (x >> 8)) & 0x0000_FFFF
}

/// Position `(u, r2)` in `[0, 1)^2` of logical point `j` inside its leaf at `2^q` points per
/// atom: the `q` bits of `j` are a Morton code (most significant bit first) selecting a cell
/// of a `2^ceil(q/2) x 2^floor(q/2)` grid, and the seed jitters the point inside its cell.
/// Indices with distinct leading bits therefore form a jittered 2D grid at every even depth.
pub fn leaf_uv(j: u32, q: u32, seed: &PointSeed) -> (f32, f32) {
    let q = q.min(32);
    let jj = if q == 0 { 0 } else { j << (32 - q) };
    let a = compact1by1(jj >> 1);
    let b = compact1by1(jj);
    let qa = q.div_ceil(2);
    let qb = q / 2;
    let inv_65536 = 1.0f32 / 65536.0;
    let step_u = f32::from_bits((127 - qa) << 23);
    let step_v = f32::from_bits((127 - qb) << 23);
    let cell_u = a as f32 * inv_65536;
    let cell_v = b as f32 * inv_65536;
    let u_raw = cell_u + seed.r3.clamp(0.0, 0.999_999_94) * step_u;
    let v_raw = cell_v + seed.r2.clamp(0.0, 0.999_999_94) * step_v;
    let end_u = (a + (1u32 << (16 - qa))) as f32 * inv_65536;
    let end_v = (b + (1u32 << (16 - qb))) as f32 * inv_65536;
    let max_u = f32::from_bits(end_u.to_bits() - 1);
    let max_v = f32::from_bits(end_v.to_bits() - 1);
    (u_raw.min(max_u), v_raw.min(max_v))
}

/// Maps sample ordinal `k` of a node at `level` with `2^q` points per atom to
/// `(leaf_rel, j)`: an Owen-scrambled van der Corput order (`reverse_bits(owen_permute(k, scramble))`)
/// extended branchlessly into a 64-bit `u32`-pair stream `(x_hi, x_lo)` so every power-of-two
/// prefix is stratified over `leaf_rel * 2^q + j`, C6 `leaf_rel` depends only on `k mod 2^level`,
/// and ALU cost is uniform across all `q = 0..=32`.
pub fn select_logical(k: u32, level: u32, q: u32, scramble: u32) -> (u32, u32) {
    let lv = level.min(32);
    let qb = q.min(32);
    let x_hi = owen_permute(k, scramble).reverse_bits();
    let leaf_rel = if lv > 0 { x_hi >> ((32 - lv) & 31) } else { 0 };
    let hi_part = if lv < 32 { x_hi << (lv & 31) } else { 0 };
    let lo_part = if lv > 0 && lv + qb > 32 {
        let x_lo = owen_permute(k ^ 0x51ED_270B, scramble ^ 0x9E37_79B9).reverse_bits();
        x_lo >> ((32 - lv) & 31)
    } else {
        0
    };
    let rem_hi = hi_part | lo_part;
    let j = if qb > 0 {
        rem_hi >> ((32 - qb) & 31)
    } else {
        0
    };
    (leaf_rel, j)
}

/// Baseline sampler: independent uniform sampling with replacement. `(leaf_rel, j)` are
/// hashed from `(k, scramble)` alone, so there is no stratification and no bijection;
/// distinct ordinals may collide. Same ranges as [`select_logical`].
pub fn select_hashed(k: u32, level: u32, q: u32, scramble: u32) -> (u32, u32) {
    let h = pcg3d([k, scramble, 0x68E3_1DA4]);
    let leaf_rel = if level == 0 {
        0
    } else {
        h[0] >> (32 - level.min(32))
    };
    let j = if q == 0 { 0 } else { h[1] >> (32 - q.min(32)) };
    (leaf_rel, j)
}

/// WGSL mirror of this module. Requires the ABI prelude, `WGSL_SCENE_BINDINGS` and
/// `hash::WGSL` (for `pcg3d` and `owen_permute`) to precede it.
pub const WGSL: &str = r#"
struct SurfacePoint { pos: vec3<f32>, normal: vec3<f32>, color: vec4<f32> }

fn oct_decode(e: u32) -> vec3<f32> {
    let ix = e & 0xFFFFu;
    let iy = e >> 16u;
    let d = vec2<f32>(f32(ix) - 32767.0, f32(iy) - 32767.0);
    let v = select(d / 32767.0, vec2<f32>(0.0, 0.0), vec2<bool>(ix == 32767u, iy == 32767u));
    var n = vec3<f32>(v.x, v.y, 1.0 - abs(v.x) - abs(v.y));
    if (n.z < 0.0) {
        let sx = select(1.0, -1.0, v.x < 0.0);
        let sy = select(1.0, -1.0, v.y < 0.0);
        n = vec3<f32>((1.0 - abs(v.y)) * sx, (1.0 - abs(v.x)) * sy, n.z);
    }
    let l = sqrt(dot(n, n));
    if (l > 0.0) {
        return n / l;
    }
    return vec3<f32>(0.0, 0.0, 1.0);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow(max((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(0.0)), vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn unpack_color(c: u32) -> vec4<f32> {
    let r = f32(c & 0xFFu);
    let g = f32((c >> 8u) & 0xFFu);
    let b = f32((c >> 16u) & 0xFFu);
    let a = f32(c >> 24u);
    return vec4<f32>(srgb_to_linear(vec3<f32>(r, g, b) / 255.0), a / 255.0);
}

fn unpack_rgb9e5(c: u32, a: u32) -> vec4<f32> {
    let rm = f32(c & 0x1FFu);
    let gm = f32((c >> 9u) & 0x1FFu);
    let bm = f32((c >> 18u) & 0x1FFu);
    let exp = c >> 27u;
    let scale = bitcast<f32>((103u + exp) << 23u);
    return vec4<f32>(rm * scale, gm * scale, bm * scale, f32(a & 0xFFu) / 255.0);
}

fn sample_normalize_or(n: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(n, n);
    if (l2 > 1e-8) {
        return n / sqrt(l2);
    }
    return fallback;
}

fn sample_prim(prim_index: u32, surfel: bool, s: f32, r2: f32) -> SurfacePoint {
    let p = load_prim(prim_index);
    let p0 = p.p0;
    let e1 = p.e1;
    let e2 = p.e2;
    let linear_packed = (p.flags & PRIM_LINEAR_RGB9E5) != 0u;
    var out: SurfacePoint;
    if (surfel) {
        let rr = sqrt(s);
        let th = 6.283185307179586 * r2;
        let a = rr * cos(th);
        let b = rr * sin(th);
        out.pos = p0 + e1 * a + e2 * b;
        out.normal = oct_decode(p.n0);
        if (linear_packed) {
            out.color = unpack_rgb9e5(p.c0, p.flags & 0xFFu);
        } else {
            out.color = unpack_color(p.c0);
        }
        return out;
    }
    let su = sqrt(s);
    let b1 = su * (1.0 - r2);
    let b2 = su * r2;
    let b0 = 1.0 - su;
    out.pos = p0 + e1 * b1 + e2 * b2;
    var l0: vec4<f32>;
    var l1: vec4<f32>;
    var l2: vec4<f32>;
    if (linear_packed) {
        l0 = unpack_rgb9e5(p.c0, p.flags & 0xFFu);
        l1 = unpack_rgb9e5(p.c1, (p.flags >> 8u) & 0xFFu);
        l2 = unpack_rgb9e5(p.c2, (p.flags >> 16u) & 0xFFu);
    } else {
        l0 = unpack_color(p.c0);
        l1 = unpack_color(p.c1);
        l2 = unpack_color(p.c2);
    }
    out.color = l0 * b0 + l1 * b1 + l2 * b2;
    let n = oct_decode(p.n0) * b0 + oct_decode(p.n1) * b1 + oct_decode(p.n2) * b2;
    if (dot(n, n) > 1e-8) {
        out.normal = sample_normalize_or(n, vec3<f32>(0.0, 1.0, 0.0));
    } else {
        let face = sample_normalize_or(cross(e1, e2), vec3<f32>(0.0, 1.0, 0.0));
        out.normal = face;
    }
    return out;
}

// atlas = (prim_base, frag_base, atom_base, atoms_log2)
fn sample_leaf(atlas: vec4<u32>, leaf: u32, u: f32, r2: f32) -> SurfacePoint {
    let atom = &atoms[atlas.z + leaf];
    return sample_leaf_frags(atlas.x, atlas.y + (*atom).frag_start, (*atom).frag_count, u, r2);
}

// The same sample from an already fetched atom: absolute first fragment index and fragment count.
fn sample_leaf_frags(prim_base: u32, frag_start: u32, count: u32, u: f32, r2: f32) -> SurfacePoint {
    if (count == 0u) {
        return SurfacePoint(vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), vec4<f32>(0.0));
    }
    var lo = 0u;
    var hi = count - 1u;
    for (var it = 0u; it < 32u; it = it + 1u) {
        if (lo >= hi) {
            break;
        }
        let mid = lo + (hi - lo) / 2u;
        if (fragments[frag_start + mid].cdf_end > u) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    let frag = &fragments[frag_start + lo];
    var base = 0.0;
    if (lo > 0u) {
        base = fragments[frag_start + lo - 1u].cdf_end;
    }
    let v = clamp((u - base) / max((*frag).cdf_end - base, 1e-20), 0.0, 1.0);
    let s = (*frag).s0 + ((*frag).s1 - (*frag).s0) * v;
    let prim_tag = (*frag).prim;
    return sample_prim(prim_base + (prim_tag & 0x7FFFFFFFu), (prim_tag >> 31u) == 1u, s, r2);
}

fn select_logical(k: u32, level: u32, q: u32, scramble: u32) -> vec2<u32> {
    let lv = min(level, 32u);
    let qb = min(q, 32u);
    let x_hi = reverseBits(owen_permute(k, scramble));
    let leaf_rel = select(0u, x_hi >> ((32u - lv) & 31u), lv > 0u);
    let hi_part = select(0u, x_hi << (lv & 31u), lv < 32u);
    var lo_part = 0u;
    if (lv > 0u && lv + qb > 32u) {
        let x_lo = reverseBits(owen_permute(k ^ 0x51ED270Bu, scramble ^ 0x9E3779B9u));
        lo_part = x_lo >> ((32u - lv) & 31u);
    }
    let rem_hi = hi_part | lo_part;
    let j = select(0u, rem_hi >> ((32u - qb) & 31u), qb > 0u);
    return vec2<u32>(leaf_rel, j);
}

fn select_hashed(k: u32, level: u32, q: u32, scramble: u32) -> vec2<u32> {
    let h = pcg3d(vec3<u32>(k, scramble, 0x68E31DA4u));
    var leaf_rel = 0u;
    if (level > 0u) {
        leaf_rel = h.x >> (32u - min(level, 32u));
    }
    var j = 0u;
    if (q > 0u) {
        j = h.y >> (32u - min(q, 32u));
    }
    return vec2<u32>(leaf_rel, j);
}

fn leaf_uv(j: u32, q: u32, r2seed: f32, r3seed: f32) -> vec2<f32> {
    let qc = min(q, 32u);
    var jj = 0u;
    if (qc > 0u) {
        jj = j << (32u - qc);
    }
    let a = compact1by1(jj >> 1u);
    let b = compact1by1(jj);
    let qa = (qc + 1u) / 2u;
    let qb = qc / 2u;
    let inv_65536 = 1.0 / 65536.0;
    let step_u = bitcast<f32>((127u - qa) << 23u);
    let step_v = bitcast<f32>((127u - qb) << 23u);
    let cell_u = f32(a) * inv_65536;
    let cell_v = f32(b) * inv_65536;
    let u_raw = cell_u + clamp(r3seed, 0.0, 0.99999994) * step_u;
    let v_raw = cell_v + clamp(r2seed, 0.0, 0.99999994) * step_v;
    let end_u = f32(a + (1u << (16u - qa))) * inv_65536;
    let end_v = f32(b + (1u << (16u - qb))) * inv_65536;
    let max_u = bitcast<f32>(bitcast<u32>(end_u) - 1u);
    let max_v = bitcast<f32>(bitcast<u32>(end_v) - 1u);
    return vec2<f32>(min(u_raw, max_u), min(v_raw, max_v));
}

fn compact1by1(v: u32) -> u32 {
    var x = v & 0x55555555u;
    x = (x ^ (x >> 1u)) & 0x33333333u;
    x = (x ^ (x >> 2u)) & 0x0F0F0F0Fu;
    x = (x ^ (x >> 4u)) & 0x00FF00FFu;
    x = (x ^ (x >> 8u)) & 0x0000FFFFu;
    return x;
}
"#;

/// Returns the sampler WGSL module tuned for `profile` (`FastGpu` uses `inverseSqrt`;
/// `StrictDeterministic` keeps IEEE `sqrt` + division).
pub fn wgsl_for(profile: MathProfile) -> String {
    match profile {
        MathProfile::StrictDeterministic => WGSL.to_owned(),
        MathProfile::FastGpu => WGSL
            .replace(
                "    let l = sqrt(dot(n, n));\n    if (l > 0.0) {\n        return n / l;\n    }\n    return vec3<f32>(0.0, 0.0, 1.0);",
                "    return n * inverseSqrt(dot(n, n));",
            )
            .replace("return n / sqrt(l2);", "return n * inverseSqrt(l2);"),
    }
}
