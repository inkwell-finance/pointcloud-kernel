//! Triangle subdivision by longest-edge bisection and bilinear texture sampling.

use pck_core::abi::NONE;
use pck_core::asset::Texture;
use pck_core::math::srgb_to_linear;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// A world-space triangle with per-vertex attributes.
#[derive(Clone, Copy, Debug)]
pub struct Tri {
    /// Vertex positions.
    pub p: [[f32; 3]; 3],
    /// Vertex normals (unit).
    pub n: [[f32; 3]; 3],
    /// Vertex texture coordinates.
    pub uv: [[f32; 2]; 3],
    /// Linear rgba vertex colour factor.
    pub c: [[f32; 4]; 3],
    /// Texture index or `pck_core::abi::NONE`.
    pub tex: u32,
    /// Mass weight.
    pub weight: f32,
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| f64::from(a[k]) - f64::from(b[k]))
}

/// Geometric area of the triangle in f64.
pub fn tri_area(t: &Tri) -> f64 {
    let e1 = sub(t.p[1], t.p[0]);
    let e2 = sub(t.p[2], t.p[0]);
    let c = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
}

/// Bilinear sample with clamp-to-edge; texel centres sit at `(i + 0.5) / size`.
/// Returns linear rgb and linear alpha.
pub fn sample_texture(tex: &Texture, uv: [f32; 2]) -> [f32; 4] {
    let (w, h) = (tex.width as usize, tex.height as usize);
    if w == 0 || h == 0 || tex.rgba8.len() < w * h * 4 {
        return [1.0; 4];
    }
    let x = uv[0] * w as f32 - 0.5;
    let y = uv[1] * h as f32 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let clampi = |v: f32, n: usize| (v.max(0.0) as usize).min(n - 1);
    let (xa, xb) = (clampi(x0, w), clampi(x0 + 1.0, w));
    let (ya, yb) = (clampi(y0, h), clampi(y0 + 1.0, h));
    let texel = |xi: usize, yi: usize| -> [f32; 4] {
        let o = (yi * w + xi) * 4;
        let b = &tex.rgba8[o..o + 4];
        [
            srgb_to_linear(f32::from(b[0]) / 255.0),
            srgb_to_linear(f32::from(b[1]) / 255.0),
            srgb_to_linear(f32::from(b[2]) / 255.0),
            f32::from(b[3]) / 255.0,
        ]
    };
    let (t00, t10, t01, t11) = (texel(xa, ya), texel(xb, ya), texel(xa, yb), texel(xb, yb));
    [0, 1, 2, 3].map(|k| {
        let top = t00[k] + (t10[k] - t00[k]) * fx;
        let bot = t01[k] + (t11[k] - t01[k]) * fx;
        top + (bot - top) * fy
    })
}

fn uv_area(t: &Tri) -> f64 {
    let a = [0, 1].map(|k| f64::from(t.uv[1][k]) - f64::from(t.uv[0][k]));
    let b = [0, 1].map(|k| f64::from(t.uv[2][k]) - f64::from(t.uv[0][k]));
    0.5 * (a[0] * b[1] - a[1] * b[0]).abs()
}

fn needs_split(t: &Tri, max_area: f64, textures: &[Texture], texel_limit: Option<f32>) -> bool {
    let area = tri_area(t);
    if !area.is_finite() {
        return false;
    }
    if area > max_area {
        return true;
    }
    if let (Some(limit), Some(tex)) = (texel_limit, textures.get(t.tex as usize)) {
        if t.tex != NONE {
            return uv_area(t) * f64::from(tex.width) * f64::from(tex.height) > f64::from(limit);
        }
    }
    false
}

fn mid3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|k| 0.5 * (a[k] + b[k]))
}

fn split(t: &Tri) -> (Tri, Tri) {
    let len2 = |i: usize, j: usize| {
        let d = sub(t.p[i], t.p[j]);
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    };
    let l = [len2(0, 1), len2(1, 2), len2(2, 0)];
    let mut a = 0;
    for k in 1..3 {
        if l[k] > l[a] {
            a = k;
        }
    }
    let (b, c) = ((a + 1) % 3, (a + 2) % 3);
    let mp = mid3(t.p[a], t.p[b]);
    let muv = [
        0.5 * (t.uv[a][0] + t.uv[b][0]),
        0.5 * (t.uv[a][1] + t.uv[b][1]),
    ];
    let mc = [0, 1, 2, 3].map(|k| 0.5 * (t.c[a][k] + t.c[b][k]));
    let mut mn = mid3(t.n[a], t.n[b]);
    let ln = (mn[0] * mn[0] + mn[1] * mn[1] + mn[2] * mn[2]).sqrt();
    mn = if ln > 0.0 { mn.map(|v| v / ln) } else { t.n[a] };
    let first = Tri {
        p: [t.p[a], mp, t.p[c]],
        n: [t.n[a], mn, t.n[c]],
        uv: [t.uv[a], muv, t.uv[c]],
        c: [t.c[a], mc, t.c[c]],
        ..*t
    };
    let second = Tri {
        p: [mp, t.p[b], t.p[c]],
        n: [mn, t.n[b], t.n[c]],
        uv: [muv, t.uv[b], t.uv[c]],
        c: [mc, t.c[b], t.c[c]],
        ..*t
    };
    (first, second)
}

/// Triangles per parallel work chunk of [`subdivide`] (fixed: never depends on threads).
const CHUNK: usize = 4096;

/// Concatenates `parts` in order into one vector, copying the parts in parallel into disjoint
/// slices. `fill` is any value of `T` used to initialise the output.
pub(crate) fn par_concat<T: Copy + Send + Sync>(mut parts: Vec<Vec<T>>, fill: T) -> Vec<T> {
    if parts.len() == 1 {
        return parts.swap_remove(0);
    }
    let total: usize = parts.iter().map(Vec::len).sum();
    let mut out: Vec<T> = (0..total).into_par_iter().map(|_| fill).collect();
    let mut rest = out.as_mut_slice();
    let mut dsts = Vec::with_capacity(parts.len());
    for p in &parts {
        let (head, tail) = std::mem::take(&mut rest).split_at_mut(p.len());
        dsts.push(head);
        rest = tail;
    }
    dsts.into_par_iter()
        .zip(parts.par_iter())
        .for_each(|(d, p)| d.copy_from_slice(p));
    out
}

/// Fully refines one triangle into `out` by depth-first longest-edge bisection.
///
/// Returns `false` as soon as `out` plus the pending pieces could exceed `limit`.
fn refine_into(
    t: Tri,
    max_area: f64,
    textures: &[Texture],
    texel_limit: Option<f32>,
    limit: usize,
    out: &mut Vec<Tri>,
) -> bool {
    if !needs_split(&t, max_area, textures, texel_limit) {
        out.push(t);
        return out.len() <= limit;
    }
    let mut stack = vec![t];
    while let Some(t) = stack.pop() {
        if needs_split(&t, max_area, textures, texel_limit) {
            let (a, b) = split(&t);
            stack.push(b);
            stack.push(a);
        } else {
            out.push(t);
        }
        if out.len() + stack.len() > limit {
            return false;
        }
    }
    true
}

/// Splits triangles by longest-edge bisection until each has area `<= max_area` and (for
/// textured triangles under a `texel_limit`) covers at most `texel_limit` texels.
///
/// The result is the set of leaves of each triangle's bisection tree, computed in parallel
/// over fixed chunks of input triangles and concatenated in input order (depth-first within
/// a triangle). If nothing needs splitting the input is returned as is. If the leaf set
/// would exceed `max_prims`, the serial largest-first procedure runs instead and stops
/// splitting when the count reaches `max_prims`. No triangle is ever dropped.
/// Deterministic and independent of the thread count.
pub fn subdivide(
    tris: Vec<Tri>,
    max_area: f64,
    textures: &[Texture],
    texel_limit: Option<f32>,
    max_prims: usize,
) -> Vec<Tri> {
    if tris
        .par_iter()
        .all(|t| !needs_split(t, max_area, textures, texel_limit))
    {
        return tris;
    }
    let parts: Option<Vec<Vec<Tri>>> = tris
        .par_chunks(CHUNK)
        .map(|chunk| {
            let mut out = Vec::with_capacity(chunk.len());
            for &t in chunk {
                if !refine_into(t, max_area, textures, texel_limit, max_prims, &mut out) {
                    return None;
                }
            }
            Some(out)
        })
        .collect();
    if let Some(parts) = parts {
        let total: usize = parts.iter().map(Vec::len).sum();
        if total <= max_prims.max(tris.len()) {
            return par_concat(parts, tris[0]);
        }
    }
    subdivide_capped(tris, max_area, textures, texel_limit, max_prims)
}

/// Serial largest-first bisection that stops at `max_prims` triangles.
fn subdivide_capped(
    tris: Vec<Tri>,
    max_area: f64,
    textures: &[Texture],
    texel_limit: Option<f32>,
    max_prims: usize,
) -> Vec<Tri> {
    let mut arena = tris;
    // Max-heap on (area bits, lower index first); positive f64 bits order like the values.
    let mut heap: BinaryHeap<(u64, Reverse<usize>)> = BinaryHeap::new();
    for (i, t) in arena.iter().enumerate() {
        if needs_split(t, max_area, textures, texel_limit) {
            heap.push((tri_area(t).to_bits(), Reverse(i)));
        }
    }
    while arena.len() < max_prims {
        let Some((_, Reverse(i))) = heap.pop() else {
            break;
        };
        let (a, b) = split(&arena[i]);
        let j = arena.len();
        for (idx, t) in [(i, a), (j, b)] {
            if needs_split(&t, max_area, textures, texel_limit) {
                heap.push((tri_area(&t).to_bits(), Reverse(idx)));
            }
            if idx == i {
                arena[i] = t;
            } else {
                arena.push(t);
            }
        }
    }
    arena
}
