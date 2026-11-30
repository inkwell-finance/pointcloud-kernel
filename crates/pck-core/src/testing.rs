//! Hand-built atlases for the tests of this and downstream crates (feature `testing`).
//!
//! Every atlas returned here passes [`Atlas::validate`]: it has the full `2*M - 1` hierarchy
//! with bounding spheres from [`sphere_merge`], and one proxy surfel prim per node appended
//! after the geometry prims.

use crate::abi::{GpuAtom, GpuFragment, GpuPrim, NONE, PRIM_SURFEL};
use crate::atlas::Atlas;
use crate::math::{oct_encode, pack_rgba8, sphere_merge, unpack_rgba8, Aabb};

/// One fragment of a leaf: `(prim, s0, s1, cdf_end)`; `prim` may carry [`PRIM_SURFEL`].
pub type FragSpec = (u32, f32, f32, f32);

/// A triangle prim with vertices `p0`, `p0 + e1`, `p0 + e2`, the given sRGB8 vertex colours
/// and `+Z` vertex normals.
pub fn tri_prim(p0: [f32; 3], e1: [f32; 3], e2: [f32; 3], colors: [u32; 3]) -> GpuPrim {
    let n = oct_encode([0.0, 0.0, 1.0]);
    GpuPrim {
        p0,
        c0: colors[0],
        e1,
        c1: colors[1],
        e2,
        c2: colors[2],
        n0: n,
        n1: n,
        n2: n,
        flags: 0,
    }
}

/// Red, green, blue vertex colours.
pub fn rgb_colors() -> [u32; 3] {
    [
        pack_rgba8([255, 0, 0, 255]),
        pack_rgba8([0, 255, 0, 255]),
        pack_rgba8([0, 0, 255, 255]),
    ]
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Points that bound a prim: triangle vertices, or the four axis tips of a surfel.
fn prim_points(prim: &GpuPrim, surfel: bool) -> Vec<[f32; 3]> {
    if surfel {
        vec![
            add(prim.p0, prim.e1),
            sub(prim.p0, prim.e1),
            add(prim.p0, prim.e2),
            sub(prim.p0, prim.e2),
        ]
    } else {
        vec![prim.p0, add(prim.p0, prim.e1), add(prim.p0, prim.e2)]
    }
}

fn mean_color(colors: &[[u8; 4]]) -> [u8; 4] {
    let n = colors.len().max(1) as u32;
    let mut out = [0u8; 4];
    for (c, o) in out.iter_mut().enumerate() {
        let sum: u32 = colors.iter().map(|k| u32::from(k[c])).sum();
        *o = ((sum + n / 2) / n) as u8;
    }
    out
}

fn triangle_area(prim: &GpuPrim) -> f64 {
    let (a, b) = (prim.e1, prim.e2);
    let c = [
        f64::from(a[1]) * f64::from(b[2]) - f64::from(a[2]) * f64::from(b[1]),
        f64::from(a[2]) * f64::from(b[0]) - f64::from(a[0]) * f64::from(b[2]),
        f64::from(a[0]) * f64::from(b[1]) - f64::from(a[1]) * f64::from(b[0]),
    ];
    0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
}

/// Builds a valid atlas from geometry prims and one fragment list per leaf (`leaves.len()`
/// must be a power of two). Leaf spheres bound the vertices of the referenced prims; inner
/// spheres come from [`sphere_merge`]; proxy surfels carry the node sphere and mean colour.
pub fn build_atlas(geo: Vec<GpuPrim>, leaves: &[Vec<FragSpec>]) -> Atlas {
    let m = leaves.len().max(1);
    let geo_count = geo.len();
    // Per node: sphere, mean colour, fragment range.
    let mut nodes: Vec<([f32; 4], [u8; 4], u32, u32)> = Vec::with_capacity(2 * m - 1);
    let mut fragments = Vec::new();
    for leaf in leaves {
        let start = fragments.len() as u32;
        let mut points = Vec::new();
        let mut colors = Vec::new();
        for &(prim, s0, s1, cdf_end) in leaf {
            fragments.push(GpuFragment {
                prim,
                s0,
                s1,
                cdf_end,
            });
            if let Some(p) = geo.get((prim & !PRIM_SURFEL) as usize) {
                points.extend(prim_points(p, prim & PRIM_SURFEL != 0));
                colors.extend([p.c0, p.c1, p.c2].map(unpack_rgba8));
            }
        }
        let bb = Aabb::from_points(points.iter().copied());
        let c = bb.center();
        let r = points
            .iter()
            .map(|p| {
                let d = sub(*p, c);
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            })
            .fold(0.0f32, f32::max);
        nodes.push((
            [c[0], c[1], c[2], r],
            mean_color(&colors),
            start,
            leaf.len() as u32,
        ));
    }
    let (mut lo, mut width) = (0usize, m);
    while width > 1 {
        for g in 0..width / 2 {
            let (ls, lc, lstart, lcount) = nodes[lo + 2 * g];
            let (rs, rc, _, rcount) = nodes[lo + 2 * g + 1];
            nodes.push((
                sphere_merge(ls, rs),
                mean_color(&[lc, rc]),
                lstart,
                lcount + rcount,
            ));
        }
        lo += width;
        width /= 2;
    }
    let mut prims = geo;
    let mut atoms = Vec::with_capacity(nodes.len());
    for (i, &(s, color, frag_start, frag_count)) in nodes.iter().enumerate() {
        atoms.push(GpuAtom {
            center: [s[0], s[1], s[2]],
            radius: s[3],
            frag_start,
            frag_count,
            proxy_prim: (geo_count + i) as u32,
            cone: NONE,
        });
        prims.push(GpuPrim {
            p0: [s[0], s[1], s[2]],
            c0: pack_rgba8(color),
            e1: [s[3], 0.0, 0.0],
            c1: 0,
            e2: [0.0, s[3], 0.0],
            c2: 0,
            n0: oct_encode([0.0, 0.0, 1.0]),
            n1: 0,
            n2: 0,
            flags: 0,
        });
    }
    let mut bounds = Aabb::EMPTY;
    let mut total_area = 0.0;
    for p in prims.iter().take(geo_count) {
        for v in prim_points(p, false) {
            bounds.expand(v);
        }
        total_area += triangle_area(p);
    }
    Atlas {
        prims,
        fragments,
        atoms,
        atoms_log2: m.trailing_zeros(),
        bounds,
        total_area,
        content_hash: 0,
    }
}

/// Right triangle `(0,0,0)`, `(1,0,0)`, `(0,1,0)` (red, green, blue vertices) with `M = 2`
/// leaves split at `s = 0.5`.
pub fn triangle_atlas() -> Atlas {
    build_atlas(
        vec![tri_prim(
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            rgb_colors(),
        )],
        &[vec![(0, 0.0, 0.5, 1.0)], vec![(0, 0.5, 1.0, 1.0)]],
    )
}

/// Unit square from two triangles with `M = 4` leaves, each holding a quarter of the area.
/// Leaf 0: triangle A, `s` in `[0, 0.5]`. Leaf 1: triangle A, `s` in `[0.5, 1]` as two
/// fragments. Leaves 2 and 3: triangle B (from `(1,1,0)`), `s` in `[0, 0.5]` and `[0.5, 1]`.
pub fn square_atlas() -> Atlas {
    let a = tri_prim([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rgb_colors());
    let b = tri_prim(
        [1.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        rgb_colors(),
    );
    build_atlas(
        vec![a, b],
        &[
            vec![(0, 0.0, 0.5, 1.0)],
            vec![(0, 0.5, 0.75, 0.5), (0, 0.75, 1.0, 1.0)],
            vec![(1, 0.0, 0.5, 1.0)],
            vec![(1, 0.5, 1.0, 1.0)],
        ],
    )
}

fn vertex_color(p: [f32; 3]) -> u32 {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    pack_rgba8([q(p[0]), q(p[1]), q(0.5 * (p[0] + p[1])), 255])
}

/// Splits a Morton-style cell index into `(x, y)` for a `2^bx` by `2^by` grid, alternating
/// bits and giving the remaining bits to the longer axis.
fn cell_xy(c: u32, bx: u32, by: u32) -> (u32, u32) {
    let (mut x, mut y, mut sx, mut sy, mut b) = (0u32, 0u32, 0u32, 0u32, 0u32);
    while sx < bx || sy < by {
        if sx < bx {
            x |= ((c >> b) & 1) << sx;
            sx += 1;
            b += 1;
        }
        if sy < by {
            y |= ((c >> b) & 1) << sy;
            sy += 1;
            b += 1;
        }
    }
    (x, y)
}

/// The unit square `[0,1]^2` at `z = 0` as a regular grid of equal-area right triangles, in
/// `M = 2^atoms_log2` leaves of `2^tris_per_leaf_log2` whole triangles each (requires
/// `atoms_log2 >= 1` so the triangle count `2^(P+t)` splits into cell pairs).
///
/// Vertex colours derive from position, normals are `+Z`, fragments cover `s` in `[0, 1]` with
/// `cdf_end = (i+1)/count`. Cells are visited in Morton order so leaves are compact patches.
pub fn grid_atlas(atoms_log2: u32, tris_per_leaf_log2: u32) -> Atlas {
    let cells_log2 = atoms_log2 + tris_per_leaf_log2 - 1;
    let bx = cells_log2.div_ceil(2);
    let by = cells_log2 / 2;
    let (dx, dy) = (1.0 / (1u32 << bx) as f32, 1.0 / (1u32 << by) as f32);
    let mut geo = Vec::with_capacity(2usize << cells_log2);
    for c in 0..(1u32 << cells_log2) {
        let (cx, cy) = cell_xy(c, bx, by);
        let (x0, y0) = (cx as f32 * dx, cy as f32 * dy);
        let (x1, y1) = (x0 + dx, y0 + dy);
        for (p0, e1, e2) in [
            ([x0, y0, 0.0], [dx, 0.0, 0.0], [0.0, dy, 0.0]),
            ([x1, y1, 0.0], [-dx, 0.0, 0.0], [0.0, -dy, 0.0]),
        ] {
            let colors = [
                vertex_color(p0),
                vertex_color(add(p0, e1)),
                vertex_color(add(p0, e2)),
            ];
            geo.push(tri_prim(p0, e1, e2, colors));
        }
    }
    let count = 1u32 << tris_per_leaf_log2;
    let leaves: Vec<Vec<FragSpec>> = (0..(1u32 << atoms_log2))
        .map(|leaf| {
            (0..count)
                .map(|i| {
                    let cdf = if i + 1 == count {
                        1.0
                    } else {
                        (i + 1) as f32 / count as f32
                    };
                    (leaf * count + i, 0.0, 1.0, cdf)
                })
                .collect()
        })
        .collect();
    build_atlas(geo, &leaves)
}
