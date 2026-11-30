//! Workload L oracles: the recipe's closed-form counts, bounds and areas, and the decoding of
//! every baked prim back to the input id it came from.
//!
//! Nothing here calls the generator or the importer: the grid is `2500` cells per row, spacing
//! `0.01`, `z = 0.1 sin(0.1 x) cos(0.1 y)`, alternating diagonals, centres for points.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use pck_core::abi::PRIM_SURFEL;
use pck_core::atlas::Atlas;
use pck_core::math::Aabb;
use rayon::prelude::*;

/// Cells per grid row.
pub(super) const WIDTH: u64 = 2500;
/// Grid spacing.
pub(super) const STEP: f64 = 0.01;

/// Axis-aligned box in f64: `(min, max)`.
pub(super) type Box3 = ([f64; 3], [f64; 3]);

const EMPTY: Box3 = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);

/// Surface height of the recipe at grid position `(x, y)`.
fn surface_z(x: f64, y: f64) -> f32 {
    (0.1 * (0.1 * x).sin() * (0.1 * y).cos()) as f32
}

/// World position (as stored in the file, f32) of grid vertex `(x, y)`.
pub(super) fn vertex(x: u64, y: u64) -> [f32; 3] {
    let (wx, wy) = (x as f64 * STEP, y as f64 * STEP);
    [wx as f32, wy as f32, surface_z(wx, wy)]
}

/// World position of the centre of cell `i` (row-major).
pub(super) fn centre(i: u64) -> [f32; 3] {
    let wx = ((i % WIDTH) as f64 + 0.5) * STEP;
    let wy = ((i / WIDTH) as f64 + 0.5) * STEP;
    [wx as f32, wy as f32, surface_z(wx, wy)]
}

/// The two triangles of cell `(cx, cy)` as vertex grid coordinates, alternating diagonals.
pub(super) fn cell_triangles(cx: u64, cy: u64) -> [[(u64, u64); 3]; 2] {
    let (v00, v10, v01, v11) = ((cx, cy), (cx + 1, cy), (cx, cy + 1), (cx + 1, cy + 1));
    if (cx + cy).is_multiple_of(2) {
        [[v00, v10, v11], [v00, v11, v01]]
    } else {
        [[v00, v10, v01], [v10, v11, v01]]
    }
}

/// Cells in cell row `row` of a grid of `cells` cells.
pub(super) fn row_cells(cells: u64, row: u64) -> u64 {
    let top = (cells - 1) / WIDTH;
    match row.cmp(&top) {
        std::cmp::Ordering::Less => WIDTH,
        std::cmp::Ordering::Equal => (cells - 1) % WIDTH + 1,
        std::cmp::Ordering::Greater => 0,
    }
}

fn grow(b: &mut Box3, p: [f32; 3]) {
    for (k, &v) in p.iter().enumerate() {
        b.0[k] = b.0[k].min(f64::from(v));
        b.1[k] = b.1[k].max(f64::from(v));
    }
}

fn union(a: Box3, b: Box3) -> Box3 {
    (
        [0, 1, 2].map(|k| a.0[k].min(b.0[k])),
        [0, 1, 2].map(|k| a.1[k].max(b.1[k])),
    )
}

/// Largest absolute difference between `got` and the expected box over all six numbers.
pub(super) fn max_abs_diff(got: &Aabb, want: &Box3) -> f64 {
    (0..3)
        .flat_map(|k| {
            [
                (f64::from(got.min[k]) - want.0[k]).abs(),
                (f64::from(got.max[k]) - want.1[k]).abs(),
            ]
        })
        .fold(0.0, f64::max)
}

/// Closed-form expectation of the mesh fixture.
pub(super) struct MeshExpect {
    /// Vertices the file declares (all four corners of every cell used).
    pub vertices: u64,
    /// Bounds of every declared vertex (what the importer reports).
    pub all: Box3,
    /// Bounds of the vertices the triangles reference (what the bake reports).
    pub referenced: Box3,
    /// Sum of the triangle areas.
    pub area: f64,
}

fn area(p: [[f32; 3]; 3]) -> f64 {
    let d = |a: [f32; 3], b: [f32; 3]| [0, 1, 2].map(|k| f64::from(a[k]) - f64::from(b[k]));
    let (e1, e2) = (d(p[1], p[0]), d(p[2], p[0]));
    let c = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    0.5 * (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
}

/// Counts, bounds and area of the mesh of `m` triangles.
pub(super) fn mesh_expect(m: u64) -> MeshExpect {
    let cells = m.div_ceil(2);
    let top = (cells - 1) / WIDTH;
    let vertices = (0..=top + 1)
        .map(|y| {
            let here = row_cells(cells, y);
            let below = if y == 0 { 0 } else { row_cells(cells, y - 1) };
            here.max(below) + 1
        })
        .sum();
    let (all, referenced, total) = (0..=top)
        .into_par_iter()
        .map(|cy| {
            let (mut all, mut refd, mut sum) = (EMPTY, EMPTY, 0.0);
            for cx in 0..row_cells(cells, cy) {
                let cell = cy * WIDTH + cx;
                for (x, y) in [(cx, cy), (cx + 1, cy), (cx, cy + 1), (cx + 1, cy + 1)] {
                    grow(&mut all, vertex(x, y));
                }
                for (t, tri) in cell_triangles(cx, cy).iter().enumerate() {
                    if 2 * cell + t as u64 >= m {
                        continue;
                    }
                    let p = tri.map(|(x, y)| vertex(x, y));
                    p.iter().for_each(|&v| grow(&mut refd, v));
                    sum += area(p);
                }
            }
            (all, refd, sum)
        })
        .reduce(
            || (EMPTY, EMPTY, 0.0),
            |a, b| (union(a.0, b.0), union(a.1, b.1), a.2 + b.2),
        );
    MeshExpect {
        vertices,
        all,
        referenced,
        area: total,
    }
}

/// Bounds of the `n` cell centres of the point fixture.
pub(super) fn points_bounds(n: u64) -> Box3 {
    let rows = (n - 1) / WIDTH;
    (0..=rows)
        .into_par_iter()
        .map(|row| {
            let mut b = EMPTY;
            let cols = if row < rows {
                WIDTH
            } else {
                (n - 1) % WIDTH + 1
            };
            for cx in 0..cols {
                grow(&mut b, centre(row * WIDTH + cx));
            }
            b
        })
        .reduce(|| EMPTY, union)
}

/// What the decoding of the baked prims found.
#[derive(Debug, Default)]
pub(super) struct Coverage {
    /// Geometry prims in the atlas (proxies excluded).
    pub geometry_prims: u64,
    /// Input ids no baked prim decodes to.
    pub not_represented: u64,
    /// Baked prims that decode to no valid input id.
    pub stray: u64,
    /// Geometry prims no leaf fragment references.
    pub unreferenced: u64,
}

fn geometry_len(atlas: &Atlas) -> usize {
    atlas.prims.len().saturating_sub(atlas.atoms.len())
}

fn count_zero(marks: &[AtomicU8]) -> u64 {
    marks
        .par_iter()
        .filter(|m| m.load(Ordering::Relaxed) == 0)
        .count() as u64
}

fn unreferenced(atlas: &Atlas, geo: usize) -> u64 {
    let seen: Vec<AtomicU8> = (0..geo).map(|_| AtomicU8::new(0)).collect();
    atlas.fragments.par_iter().for_each(|f| {
        if let Some(m) = seen.get((f.prim & !PRIM_SURFEL) as usize) {
            m.store(1, Ordering::Relaxed);
        }
    });
    count_zero(&seen)
}

/// Decodes every baked triangle prim to the input triangle id `2 * cell + which` from the
/// position of its centroid in the recipe grid (the prims carry no source id).
pub(super) fn mesh_coverage(atlas: &Atlas, m: u64) -> Coverage {
    let geo = geometry_len(atlas);
    let marks: Vec<AtomicU8> = (0..m).map(|_| AtomicU8::new(0)).collect();
    let stray = AtomicU64::new(0);
    atlas.prims[..geo].par_iter().for_each(|p| {
        let c =
            [0, 1].map(|k| f64::from(p.p0[k]) + (f64::from(p.e1[k]) + f64::from(p.e2[k])) / 3.0);
        let (u, v) = (c[0] / STEP, c[1] / STEP);
        let (fu, fv) = (u.floor(), v.floor());
        let id = if fu < 0.0 || fv < 0.0 || fu >= WIDTH as f64 {
            None
        } else {
            let (cx, cy) = (fu as u64, fv as u64);
            let (fx, fy) = (u - fu, v - fv);
            let second = if (cx + cy) % 2 == 0 {
                fy > fx
            } else {
                fx + fy > 1.0
            };
            Some(2 * (cy * WIDTH + cx) + u64::from(second))
        };
        match id.and_then(|i| marks.get(i as usize)) {
            Some(mark) => mark.store(1, Ordering::Relaxed),
            None => {
                stray.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    Coverage {
        geometry_prims: geo as u64,
        not_represented: count_zero(&marks),
        stray: stray.load(Ordering::Relaxed),
        unreferenced: unreferenced(atlas, geo),
    }
}

/// Decodes every baked surfel prim to the input point id `row * 2500 + column` from its
/// centre in the recipe grid.
pub(super) fn points_coverage(atlas: &Atlas, n: u64) -> Coverage {
    let geo = geometry_len(atlas);
    let marks: Vec<AtomicU8> = (0..n).map(|_| AtomicU8::new(0)).collect();
    let stray = AtomicU64::new(0);
    atlas.prims[..geo].par_iter().for_each(|p| {
        let (u, v) = (
            f64::from(p.p0[0]) / STEP - 0.5,
            f64::from(p.p0[1]) / STEP - 0.5,
        );
        let (cx, cy) = (u.round(), v.round());
        let exact = (u - cx).abs() < 0.25 && (v - cy).abs() < 0.25 && cx >= 0.0 && cy >= 0.0;
        let id = (exact && cx < WIDTH as f64).then(|| cy as u64 * WIDTH + cx as u64);
        match id.and_then(|i| marks.get(i as usize)) {
            Some(mark) => mark.store(1, Ordering::Relaxed),
            None => {
                stray.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    Coverage {
        geometry_prims: geo as u64,
        not_represented: count_zero(&marks),
        stray: stray.load(Ordering::Relaxed),
        unreferenced: unreferenced(atlas, geo),
    }
}
