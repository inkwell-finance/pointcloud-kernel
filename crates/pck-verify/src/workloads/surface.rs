//! The R/D surface pair: a displaced `(u, v)` grid in a source and a target pose.

use std::f64::consts::PI;

use pck_core::asset::MeshData;

/// Vertex index of grid corner `(i, j)` in a grid of `nu` cells across.
fn vertex(nu: u32, i: u32, j: u32) -> u32 {
    j * (nu + 1) + i
}

/// Two triangles per cell, cell order row-major, diagonals alternating by checker parity.
fn grid_indices(nu: u32, nv: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(6 * nu as usize * nv as usize);
    for j in 0..nv {
        for i in 0..nu {
            let v00 = vertex(nu, i, j);
            let v10 = vertex(nu, i + 1, j);
            let v01 = vertex(nu, i, j + 1);
            let v11 = vertex(nu, i + 1, j + 1);
            if (i + j) % 2 == 0 {
                out.extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
            } else {
                out.extend_from_slice(&[v00, v10, v01, v10, v11, v01]);
            }
        }
    }
    out
}

/// Geometric vertex normals: the normalized sum of the incident face area vectors, flipped
/// toward `+Z` when they point away from it.
fn geometric_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut sums = vec![[0.0f64; 3]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let p = |k: usize| positions[tri[k] as usize].map(f64::from);
        let (a, b, c) = (p(0), p(1), p(2));
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let area = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for &v in tri {
            for (s, x) in sums[v as usize].iter_mut().zip(area) {
                *s += x;
            }
        }
    }
    sums.iter()
        .map(|s| {
            let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            let sign = if s[2] < 0.0 { -1.0 } else { 1.0 };
            let k = if len > 0.0 { sign / len } else { 0.0 };
            [(s[0] * k) as f32, (s[1] * k) as f32, (s[2] * k) as f32]
        })
        .collect()
}

/// `round(255 x)` clamped to a byte.
fn unit_byte(x: f64) -> u8 {
    (255.0 * x).round().clamp(0.0, 255.0) as u8
}

/// Source and target meshes of an `nu x nv` cell grid with the R recipe's displacement,
/// normals and colours. The target's triangle record order is reversed when `reverse_target`.
pub(super) fn grid_pair(nu: u32, nv: u32, reverse_target: bool) -> (MeshData, MeshData) {
    let count = (nu as usize + 1) * (nv as usize + 1);
    let mut src_pos = Vec::with_capacity(count);
    let mut dst_pos = Vec::with_capacity(count);
    let mut src_col = Vec::with_capacity(count);
    let mut dst_col = Vec::with_capacity(count);
    for j in 0..=nv {
        for i in 0..=nu {
            let u = f64::from(i) / f64::from(nu);
            let v = f64::from(j) / f64::from(nv);
            let x = 3.2 * (u - 0.5);
            let y = 1.8 * (v - 0.5);
            let z = 0.08 * (6.0 * PI * u).sin() * (4.0 * PI * v).cos();
            src_pos.push([x as f32, y as f32, z as f32]);
            dst_pos.push([
                (x + 0.05 * (2.0 * PI * v).sin()) as f32,
                (y + 0.04 * (2.0 * PI * u).sin()) as f32,
                (z + 0.16 * (8.0 * PI * u).cos() * (6.0 * PI * v).sin()) as f32,
            ]);
            let (r, g, b) = (unit_byte(u), unit_byte(v), unit_byte(0.25 + 0.5 * u * v));
            src_col.push([r, g, b, 255]);
            dst_col.push([b, g, r, 255]);
        }
    }
    let src_idx = grid_indices(nu, nv);
    let dst_idx: Vec<u32> = if reverse_target {
        src_idx.chunks_exact(3).rev().flatten().copied().collect()
    } else {
        src_idx.clone()
    };
    let src = MeshData {
        name: "source".into(),
        normals: Some(geometric_normals(&src_pos, &src_idx)),
        positions: src_pos,
        indices: src_idx,
        colors: Some(src_col),
        ..MeshData::default()
    };
    let dst = MeshData {
        name: "target".into(),
        normals: Some(geometric_normals(&dst_pos, &dst_idx)),
        positions: dst_pos,
        indices: dst_idx,
        colors: Some(dst_col),
        ..MeshData::default()
    };
    (src, dst)
}

/// Source and target meshes of workload R (256 x 144 cells), exposed for tests.
///
/// The target's triangle record order is reversed when `reverse_target` is set (the recipe);
/// vertex order and indices are otherwise shared with the source.
pub fn r_grid(reverse_target: bool) -> (MeshData, MeshData) {
    grid_pair(256, 144, reverse_target)
}
