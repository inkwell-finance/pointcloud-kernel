//! Edge emphasis: thin crossed ribbons along feature edges carrying a share of the total mass.

use pck_core::asset::MeshData;

use super::{cross, length, sub, unit, Edge};

/// Total triangle area of `mesh` (unweighted), accumulated in `f64`.
pub fn mesh_area(mesh: &MeshData) -> f64 {
    let p = |i: u32| mesh.positions.get(i as usize).map(|v| v.map(f64::from));
    mesh.indices
        .chunks_exact(3)
        .filter_map(|t| {
            let (a, b, c) = (p(t[0])?, p(t[1])?, p(t[2])?);
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            Some(0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt())
        })
        .sum()
}

/// Two crossed ribbons of `width` around every edge, so each edge is visible from any direction.
///
/// Normals are flat. `weight` is chosen so that `area * weight = share / (1 - share) *
/// face_mass`, i.e. the ribbons carry fraction `share` of the combined mass. Returns `None` when
/// `share` is not in `(0, 1)`, there are no edges, `face_mass` is not positive, or the ribbons
/// have no area.
pub fn edge_ribbons(edges: &[Edge], width: f32, face_mass: f64, share: f32) -> Option<MeshData> {
    if share >= 1.0
        || !positive(f64::from(share))
        || !positive(face_mass)
        || !positive(f64::from(width))
    {
        return None;
    }
    let half = width * 0.5;
    let mut mesh = MeshData {
        name: "edges".to_string(),
        ..MeshData::default()
    };
    let mut normals = Vec::new();
    for &(a, b) in edges {
        let Some(d) = unit(sub(b, a)) else { continue };
        // Any vector least aligned with the edge gives the first ribbon direction.
        let axis = if d[0].abs() <= d[1].abs() && d[0].abs() <= d[2].abs() {
            [1.0, 0.0, 0.0]
        } else if d[1].abs() <= d[2].abs() {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let Some(e1) = unit(cross(d, axis)) else {
            continue;
        };
        let e2 = cross(d, e1);
        debug_assert!(length(e2) > 0.99);
        // Ribbon spanned by (d, e1) has normal e2; ribbon spanned by (d, e2) has normal e1.
        for (side, normal) in [(e1, e2), (e2, e1)] {
            let off = [side[0] * half, side[1] * half, side[2] * half];
            let base = mesh.positions.len() as u32;
            mesh.positions.extend([
                [a[0] - off[0], a[1] - off[1], a[2] - off[2]],
                [a[0] + off[0], a[1] + off[1], a[2] + off[2]],
                [b[0] + off[0], b[1] + off[1], b[2] + off[2]],
                [b[0] - off[0], b[1] - off[1], b[2] - off[2]],
            ]);
            normals.extend([normal; 4]);
            mesh.indices
                .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
    let area = mesh_area(&mesh);
    if mesh.positions.is_empty() || !positive(area) {
        return None;
    }
    let s = f64::from(share);
    mesh.weight = (s / (1.0 - s) * face_mass / area) as f32;
    mesh.normals = Some(normals);
    Some(mesh)
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}
