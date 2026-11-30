//! Pure-Rust iterative Earcut polygon triangulation with Newell-normal 2D projection.

use crate::util::fan_triangulate;

/// Triangulates a simple (possibly concave) 3D polygon into triangles, preserving winding.
///
/// Projects vertices onto the dominant plane of the polygon's Newell normal so that 2D signed
/// area is positive, then clips ears iteratively starting from vertex `1` (matching
/// [`fan_triangulate`] on convex quads). Degenerate or self-intersecting polygons fall back to
/// [`fan_triangulate`] without dropping geometry.
pub fn earcut_triangulate(polygon: &[u32], pos_of: impl Fn(u32) -> [f64; 3], out: &mut Vec<u32>) {
    let m = polygon.len();
    if m < 3 {
        return;
    }
    if m == 3 {
        out.extend_from_slice(polygon);
        return;
    }

    let p0 = pos_of(polygon[0]);
    if !p0.iter().all(|c| c.is_finite()) {
        fan_triangulate(polygon, out);
        return;
    }
    let mut pts3 = Vec::with_capacity(m);
    for &idx in polygon {
        let p = pos_of(idx);
        let q = [p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]];
        if !q.iter().all(|c| c.is_finite()) {
            fan_triangulate(polygon, out);
            return;
        }
        pts3.push(q);
    }

    let mut n = [0.0f64; 3];
    for i in 0..m {
        let a = pts3[i];
        let b = pts3[(i + 1) % m];
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let n2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if !n2.is_finite() || n2 == 0.0 {
        fan_triangulate(polygon, out);
        return;
    }

    let ax = n[0].abs();
    let ay = n[1].abs();
    let az = n[2].abs();
    let pts: Vec<[f64; 2]> = if az >= ax && az >= ay {
        if n[2] >= 0.0 {
            pts3.iter().map(|p| [p[0], p[1]]).collect()
        } else {
            pts3.iter().map(|p| [p[1], p[0]]).collect()
        }
    } else if ay >= ax {
        if n[1] >= 0.0 {
            pts3.iter().map(|p| [p[2], p[0]]).collect()
        } else {
            pts3.iter().map(|p| [p[0], p[2]]).collect()
        }
    } else if n[0] >= 0.0 {
        pts3.iter().map(|p| [p[1], p[2]]).collect()
    } else {
        pts3.iter().map(|p| [p[2], p[1]]).collect()
    };

    let mut prev: Vec<usize> = (0..m).map(|i| if i == 0 { m - 1 } else { i - 1 }).collect();
    let mut next: Vec<usize> = (0..m).map(|i| (i + 1) % m).collect();
    let mut active = vec![true; m];
    let mut rem = m;
    let mut cur = 1usize;
    let mut pass = 0u8;

    while rem > 3 {
        let mut found = false;
        let mut scan = cur;
        let limit = rem;
        for _ in 0..limit {
            let p = prev[scan];
            let q = next[scan];
            if is_ear(&pts, &active, p, scan, q, pass == 0) {
                out.extend_from_slice(&[polygon[p], polygon[scan], polygon[q]]);
                active[scan] = false;
                next[p] = q;
                prev[q] = p;
                rem -= 1;
                cur = q;
                pass = 0;
                found = true;
                break;
            }
            scan = q;
        }
        if !found {
            if pass == 0 {
                pass = 1;
            } else {
                let mut rest = Vec::with_capacity(rem);
                let mut k = cur;
                for _ in 0..rem {
                    rest.push(polygon[k]);
                    k = next[k];
                }
                fan_triangulate(&rest, out);
                return;
            }
        }
    }

    out.extend_from_slice(&[polygon[prev[cur]], polygon[cur], polygon[next[cur]]]);
}

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn is_ear(pts: &[[f64; 2]], active: &[bool], p: usize, i: usize, q: usize, strict: bool) -> bool {
    let (a, b, c) = (pts[p], pts[i], pts[q]);
    let area = orient2d(a, b, c);
    if strict {
        if area <= 0.0 {
            return false;
        }
    } else if area < 0.0 {
        return false;
    }
    for (j, &pt) in pts.iter().enumerate() {
        if !active[j] || j == p || j == i || j == q {
            continue;
        }
        if pt == a || pt == b || pt == c {
            continue;
        }
        if orient2d(a, b, pt) >= 0.0 && orient2d(b, c, pt) >= 0.0 && orient2d(c, a, pt) >= 0.0 {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_quad_matches_fan_indices() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let mut out = Vec::new();
        earcut_triangulate(&[0, 1, 2, 3], |i| pos[i as usize], &mut out);
        assert_eq!(out, vec![0, 1, 2, 0, 2, 3]);
    }

    #[test]
    fn concave_chevron_preserves_positive_area_and_winding() {
        // Arrow/chevron pointing +X with reflex vertex at index 3: (0.2, 0.5).
        // CCW outer boundary: (0,0) -> (2,0) -> (1,0.5) -> (2,1) -> (0,1) -> (0.5,0.5)
        let pos = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ];
        let mut out = Vec::new();
        earcut_triangulate(&[0, 1, 2, 3, 4, 5], |i| pos[i as usize], &mut out);
        assert_eq!(out.len(), 12);
        let mut area_sum = 0.0;
        for tri in out.chunks_exact(3) {
            let a = pos[tri[0] as usize];
            let b = pos[tri[1] as usize];
            let c = pos[tri[2] as usize];
            let cross_z = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            assert!(cross_z > 0.0, "triangle {tri:?} inverted: {cross_z}");
            area_sum += 0.5 * cross_z;
        }
        // Exact polygon area = 2.0 * 1.0 - 0.5 * 1.0 * 1.0 - 0.5 * 1.0 * 0.5 = 1.25
        assert!((area_sum - 1.25).abs() < 1e-12, "area_sum = {area_sum}");
    }

    #[test]
    fn tilted_3d_concave_polygon_preserves_newell_normal() {
        // L-shape on plane x + y + z = 0 (rotated into 3D)
        let pos = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, -2.0],
            [2.0, 1.0, -3.0],
            [1.0, 1.0, -2.0],
            [1.0, 2.0, -3.0],
            [0.0, 2.0, -2.0],
        ];
        let mut out = Vec::new();
        earcut_triangulate(&[0, 1, 2, 3, 4, 5], |i| pos[i as usize], &mut out);
        assert_eq!(out.len(), 12);
        for tri in out.chunks_exact(3) {
            let a = pos[tri[0] as usize];
            let b = pos[tri[1] as usize];
            let c = pos[tri[2] as usize];
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            // Plane normal is (1, 1, 1)
            let dot = n[0] + n[1] + n[2];
            assert!(dot > 0.0, "triangle {tri:?} inverted: {n:?}");
        }
    }
}
