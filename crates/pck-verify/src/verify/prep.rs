//! Scene preparation: world/clip transforms, vertex attributes and per-row triangle bins.

use super::RefCamera;
use glam::{DMat4, DVec4, Mat3, Mat4, Vec3};
use pck_core::asset::{Geometry, SceneAsset};

/// One transformed vertex.
pub(super) struct Vtx {
    /// Clip-space `(x, y, w)`.
    pub clip: [f64; 3],
    /// View-space depth (distance along the viewing axis).
    pub depth: f64,
    /// World-space normal (not yet normalized).
    pub normal: [f32; 3],
    /// Linear colour including the material base colour.
    pub color: [f32; 3],
    /// Texture coordinates.
    pub uv: [f32; 2],
}

/// One triangle ready for the edge test.
pub(super) struct Tri {
    /// Vertex indices into `Prepared::verts`.
    pub v: [u32; 3],
    /// `lambda_i = inv[i] . (px, py, 1)`: perspective-correct (unnormalized) weights.
    pub inv: [[f64; 3]; 3],
    /// Base-colour texture index when the mesh is UV-mapped and textured.
    pub tex: Option<usize>,
    /// First pixel column that can be covered.
    pub x0: u32,
    /// Last pixel column that can be covered.
    pub x1: u32,
}

/// All triangles of a scene plus the per-row bins.
pub(super) struct Prepared {
    /// Transformed vertices.
    pub verts: Vec<Vtx>,
    /// Triangles.
    pub tris: Vec<Tri>,
    /// For each image row, the triangles whose bounding box touches it.
    pub rows: Vec<Vec<u32>>,
}

/// Exact sRGB8 to linear decode.
pub(super) fn srgb_decode(code: u8) -> f32 {
    let c = f64::from(code) / 255.0;
    let lin = if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    };
    lin as f32
}

fn smooth_normals(pos: &[[f32; 3]], idx: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![Vec3::ZERO; pos.len()];
    for t in idx.chunks_exact(3) {
        let p: Vec<Vec3> = t
            .iter()
            .filter_map(|&i| pos.get(i as usize).map(|&q| Vec3::from(q)))
            .collect();
        if p.len() != 3 {
            continue;
        }
        let n = (p[1] - p[0]).cross(p[2] - p[0]);
        for &i in t {
            acc[i as usize] += n;
        }
    }
    acc.into_iter()
        .map(|n| n.normalize_or_zero().to_array())
        .collect()
}

fn inverse_rows(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, k]] = m;
    let det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() < 1e-300 {
        return None;
    }
    let inv = [
        [e * k - f * h, c * h - b * k, b * f - c * e],
        [f * g - d * k, a * k - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ];
    // Column i of the inverse (divided by det) gives lambda_i.
    let col = |i: usize| [inv[0][i] / det, inv[1][i] / det, inv[2][i] / det];
    Some([col(0), col(1), col(2)])
}

/// Transforms every mesh instance and bins the resulting triangles by image row.
pub(super) fn prepare(asset: &SceneAsset, model: Mat4, cam: &RefCamera) -> Prepared {
    let (w, h) = (cam.width as usize, cam.height as usize);
    let mut p = Prepared {
        verts: Vec::new(),
        tris: Vec::new(),
        rows: vec![Vec::new(); h],
    };
    let near = f64::from(cam.near);
    let proj_view = cam.proj.as_dmat4() * cam.view.as_dmat4();
    for (geo, world) in asset.instances() {
        let Geometry::Mesh(k) = geo else { continue };
        let Some(mesh) = asset.meshes.get(k) else {
            continue;
        };
        let m = model * world;
        let vp: DMat4 = proj_view * m.as_dmat4();
        let vm: DMat4 = cam.view.as_dmat4() * m.as_dmat4();
        let m3 = Mat3::from_mat4(m);
        let nm = if m3.determinant().abs() < 1e-20 {
            Mat3::IDENTITY
        } else {
            m3.inverse().transpose()
        };
        let mat = mesh.material.and_then(|i| asset.materials.get(i));
        let base = mat.map_or([1.0; 4], |m| m.base_color);
        let tex = match (&mesh.uvs, mat.and_then(|m| m.base_color_texture)) {
            (Some(_), Some(t)) if t < asset.textures.len() => Some(t),
            _ => None,
        };
        let normals = match &mesh.normals {
            Some(n) if n.len() == mesh.positions.len() => n.clone(),
            _ => smooth_normals(&mesh.positions, &mesh.indices),
        };
        let first = p.verts.len() as u32;
        for (i, pos) in mesh.positions.iter().enumerate() {
            let q = DVec4::new(f64::from(pos[0]), f64::from(pos[1]), f64::from(pos[2]), 1.0);
            let c = vp * q;
            let v = vm * q;
            let col = mesh
                .colors
                .as_ref()
                .and_then(|c| c.get(i))
                .map_or([1.0; 3], |c| {
                    [srgb_decode(c[0]), srgb_decode(c[1]), srgb_decode(c[2])]
                });
            let uv = mesh.uvs.as_ref().and_then(|u| u.get(i)).copied();
            p.verts.push(Vtx {
                clip: [c.x, c.y, c.w],
                depth: -v.z,
                normal: (nm * Vec3::from(normals[i])).to_array(),
                color: [col[0] * base[0], col[1] * base[1], col[2] * base[2]],
                uv: uv.unwrap_or([0.0; 2]),
            });
        }
        for t in mesh.indices.chunks_exact(3) {
            if t.iter().any(|&i| i as usize >= mesh.positions.len()) {
                continue;
            }
            let v = [first + t[0], first + t[1], first + t[2]];
            push_tri(&mut p, v, tex, near, (w, h));
        }
    }
    p
}

fn push_tri(p: &mut Prepared, v: [u32; 3], tex: Option<usize>, near: f64, (w, h): (usize, usize)) {
    let vs = [
        &p.verts[v[0] as usize],
        &p.verts[v[1] as usize],
        &p.verts[v[2] as usize],
    ];
    // No convex combination of the vertices can reach the near plane or lie in front of the eye.
    if vs.iter().all(|q| q.depth < near) || vs.iter().all(|q| q.clip[2] <= 0.0) {
        return;
    }
    let Some(inv) = inverse_rows([vs[0].clip, vs[1].clip, vs[2].clip]) else {
        return;
    };
    let (mut x0, mut x1, mut y0, mut y1) = (0i64, w as i64 - 1, 0i64, h as i64 - 1);
    if vs.iter().all(|q| q.clip[2] > 1e-12) {
        let sx = |q: &Vtx| (q.clip[0] / q.clip[2] + 1.0) * 0.5 * w as f64;
        let sy = |q: &Vtx| (1.0 - q.clip[1] / q.clip[2]) * 0.5 * h as f64;
        let range = |f: &dyn Fn(&Vtx) -> f64| {
            let lo = vs.iter().map(|q| f(q)).fold(f64::INFINITY, f64::min);
            let hi = vs.iter().map(|q| f(q)).fold(f64::NEG_INFINITY, f64::max);
            (lo.floor() as i64 - 1, hi.ceil() as i64 + 1)
        };
        let (a, b) = range(&sx);
        let (c, d) = range(&sy);
        x0 = x0.max(a);
        x1 = x1.min(b);
        y0 = y0.max(c);
        y1 = y1.min(d);
    }
    if x0 > x1 || y0 > y1 {
        return;
    }
    let id = p.tris.len() as u32;
    p.tris.push(Tri {
        v,
        inv,
        tex,
        x0: x0 as u32,
        x1: x1 as u32,
    });
    for row in y0..=y1 {
        p.rows[row as usize].push(id);
    }
}
