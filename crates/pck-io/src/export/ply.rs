//! Binary little-endian PLY exporter and the shared scene flattening used by every exporter.

use glam::{Mat3, Mat4, Vec3};
use pck_core::asset::{Geometry, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::Exporter;
use std::io::Write;
use std::path::Path;

/// All geometry of a scene merged into one world-space vertex list.
pub(crate) struct Flat {
    /// World positions including `asset.origin`.
    pub positions: Vec<[f64; 3]>,
    /// Per-vertex normals, present when any contributing geometry has them.
    pub normals: Option<Vec<[f32; 3]>>,
    /// Per-vertex RGBA8, present when any contributing geometry has colours.
    pub colors: Option<Vec<[u8; 4]>>,
    /// Triangle indices over the merged vertex list.
    pub indices: Vec<u32>,
    /// Vertices from this index on are loose points.
    pub point_start: usize,
}

impl Flat {
    /// True when the largest absolute coordinate exceeds the f32-safe range.
    pub(crate) fn is_large(&self) -> bool {
        self.positions
            .iter()
            .any(|p| p.iter().any(|c| c.abs() > 1e5))
    }
}

/// One geometry's vertex attributes, borrowed.
struct Part<'a> {
    positions: &'a [[f32; 3]],
    normals: Option<&'a Vec<[f32; 3]>>,
    colors: Option<&'a Vec<[u8; 4]>>,
}

fn append(
    flat: &mut Flat,
    normals: &mut Vec<[f32; 3]>,
    colors: &mut Vec<[u8; 4]>,
    part: &Part<'_>,
    m: Mat4,
    origin: [f64; 3],
) {
    let m3 = Mat3::from_mat4(m);
    let det = m3.determinant();
    let nm = if det.abs() > 0.0 && det.is_finite() {
        m3.inverse().transpose()
    } else {
        Mat3::IDENTITY
    };
    for (i, p) in part.positions.iter().enumerate() {
        let w = m.transform_point3(Vec3::from(*p));
        flat.positions.push([
            origin[0] + f64::from(w.x),
            origin[1] + f64::from(w.y),
            origin[2] + f64::from(w.z),
        ]);
        if let Some(n) = part.normals.and_then(|n| n.get(i)) {
            let t = (nm * Vec3::from(*n)).normalize_or_zero();
            normals.push(t.to_array());
        }
        colors.push(
            part.colors
                .and_then(|c| c.get(i))
                .copied()
                .unwrap_or([255, 255, 255, 255]),
        );
    }
}

/// Merges every instance of `asset` into world space (meshes first, then loose points).
pub(crate) fn flatten(asset: &SceneAsset) -> Flat {
    let mut flat = Flat {
        positions: Vec::new(),
        normals: None,
        colors: None,
        indices: Vec::new(),
        point_start: 0,
    };
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut colors: Vec<[u8; 4]> = Vec::new();
    let mut any_normals = false;
    let mut any_colors = false;
    let inst = asset.instances();
    for (g, m) in &inst {
        if let Geometry::Mesh(k) = *g {
            let Some(mesh) = asset.meshes.get(k) else {
                continue;
            };
            if mesh.positions.is_empty() {
                continue;
            }
            any_normals |= mesh.normals.is_some();
            any_colors |= mesh.colors.is_some();
            let base = u32::try_from(flat.positions.len()).unwrap_or(u32::MAX);
            let part = Part {
                positions: &mesh.positions,
                normals: mesh.normals.as_ref(),
                colors: mesh.colors.as_ref(),
            };
            append(
                &mut flat,
                &mut normals,
                &mut colors,
                &part,
                *m,
                asset.origin,
            );
            let flip = Mat3::from_mat4(*m).determinant() < 0.0;
            for tri in mesh.indices.chunks_exact(3) {
                if flip {
                    flat.indices
                        .extend_from_slice(&[base + tri[0], base + tri[2], base + tri[1]]);
                } else {
                    flat.indices
                        .extend_from_slice(&[base + tri[0], base + tri[1], base + tri[2]]);
                }
            }
            if mesh.normals.is_none() {
                let mut synth = vec![Vec3::ZERO; mesh.positions.len()];
                for tri in mesh.indices.chunks_exact(3) {
                    let [i0, i1, i2] = if flip {
                        [tri[0] as usize, tri[2] as usize, tri[1] as usize]
                    } else {
                        [tri[0] as usize, tri[1] as usize, tri[2] as usize]
                    };
                    if i0 < synth.len() && i1 < synth.len() && i2 < synth.len() {
                        let w0 = m.transform_point3(Vec3::from(mesh.positions[i0]));
                        let w1 = m.transform_point3(Vec3::from(mesh.positions[i1]));
                        let w2 = m.transform_point3(Vec3::from(mesh.positions[i2]));
                        let fnrm = (w1 - w0).cross(w2 - w0);
                        synth[i0] += fnrm;
                        synth[i1] += fnrm;
                        synth[i2] += fnrm;
                    }
                }
                for s in synth {
                    let n = s.normalize_or_zero();
                    normals.push(if n.length_squared() > 0.0 {
                        n.to_array()
                    } else {
                        [0.0, 0.0, 1.0]
                    });
                }
            }
        }
    }
    flat.point_start = flat.positions.len();
    for (g, m) in &inst {
        if let Geometry::Points(k) = *g {
            let Some(pts) = asset.points.get(k) else {
                continue;
            };
            if pts.positions.is_empty() {
                continue;
            }
            any_normals |= pts.normals.is_some();
            any_colors |= pts.colors.is_some();
            let part = Part {
                positions: &pts.positions,
                normals: pts.normals.as_ref(),
                colors: pts.colors.as_ref(),
            };
            append(
                &mut flat,
                &mut normals,
                &mut colors,
                &part,
                *m,
                asset.origin,
            );
            if pts.normals.is_none() {
                normals.extend(std::iter::repeat_n([0.0, 0.0, 1.0], pts.positions.len()));
            }
        }
    }
    if any_normals && normals.len() == flat.positions.len() && !normals.is_empty() {
        flat.normals = Some(normals);
    }
    if any_colors {
        flat.colors = Some(colors);
    }
    flat
}

/// Flattens `asset`, failing when it holds no vertices.
pub(crate) fn flatten_nonempty(asset: &SceneAsset) -> Result<Flat, IoError> {
    let flat = flatten(asset);
    if flat.positions.is_empty() {
        return Err(IoError::Unsupported("nothing to export".into()));
    }
    Ok(flat)
}

/// Writes binary little-endian PLY.
pub struct PlyExporter;

impl Exporter for PlyExporter {
    fn name(&self) -> &'static str {
        "ply"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["ply"]
    }

    fn export(&self, asset: &SceneAsset, path: &Path) -> Result<(), IoError> {
        let flat = flatten_nonempty(asset)?;
        let big = flat.is_large();
        let ft = if big { "double" } else { "float" };
        let mut h =
            String::from("ply\nformat binary_little_endian 1.0\ncomment pointcloud-kernel\n");
        h.push_str(&format!("element vertex {}\n", flat.positions.len()));
        for a in ["x", "y", "z"] {
            h.push_str(&format!("property {ft} {a}\n"));
        }
        if flat.normals.is_some() {
            for a in ["nx", "ny", "nz"] {
                h.push_str(&format!("property float {a}\n"));
            }
        }
        if flat.colors.is_some() {
            for a in ["red", "green", "blue", "alpha"] {
                h.push_str(&format!("property uchar {a}\n"));
            }
        }
        let tris = flat.indices.len() / 3;
        if tris > 0 {
            h.push_str(&format!(
                "element face {tris}\nproperty list uchar int vertex_indices\n"
            ));
        }
        h.push_str("end_header\n");
        let mut buf: Vec<u8> = Vec::with_capacity(h.len() + flat.positions.len() * 28);
        buf.extend_from_slice(h.as_bytes());
        for (i, p) in flat.positions.iter().enumerate() {
            for c in p {
                if big {
                    buf.extend_from_slice(&c.to_le_bytes());
                } else {
                    #[allow(clippy::cast_possible_truncation)]
                    buf.extend_from_slice(&(*c as f32).to_le_bytes());
                }
            }
            if let Some(n) = flat.normals.as_ref().and_then(|n| n.get(i)) {
                for c in n {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
            if let Some(c) = flat.colors.as_ref().and_then(|c| c.get(i)) {
                buf.extend_from_slice(c);
            }
        }
        for t in flat.indices.chunks_exact(3) {
            buf.push(3);
            for i in t {
                buf.extend_from_slice(&i32::try_from(*i).unwrap_or(i32::MAX).to_le_bytes());
            }
        }
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(&buf)?;
        f.flush()?;
        Ok(())
    }
}
