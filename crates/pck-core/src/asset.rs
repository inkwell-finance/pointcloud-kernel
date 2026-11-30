//! CPU-side import result: meshes, point clouds, materials and a node hierarchy.

use crate::error::CoreError;
use crate::math::Aabb;
use glam::Mat4;

/// A triangle mesh.
#[derive(Clone, Debug)]
pub struct MeshData {
    /// Display name.
    pub name: String,
    /// Vertex positions.
    pub positions: Vec<[f32; 3]>,
    /// Triangle list; length is a multiple of 3, every index `< positions.len()`.
    pub indices: Vec<u32>,
    /// Per-vertex normals.
    pub normals: Option<Vec<[f32; 3]>>,
    /// Per-vertex sRGB8 + alpha colors.
    pub colors: Option<Vec<[u8; 4]>>,
    /// Per-vertex texture coordinates.
    pub uvs: Option<Vec<[f32; 2]>>,
    /// Index into `SceneAsset::materials`.
    pub material: Option<usize>,
    /// Mass multiplier for sampling density; 1.0 = area-proportional.
    pub weight: f32,
}

impl Default for MeshData {
    fn default() -> Self {
        Self {
            name: String::new(),
            positions: Vec::new(),
            indices: Vec::new(),
            normals: None,
            colors: None,
            uvs: None,
            material: None,
            weight: 1.0,
        }
    }
}

/// A point cloud.
#[derive(Clone, Debug)]
pub struct PointData {
    /// Display name.
    pub name: String,
    /// Point positions.
    pub positions: Vec<[f32; 3]>,
    /// Per-point normals.
    pub normals: Option<Vec<[f32; 3]>>,
    /// Per-point sRGB8 + alpha colors.
    pub colors: Option<Vec<[u8; 4]>>,
    /// Surfel radius per point if known.
    pub radii: Option<Vec<f32>>,
    /// Mass multiplier for sampling density; 1.0 = area-proportional.
    pub weight: f32,
}

impl Default for PointData {
    fn default() -> Self {
        Self {
            name: String::new(),
            positions: Vec::new(),
            normals: None,
            colors: None,
            radii: None,
            weight: 1.0,
        }
    }
}

/// A surface material.
#[derive(Clone, Debug, Default)]
pub struct Material {
    /// Display name.
    pub name: String,
    /// Linear RGBA base color.
    pub base_color: [f32; 4],
    /// Index into `SceneAsset::textures`.
    pub base_color_texture: Option<usize>,
    /// Linear emissive color.
    pub emissive: [f32; 3],
}

/// An RGBA8 texture.
#[derive(Clone, Debug, Default)]
pub struct Texture {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// sRGB pixels, row-major, top-left origin.
    pub rgba8: Vec<u8>,
}

/// Reference from a node to geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geometry {
    /// Index into `SceneAsset::meshes`.
    Mesh(usize),
    /// Index into `SceneAsset::points`.
    Points(usize),
}

/// A node of the scene hierarchy.
#[derive(Clone, Debug, Default)]
pub struct Node {
    /// Display name.
    pub name: String,
    /// Parent node index; `None` for roots.
    pub parent: Option<usize>,
    /// Transform relative to the parent.
    pub local: Mat4,
    /// Geometry instanced by this node.
    pub geometry: Vec<Geometry>,
}

/// A complete imported scene.
#[derive(Clone, Debug, Default)]
pub struct SceneAsset {
    /// Triangle meshes.
    pub meshes: Vec<MeshData>,
    /// Point clouds.
    pub points: Vec<PointData>,
    /// Materials.
    pub materials: Vec<Material>,
    /// Textures.
    pub textures: Vec<Texture>,
    /// Node hierarchy; empty means every geometry is instanced once at identity.
    pub nodes: Vec<Node>,
    /// World = origin + position (large-coordinate formats recenter here).
    pub origin: [f64; 3],
    /// Importer name, e.g. `"gltf"`.
    pub source_format: String,
}

fn bad(msg: String) -> CoreError {
    CoreError::InvalidAsset(msg)
}

fn check_len<T>(what: &str, name: &str, v: &Option<Vec<T>>, n: usize) -> Result<(), CoreError> {
    match v {
        Some(v) if v.len() != n => Err(bad(format!(
            "{name}: {what} length {} does not match position count {n}",
            v.len()
        ))),
        _ => Ok(()),
    }
}

fn check_finite(name: &str, positions: &[[f32; 3]]) -> Result<(), CoreError> {
    match positions
        .iter()
        .position(|p| p.iter().any(|c| !c.is_finite()))
    {
        Some(i) => Err(bad(format!("{name}: non-finite position at index {i}"))),
        None => Ok(()),
    }
}

fn check_weight(name: &str, w: f32) -> Result<(), CoreError> {
    if w.is_finite() && w > 0.0 {
        Ok(())
    } else {
        Err(bad(format!(
            "{name}: weight {w} must be finite and positive"
        )))
    }
}

impl SceneAsset {
    /// Checks every structural invariant of the asset.
    pub fn validate(&self) -> Result<(), CoreError> {
        for (i, m) in self.meshes.iter().enumerate() {
            let name = format!("mesh {i} ({})", m.name);
            let n = m.positions.len();
            check_finite(&name, &m.positions)?;
            check_weight(&name, m.weight)?;
            if m.indices.len() % 3 != 0 {
                return Err(bad(format!(
                    "{name}: index count {} is not a multiple of 3",
                    m.indices.len()
                )));
            }
            if let Some(&ix) = m.indices.iter().find(|&&ix| ix as usize >= n) {
                return Err(bad(format!(
                    "{name}: index {ix} out of range for {n} vertices"
                )));
            }
            check_len("normals", &name, &m.normals, n)?;
            check_len("colors", &name, &m.colors, n)?;
            check_len("uvs", &name, &m.uvs, n)?;
            if let Some(mat) = m.material {
                if mat >= self.materials.len() {
                    return Err(bad(format!("{name}: material {mat} out of range")));
                }
            }
        }
        for (i, p) in self.points.iter().enumerate() {
            let name = format!("points {i} ({})", p.name);
            let n = p.positions.len();
            check_finite(&name, &p.positions)?;
            check_weight(&name, p.weight)?;
            check_len("normals", &name, &p.normals, n)?;
            check_len("colors", &name, &p.colors, n)?;
            check_len("radii", &name, &p.radii, n)?;
        }
        for (i, m) in self.materials.iter().enumerate() {
            if let Some(t) = m.base_color_texture {
                if t >= self.textures.len() {
                    return Err(bad(format!("material {i}: texture {t} out of range")));
                }
            }
        }
        for (i, t) in self.textures.iter().enumerate() {
            let expect = (t.width as usize)
                .checked_mul(t.height as usize)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| {
                    bad(format!(
                        "texture {i}: dimensions {}x{} overflow",
                        t.width, t.height
                    ))
                })?;
            if t.rgba8.len() != expect {
                return Err(bad(format!(
                    "texture {i}: {} bytes, expected {expect}",
                    t.rgba8.len()
                )));
            }
        }
        let nn = self.nodes.len();
        for (i, node) in self.nodes.iter().enumerate() {
            if let Some(p) = node.parent {
                if p >= nn {
                    return Err(bad(format!("node {i}: parent {p} out of range")));
                }
            }
            for g in &node.geometry {
                let ok = match *g {
                    Geometry::Mesh(k) => k < self.meshes.len(),
                    Geometry::Points(k) => k < self.points.len(),
                };
                if !ok {
                    return Err(bad(format!("node {i}: geometry {g:?} out of range")));
                }
            }
        }
        for i in 0..nn {
            let mut cur = self.nodes[i].parent;
            let mut steps = 0;
            while let Some(c) = cur {
                steps += 1;
                if steps > nn {
                    return Err(bad(format!("node {i}: parent cycle")));
                }
                cur = self.nodes[c].parent;
            }
        }
        Ok(())
    }

    /// World matrix of every node (parent chain product; parents may follow children).
    ///
    /// Cycles and out-of-range parents are treated as roots; call [`SceneAsset::validate`] first.
    pub fn world_transforms(&self) -> Vec<Mat4> {
        let n = self.nodes.len();
        let mut out = vec![Mat4::IDENTITY; n];
        let mut state = vec![0u8; n];
        for i in 0..n {
            let mut chain = Vec::new();
            let mut cur = Some(i);
            let mut base = Mat4::IDENTITY;
            while let Some(c) = cur {
                if c >= n || state[c] == 1 {
                    break;
                }
                if state[c] == 2 {
                    base = out[c];
                    break;
                }
                state[c] = 1;
                chain.push(c);
                cur = self.nodes[c].parent;
            }
            for &c in chain.iter().rev() {
                base *= self.nodes[c].local;
                out[c] = base;
                state[c] = 2;
            }
        }
        out
    }

    /// Wraps one mesh as a node-less asset.
    pub fn single_mesh(mesh: MeshData) -> SceneAsset {
        SceneAsset {
            meshes: vec![mesh],
            ..SceneAsset::default()
        }
    }

    /// Wraps one point cloud as a node-less asset.
    pub fn single_points(points: PointData) -> SceneAsset {
        SceneAsset {
            points: vec![points],
            ..SceneAsset::default()
        }
    }

    /// Every geometry paired with its world matrix.
    ///
    /// Node-referenced geometry comes first, in node order; meshes and point sets
    /// referenced by no node follow at identity (meshes first, then points, by index).
    pub fn instances(&self) -> Vec<(Geometry, Mat4)> {
        let world = self.world_transforms();
        let mut mesh_used = vec![false; self.meshes.len()];
        let mut pts_used = vec![false; self.points.len()];
        let mut out = Vec::new();
        for (node, m) in self.nodes.iter().zip(&world) {
            for g in &node.geometry {
                match *g {
                    Geometry::Mesh(k) => {
                        if let Some(u) = mesh_used.get_mut(k) {
                            *u = true;
                        }
                    }
                    Geometry::Points(k) => {
                        if let Some(u) = pts_used.get_mut(k) {
                            *u = true;
                        }
                    }
                }
                out.push((*g, *m));
            }
        }
        for (k, used) in mesh_used.iter().enumerate() {
            if !used {
                out.push((Geometry::Mesh(k), Mat4::IDENTITY));
            }
        }
        for (k, used) in pts_used.iter().enumerate() {
            if !used {
                out.push((Geometry::Points(k), Mat4::IDENTITY));
            }
        }
        out
    }

    /// Bounds of all geometry with node world transforms applied (ignores `origin`).
    ///
    /// Geometry referenced by no node counts at identity.
    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::EMPTY;
        for (g, m) in self.instances() {
            let pos = match g {
                Geometry::Mesh(k) => self.meshes.get(k).map(|d| &d.positions),
                Geometry::Points(k) => self.points.get(k).map(|d| &d.positions),
            };
            for p in pos.into_iter().flatten() {
                b.expand(m.transform_point3((*p).into()).to_array());
            }
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn tri() -> MeshData {
        MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            indices: vec![0, 1, 2],
            ..MeshData::default()
        }
    }

    fn is_invalid(a: &SceneAsset, needle: &str) {
        match a.validate() {
            Err(CoreError::InvalidAsset(m)) => assert!(m.contains(needle), "{m}"),
            other => panic!("expected invalid asset, got {other:?}"),
        }
    }

    #[test]
    fn valid_asset_passes() {
        assert_eq!(SceneAsset::single_mesh(tri()).validate(), Ok(()));
        assert_eq!(MeshData::default().weight, 1.0);
        assert_eq!(PointData::default().weight, 1.0);
    }

    #[test]
    fn rejects_out_of_range_index() {
        let mut m = tri();
        m.indices = vec![0, 1, 3];
        is_invalid(&SceneAsset::single_mesh(m), "out of range");
    }

    #[test]
    fn rejects_normals_length_mismatch() {
        let mut m = tri();
        m.normals = Some(vec![[0.0, 0.0, 1.0]; 2]);
        is_invalid(&SceneAsset::single_mesh(m), "normals length");
    }

    #[test]
    fn rejects_non_finite_position() {
        let mut m = tri();
        m.positions[1][2] = f32::NAN;
        is_invalid(&SceneAsset::single_mesh(m), "non-finite");
    }

    #[test]
    fn rejects_bad_weight() {
        for w in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            let mut m = tri();
            m.weight = w;
            is_invalid(&SceneAsset::single_mesh(m), "weight");
            let p = PointData {
                positions: vec![[0.0; 3]],
                weight: w,
                ..PointData::default()
            };
            is_invalid(&SceneAsset::single_points(p), "weight");
        }
    }

    #[test]
    fn rejects_parent_cycle() {
        let mut a = SceneAsset::single_mesh(tri());
        a.nodes = vec![
            Node {
                parent: Some(1),
                local: Mat4::IDENTITY,
                ..Node::default()
            },
            Node {
                parent: Some(0),
                local: Mat4::IDENTITY,
                ..Node::default()
            },
        ];
        is_invalid(&a, "cycle");
    }

    #[test]
    fn world_transforms_two_level() {
        // child listed before its parent
        let a = SceneAsset {
            nodes: vec![
                Node {
                    parent: Some(1),
                    local: Mat4::from_translation(Vec3::new(0.0, 5.0, 0.0)),
                    ..Node::default()
                },
                Node {
                    parent: None,
                    local: Mat4::from_scale(Vec3::splat(2.0)),
                    ..Node::default()
                },
            ],
            ..SceneAsset::default()
        };
        let w = a.world_transforms();
        assert_eq!(w[1], Mat4::from_scale(Vec3::splat(2.0)));
        let expect = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 10.0, 0.0, 1.0],
        ];
        assert_eq!(w[0].to_cols_array_2d(), expect);
    }

    #[test]
    fn bounds_apply_node_transforms() {
        let mut a = SceneAsset::single_mesh(tri());
        assert_eq!(a.bounds().max, [1.0, 1.0, 0.0]);
        a.nodes = vec![Node {
            local: Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
            geometry: vec![Geometry::Mesh(0)],
            ..Node::default()
        }];
        let b = a.bounds();
        assert_eq!(b.min, [10.0, 0.0, 0.0]);
        assert_eq!(b.max, [11.0, 1.0, 0.0]);
        a.points.push(PointData {
            positions: vec![[-3.0, 0.0, 0.0]],
            ..PointData::default()
        });
        assert_eq!(a.bounds().min, [-3.0, 0.0, 0.0]);
    }

    #[test]
    fn instances_two_nodes_one_mesh_and_unreferenced_points() {
        let a = SceneAsset {
            meshes: vec![tri()],
            points: vec![PointData::default(), PointData::default()],
            nodes: vec![
                Node {
                    parent: Some(1),
                    local: Mat4::from_translation(Vec3::new(0.0, 5.0, 0.0)),
                    geometry: vec![Geometry::Mesh(0)],
                    ..Node::default()
                },
                Node {
                    parent: None,
                    local: Mat4::from_scale(Vec3::splat(2.0)),
                    geometry: vec![Geometry::Mesh(0), Geometry::Points(1)],
                    ..Node::default()
                },
            ],
            ..SceneAsset::default()
        };
        let inst = a.instances();
        let child =
            Mat4::from_scale(Vec3::splat(2.0)) * Mat4::from_translation(Vec3::new(0.0, 5.0, 0.0));
        assert_eq!(inst.len(), 4);
        assert_eq!(inst[0], (Geometry::Mesh(0), child));
        assert_eq!(
            inst[1],
            (Geometry::Mesh(0), Mat4::from_scale(Vec3::splat(2.0)))
        );
        assert_eq!(
            inst[2],
            (Geometry::Points(1), Mat4::from_scale(Vec3::splat(2.0)))
        );
        assert_eq!(inst[3], (Geometry::Points(0), Mat4::IDENTITY));
        assert_eq!(inst[0].1.to_cols_array_2d()[3], [0.0, 10.0, 0.0, 1.0]);
        let flat = SceneAsset::single_mesh(tri());
        assert_eq!(flat.instances(), vec![(Geometry::Mesh(0), Mat4::IDENTITY)]);
    }

    #[test]
    fn rejects_overflowing_texture_dimensions() {
        let mut a = SceneAsset::default();
        a.textures.push(Texture {
            width: 1 << 31,
            height: 1 << 31,
            rgba8: Vec::new(),
        });
        is_invalid(&a, "overflow");
    }
}
