//! Basic shapes: octahedron, sphere, torus.

use std::f32::consts::{PI, TAU};

use pck_core::asset::{MeshData, SceneAsset};
use pck_core::error::IoError;

use super::{assemble, flat_mesh, orient_to_normals, parse_error, Edge, Generator, Params};

type Tri = [[f32; 3]; 3];

/// Flat-shaded polyhedron around the origin, with feature edges, through [`assemble`].
fn polyhedron(
    name: &str,
    tris: &[Tri],
    edges: &[Edge],
    params: &Params,
    default_share: f32,
) -> Result<SceneAsset, IoError> {
    let mesh = flat_mesh(name, tris, [0.0; 3]);
    assemble(name, mesh, edges, params, default_share)
}

fn positive(params: &Params, key: &str, default: f32) -> Result<f32, IoError> {
    let v = params.f32(key, default)?;
    if v > 0.0 {
        Ok(v)
    } else {
        Err(parse_error(format!(
            "parameter '{key}': {v} must be positive"
        )))
    }
}

fn at_least(params: &Params, key: &str, default: u32, min: u32, max: u32) -> Result<u32, IoError> {
    let v = params.u32(key, default)?;
    if (min..=max).contains(&v) {
        Ok(v)
    } else {
        Err(parse_error(format!(
            "parameter '{key}': {v} must be between {min} and {max}"
        )))
    }
}

const MAX_GRID_VERTICES: u64 = 1_048_576;

/// Triangle indices of a `nu x rows` vertex grid (index `row * nu + column`), `u` wrapping.
///
/// With `wrap_v` the rows wrap too (torus); without it the first and last rows are poles whose
/// vertices coincide, and the degenerate triangle at each pole is omitted.
pub(crate) fn grid_indices(nu: u32, rows: u32, wrap_v: bool) -> Result<Vec<u32>, IoError> {
    if nu == 0 || rows == 0 || (!wrap_v && rows < 2) {
        return Ok(Vec::new());
    }
    let vert_count = u64::from(nu) * u64::from(rows);
    if vert_count > u64::from(u32::MAX) {
        return Err(parse_error("grid vertex count overflows u32".into()));
    }
    let quad_rows = if wrap_v { rows } else { rows - 1 };
    let cap = (quad_rows as usize)
        .checked_mul(nu as usize)
        .and_then(|n| n.checked_mul(6))
        .ok_or_else(|| parse_error("grid index count overflows".into()))?;
    let mut indices = Vec::with_capacity(cap);
    for j in 0..quad_rows {
        let j1 = (j + 1) % rows;
        for i in 0..nu {
            let i1 = (i + 1) % nu;
            let (a, b, c, d) = (j * nu + i, j * nu + i1, j1 * nu + i, j1 * nu + i1);
            if wrap_v || j > 0 {
                indices.extend([a, b, c]);
            }
            if wrap_v || j + 2 < rows {
                indices.extend([b, d, c]);
            }
        }
    }
    Ok(indices)
}

/// Octahedron with vertices on the axes.
pub struct Octahedron;

impl Generator for Octahedron {
    fn name(&self) -> &'static str {
        "octahedron"
    }

    fn describe(&self) -> &'static str {
        "octahedron: radius=1.5, edge_share=0, edge_width=0.004, color, seed"
    }

    fn generate(&self, params: &Params) -> Result<SceneAsset, IoError> {
        params.check_keys(&["radius"])?;
        let r = positive(params, "radius", 1.5)?;
        // +x, -x, +y, -y, +z, -z
        let v = [
            [r, 0.0, 0.0],
            [-r, 0.0, 0.0],
            [0.0, r, 0.0],
            [0.0, -r, 0.0],
            [0.0, 0.0, r],
            [0.0, 0.0, -r],
        ];
        let mut tris = Vec::new();
        for &vx in &v[0..2] {
            for &vy in &v[2..4] {
                for &vz in &v[4..6] {
                    tris.push([vx, vy, vz]);
                }
            }
        }
        let mut edges = Vec::new();
        for a in 0..6_usize {
            for b in a + 1..6 {
                if b != (a ^ 1) {
                    edges.push((v[a], v[b]));
                }
            }
        }
        polyhedron("octahedron", &tris, &edges, params, 0.0)
    }
}

/// UV sphere with smooth normals.
pub struct Sphere;

impl Generator for Sphere {
    fn name(&self) -> &'static str {
        "sphere"
    }

    fn describe(&self) -> &'static str {
        "sphere: radius=1, segments=64, rings=32, edge_share=0, edge_width=0.004, color, seed"
    }

    fn generate(&self, params: &Params) -> Result<SceneAsset, IoError> {
        params.check_keys(&["radius", "segments", "rings"])?;
        let radius = positive(params, "radius", 1.0)?;
        let nu = at_least(params, "segments", 64, 3, 4096)?;
        let rows = at_least(params, "rings", 32, 2, 4096)? + 1;
        let total = u64::from(nu) * u64::from(rows);
        if total > MAX_GRID_VERTICES {
            return Err(parse_error(format!(
                "sphere vertex count {total} exceeds maximum {MAX_GRID_VERTICES}"
            )));
        }
        let cap = usize::try_from(total)
            .map_err(|_| parse_error("sphere vertex count overflows".into()))?;
        let mut positions = Vec::with_capacity(cap);
        let mut normals = Vec::with_capacity(cap);
        for j in 0..rows {
            let v = PI * j as f32 / (rows - 1) as f32;
            let (sv, cv) = v.sin_cos();
            for i in 0..nu {
                let (su, cu) = (TAU * i as f32 / nu as f32).sin_cos();
                let dir = [sv * cu, cv, sv * su];
                normals.push(dir);
                positions.push(dir.map(|c| c * radius));
            }
        }
        let mut mesh = MeshData {
            positions,
            indices: grid_indices(nu, rows, false)?,
            normals: Some(normals),
            ..MeshData::default()
        };
        orient_to_normals(&mut mesh);
        assemble("sphere", mesh, &[], params, 0.0)
    }
}

/// Torus around the Y axis with smooth normals.
pub struct Torus;

impl Generator for Torus {
    fn name(&self) -> &'static str {
        "torus"
    }

    fn describe(&self) -> &'static str {
        "torus: major=1, minor=0.32, segments=96, sides=32, edge_share=0, edge_width=0.004, color, seed"
    }

    fn generate(&self, params: &Params) -> Result<SceneAsset, IoError> {
        params.check_keys(&["major", "minor", "segments", "sides"])?;
        let major = positive(params, "major", 1.0)?;
        let minor = positive(params, "minor", 0.32)?;
        let nu = at_least(params, "segments", 96, 3, 4096)?;
        let nv = at_least(params, "sides", 32, 3, 4096)?;
        let total = u64::from(nu) * u64::from(nv);
        if total > MAX_GRID_VERTICES {
            return Err(parse_error(format!(
                "torus vertex count {total} exceeds maximum {MAX_GRID_VERTICES}"
            )));
        }
        let cap = usize::try_from(total)
            .map_err(|_| parse_error("torus vertex count overflows".into()))?;
        let mut positions = Vec::with_capacity(cap);
        let mut normals = Vec::with_capacity(cap);
        for j in 0..nv {
            let (sv, cv) = (TAU * j as f32 / nv as f32).sin_cos();
            for i in 0..nu {
                let (su, cu) = (TAU * i as f32 / nu as f32).sin_cos();
                let ring = major + minor * cv;
                positions.push([ring * cu, minor * sv, ring * su]);
                normals.push([cv * cu, sv, cv * su]);
            }
        }
        let mut mesh = MeshData {
            positions,
            indices: grid_indices(nu, nv, true)?,
            normals: Some(normals),
            ..MeshData::default()
        };
        orient_to_normals(&mut mesh);
        assemble("torus", mesh, &[], params, 0.0)
    }
}
