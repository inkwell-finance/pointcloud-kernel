//! The V fidelity shapes: cube, sphere, torus and the textured cube, plus the Fibonacci
//! cloud colours shared with workload M.

use std::f64::consts::{PI, TAU};

use glam::Mat4;
use pck_core::asset::{Geometry, Material, MeshData, Node, SceneAsset, Texture};

/// Face colours (sRGB8, values 48/208): red, green, blue, cyan, magenta, yellow.
const FACE_COLORS: [[u8; 4]; 6] = [
    [208, 48, 48, 255],
    [48, 208, 48, 255],
    [48, 48, 208, 255],
    [48, 208, 208, 255],
    [208, 48, 208, 255],
    [208, 208, 48, 255],
];

/// Face frames `(normal, u axis, v axis)` with `u x v = normal`: +X, -X, +Y, -Y, +Z, -Z.
const FACES: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
    ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
    ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
    ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
    ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
];

/// Corner signs `(su, sv)` of a face quad, counter-clockwise seen from outside.
const CORNERS: [(f32, f32); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];

/// Colour of the V sphere gradient at a point of the unit sphere: `round(127.5 (p + 1))` on
/// x and y, 128 on blue.
pub(super) fn sphere_color(x: f64, y: f64) -> [u8; 4] {
    let ch = |c: f64| (127.5 * (c + 1.0)).round().clamp(0.0, 255.0) as u8;
    [ch(x), ch(y), 128, 255]
}

/// Cube of edge `side` centred at the origin: 24 vertices, flat normals, one colour per face.
pub(super) fn cube_mesh(side: f32) -> MeshData {
    let h = 0.5 * side;
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut colors = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (f, (n, u, v)) in FACES.iter().enumerate() {
        let base = positions.len() as u32;
        for (su, sv) in CORNERS {
            positions.push([
                h * (n[0] + su * u[0] + sv * v[0]),
                h * (n[1] + su * u[1] + sv * v[1]),
                h * (n[2] + su * u[2] + sv * v[2]),
            ]);
            normals.push(*n);
            colors.push(FACE_COLORS[f]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData {
        name: "cube".into(),
        positions,
        indices,
        normals: Some(normals),
        colors: Some(colors),
        ..MeshData::default()
    }
}

/// Unit sphere of 128 longitudes x 64 latitudes centred at `centre`: `129 x 65` vertices
/// (duplicated seam and pole rings), radial normals, the V gradient colours.
pub(super) fn sphere_mesh(centre: [f32; 3]) -> MeshData {
    const LON: u32 = 128;
    const LAT: u32 = 64;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut colors = Vec::new();
    for j in 0..=LAT {
        let theta = PI * f64::from(j) / f64::from(LAT);
        for i in 0..=LON {
            let phi = TAU * f64::from(i) / f64::from(LON);
            let p = [
                theta.sin() * phi.cos(),
                theta.cos(),
                theta.sin() * phi.sin(),
            ];
            positions.push([
                p[0] as f32 + centre[0],
                p[1] as f32 + centre[1],
                p[2] as f32 + centre[2],
            ]);
            normals.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            colors.push(sphere_color(p[0], p[1]));
        }
    }
    let mut indices = Vec::new();
    for j in 0..LAT {
        for i in 0..LON {
            let a = j * (LON + 1) + i;
            let (b, c) = (a + 1, a + LON + 1);
            let d = c + 1;
            if j != 0 {
                indices.extend_from_slice(&[a, b, c]);
            }
            if j != LAT - 1 {
                indices.extend_from_slice(&[b, d, c]);
            }
        }
    }
    MeshData {
        name: "sphere".into(),
        positions,
        indices,
        normals: Some(normals),
        colors: Some(colors),
        ..MeshData::default()
    }
}

/// Torus (major 1, minor 0.32) about the Y axis with 160 x 48 segments, smooth normals and
/// eight longitudinal bands alternating `(80,160,208)` / `(208,128,64)`. Every band owns its
/// vertex columns and the tube seam is duplicated, so colours never blend across a split.
pub(super) fn torus_mesh() -> MeshData {
    const BANDS: u32 = 8;
    const PER_BAND: u32 = 20;
    const COLUMNS: u32 = PER_BAND + 1;
    const RING: u32 = 48;
    const ROWS: u32 = RING + 1;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut colors = Vec::new();
    for band in 0..BANDS {
        let color = if band % 2 == 0 {
            [80, 160, 208, 255]
        } else {
            [208, 128, 64, 255]
        };
        for c in 0..COLUMNS {
            let u = TAU * f64::from(band * PER_BAND + c) / f64::from(BANDS * PER_BAND);
            for j in 0..ROWS {
                let v = TAU * f64::from(j) / f64::from(RING);
                let ring = 1.0 + 0.32 * v.cos();
                positions.push([
                    (ring * u.cos()) as f32,
                    (0.32 * v.sin()) as f32,
                    (ring * u.sin()) as f32,
                ]);
                normals.push([
                    (v.cos() * u.cos()) as f32,
                    v.sin() as f32,
                    (v.cos() * u.sin()) as f32,
                ]);
                colors.push(color);
            }
        }
    }
    let mut indices = Vec::new();
    for band in 0..BANDS {
        for c in 0..PER_BAND {
            for j in 0..RING {
                let a = (band * COLUMNS + c) * ROWS + j;
                let b = a + ROWS;
                indices.extend_from_slice(&[a, a + 1, b, b, a + 1, b + 1]);
            }
        }
    }
    MeshData {
        name: "torus".into(),
        positions,
        indices,
        normals: Some(normals),
        colors: Some(colors),
        ..MeshData::default()
    }
}

/// The textured cube as an in-memory asset: unit cube, white vertex colours, full-face UVs,
/// one material using a 32 x 32 sRGB texture `round(255 (u, v, .5 + .25 sin(4 pi u) cos(4 pi v)))`
/// sampled at texel centres, and one identity node.
pub(super) fn textured_cube_asset() -> SceneAsset {
    let mut mesh = cube_mesh(1.0);
    mesh.name = "textured_cube".into();
    mesh.colors = Some(vec![[255; 4]; 24]);
    mesh.uvs = Some(
        (0..6)
            .flat_map(|_| CORNERS.map(|(su, sv)| [0.5 * (su + 1.0), 0.5 * (sv + 1.0)]))
            .collect(),
    );
    mesh.material = Some(0);
    let mut rgba8 = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32u32 {
        for x in 0..32u32 {
            let u = (f64::from(x) + 0.5) / 32.0;
            let v = (f64::from(y) + 0.5) / 32.0;
            let b = 0.5 + 0.25 * (4.0 * PI * u).sin() * (4.0 * PI * v).cos();
            for c in [u, v, b] {
                rgba8.push((255.0 * c).round().clamp(0.0, 255.0) as u8);
            }
            rgba8.push(255);
        }
    }
    SceneAsset {
        meshes: vec![mesh],
        materials: vec![Material {
            name: "checker".into(),
            base_color: [1.0; 4],
            base_color_texture: Some(0),
            emissive: [0.0; 3],
        }],
        textures: vec![Texture {
            width: 32,
            height: 32,
            rgba8,
        }],
        nodes: vec![Node {
            name: "textured_cube".into(),
            parent: None,
            local: Mat4::IDENTITY,
            geometry: vec![Geometry::Mesh(0)],
        }],
        source_format: "workloads".into(),
        ..SceneAsset::default()
    }
}
