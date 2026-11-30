//! Worked example for docs/EXTENDING.md section 3: a seeded triangular prism implementing
//! `Generator`, registered with `Registry::register_generator` and addressed as
//! `proc:prism?height=..&seed=..`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::asset::{MeshData, SceneAsset};
use pck_core::error::IoError;
use pck_io::procedural::{Generator, Params, Rng};
use pck_io::{ImportOptions, Registry};
use std::f32::consts::TAU;

type Tri = [[f32; 3]; 3];

/// Triangular prism along Y, centred on the origin; the seed jitters the corner radii.
pub struct Prism;

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Appends one flat-shaded triangle wound to face away from the origin.
fn push_tri(mesh: &mut MeshData, tri: Tri) {
    let [a, mut b, mut c] = tri;
    let n = cross(sub(b, a), sub(c, a));
    let centroid: [f32; 3] = std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.0);
    if n[0] * centroid[0] + n[1] * centroid[1] + n[2] * centroid[2] < 0.0 {
        std::mem::swap(&mut b, &mut c);
    }
    let n = cross(sub(b, a), sub(c, a));
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-20);
    let n = n.map(|x| x / len);
    let base = mesh.positions.len() as u32;
    mesh.positions.extend([a, b, c]);
    mesh.normals.get_or_insert_with(Vec::new).extend([n; 3]);
    mesh.indices.extend([base, base + 1, base + 2]);
}

impl Generator for Prism {
    fn name(&self) -> &'static str {
        "prism"
    }

    fn describe(&self) -> &'static str {
        "prism: height=1.0, color, seed=17 (corner radii jittered by +-10%)"
    }

    fn generate(&self, params: &Params) -> Result<SceneAsset, IoError> {
        if let Some(key) = params
            .unknown_keys(&["height", "color", "seed"])
            .into_iter()
            .next()
        {
            return Err(IoError::Unsupported(format!("unknown parameter '{key}'")));
        }
        let height = params.f32("height", 1.0)?;
        if height <= 0.0 {
            return Err(IoError::Unsupported(format!(
                "parameter 'height': {height} must be positive"
            )));
        }
        let mut rng = Rng::new(params.seed()?);
        let corner = |i: usize, y: f32, r: f32| {
            let a = TAU * i as f32 / 3.0;
            [r * a.cos(), y, r * a.sin()]
        };
        let radii: [f32; 3] = std::array::from_fn(|_| rng.range(0.9, 1.1));
        let top: [[f32; 3]; 3] = std::array::from_fn(|i| corner(i, height / 2.0, radii[i]));
        let bottom: [[f32; 3]; 3] = std::array::from_fn(|i| corner(i, -height / 2.0, radii[i]));
        let mut mesh = MeshData {
            name: "prism".to_string(),
            ..MeshData::default()
        };
        push_tri(&mut mesh, [top[0], top[1], top[2]]);
        push_tri(&mut mesh, [bottom[0], bottom[1], bottom[2]]);
        for i in 0..3 {
            let j = (i + 1) % 3;
            push_tri(&mut mesh, [top[i], top[j], bottom[j]]);
            push_tri(&mut mesh, [top[i], bottom[j], bottom[i]]);
        }
        if params.has("color") {
            let c = params.color("color", [255; 4])?;
            mesh.colors = Some(vec![c; mesh.positions.len()]);
        }
        let asset = SceneAsset {
            meshes: vec![mesh],
            source_format: "proc".to_string(),
            ..SceneAsset::default()
        };
        asset.validate()?;
        Ok(asset)
    }
}

/// Every position and index as little-endian bytes, for byte-identity comparison.
fn bytes(asset: &SceneAsset) -> Vec<u8> {
    let m = &asset.meshes[0];
    let mut out = Vec::new();
    for p in m.positions.iter().flatten() {
        out.extend_from_slice(&p.to_le_bytes());
    }
    for n in m.normals.iter().flatten().flatten() {
        out.extend_from_slice(&n.to_le_bytes());
    }
    for i in &m.indices {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

fn main() {
    let mut registry = Registry::with_defaults();
    registry.register_generator(Box::new(Prism));
    let opts = ImportOptions::default();

    let a = registry
        .import_uri("proc:prism?height=2.5&seed=17", &opts)
        .unwrap();
    let b = registry
        .import_uri("proc:prism?height=2.5&seed=17", &opts)
        .unwrap();
    assert_eq!(bytes(&a), bytes(&b), "same seed must give identical bytes");

    let other = registry
        .import_uri("proc:prism?height=2.5&seed=18", &opts)
        .unwrap();
    assert_ne!(bytes(&a), bytes(&other), "a different seed must differ");

    a.validate().unwrap();
    let mesh = &a.meshes[0];
    assert_eq!(mesh.positions.len(), 24);
    assert_eq!(mesh.indices.len(), 24);
    assert_eq!(mesh.normals.as_ref().unwrap().len(), 24);
    let bounds = a.bounds();
    assert!((bounds.max[1] - bounds.min[1] - 2.5).abs() < 1e-6);

    let tinted = registry
        .import_uri("proc:prism?color=ff8000&seed=17", &opts)
        .unwrap();
    assert_eq!(
        tinted.meshes[0].colors.as_ref().unwrap()[0],
        [255, 128, 0, 255]
    );

    for bad in [
        "proc:prism?height=0",
        "proc:prism?depth=1",
        "proc:prism?seed=x",
    ] {
        assert!(registry.import_uri(bad, &opts).is_err(), "{bad}");
    }
    assert!(registry.generators().any(|g| g.name() == "prism"));

    println!(
        "prism: {} vertices, {} triangles, height {:.3}, {} bytes per generation",
        mesh.positions.len(),
        mesh.indices.len() / 3,
        bounds.max[1] - bounds.min[1],
        bytes(&a).len()
    );
}
