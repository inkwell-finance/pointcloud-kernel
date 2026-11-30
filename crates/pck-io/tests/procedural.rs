//! Procedural generators: shapes, determinism, edge ribbons, parameter errors, extensibility.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use pck_core::asset::{MeshData, SceneAsset};
use pck_io::procedural::{
    default_generators, edge_ribbons, generate, mesh_area, Generator, Params,
};
use pck_io::IoError;

fn make(spec: &str) -> Result<SceneAsset, IoError> {
    let gens = default_generators();
    generate(spec, gens.iter().map(|g| g.as_ref()))
}

fn build(spec: &str) -> SceneAsset {
    make(spec).unwrap()
}

fn assert_same(a: &SceneAsset, b: &SceneAsset) {
    assert_eq!(a.meshes.len(), b.meshes.len());
    for (x, y) in a.meshes.iter().zip(&b.meshes) {
        assert_eq!(x.name, y.name);
        assert_eq!(x.positions, y.positions);
        assert_eq!(x.indices, y.indices);
        assert_eq!(x.normals, y.normals);
        assert_eq!(x.colors, y.colors);
        assert_eq!(x.weight, y.weight);
    }
}

#[test]
fn every_default_generator_is_valid_finite_and_deterministic() {
    let gens = default_generators();
    let names: Vec<&str> = gens.iter().map(|g| g.name()).collect();
    assert_eq!(names.len(), 3);
    for expected in ["octahedron", "sphere", "torus"] {
        assert!(names.contains(&expected), "missing generator {expected}");
    }
    for g in &gens {
        assert!(!g.describe().is_empty());
        let params = Params::parse("seed=17").unwrap();
        let a = g.generate(&params).unwrap();
        let b = g.generate(&params).unwrap();
        a.validate().unwrap();
        assert_eq!(a.source_format, "proc");
        assert!(
            !a.meshes[0].indices.is_empty(),
            "{} has no triangle",
            g.name()
        );
        for m in &a.meshes {
            assert!(m.positions.iter().flatten().all(|c| c.is_finite()));
            let normals = m.normals.as_ref().expect("normals present");
            assert_eq!(normals.len(), m.positions.len());
            assert!(normals.iter().flatten().all(|c| c.is_finite()));
        }
        assert_same(&a, &b);
    }
}

#[test]
fn octahedron_edges_carry_their_share_of_the_mass() {
    let asset = build("octahedron?radius=1&edge_share=0.3");
    assert_eq!(asset.meshes.len(), 2);
    let faces = &asset.meshes[0];
    let edges = &asset.meshes[1];
    assert_eq!(edges.name, "edges");
    let face_mass = mesh_area(faces);
    let edge_mass = mesh_area(edges) * f64::from(edges.weight);
    assert!((edge_mass / (edge_mass + face_mass) - 0.3).abs() < 1e-5);
    // 12 edges, two ribbons of 4 vertices each.
    assert_eq!(edges.positions.len(), 12 * 2 * 4);
}

#[test]
fn octahedron_has_eight_faces_on_the_axes() {
    let asset = build("octahedron?radius=1.5&edge_share=0");
    let m = &asset.meshes[0];
    assert_eq!(m.indices.len(), 8 * 3);
    for p in &m.positions {
        let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        assert!((d - 1.5).abs() < 1e-6);
        assert_eq!(p.iter().filter(|c| **c != 0.0).count(), 1);
    }
}

#[test]
fn sphere_vertices_lie_on_the_unit_sphere() {
    let asset = build("sphere");
    let m = &asset.meshes[0];
    assert_eq!(asset.meshes.len(), 1);
    for (p, n) in m.positions.iter().zip(m.normals.as_ref().unwrap()) {
        let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        assert!((d - 1.0).abs() < 1e-5);
        for (pc, nc) in p.iter().zip(n) {
            assert!((pc - nc).abs() < 1e-5);
        }
    }
    let area = mesh_area(m);
    assert!((area / (4.0 * PI) - 1.0).abs() < 0.01, "{area}");
    // No degenerate triangle: every triangle has positive area.
    for t in m.indices.chunks_exact(3) {
        let single = MeshData {
            positions: t.iter().map(|&i| m.positions[i as usize]).collect(),
            indices: vec![0, 1, 2],
            ..MeshData::default()
        };
        assert!(mesh_area(&single) > 0.0);
    }
    // Triangles wind counter-clockwise seen from outside.
    for t in m.indices.chunks_exact(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| m.positions[i as usize]);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        assert!(n[0] * a[0] + n[1] * a[1] + n[2] * a[2] > 0.0);
    }
}

#[test]
fn torus_area_matches_the_analytic_value() {
    let asset = build("torus?major=1.5&minor=0.4");
    let area = mesh_area(&asset.meshes[0]);
    let expected = 4.0 * PI * PI * 1.5 * 0.4;
    assert!((area / expected - 1.0).abs() < 0.01, "{area} vs {expected}");
    let default_area = mesh_area(&build("torus").meshes[0]);
    let expected = 4.0 * PI * PI * 0.32;
    assert!((default_area / expected - 1.0).abs() < 0.01);
}

#[test]
fn edge_ribbons_hit_the_requested_mass_share() {
    let mut v = Vec::new();
    for i in 0..8_u32 {
        v.push([
            f32::from(u8::from(i & 1 != 0)),
            f32::from(u8::from(i & 2 != 0)),
            f32::from(u8::from(i & 4 != 0)),
        ]);
    }
    let mut edges = Vec::new();
    for a in 0..8_usize {
        for b in a + 1..8 {
            if matches!(a ^ b, 1 | 2 | 4) {
                edges.push((v[a], v[b]));
            }
        }
    }
    assert_eq!(edges.len(), 12);
    let ribbons = edge_ribbons(&edges, 0.01, 6.0, 0.3).unwrap();
    let mass = mesh_area(&ribbons) * f64::from(ribbons.weight);
    assert!((mass - 0.3 / 0.7 * 6.0).abs() < 1e-4, "{mass}");
    // Two ribbons per edge, each of area edge length x width.
    assert!((mesh_area(&ribbons) - 12.0 * 2.0 * 0.01).abs() < 1e-6);
    assert!(edge_ribbons(&edges, 0.01, 6.0, 0.0).is_none());
    assert!(edge_ribbons(&[], 0.01, 6.0, 0.3).is_none());
}

#[test]
fn colour_parameter_colours_every_vertex() {
    let asset = build("octahedron?color=ff8000");
    for m in &asset.meshes {
        let colors = m.colors.as_ref().unwrap();
        assert_eq!(colors.len(), m.positions.len());
        assert!(colors.iter().all(|c| *c == [255, 128, 0, 255]));
    }
    assert!(build("octahedron").meshes[0].colors.is_none());
    assert!(matches!(
        make("octahedron?color=zzz"),
        Err(IoError::Parse { .. })
    ));
}

#[test]
fn generate_reports_bad_specs() {
    match make("nonesuch") {
        Err(IoError::Unsupported(m)) => assert!(m.contains("nonesuch"), "{m}"),
        other => panic!("unexpected {other:?}"),
    }
    match make("octahedron?bogus=1") {
        Err(IoError::Unsupported(m)) => assert!(m.contains("bogus"), "{m}"),
        other => panic!("unexpected {other:?}"),
    }
    match make("octahedron?radius=abc") {
        Err(IoError::Parse { format, .. }) => assert_eq!(format, "proc"),
        other => panic!("unexpected {other:?}"),
    }
    assert!(matches!(
        make("octahedron?radius"),
        Err(IoError::Parse { .. })
    ));
}

#[test]
fn params_parse_typed_values() {
    let p = Params::parse("a=1.5&b=7&c=true&d=#10ff20&seed=4").unwrap();
    assert_eq!(p.f32("a", 0.0).unwrap(), 1.5);
    assert_eq!(p.u32("b", 0).unwrap(), 7);
    assert!(p.bool("c", false).unwrap());
    assert_eq!(p.color("d", [0; 4]).unwrap(), [0x10, 0xff, 0x20, 255]);
    assert_eq!(p.seed().unwrap(), 4);
    assert_eq!(p.f32("missing", 2.5).unwrap(), 2.5);
    assert_eq!(Params::parse("").unwrap().seed().unwrap(), 17);
    assert_eq!(p.unknown_keys(&["a", "b", "seed"]), vec!["c", "d"]);
}

struct Prism;

impl Generator for Prism {
    fn name(&self) -> &'static str {
        "prism"
    }

    fn describe(&self) -> &'static str {
        "prism: height=1"
    }

    fn generate(&self, params: &Params) -> Result<SceneAsset, IoError> {
        let h = params.f32("height", 1.0)?;
        let mut positions = Vec::new();
        for y in [0.0, h] {
            for k in 0..3_u8 {
                let a = f32::from(k) * std::f32::consts::TAU / 3.0;
                positions.push([a.cos(), y, a.sin()]);
            }
        }
        let indices = vec![
            0, 2, 1, 3, 4, 5, 0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4, 2, 0, 3, 2, 3, 5,
        ];
        Ok(SceneAsset {
            meshes: vec![MeshData {
                name: "prism".into(),
                positions,
                indices,
                ..MeshData::default()
            }],
            source_format: "proc".into(),
            ..SceneAsset::default()
        })
    }
}

#[test]
fn a_third_party_generator_is_found_by_name() {
    let defaults = default_generators();
    let prism = Prism;
    let all = defaults
        .iter()
        .map(|g| g.as_ref())
        .chain(std::iter::once(&prism as &dyn Generator));
    let asset = generate("prism?height=2", all).unwrap();
    asset.validate().unwrap();
    assert_eq!(asset.meshes[0].indices.len(), 8 * 3);
    let top = asset.meshes[0]
        .positions
        .iter()
        .map(|p| p[1])
        .fold(0.0, f32::max);
    assert_eq!(top, 2.0);
}
