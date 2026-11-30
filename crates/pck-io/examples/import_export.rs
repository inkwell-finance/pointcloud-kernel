//! Standalone pck-io example: PLY round trip, a procedural sphere and a custom importer.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;

use pck_core::asset::{MeshData, PointData, SceneAsset};
use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};
use pck_io::Registry;

/// A made-up format: files starting with `PCKDEMO` hold three points of a line.
struct DemoImporter;

impl Importer for DemoImporter {
    fn name(&self) -> &'static str {
        "pckdemo"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["pckdemo"]
    }

    fn sniff(&self, head: &[u8]) -> bool {
        head.starts_with(b"PCKDEMO")
    }

    fn import(&self, _path: &Path, _opts: &ImportOptions) -> Result<SceneAsset, IoError> {
        Ok(SceneAsset::single_points(PointData {
            name: "demo".into(),
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            normals: None,
            colors: None,
            radii: None,
            weight: 1.0,
        }))
    }
}

fn counts(asset: &SceneAsset) -> (usize, usize) {
    let vertices = asset.meshes.iter().map(|m| m.positions.len()).sum();
    let triangles = asset.meshes.iter().map(|m| m.indices.len() / 3).sum();
    (vertices, triangles)
}

fn main() {
    let registry = Registry::with_defaults();
    let opts = ImportOptions::default();
    let dir = std::env::temp_dir();

    // (1) A coloured quad as two triangles: export to binary PLY, import it back.
    let quad = SceneAsset::single_mesh(MeshData {
        name: "quad".into(),
        positions: vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.5],
            [0.0, 1.0, 0.5],
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        colors: Some(vec![
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ]),
        ..MeshData::default()
    });
    let ply = dir.join(format!("pck_import_export_{}.ply", std::process::id()));
    registry.export(&quad, &ply).expect("export PLY");
    let back = registry.import(&ply, &opts).expect("import PLY");
    std::fs::remove_file(&ply).expect("remove temp PLY");
    let (vertices, triangles) = counts(&back);
    println!("ply round trip: {vertices} vertices, {triangles} triangles");
    assert_eq!(vertices, 4);
    assert_eq!(triangles, 2);
    let (a, b) = (quad.bounds(), back.bounds());
    let bounds_err = (0..3)
        .flat_map(|k| [(a.min[k] - b.min[k]).abs(), (a.max[k] - b.max[k]).abs()])
        .fold(0.0f32, f32::max);
    println!(
        "bounds {:?}..{:?}, max difference {bounds_err:e}",
        b.min, b.max
    );
    assert!(bounds_err <= 1e-6, "bounds differ by {bounds_err}");

    // (1b) Workload F mesh payload (quad + triangle sharing positions) written by hand as OBJ
    // and as ASCII PLY; both importers must give 5 vertices, 3 triangles and these bounds.
    let verts = [
        [0.0f32, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 3.0],
    ];
    let mut obj = String::new();
    for v in verts {
        obj += &format!("v {} {} {}\n", v[0], v[1], v[2]);
    }
    obj += "f 1 2 3 4\nf 1 2 5\n";
    let mut plyt = String::from("ply\nformat ascii 1.0\nelement vertex 5\nproperty float x\nproperty float y\nproperty float z\nelement face 2\nproperty list uchar int vertex_indices\nend_header\n");
    for v in verts {
        plyt += &format!("{} {} {}\n", v[0], v[1], v[2]);
    }
    plyt += "4 0 1 2 3\n3 0 1 4\n";
    for (ext, text) in [("obj", &obj), ("ply", &plyt)] {
        let path = dir.join(format!("pck_f_pack_{}.{ext}", std::process::id()));
        std::fs::write(&path, text).expect("write F file");
        let asset = registry.import(&path, &opts).expect("import F mesh");
        std::fs::remove_file(&path).expect("remove F file");
        let (v, t) = counts(&asset);
        let b = asset.bounds();
        println!(
            "F {ext}: {v} vertices, {t} triangles, bounds {:?}..{:?}",
            b.min, b.max
        );
        assert_eq!((v, t), (5, 3), "{ext} counts");
        assert_eq!((b.min, b.max), ([0.0; 3], [2.0, 1.0, 3.0]), "{ext} bounds");
        let mut sorted: Vec<[f32; 3]> = asset.meshes[0].positions.clone();
        sorted.sort_by(|p, q| p.partial_cmp(q).expect("finite"));
        let mut want = verts.to_vec();
        want.sort_by(|p, q| p.partial_cmp(q).expect("finite"));
        assert_eq!(sorted, want, "{ext} positions");
        // Export round trip through binary PLY keeps the counts.
        let out = dir.join(format!("pck_f_pack_rt_{}_{ext}.ply", std::process::id()));
        registry.export(&asset, &out).expect("export F");
        let again = registry.import(&out, &opts).expect("re-import F");
        std::fs::remove_file(&out).expect("remove F export");
        assert_eq!(counts(&again), (5, 3), "{ext} round trip");
    }

    // (2) The procedural unit sphere: every vertex lies on radius 1.
    let sphere = registry
        .import_uri("proc:sphere", &opts)
        .expect("proc:sphere");
    let radius_err = sphere
        .meshes
        .iter()
        .flat_map(|m| m.positions.iter())
        .chain(sphere.points.iter().flat_map(|p| p.positions.iter()))
        .map(|p| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0).abs())
        .fold(0.0f32, f32::max);
    let (sv, st) = counts(&sphere);
    println!("proc:sphere: {sv} vertices, {st} triangles, max radius error {radius_err:e}");
    assert!(sv > 0 && st > 0);
    assert!(radius_err <= 1e-5, "radius error {radius_err}");

    // (3) A custom importer for a made-up extension is chosen by sniffing and by extension.
    let mut custom = Registry::with_defaults();
    custom.register_importer(Box::new(DemoImporter));
    let demo = dir.join(format!("pck_import_export_{}.pckdemo", std::process::id()));
    std::fs::write(&demo, b"PCKDEMO\n").expect("write demo file");
    let chosen = custom
        .importer_for(&demo, b"PCKDEMO\n")
        .map(|i| i.name())
        .unwrap_or("none");
    let by_extension = custom
        .importer_for(&demo, b"")
        .map(|i| i.name())
        .unwrap_or("none");
    let loaded = custom.import(&demo, &opts).expect("import demo file");
    std::fs::remove_file(&demo).expect("remove temp demo file");
    println!(
        "custom importer chosen by sniff: {chosen}, by extension: {by_extension}, points: {}",
        loaded
            .points
            .iter()
            .map(|p| p.positions.len())
            .sum::<usize>()
    );
    assert_eq!(chosen, "pckdemo");
    assert_eq!(by_extension, "pckdemo");
    assert_eq!(loaded.points[0].positions.len(), 3);
    assert!(custom.import_extensions().contains(&"pckdemo"));

    println!("import_export: all checks passed");
}
