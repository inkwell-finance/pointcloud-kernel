//! Regression tests for M2a format importer and exporter geometry fixes (#11).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use glam::{Mat4, Vec3};
use las::{Builder, Color, Point, Writer};
use pck_core::asset::{Geometry, MeshData, Node, SceneAsset};
use pck_core::math::srgb_to_linear;
use pck_core::traits::{Exporter, ImportOptions, Importer};
use pck_io::export::las_io::LasExporter;
use pck_io::export::ply::PlyExporter;
use pck_io::formats::las_io::LasImporter;
use pck_io::formats::obj::ObjImporter;
use pck_io::formats::off::OffImporter;
use pck_io::formats::ply::PlyImporter;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("pck_fmt_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_las_points(path: &std::path::Path, colors: &[[u16; 3]]) {
    let mut b = Builder::from((1, 2));
    b.point_format = las::point::Format::new(2).unwrap();
    let header = b.into_header().unwrap();
    let mut w = Writer::from_path(path, header).unwrap();
    for (i, &[red, green, blue]) in colors.iter().enumerate() {
        w.write_point(Point {
            x: i as f64,
            y: 0.0,
            z: 0.0,
            color: Some(Color { red, green, blue }),
            ..Point::default()
        })
        .unwrap();
    }
    w.close().unwrap();
}

#[test]
fn las_8bit_and_16bit_rgb_autodetection() {
    let dir = scratch_dir("las_rgb");

    // 8-bit values stored directly in u16 channels (<= 255).
    let p8 = dir.join("rgb8.las");
    write_las_points(&p8, &[[200, 100, 50], [10, 20, 30]]);
    let a8 = LasImporter.import(&p8, &ImportOptions::default()).unwrap();
    assert_eq!(
        a8.points[0].colors.as_ref().unwrap(),
        &vec![[200, 100, 50, 255], [10, 20, 30, 255]]
    );

    // 16-bit where first point is <= 255 but second point exceeds 255.
    let p16 = dir.join("rgb16.las");
    write_las_points(&p16, &[[200, 100, 50], [65535, 0, 32896]]);
    let a16 = LasImporter.import(&p16, &ImportOptions::default()).unwrap();
    assert_eq!(
        a16.points[0].colors.as_ref().unwrap(),
        &vec![[0, 0, 0, 255], [255, 0, 128, 255]]
    );

    // Thinning with max_points=1 keeps only point 0, yet still detects 16-bit from point 1.
    let thinned = LasImporter
        .import(
            &p16,
            &ImportOptions {
                max_points: Some(1),
                ..ImportOptions::default()
            },
        )
        .unwrap();
    assert_eq!(
        thinned.points[0].colors.as_ref().unwrap(),
        &vec![[0, 0, 0, 255]]
    );

    // All-black [0, 0, 0] stays [0, 0, 0, 255].
    let p0 = dir.join("black.las");
    write_las_points(&p0, &[[0, 0, 0]]);
    let a0 = LasImporter.import(&p0, &ImportOptions::default()).unwrap();
    assert_eq!(a0.points[0].colors.as_ref().unwrap(), &vec![[0, 0, 0, 255]]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ply_ushort_colors_scale_across_full_range() {
    let dir = scratch_dir("ply_u16");
    let ascii = dir.join("u16_ascii.ply");
    std::fs::write(
        &ascii,
        "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nproperty ushort red\nproperty ushort green\nproperty ushort blue\nend_header\n0 0 0 0 32896 65535\n1 0 0 32768 16384 49152\n",
    )
    .unwrap();
    let a = PlyImporter
        .import(&ascii, &ImportOptions::default())
        .unwrap();
    let cols = a.points[0].colors.as_ref().unwrap();
    assert_eq!(cols[0], [0, 128, 255, 255]);
    assert_eq!(cols[1], [128, 64, 191, 255]);

    // Binary big-endian ushort check.
    let be = dir.join("u16_be.ply");
    let mut bytes = b"ply\nformat binary_big_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty uint16 red\nproperty uint16 green\nproperty uint16 blue\nend_header\n".to_vec();
    for f in [0.0f32, 0.0, 0.0] {
        bytes.extend_from_slice(&f.to_be_bytes());
    }
    for u in [0u16, 32896, 65535] {
        bytes.extend_from_slice(&u.to_be_bytes());
    }
    std::fs::write(&be, bytes).unwrap();
    let b = PlyImporter.import(&be, &ImportOptions::default()).unwrap();
    assert_eq!(b.points[0].colors.as_ref().unwrap()[0], [0, 128, 255, 255]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn obj_inline_comments_and_map_kd_texture_loading() {
    let dir = scratch_dir("obj_tex");

    // Write a 2x2 RGBA PNG texture.
    let tex_path = dir.join("albedo.png");
    let expected_pixels: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255, // row 0
        0, 0, 255, 255, 255, 255, 0, 255, // row 1
    ];
    let img = image::RgbaImage::from_raw(2, 2, expected_pixels.to_vec()).unwrap();
    img.save(&tex_path).unwrap();

    // Test inline # comments everywhere + map_Kd with options and without Kd (defaults Kd to 1,1,1) + with Kd.
    let mtl = "\u{feff}newmtl tex_only # comment\nmap_Kd -s 1 1 1 albedo.png # inline\nnewmtl tinted # c\nKd 0.5 0.25 0.1 # ignored: 0.9\nmap_Kd albedo.png\n";
    std::fs::write(dir.join("mats.mtl"), mtl).unwrap();

    let obj = "\u{feff}mtllib mats.mtl # lib comment\n\
        v 0 0 0 # 9 9 9 must not become color\n\
        v 1 0 0 # comment\n\
        v 0 1 0 # comment\n\
        vt 0 0 # uv\n\
        vt 1 0 # uv\n\
        vt 0 1 # uv\n\
        vn 0 0 1 # n\n\
        vn 0 0 1 # n\n\
        vn 0 0 1 # n\n\
        usemtl tex_only # use\n\
        f 1/1/1 2/2/2 3/3/3 # face\n\
        usemtl tinted # second\n\
        f 1/1/1 2/2/2 3/3/3 # face 2\n";
    let obj_path = dir.join("scene.obj");
    std::fs::write(&obj_path, obj).unwrap();

    let asset = ObjImporter
        .import(&obj_path, &ImportOptions::default())
        .unwrap();
    // Same canonical texture referenced twice is cached once.
    assert_eq!(asset.textures.len(), 1);
    assert_eq!(asset.textures[0].width, 2);
    assert_eq!(asset.textures[0].height, 2);
    assert_eq!(asset.textures[0].rgba8, expected_pixels);

    assert_eq!(asset.meshes.len(), 2);
    assert!(asset.meshes[0].colors.is_none());
    assert_eq!(asset.materials[0].base_color_texture, Some(0));
    assert_eq!(asset.materials[0].base_color, [1.0, 1.0, 1.0, 1.0]);

    assert_eq!(asset.materials[1].base_color_texture, Some(0));
    assert!((asset.materials[1].base_color[0] - srgb_to_linear(0.5)).abs() < 1e-6);
    assert!((asset.materials[1].base_color[1] - srgb_to_linear(0.25)).abs() < 1e-6);
    assert!((asset.materials[1].base_color[2] - srgb_to_linear(0.1)).abs() < 1e-6);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn concave_polygons_triangulate_accurately_in_obj_ply_and_off() {
    let dir = scratch_dir("earcut_importers");
    // Concave chevron on XY plane with area 1.25 and +Z normal.
    let verts = [
        [0.0f64, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [1.0, 0.5, 0.0],
        [2.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.0],
    ];

    let check_mesh = |label: &str, asset: &SceneAsset| {
        let m = &asset.meshes[0];
        assert_eq!(m.indices.len(), 12, "{label}");
        let mut area = 0.0f64;
        for tri in m.indices.chunks_exact(3) {
            let a = m.positions[tri[0] as usize];
            let b = m.positions[tri[1] as usize];
            let c = m.positions[tri[2] as usize];
            let cz = f64::from(b[0] - a[0]) * f64::from(c[1] - a[1])
                - f64::from(b[1] - a[1]) * f64::from(c[0] - a[0]);
            assert!(cz > 0.0, "{label}: inverted tri {tri:?}: {cz}");
            area += 0.5 * cz;
        }
        assert!((area - 1.25).abs() < 1e-5, "{label}: area {area}");
    };

    // OBJ
    let mut obj_src = String::new();
    for v in &verts {
        obj_src.push_str(&format!("v {} {} {}\n", v[0], v[1], v[2]));
    }
    obj_src.push_str("f 1 2 3 4 5 6\n");
    let obj_p = dir.join("concave.obj");
    std::fs::write(&obj_p, obj_src).unwrap();
    check_mesh(
        "obj",
        &ObjImporter
            .import(&obj_p, &ImportOptions::default())
            .unwrap(),
    );

    // OFF
    let mut off_src = String::from("OFF\n6 1 0\n");
    for v in &verts {
        off_src.push_str(&format!("{} {} {}\n", v[0], v[1], v[2]));
    }
    off_src.push_str("6 0 1 2 3 4 5\n");
    let off_p = dir.join("concave.off");
    std::fs::write(&off_p, off_src).unwrap();
    check_mesh(
        "off",
        &OffImporter
            .import(&off_p, &ImportOptions::default())
            .unwrap(),
    );

    // PLY (face element BEFORE vertex element!)
    let mut ply_src = String::from(
        "ply\nformat ascii 1.0\nelement face 1\nproperty list uchar int vertex_indices\nelement vertex 6\nproperty float x\nproperty float y\nproperty float z\nend_header\n6 0 1 2 3 4 5\n",
    );
    for v in &verts {
        ply_src.push_str(&format!("{} {} {}\n", v[0], v[1], v[2]));
    }
    let ply_p = dir.join("concave.ply");
    std::fs::write(&ply_p, ply_src).unwrap();
    check_mesh(
        "ply_deferred",
        &PlyImporter
            .import(&ply_p, &ImportOptions::default())
            .unwrap(),
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ply_export_flips_negative_det_winding_and_synthesizes_partial_normals() {
    let dir = scratch_dir("ply_export");

    // Mesh 0: triangle in XY with +Z normals, transformed by reflection X -> -X (det = -1).
    let mesh0 = MeshData {
        name: "mirrored".into(),
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        indices: vec![0, 1, 2],
        normals: Some(vec![[0.0, 0.0, 1.0]; 3]),
        ..MeshData::default()
    };
    // Mesh 1: triangle without normals (normals: None), transformed by identity.
    let mesh1 = MeshData {
        name: "no_nrm".into(),
        positions: vec![[2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
        indices: vec![0, 1, 2],
        normals: None,
        ..MeshData::default()
    };
    let asset = SceneAsset {
        meshes: vec![mesh0, mesh1],
        nodes: vec![
            Node {
                local: Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)),
                geometry: vec![Geometry::Mesh(0)],
                ..Node::default()
            },
            Node {
                local: Mat4::IDENTITY,
                geometry: vec![Geometry::Mesh(1)],
                ..Node::default()
            },
        ],
        ..SceneAsset::default()
    };

    let out_ply = dir.join("mixed.ply");
    PlyExporter.export(&asset, &out_ply).unwrap();
    let re = PlyImporter
        .import(&out_ply, &ImportOptions::default())
        .unwrap();
    let m = &re.meshes[0];
    let nrms = m
        .normals
        .as_ref()
        .expect("partial normals should be preserved");
    assert_eq!(nrms.len(), 6);
    for tri in m.indices.chunks_exact(3) {
        let a = Vec3::from(m.positions[tri[0] as usize]);
        let b = Vec3::from(m.positions[tri[1] as usize]);
        let c = Vec3::from(m.positions[tri[2] as usize]);
        let geo_n = (b - a).cross(c - a);
        let vert_n = Vec3::from(nrms[tri[0] as usize]);
        assert!(
            geo_n.dot(vert_n) > 0.0,
            "triangle winding opposes normal: geo={geo_n:?}, nrm={vert_n:?}"
        );
        assert!((vert_n.length() - 1.0).abs() < 1e-5);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn las_export_handles_huge_and_tiny_scales() {
    let dir = scratch_dir("las_scale");

    // 1) Huge span [-1e8, +1e8] (previously failed with InvalidInverseTransform at scale=0.001).
    let huge = SceneAsset::single_points(pck_core::asset::PointData {
        positions: vec![[-1.0e8, 0.0, 0.0], [1.0e8, 5.0e7, -5.0e7]],
        ..Default::default()
    });
    let huge_path = dir.join("huge.las");
    LasExporter.export(&huge, &huge_path).unwrap();
    let huge_back = LasImporter
        .import(
            &huge_path,
            &ImportOptions {
                recenter: false,
                ..Default::default()
            },
        )
        .unwrap();
    assert!((huge_back.points[0].positions[0][0] - (-1.0e8)).abs() <= 16.0);
    assert!((huge_back.points[0].positions[1][0] - 1.0e8).abs() <= 16.0);

    // 2) Tiny span [0.0, 0.001] (previously quantized to 0.001).
    let tiny = SceneAsset::single_points(pck_core::asset::PointData {
        positions: vec![[0.0, 0.0, 0.0], [0.000_25, 0.000_75, 0.001]],
        ..Default::default()
    });
    let tiny_path = dir.join("tiny.las");
    LasExporter.export(&tiny, &tiny_path).unwrap();
    let tiny_back = LasImporter
        .import(
            &tiny_path,
            &ImportOptions {
                recenter: false,
                ..Default::default()
            },
        )
        .unwrap();
    let p1 = tiny_back.points[0].positions[1];
    assert!((p1[0] - 0.000_25).abs() < 1e-6, "got {}", p1[0]);
    assert!((p1[1] - 0.000_75).abs() < 1e-6, "got {}", p1[1]);
    assert!((p1[2] - 0.001).abs() < 1e-6, "got {}", p1[2]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn las_export_rejects_mixed_finite_and_nan_points() {
    let dir = scratch_dir("las_nan");
    let out = dir.join("nan.las");
    let mixed = SceneAsset::single_points(pck_core::asset::PointData {
        positions: vec![[10.0, 20.0, 30.0], [f32::NAN, 0.0, 0.0]],
        ..Default::default()
    });
    assert!(
        matches!(
            LasExporter.export(&mixed, &out),
            Err(pck_core::error::IoError::Unsupported(_))
        ),
        "mixed finite + NaN points must be rejected"
    );

    let inf_mesh = SceneAsset {
        meshes: vec![MeshData {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, f32::INFINITY, 0.0]],
            indices: vec![0, 1, 2],
            ..Default::default()
        }],
        ..Default::default()
    };
    assert!(
        matches!(
            LasExporter.export(&inf_mesh, &out),
            Err(pck_core::error::IoError::Unsupported(_))
        ),
        "mixed finite + Inf mesh vertices must be rejected"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
