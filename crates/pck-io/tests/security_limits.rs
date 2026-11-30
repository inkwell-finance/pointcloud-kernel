//! Security, path-traversal jailing, decompression cap, and checked arithmetic tests (#7-#10).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::error::IoError;
use pck_core::traits::{ImportOptions, Importer};
use pck_io::formats::gltf2::GltfImporter;
use pck_io::formats::obj::ObjImporter;
use pck_io::formats::off::OffImporter;
use pck_io::formats::pcd::PcdImporter;
use pck_io::formats::ply::PlyImporter;
use pck_io::Registry;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

fn scratch_dir(tag: &str) -> PathBuf {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("pck_sec_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn assert_parse_err(res: Result<pck_core::asset::SceneAsset, IoError>, fmt: &str, ctx: &str) {
    match res {
        Err(IoError::Parse { format, .. }) => assert_eq!(format, fmt, "{ctx}"),
        other => panic!("{ctx}: expected IoError::Parse({fmt}), got {other:?}"),
    }
}

#[test]
fn obj_mtllib_rejects_traversal_and_oversize_but_allows_valid_and_missing() {
    let root = scratch_dir("obj_mtl");
    let sub = root.join("scene");
    let nested = sub.join("mats");
    std::fs::create_dir_all(&nested).unwrap();

    // Real outside MTL that must never be read via traversal.
    std::fs::write(root.join("secret.mtl"), "newmtl stolen\nKd 1 0 0\n").unwrap();
    std::fs::write(nested.join("ok.mtl"), "newmtl good\nKd 0 1 0\n").unwrap();

    let base_geom = "usemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
    let bad_refs = [
        "../secret.mtl",
        "mats/../../secret.mtl",
        "/etc/passwd",
        r"C:\Windows\win.ini",
        r"\\server\share\evil.mtl",
        "file://secret.mtl",
        "",
    ];
    for r in bad_refs {
        let obj_path = sub.join("bad.obj");
        std::fs::write(&obj_path, format!("mtllib {r}\n{base_geom}")).unwrap();
        let res = ObjImporter.import(&obj_path, &ImportOptions::default());
        assert_parse_err(res, "obj", &format!("mtllib '{r}'"));
    }

    // Valid nested relative path succeeds.
    let ok_obj = sub.join("ok.obj");
    std::fs::write(
        &ok_obj,
        "mtllib ./mats/ok.mtl\nusemtl good\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    )
    .unwrap();
    let asset = ObjImporter
        .import(&ok_obj, &ImportOptions::default())
        .unwrap();
    assert!((asset.materials[0].base_color[1] - 1.0).abs() < 1e-5);

    // Missing relative MTL is still allowed (non-error).
    let missing_obj = sub.join("missing.obj");
    std::fs::write(&missing_obj, format!("mtllib nothere.mtl\n{base_geom}")).unwrap();
    assert!(ObjImporter
        .import(&missing_obj, &ImportOptions::default())
        .is_ok());

    // Oversized MTL (> 16 MiB) is rejected.
    let big_mtl = sub.join("huge.mtl");
    {
        let f = std::fs::File::create(&big_mtl).unwrap();
        f.set_len(16 * 1024 * 1024 + 64).unwrap();
    }
    let big_obj = sub.join("big.obj");
    std::fs::write(&big_obj, format!("mtllib huge.mtl\n{base_geom}")).unwrap();
    assert_parse_err(
        ObjImporter.import(&big_obj, &ImportOptions::default()),
        "obj",
        "oversized mtl",
    );

    // Symlink escape check (skip gracefully if Windows denies symlink creation privilege).
    #[cfg(windows)]
    let link_res =
        std::os::windows::fs::symlink_file(root.join("secret.mtl"), sub.join("link.mtl"));
    #[cfg(unix)]
    let link_res = std::os::unix::fs::symlink(root.join("secret.mtl"), sub.join("link.mtl"));
    if link_res.is_ok() {
        let sym_obj = sub.join("sym.obj");
        std::fs::write(&sym_obj, format!("mtllib link.mtl\n{base_geom}")).unwrap();
        assert_parse_err(
            ObjImporter.import(&sym_obj, &ImportOptions::default()),
            "obj",
            "symlink escape mtl",
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn obj_map_kd_rejects_traversal() {
    let root = scratch_dir("obj_map_kd");
    let sub = root.join("scene");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(root.join("escape.png"), b"notapng").unwrap();
    std::fs::write(sub.join("mat.mtl"), "newmtl m\nmap_Kd ../escape.png\n").unwrap();
    let obj = sub.join("a.obj");
    std::fs::write(
        &obj,
        "mtllib mat.mtl\nusemtl m\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
    )
    .unwrap();
    assert_parse_err(
        ObjImporter.import(&obj, &ImportOptions::default()),
        "obj",
        "map_Kd traversal",
    );
    let _ = std::fs::remove_dir_all(&root);
}

fn minimal_gltf_with_buffer_uri(uri: &str, byte_len: usize) -> String {
    format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{byte_len},"uri":"{uri}"}}]}}"#
    )
}

#[test]
fn gltf_rejects_traversal_schemes_bad_percent_and_bad_data_uri() {
    let root = scratch_dir("gltf_sec");
    let sub = root.join("scene");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(root.join("secret.bin"), [0u8; 36]).unwrap();

    let bad_uris = [
        "../secret.bin",
        "%2e%2e%2fsecret.bin",
        "file:///secret.bin",
        "file:secret.bin",
        "http://example.com/a.bin",
        "https://example.com/a.bin",
        r"C:\\secret.bin",
        "/abs/secret.bin",
        "bad%ZZescape.bin",
        "nul%00byte.bin",
        "data:application/octet-stream;base64,!!!invalid!!!",
        "data:text/plain,hello",
        "data:\u{00e9}\u{00e9}\u{00e9}\u{00e9},AAAA",
        "data:\u{1F600}123456,AAAA",
    ];
    for uri in bad_uris {
        let gltf_path = sub.join("bad.gltf");
        std::fs::write(&gltf_path, minimal_gltf_with_buffer_uri(uri, 36)).unwrap();
        assert_parse_err(
            GltfImporter.import(&gltf_path, &ImportOptions::default()),
            "gltf",
            &format!("buffer uri '{uri}'"),
        );
    }

    // Image URI traversal also rejected.
    let img_gltf = sub.join("bad_img.gltf");
    let bin = "AAAA".repeat(12); // 36 zero bytes in base64
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"images":[{{"uri":"%2e%2e/escape.png"}}],"buffers":[{{"byteLength":36,"uri":"data:application/octet-stream;base64,{bin}"}}]}}"#
    );
    std::fs::write(&img_gltf, json).unwrap();
    assert_parse_err(
        GltfImporter.import(&img_gltf, &ImportOptions::default()),
        "gltf",
        "image uri %2e%2e",
    );

    // Valid relative .bin + data:image/png;base64 succeeds.
    let valid_bin = sub.join("ok.bin");
    let mut pos_bytes = Vec::new();
    for f in [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
        pos_bytes.extend_from_slice(&f.to_le_bytes());
    }
    std::fs::write(&valid_bin, &pos_bytes).unwrap();
    let ok_json = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],"bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36,"uri":"ok.bin"}],"images":[{"uri":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAEklEQVR42mP4z8DwHwyBNBgAAEnICfcD2WTxAAAAAElFTkSuQmCC","mimeType":"image/png"}]}"#;
    let ok_gltf = sub.join("ok.gltf");
    std::fs::write(&ok_gltf, ok_json).unwrap();
    let asset = GltfImporter
        .import(&ok_gltf, &ImportOptions::default())
        .unwrap();
    assert_eq!(asset.textures.len(), 1);
    assert_eq!(asset.textures[0].width, 2);
    assert_eq!(asset.textures[0].height, 2);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn pcd_rejects_oversized_lzf_and_count_overflow() {
    let root = scratch_dir("pcd_sec");

    // 1) ASCII PCD with COUNT usize::MAX (would wrap total to 0 in release).
    let ascii_pcd = root.join("overflow.pcd");
    let count_max = usize::MAX;
    std::fs::write(
        &ascii_pcd,
        format!(
            "VERSION 0.7\nFIELDS x y z pad\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 {count_max}\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n0 0 0 0\n"
        ),
    )
    .unwrap();
    assert_parse_err(
        PcdImporter.import(&ascii_pcd, &ImportOptions::default()),
        "pcd",
        "ascii COUNT overflow",
    );

    // 2) binary_compressed PCD claiming > 256 MiB decompressed with plausible csize.
    let comp_pcd = root.join("bomb.pcd");
    let csize: u32 = 1_100_000; // 1.1M * 264 + 264 > 256 MiB
    let usize_bad: u32 = 256 * 1024 * 1024 + 1;
    let mut bytes = b"VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA binary_compressed\n".to_vec();
    bytes.extend_from_slice(&csize.to_le_bytes());
    bytes.extend_from_slice(&usize_bad.to_le_bytes());
    bytes.resize(bytes.len() + csize as usize, 0);
    std::fs::write(&comp_pcd, bytes).unwrap();
    assert_parse_err(
        PcdImporter.import(&comp_pcd, &ImportOptions::default()),
        "pcd",
        "LZF > 256 MiB",
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn off_and_procedural_reject_overflow_and_huge_grids() {
    let root = scratch_dir("off_proc");
    let off_path = root.join("overflow.off");
    std::fs::write(
        &off_path,
        format!("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n{} 0 1 2\n", usize::MAX),
    )
    .unwrap();
    assert_parse_err(
        OffImporter.import(&off_path, &ImportOptions::default()),
        "off",
        "OFF face count usize::MAX",
    );

    let reg = Registry::with_defaults();
    assert_parse_err(
        reg.import_uri(
            "proc:sphere?segments=4096&rings=4096",
            &ImportOptions::default(),
        ),
        "proc",
        "huge sphere",
    );
    assert_parse_err(
        reg.import_uri(
            "proc:torus?segments=4096&sides=4096",
            &ImportOptions::default(),
        ),
        "proc",
        "huge torus",
    );
    assert!(reg
        .import_uri(
            "proc:sphere?segments=64&rings=32",
            &ImportOptions::default(),
        )
        .is_ok());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn ply_empty_face_properties_does_not_hang() {
    let root = scratch_dir("ply_empty_face");
    let ply_path = root.join("empty_face.ply");
    std::fs::write(
        &ply_path,
        "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nelement face 1000000000\nend_header\n0 0 0\n",
    )
    .unwrap();
    let start = std::time::Instant::now();
    let asset = PlyImporter
        .import(&ply_path, &ImportOptions::default())
        .unwrap();
    assert!(
        start.elapsed() < std::time::Duration::from_secs(2),
        "PLY with empty face properties took {:?}",
        start.elapsed()
    );
    assert_eq!(asset.points[0].positions, vec![[0.0, 0.0, 0.0]]);
    let _ = std::fs::remove_dir_all(&root);
}
