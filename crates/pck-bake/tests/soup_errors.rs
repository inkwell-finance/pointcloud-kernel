//! Typed errors for malformed inputs of the soup stage.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_bake::hilbert::hilbert_index;
use pck_bake::surfel::{estimate_surfels, knn};
use pck_bake::{build_soup, BakeError, BakeOptions};
use pck_core::asset::{Material, MeshData, SceneAsset, Texture};

#[test]
fn malformed_inputs_are_typed_errors() {
    assert!(matches!(
        hilbert_index([0; 3], 0),
        Err(BakeError::InvalidOption(_))
    ));
    assert!(matches!(
        hilbert_index([0; 3], 22),
        Err(BakeError::InvalidOption(_))
    ));
    assert!(
        matches!(hilbert_index([16, 0, 0], 4), Err(BakeError::InvalidOption(m)) if m.contains("16"))
    );
    let pts = [[0.0f32; 3]; 5];
    assert!(matches!(knn(&pts, 0), Err(BakeError::InvalidOption(_))));
    assert!(matches!(knn(&pts, 5), Err(BakeError::InvalidOption(m)) if m.contains("k = 5")));
    assert!(knn(&pts, 4).is_ok());
}

#[test]
fn inconsistent_array_lengths_are_typed_errors() {
    let pts = [[0.0f32; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    match estimate_surfels(&pts, Some(&[[0.0, 1.0, 0.0]; 2]), None, 4) {
        Err(BakeError::InvalidOption(m)) => {
            assert!(
                m.contains("normals") && m.contains('2') && m.contains('3'),
                "{m}"
            );
        }
        other => panic!("{:?}", other.map(|s| s.radii)),
    }
    assert!(
        matches!(estimate_surfels(&pts, None, Some(&[1.0]), 4), Err(BakeError::InvalidOption(m)) if m.contains("radii"))
    );
    // A texture whose byte length disagrees with width x height is rejected at bake entry.
    let mesh = MeshData {
        positions: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        indices: vec![0, 1, 2],
        uvs: Some(vec![[0.0, 0.0]; 3]),
        material: Some(0),
        ..MeshData::default()
    };
    let mut asset = SceneAsset::single_mesh(mesh);
    asset.materials.push(Material {
        base_color: [1.0; 4],
        base_color_texture: Some(0),
        ..Material::default()
    });
    asset.textures.push(Texture {
        width: 2,
        height: 2,
        rgba8: vec![255; 15],
    });
    let opts = BakeOptions {
        atoms_log2: 3,
        ..BakeOptions::default()
    };
    assert!(matches!(
        build_soup(&asset, &opts),
        Err(BakeError::Asset(_))
    ));
}
