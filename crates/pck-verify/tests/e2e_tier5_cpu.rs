//! Tier 5 white-box adversarial CPU tests: earcut degenerate/duplicate polygons,
//! PLY mixed-scalar colors, script zero-duration / domain edges, and mirrored exports.

mod e2e;

use std::fmt::Display;

use pck_core::asset::{Geometry, MeshData, Node, SceneAsset};
use pck_core::traits::ImportOptions;
use pck_io::Registry;
use pck_script::compile;
use pck_script::runtime::{Event, Runtime};

use e2e::fixtures::TestHost;

fn ok<T, E: Display>(res: Result<T, E>, ctx: &str) -> Result<T, String> {
    res.map_err(|e| format!("{ctx}: {e}"))
}

#[test]
fn t5_cpu_01_off_concave_duplicate_and_collinear_polygons_safe() -> Result<(), String> {
    let tmp = e2e::TempDir::new("t5_off_deg");
    // Concave L-polygon with a duplicate consecutive vertex and a collinear edge vertex.
    let off = "OFF\n7 1 0\n\
               0 0 0\n0 0 0\n2 0 0\n2 1 0\n1 1 0\n1 2 0\n0 2 0\n\
               7 0 1 2 3 4 5 6\n";
    let p = tmp.write_text("deg.off", off);
    let reg = Registry::with_defaults();
    let asset = ok(reg.import(&p, &ImportOptions::default()), "import deg.off")?;
    assert_eq!(asset.meshes.len(), 1, "expected 1 mesh");
    let mesh = &asset.meshes[0];
    assert!(
        !mesh.indices.is_empty(),
        "degenerate duplicate vertex dropped whole face"
    );
    assert_eq!(mesh.indices.len() % 3, 0);
    for &idx in &mesh.indices {
        assert!((idx as usize) < mesh.positions.len(), "oob index {idx}");
    }
    Ok(())
}

#[test]
fn t5_cpu_02_ply_mixed_u16_color_and_float_alpha_import() -> Result<(), String> {
    let tmp = e2e::TempDir::new("t5_ply_col");
    let ply = "ply\nformat ascii 1.0\n\
               element vertex 2\n\
               property float x\nproperty float y\nproperty float z\n\
               property ushort red\nproperty ushort green\nproperty ushort blue\nproperty float alpha\n\
               end_header\n\
               0 0 0 65535 32768 0 0.5\n\
               1 0 0 0 0 65535 1.0\n";
    let p = tmp.write_text("u16_alpha.ply", ply);
    let reg = Registry::with_defaults();
    let asset = ok(
        reg.import(&p, &ImportOptions::default()),
        "import u16_alpha.ply",
    )?;
    let cols = asset.points[0]
        .colors
        .as_ref()
        .ok_or_else(|| "missing colors".to_string())?;
    assert_eq!(cols[0], [255, 128, 0, 128]);
    assert_eq!(cols[1], [0, 0, 255, 255]);
    Ok(())
}

#[test]
fn t5_cpu_03_script_zero_duration_repeat_zero_and_morph_zero() -> Result<(), String> {
    let prog = ok(
        compile("timeline { repeat 0 { wait 1; } wait 0; morph \"b\" over 0; }"),
        "compile zero-duration",
    )?;
    let mut rt = Runtime::new();
    let id = rt.spawn("o", "a", &prog, Default::default());
    let mut host = TestHost::ready_all();
    rt.step(1.0 / 60.0, &mut host);
    let evs = rt.drain_events();
    assert!(
        evs.iter()
            .any(|e| matches!(e, Event::MorphCompleted { to, .. } if to.as_ref() == "b")),
        "expected MorphCompleted to b, got {evs:?}"
    );
    let st = rt
        .state(id)
        .ok_or_else(|| "missing runtime state".to_string())?;
    assert_eq!(
        st.source, "b",
        "zero-duration morph should switch source cleanly"
    );
    assert!(
        st.target.is_none(),
        "zero-duration morph must not stay stuck morphing: {:?}",
        st.target
    );
    assert!(st.finished, "zero-duration timeline should finish");
    Ok(())
}

#[test]
fn t5_cpu_04_export_ply_and_glb_mixed_mesh_without_normals_and_mirrored() -> Result<(), String> {
    let tmp = e2e::TempDir::new("t5_exp_mix");
    let mesh = MeshData {
        name: "tri".to_string(),
        positions: vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        indices: vec![0, 1, 2],
        normals: None,
        colors: Some(vec![[255, 0, 0, 255]; 3]),
        uvs: None,
        material: None,
        weight: 1.0,
    };
    let asset = SceneAsset {
        meshes: vec![mesh],
        nodes: vec![Node {
            name: "mirror".to_string(),
            parent: None,
            local: glam::Mat4::from_scale(glam::Vec3::new(-1.0, 1.0, 1.0)),
            geometry: vec![Geometry::Mesh(0)],
        }],
        ..SceneAsset::default()
    };
    let reg = Registry::with_defaults();
    for ext in ["ply", "glb"] {
        let out = tmp.join(&format!("mirrored.{ext}"));
        ok(reg.export(&asset, &out), "export")?;
        let re = ok(reg.import(&out, &ImportOptions::default()), "reimport")?;
        assert_eq!(re.meshes.len(), 1, "{ext} missing mesh");
        assert_eq!(
            re.meshes[0].indices,
            vec![0, 2, 1],
            "{ext} failed to flip det<0 winding"
        );
    }
    Ok(())
}
