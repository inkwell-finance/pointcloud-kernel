//! Workload M: the five transport inputs and the one-object morph scene between any two.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use super::common::{export_asset, fidelity_render, file_asset, point_block, prepare_dir};
use super::glb::write_glb;
use super::shapes::{cube_mesh, sphere_color, torus_mesh};
use super::Workload;
use glam::Mat4;
use pck_core::asset::{Geometry, Node, PointData, SceneAsset};
use pck_engine::camera::fit_camera;
use pck_engine::error::EngineError;
use pck_engine::scene::{ObjectDesc, RenderDesc, SceneDesc};

/// Number of Fibonacci surfel centres in the clouds.
const CLOUD_POINTS: u32 = 4096;

/// 4,096 equal-area Fibonacci sphere centres: `y = 1 - 2 (i + .5) / N`, longitude
/// `pi (3 - sqrt 5) i`, unit radial normals, surfel radius 0.04, V sphere colours.
fn fibonacci_cloud() -> PointData {
    let n = CLOUD_POINTS as usize;
    let golden = PI * (3.0 - 5f64.sqrt());
    let mut positions = Vec::with_capacity(n);
    let mut colors = Vec::with_capacity(n);
    for i in 0..CLOUD_POINTS {
        let y = 1.0 - 2.0 * (f64::from(i) + 0.5) / f64::from(CLOUD_POINTS);
        let ring = (1.0 - y * y).max(0.0).sqrt();
        let phi = golden * f64::from(i);
        let x = ring * phi.cos();
        positions.push([x as f32, y as f32, (ring * phi.sin()) as f32]);
        colors.push(sphere_color(x, y));
    }
    PointData {
        name: "cloud".into(),
        normals: Some(positions.clone()),
        positions,
        colors: Some(colors),
        radii: Some(vec![0.04; n]),
        ..PointData::default()
    }
}

/// The first cloud with x scaled by 0.65 and rotated 31 degrees about Z. Normals follow the
/// inverse transpose, colours are kept.
fn stretched_cloud() -> PointData {
    let mut cloud = fibonacci_cloud();
    cloud.name = "cloud2".into();
    let (sin, cos) = (31f64.to_radians().sin(), 31f64.to_radians().cos());
    let rotate = |v: [f64; 3]| [v[0] * cos - v[1] * sin, v[0] * sin + v[1] * cos, v[2]];
    for p in &mut cloud.positions {
        *p = rotate([f64::from(p[0]) * 0.65, f64::from(p[1]), f64::from(p[2])]).map(|c| c as f32);
    }
    if let Some(normals) = &mut cloud.normals {
        for n in normals.iter_mut() {
            let r = rotate([f64::from(n[0]) / 0.65, f64::from(n[1]), f64::from(n[2])]);
            let len = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            *n = r.map(|c| (c / len) as f32);
        }
    }
    cloud
}

/// The hierarchical scene: the V cube instanced at `x = -1.5` and `x = +1.5` beneath a parent
/// rotated 20 degrees about Y, plus the cloud at the origin under no parent.
fn hierarchical_scene() -> SceneAsset {
    let node = |name: &str, parent: Option<usize>, local: Mat4, geometry: Vec<Geometry>| Node {
        name: name.into(),
        parent,
        local,
        geometry,
    };
    SceneAsset {
        meshes: vec![cube_mesh(1.0)],
        points: vec![fibonacci_cloud()],
        nodes: vec![
            node(
                "parent",
                None,
                Mat4::from_rotation_y(20f32.to_radians()),
                Vec::new(),
            ),
            node(
                "cube_left",
                Some(0),
                Mat4::from_translation(glam::Vec3::new(-1.5, 0.0, 0.0)),
                vec![Geometry::Mesh(0)],
            ),
            node(
                "cube_right",
                Some(0),
                Mat4::from_translation(glam::Vec3::new(1.5, 0.0, 0.0)),
                vec![Geometry::Mesh(0)],
            ),
            node("cloud", None, Mat4::IDENTITY, vec![Geometry::Points(0)]),
        ],
        source_format: "workloads".into(),
        ..SceneAsset::default()
    }
}

/// The M input `name` (`cube`, `torus`, `cloud`, `cloud2` or `scene`) as an in-memory asset.
///
/// Unlike the files of [`workload_m_assets`], the clouds (including the cloud inside the
/// hierarchical scene) carry the prescribed explicit surfel radius 0.04, because no
/// supported file format can store a radius. Use it with `AssetSource::Memory`.
///
/// # Errors
/// [`EngineError::UnknownAsset`] for any other name.
pub fn workload_m_memory_asset(name: &str) -> Result<SceneAsset, EngineError> {
    Ok(match name {
        "cube" => SceneAsset::single_mesh(cube_mesh(1.0)),
        "torus" => SceneAsset::single_mesh(torus_mesh()),
        "cloud" => SceneAsset::single_points(fibonacci_cloud()),
        "cloud2" => SceneAsset::single_points(stretched_cloud()),
        "scene" => hierarchical_scene(),
        other => return Err(EngineError::UnknownAsset(other.to_string())),
    })
}

/// Writes the five M inputs into `dir` and returns `(name, file)` pairs in the order
/// `cube`, `torus`, `cloud`, `cloud2`, `scene`.
///
/// The cube and torus are the V shapes (PLY), the clouds are PLY with normals and colours
/// (no supported format carries the 0.04 surfel radius, so the baker estimates it from the
/// neighbourhood), the scene is a GLB with real nodes.
///
/// # Errors
/// [`EngineError::File`] or [`EngineError::Io`] when a file cannot be written.
pub fn workload_m_assets(dir: &Path) -> Result<Vec<(String, PathBuf)>, EngineError> {
    let dir = prepare_dir(dir)?;
    let cube = dir.join("m_cube.ply");
    let torus = dir.join("m_torus.ply");
    let cloud = dir.join("m_cloud.ply");
    let cloud2 = dir.join("m_cloud2.ply");
    let scene = dir.join("m_scene.glb");
    export_asset(&SceneAsset::single_mesh(cube_mesh(1.0)), &cube)?;
    export_asset(&SceneAsset::single_mesh(torus_mesh()), &torus)?;
    export_asset(&SceneAsset::single_points(fibonacci_cloud()), &cloud)?;
    export_asset(&SceneAsset::single_points(stretched_cloud()), &cloud2)?;
    write_glb(&hierarchical_scene(), &scene)?;
    Ok(["cube", "torus", "cloud", "cloud2", "scene"]
        .into_iter()
        .map(String::from)
        .zip([cube, torus, cloud, cloud2, scene])
        .collect())
}

/// Builds workload M for the ordered pair `from -> to` of the names returned by
/// [`workload_m_assets`] (identity pairs included).
///
/// One object `morph` starts as `from` (asset id `source`), fitted to unit bounding radius,
/// with the morph target `to` declared as asset `target`. The script is the R point program
/// with the morph parameter exposed as `param mt` (`bind morph "target" = mt;`), so the
/// caller sets `mt` to 0, .25, .5, .75 and 1. `atoms_log2` and `q` are as given; framing is V
/// at yaw 17.
///
/// # Errors
/// [`EngineError::UnknownAsset`] for a name outside the five inputs, plus the errors of
/// [`workload_m_assets`] and scene validation.
pub fn workload_m(
    dir: &Path,
    from: &str,
    to: &str,
    atoms_log2: u32,
    q: u32,
    width: u32,
    height: u32,
) -> Result<Workload, EngineError> {
    let assets = workload_m_assets(dir)?;
    let find = |name: &str| {
        assets
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, p)| p.clone())
            .ok_or_else(|| EngineError::UnknownAsset(name.to_string()))
    };
    let (from_path, to_path) = (find(from)?, find(to)?);
    let script = format!(
        "param mt = 0;\n\ntimeline {{\n  bind morph \"target\" = mt;\n}}\n\n{}",
        point_block("0.1", "")
    );
    let mut scene = SceneDesc {
        camera: fit_camera([-1.0; 3], [1.0; 3], 17.0, 19.0, 45.0, 0.8),
        render: RenderDesc {
            atoms_log2,
            ..fidelity_render(width, height)
        },
        ..SceneDesc::default()
    };
    scene.assets.insert("source".into(), file_asset(&from_path));
    scene.assets.insert("target".into(), file_asset(&to_path));
    scene.objects.push(ObjectDesc {
        name: "morph".into(),
        source: "source".into(),
        q: Some(q),
        fit: Some(1.0),
        script: Some(script),
        ..ObjectDesc::default()
    });
    scene.validate()?;
    Ok(Workload {
        name: format!("M-{from}-{to}"),
        scene,
        files: vec![from_path, to_path],
        notes: "Fixed by the recipe: the pair, fit 1.0, the R point program, V framing at yaw \
                17 (bounds of the unit-radius box), V fidelity render settings. The morph \
                parameter is the script param `mt`; the caller sets it to 0, .25, .5, .75, 1, \
                reshuffles the target leaf labelling for the holdout, and chooses P and q \
                (8/4 exhaustive, 14/28 address probes). RADIUS SOURCE: no importer reads a \
                point radius, so the files carry centres, normals and colours only and the \
                baker would estimate radii (0.05-0.06); feed the 0.04 radius through \
                `workload_m_memory_asset` (AssetSource::Memory) instead."
            .into(),
    })
}
