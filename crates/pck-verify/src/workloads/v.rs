//! Workload V: single-object fidelity views, the occluder pair and the V camera framing.

use std::path::Path;

use pck_core::asset::{Geometry, MeshData, SceneAsset};
use pck_engine::camera::fit_camera_points;
use pck_engine::error::EngineError;
use pck_engine::scene::{ObjectDesc, SceneDesc};

use super::common::{export_asset, fidelity_render, file_asset, prepare_dir};
use super::glb::write_glb;
use super::shapes::{cube_mesh, sphere_mesh, textured_cube_asset, torus_mesh};
use super::Workload;

/// Pitch of every V view in degrees.
const PITCH_DEG: f32 = 19.0;
/// Vertical field of view of every V view in degrees.
const FOV_DEG: f32 = 45.0;
/// Fraction of the image height the fitted bounding box occupies.
const FILL: f32 = 0.8;

/// The V fixtures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VCase {
    /// Unit cube, flat normals, six face colours.
    Cube,
    /// Unit sphere, 128 x 64, radial normals, position gradient colours.
    Sphere,
    /// Torus 1 / 0.32, 160 x 48, smooth normals, eight colour bands.
    Torus,
    /// Cube of side 2 with a unit sphere 3 units behind it, offset 0.35 cube widths.
    Occluder,
    /// Cube with white vertex colours, full-face UVs and an embedded 32 x 32 texture.
    TexturedCube,
}

type Vec3d = [f64; 3];

fn dot(a: Vec3d, b: Vec3d) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3d, b: Vec3d) -> Vec3d {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(a: Vec3d) -> Vec3d {
    let l = dot(a, a).sqrt();
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [1.0, 0.0, 0.0]
    }
}

/// Unit vector from the target toward the eye at `yaw` and `pitch` degrees: yaw 0 looks down
/// `-Z` from `+Z`, positive pitch looks down from above.
fn eye_direction(yaw_deg: f32, pitch_deg: f32) -> Vec3d {
    let (yaw, pitch) = (
        f64::from(yaw_deg).to_radians(),
        f64::from(pitch_deg).to_radians(),
    );
    [
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        yaw.cos() * pitch.cos(),
    ]
}

/// Camera-right and camera-up vectors for the eye direction `dir`.
fn camera_axes(dir: Vec3d) -> (Vec3d, Vec3d) {
    let forward = [-dir[0], -dir[1], -dir[2]];
    let right = normalize(cross(forward, [0.0, 1.0, 0.0]));
    (right, cross(right, forward))
}

/// World-space vertices of every mesh instance of `asset`.
fn asset_points(asset: &SceneAsset) -> Vec<[f32; 3]> {
    asset
        .instances()
        .into_iter()
        .filter_map(|(g, m)| match g {
            Geometry::Mesh(k) => asset.meshes.get(k).map(|mesh| (mesh, m)),
            Geometry::Points(_) => None,
        })
        .flat_map(|(mesh, m)| {
            mesh.positions
                .iter()
                .map(move |p| m.transform_point3(glam::Vec3::from(*p)).to_array())
        })
        .collect()
}

/// The occluder pair for the view at `yaw_deg`: a side-2 cube at the origin and a unit sphere
/// 3 units farther along the camera ray, shifted along camera-right so the projected centres
/// are 0.35 cube widths apart.
///
/// RUBRIC line 47: "projected centers offset horizontally by .35 cube widths and
/// front/back depth intervals disjoint, each with a visible exclusive region", at both
/// views. "Horizontally" is the image's horizontal, so the shift is along camera-right, and
/// "cube width" is the cube's width as seen in that view, i.e. its image-horizontal
/// silhouette extent `w = 2 (|r.x| + |r.y| + |r.z|)` (the side-2 cube's width is 2 only
/// face-on; at yaw 53 it is 2.8, and a fixed 0.7 offset hides the sphere's whole exclusive
/// region behind the cube). The shift depends on the fitted distance `D` of the union
/// (`s = 0.35 w (D + 3) / D`), so it is solved by fixed-point iteration.
fn occluder_meshes(yaw_deg: f32) -> (MeshData, MeshData) {
    let dir = eye_direction(yaw_deg, PITCH_DEG);
    let (right, _) = camera_axes(dir);
    let cube = cube_mesh(2.0);
    let offset = 0.35 * 2.0 * (right[0].abs() + right[1].abs() + right[2].abs());
    let mut shift = offset;
    let mut sphere = sphere_mesh([0.0; 3]);
    for _ in 0..60 {
        let c = [
            (-3.0 * dir[0] + shift * right[0]) as f32,
            (-3.0 * dir[1] + shift * right[1]) as f32,
            (-3.0 * dir[2] + shift * right[2]) as f32,
        ];
        sphere = sphere_mesh(c);
        let pts: Vec<[f32; 3]> = cube
            .positions
            .iter()
            .chain(sphere.positions.iter())
            .copied()
            .collect();
        let cam = fit_camera_points(&pts, yaw_deg, PITCH_DEG, FOV_DEG, FILL);
        let eye = cam.eye.map(f64::from);
        let distance = dot(eye, dir);
        // Camera-space x of the cube centre (the camera looks at the bounds centre).
        let x0 = -dot(eye, right);
        shift = (offset + x0) * (distance + 3.0) / distance - x0;
    }
    (cube, sphere)
}

/// The textured cube as an in-memory asset (white vertex colours, full-face UVs, material and
/// embedded 32 x 32 texture), identical to what [`workload_v`] writes as GLB.
pub fn v_textured_cube_asset() -> SceneAsset {
    textured_cube_asset()
}

/// Builds one V view: writes the fixture into `dir` and returns a one-object scene framed by
/// [`fit_camera`] at `yaw_deg`, pitch 19, fill 0.8.
///
/// `atoms_log2 = 14`, `q = 27`, default HQ settings except `edl = false`, `bloom = false`,
/// identity tonemap and no progressive accumulation; light `(1, 2, 3)`, ambient 0.25.
/// The textured cube is written as GLB with its texture embedded; every other case is a
/// binary PLY.
///
/// # Errors
/// [`EngineError::File`], [`EngineError::Io`] or [`EngineError::Scene`] when a file cannot be
/// written or the scene fails validation.
pub fn workload_v(
    dir: &Path,
    case: VCase,
    yaw_deg: f32,
    width: u32,
    height: u32,
) -> Result<Workload, EngineError> {
    let dir = prepare_dir(dir)?;
    let (asset, path, name) = match case {
        VCase::Cube => (
            SceneAsset::single_mesh(cube_mesh(1.0)),
            dir.join("v_cube.ply"),
            "V-cube",
        ),
        VCase::Sphere => (
            SceneAsset::single_mesh(sphere_mesh([0.0; 3])),
            dir.join("v_sphere.ply"),
            "V-sphere",
        ),
        VCase::Torus => (
            SceneAsset::single_mesh(torus_mesh()),
            dir.join("v_torus.ply"),
            "V-torus",
        ),
        VCase::Occluder => {
            let (cube, sphere) = occluder_meshes(yaw_deg);
            (
                SceneAsset {
                    meshes: vec![cube, sphere],
                    ..SceneAsset::default()
                },
                dir.join(format!("v_occluder_{yaw_deg:.3}.ply")),
                "V-occluder",
            )
        }
        VCase::TexturedCube => (
            textured_cube_asset(),
            dir.join("v_textured_cube.glb"),
            "V-textured-cube",
        ),
    };
    if case == VCase::TexturedCube {
        write_glb(&asset, &path)?;
    } else {
        export_asset(&asset, &path)?;
    }
    let camera = fit_camera_points(&asset_points(&asset), yaw_deg, PITCH_DEG, FOV_DEG, FILL);
    let mut scene = SceneDesc {
        camera,
        render: fidelity_render(width, height),
        ..SceneDesc::default()
    };
    scene.assets.insert("shape".into(), file_asset(&path));
    let mut files = vec![path];
    if case == VCase::Occluder {
        // Two independently bound objects (P=14, q=27 each) compete in the depth test; the
        // union file stays declared as asset `shape` for reference splitting.
        let (cube, sphere) = occluder_meshes(yaw_deg);
        for (id, mesh) in [("front", cube), ("back", sphere)] {
            let file = dir.join(format!("v_occluder_{id}_{yaw_deg:.3}.ply"));
            export_asset(&SceneAsset::single_mesh(mesh), &file)?;
            scene.assets.insert(id.into(), file_asset(&file));
            scene.objects.push(ObjectDesc {
                name: id.into(),
                source: id.into(),
                q: Some(27),
                ..ObjectDesc::default()
            });
            files.push(file);
        }
    } else {
        scene.objects.push(ObjectDesc {
            name: "shape".into(),
            source: "shape".into(),
            q: Some(27),
            ..ObjectDesc::default()
        });
    }
    scene.validate()?;
    Ok(Workload {
        name: name.into(),
        scene,
        files,
        notes: "Fixed by the recipe: the shape, a camera fitted at the given yaw, pitch 19 and \
                80% fill, P=14, q=27, default HQ settings with EDL, bloom and progressive off \
                and identity tonemap, light (1,2,3), ambient 0.25. The occluder shift is \
                solved for the given yaw so projected centres are 0.35 cube widths apart \
                (cube width measured at its centre plane). The textured cube is a GLB with \
                an embedded PNG texture. The caller still chooses the resolution and the \
                yaw (17 and 53 for the reference views)."
            .into(),
    })
}
