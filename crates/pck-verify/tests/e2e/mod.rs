//! Shared opaque-box E2E test helpers, RAII scratch dirs, and image/engine utilities.
#![allow(dead_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

pub(crate) mod fixtures;
pub(crate) mod gpu_helpers;
pub(crate) mod tier5;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use glam::{Mat4, Vec3};
use pck_core::asset::{MeshData, PointData, SceneAsset};
use pck_engine::camera::Camera;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{
    AssetDesc, BlendDesc, CameraDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc,
};
use pck_gpu::{ContextOptions, GpuContext};
use pck_verify::verify::{metrics, psnr, rasterize, Metrics, RefCamera, RefLight};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII temporary directory under `CARGO_TARGET_TMPDIR` cleaned up on drop.
pub(crate) struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub(crate) fn new(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("pck-e2e-{prefix}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { path: dir }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn join(&self, rel: &str) -> PathBuf {
        self.path.join(rel)
    }

    pub(crate) fn write_bytes(&self, rel: &str, bytes: &[u8]) -> PathBuf {
        let p = self.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, bytes).unwrap();
        p
    }

    pub(crate) fn write_text(&self, rel: &str, text: &str) -> PathBuf {
        self.write_bytes(rel, text.as_bytes())
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Workspace root directory (`H:\pointcloud-kernel`).
pub(crate) fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// Opens a hardware GPU context with default or customized options.
pub(crate) fn gpu_ctx(opts: ContextOptions) -> GpuContext {
    GpuContext::new_blocking(&opts).unwrap()
}

/// Builds and settles an `Engine` for a scene, failing cleanly if setup/settle fails.
pub(crate) fn settle_engine(ctx: GpuContext, scene: SceneDesc, opts: EngineOptions) -> Engine {
    let mut engine = Engine::new(ctx, scene, opts).unwrap();
    let settled = engine.settle(200_000).unwrap();
    assert!(settled, "engine did not settle within 200k steps");
    engine
}

/// Minimal single-object scene with configurable render settings.
pub(crate) fn single_asset_scene(
    asset_desc: AssetDesc,
    obj_desc: ObjectDesc,
    camera: CameraDesc,
    render: RenderDesc,
) -> SceneDesc {
    let mut assets = BTreeMap::new();
    assets.insert("a".to_string(), asset_desc);
    SceneDesc {
        assets,
        objects: vec![ObjectDesc {
            name: if obj_desc.name.is_empty() {
                "obj".to_string()
            } else {
                obj_desc.name
            },
            source: "a".to_string(),
            ..obj_desc
        }],
        camera,
        render,
        ..SceneDesc::default()
    }
}

/// Convenience `AssetDesc` pointing to a file path.
pub(crate) fn file_asset(path: &Path) -> AssetDesc {
    AssetDesc {
        path: Some(path.to_string_lossy().into_owned()),
        ..AssetDesc::default()
    }
}

/// Convenience `AssetDesc` pointing to a `proc:` spec (without `proc:` prefix).
pub(crate) fn proc_asset(spec: &str) -> AssetDesc {
    AssetDesc {
        proc: Some(spec.to_string()),
        ..AssetDesc::default()
    }
}

/// Fast headless render defaults at a modest test resolution.
pub(crate) fn test_render(w: u32, h: u32, mode: ModeDesc) -> RenderDesc {
    RenderDesc {
        width: w,
        height: h,
        mode,
        atoms_log2: 10,
        edl: false,
        bloom: false,
        progressive: false,
        ..RenderDesc::default()
    }
}

/// Converts a `CameraDesc` and `RenderDesc` into a CPU oracle `RefCamera` + `RefLight`.
pub(crate) fn ref_cam_and_light(
    cam_desc: &CameraDesc,
    render: &RenderDesc,
) -> (RefCamera, RefLight) {
    let cam = Camera::from_desc(cam_desc);
    let aspect = render.width as f32 / render.height.max(1) as f32;
    let ref_cam = RefCamera {
        view: cam.view(),
        proj: cam.proj(aspect),
        width: render.width,
        height: render.height,
        near: cam.near,
    };
    let ref_light = RefLight {
        dir: render.light_dir,
        ambient: render.ambient,
        unlit: false,
    };
    (ref_cam, ref_light)
}

/// Evaluates `verify::metrics` against a CPU triangle reference for a single asset + transform.
pub(crate) fn eval_against_oracle(
    asset: &SceneAsset,
    model: Mat4,
    engine: &Engine,
    unlit: bool,
) -> Metrics {
    let scene = engine.scene();
    let (ref_cam, mut ref_light) = ref_cam_and_light(&scene.camera, &scene.render);
    ref_light.unlit = unlit;
    let reference = rasterize(asset, model, &ref_cam, &ref_light);
    let linear = engine.read_linear().unwrap();
    let filled = engine.read_depth().unwrap();
    let raw = engine.read_resolved_depth().unwrap();
    metrics(&reference, &linear, &filled, &raw)
}

/// Computes PSNR between two linear RGBA framebuffers (`[f32; 4]`).
pub(crate) fn psnr_rgba(a: &[[f32; 4]], b: &[[f32; 4]]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sum = 0.0f64;
    for (pa, pb) in a.iter().zip(b) {
        for c in 0..3 {
            let d = f64::from(pa[c]) - f64::from(pb[c]);
            sum += d * d;
        }
    }
    let mse = sum / (3.0 * a.len().max(1) as f64);
    psnr(mse)
}

/// Counts pixels with any RGB channel strictly above `threshold`.
pub(crate) fn non_black_pixel_count(rgba8: &[u8], threshold: u8) -> usize {
    rgba8
        .chunks_exact(4)
        .filter(|px| px[0] > threshold || px[1] > threshold || px[2] > threshold)
        .count()
}

/// Builds a closed outward-facing unit-cube mesh with per-vertex normals and colors.
pub(crate) fn unit_cube_mesh(color: [u8; 4]) -> MeshData {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [-1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, -1.0, 1.0],
                [-1.0, -1.0, 1.0],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [1.0, 1.0, 1.0],
                [1.0, 1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-1.0, 1.0, -1.0],
                [-1.0, 1.0, 1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, -1.0, -1.0],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, -1.0, -1.0],
            ],
        ),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, corners) in faces {
        let base = positions.len() as u32;
        positions.extend_from_slice(&corners);
        normals.extend_from_slice(&[n; 4]);
        indices.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }
    MeshData {
        name: "cube".to_string(),
        positions,
        indices,
        normals: Some(normals),
        colors: Some(vec![color; 24]),
        ..MeshData::default()
    }
}

/// Fibonacci sphere point cloud with optional normals.
pub(crate) fn fibonacci_sphere_points(n: usize, radius: f32, with_normals: bool) -> PointData {
    let mut positions = Vec::with_capacity(n);
    let mut normals = with_normals.then(|| Vec::with_capacity(n));
    let mut colors = Vec::with_capacity(n);
    let golden = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    for i in 0..n {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * i as f64;
        let nx = (r * theta.cos()) as f32;
        let ny = y as f32;
        let nz = (r * theta.sin()) as f32;
        positions.push([nx * radius, ny * radius, nz * radius]);
        if let Some(ref mut ns) = normals {
            ns.push([nx, ny, nz]);
        }
        let cr = ((nx * 0.5 + 0.5) * 255.0).round() as u8;
        let cg = ((ny * 0.5 + 0.5) * 255.0).round() as u8;
        colors.push([cr, cg, 180, 255]);
    }
    PointData {
        name: "fib_sphere".to_string(),
        positions,
        normals,
        colors: Some(colors),
        radii: None,
        weight: 1.0,
    }
}

/// Builds a full-viewport unlit quad mesh with left/right sRGB vertex colors.
pub(crate) fn overfill_quad_asset(left: [u8; 4], right: [u8; 4]) -> SceneAsset {
    let mesh = MeshData {
        positions: vec![
            [-2.5, 2.5, 0.0],
            [2.5, 2.5, 0.0],
            [-2.5, -2.5, 0.0],
            [2.5, -2.5, 0.0],
        ],
        indices: vec![0, 2, 1, 1, 2, 3],
        normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
        colors: Some(vec![left, right, left, right]),
        ..MeshData::default()
    };
    SceneAsset::single_mesh(mesh)
}

/// Helper to build an object model matrix matching `ObjectDesc` transform order (`T * Rz * Ry * Rx * S`).
pub(crate) fn object_model_matrix(pos: [f32; 3], rot_deg: [f32; 3], scale: [f32; 3]) -> Mat4 {
    Mat4::from_translation(Vec3::from(pos))
        * Mat4::from_rotation_z(rot_deg[2].to_radians())
        * Mat4::from_rotation_y(rot_deg[1].to_radians())
        * Mat4::from_rotation_x(rot_deg[0].to_radians())
        * Mat4::from_scale(Vec3::from(scale))
}

/// Builds a `ObjectDesc` with `BlendDesc::Opaque` and `..Default::default()`.
pub(crate) fn simple_object(name: &str, source: &str, q: u32) -> ObjectDesc {
    ObjectDesc {
        name: name.to_string(),
        source: source.to_string(),
        q: Some(q),
        blend: BlendDesc::Opaque,
        ..ObjectDesc::default()
    }
}
