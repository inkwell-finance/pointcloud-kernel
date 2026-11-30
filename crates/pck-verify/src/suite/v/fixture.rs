//! V fixtures: the engine running a workload-V scene plus the original triangles imported back
//! from the files the workload wrote, which the CPU oracle rasterizes.

use glam::{Mat4, Vec3};
use pck_core::asset::{Geometry, SceneAsset};
use pck_gpu::{ContextOptions, GpuContext};
use pck_io::{ImportOptions, Registry};

use crate::suite::SuiteOptions;
use crate::verify::{rasterize, RefCamera, RefImage, RefLight};
use crate::workloads::{workload_v, VCase};
use pck_engine::camera::Camera;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::error::EngineError;
use pck_engine::scene::RenderDesc;

/// Steps `settle` may take before the fixture is declared stuck.
const SETTLE_STEPS: u32 = 2_000_000;

/// One engine readback of a rendered frame.
pub(in crate::suite) struct Shot {
    /// Linear colour entering the output encode.
    pub linear: Vec<[f32; 4]>,
    /// Depth after the default depth-aware hole fill (`S`).
    pub filled: Vec<f32>,
    /// Depth straight after resolve, before the fill (raw coverage).
    pub raw: Vec<f32>,
    /// Final RGBA8 output.
    pub pixels: Vec<u8>,
}

/// A running V scene and the oracle's inputs.
pub(in crate::suite) struct Fixture {
    /// The engine under test.
    pub engine: Engine,
    /// The workload's files imported back: the original triangles.
    pub asset: SceneAsset,
    /// Render settings the workload shipped.
    pub render: RenderDesc,
    /// Output size.
    pub size: (u32, u32),
}

/// Writes the workload into `<out>/assets`, imports the written file for the oracle, starts the
/// engine on a fresh device made from `context` and settles it.
pub(in crate::suite) fn open(
    opts: &SuiteOptions,
    context: &ContextOptions,
    case: VCase,
    yaw: f32,
) -> Result<Fixture, EngineError> {
    let workload = workload_v(
        &opts.out_dir.join("assets"),
        case,
        yaw,
        opts.width,
        opts.height,
    )?;
    let path = workload
        .files
        .first()
        .ok_or_else(|| EngineError::Config("workload V wrote no file".into()))?;
    let asset = Registry::with_defaults().import(path, &ImportOptions::default())?;
    let render = workload.scene.render.clone();
    let gpu = GpuContext::new_blocking(context)?;
    let mut engine = Engine::new(gpu, workload.scene, EngineOptions::default())?;
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Job(format!(
            "{}: the engine did not settle",
            workload.name
        )));
    }
    Ok(Fixture {
        engine,
        asset,
        render,
        size: (opts.width, opts.height),
    })
}

/// The oracle camera equal to the engine camera.
pub(in crate::suite) fn ref_camera(camera: &Camera, size: (u32, u32)) -> RefCamera {
    RefCamera {
        view: camera.view(),
        proj: camera.proj(size.0 as f32 / size.1.max(1) as f32),
        width: size.0,
        height: size.1,
        near: camera.near,
    }
}

/// The oracle light equal to the render description.
pub(in crate::suite) fn ref_light(render: &RenderDesc) -> RefLight {
    RefLight {
        dir: render.light_dir,
        ambient: render.ambient,
        unlit: false,
    }
}

/// World-space vertices of every mesh instance of `asset`.
pub(in crate::suite) fn world_points(asset: &SceneAsset) -> Vec<[f32; 3]> {
    asset
        .instances()
        .into_iter()
        .filter_map(|(geo, m)| match geo {
            Geometry::Mesh(k) => asset.meshes.get(k).map(|mesh| (mesh, m)),
            Geometry::Points(_) => None,
        })
        .flat_map(|(mesh, m)| {
            mesh.positions
                .iter()
                .map(move |p| m.transform_point3(Vec3::from(*p)).to_array())
        })
        .collect()
}

/// Extent of projected points in pixels: columns outside the frame and the vertical span.
pub(in crate::suite) struct Framing {
    /// `max(0, -left)` in pixels.
    pub left_overflow: f64,
    /// `max(0, right - W)` in pixels.
    pub right_overflow: f64,
    /// Projected height `max y - min y` in pixels.
    pub height_px: f64,
}

/// Projects `points` with `cam` (pixel `x` right, `y` down) and measures their extent.
pub(in crate::suite) fn framing(points: &[[f32; 3]], cam: &RefCamera) -> Framing {
    let vp = cam.proj * cam.view;
    let (w, h) = (f64::from(cam.width), f64::from(cam.height));
    let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in points {
        let c = vp * Vec3::from(*p).extend(1.0);
        let (nx, ny) = (f64::from(c.x / c.w), f64::from(c.y / c.w));
        let (px, py) = ((nx + 1.0) * 0.5 * w, (1.0 - ny) * 0.5 * h);
        x0 = x0.min(px);
        x1 = x1.max(px);
        y0 = y0.min(py);
        y1 = y1.max(py);
    }
    Framing {
        left_overflow: (-x0).max(0.0),
        right_overflow: (x1 - w).max(0.0),
        height_px: y1 - y0,
    }
}

impl Fixture {
    /// The oracle image of `asset` under the engine's current camera and light.
    pub(in crate::suite) fn reference_of(&self, asset: &SceneAsset) -> RefImage {
        let cam = ref_camera(self.engine.camera(), self.size);
        rasterize(asset, Mat4::IDENTITY, &cam, &ref_light(&self.render))
    }

    /// The oracle image of the imported original triangles.
    pub(in crate::suite) fn reference(&self) -> RefImage {
        self.reference_of(&self.asset)
    }

    /// The oracle camera of the engine's current camera.
    pub(in crate::suite) fn ref_cam(&self) -> RefCamera {
        ref_camera(self.engine.camera(), self.size)
    }

    /// Renders exactly one frame and reads everything back.
    pub(in crate::suite) fn shoot(&mut self) -> Result<Shot, EngineError> {
        self.engine.render()?;
        Ok(Shot {
            linear: self.engine.read_linear()?,
            filled: self.engine.read_depth()?,
            raw: self.engine.read_resolved_depth()?,
            pixels: self.engine.read_pixels()?,
        })
    }
}
