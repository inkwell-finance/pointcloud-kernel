//! Workload L stills: spatial strips of the grid, their reference rasterization and the
//! one-object engine that renders the baked file.

use std::sync::Arc;

use glam::{Mat4, Vec3, Vec4};
use pck_bake::BakeOptions;
use pck_core::asset::{MeshData, SceneAsset};
use pck_core::atlas::Atlas;
use pck_gpu::GpuContext;

use super::checks::{cell_triangles, centre, row_cells, vertex, STEP, WIDTH};
use super::fit::{fit, fit_sample};
use pck_engine::assets::{AssetSource, AssetSpec};
use pck_engine::camera::Camera;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::error::EngineError;
use pck_engine::scene::{CameraDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc};
use pck_verify::verify::{rasterize, RefCamera, RefLight};

/// Strips the grid's y extent is divided into.
pub const STRIPS: u32 = 32;
/// The strips rendered: first, middle, last.
pub const STRIP_VIEWS: [(u32, &str); 3] = [(0, "first"), (16, "middle"), (STRIPS - 1, "last")];
/// Light direction of the V setup.
const LIGHT: [f32; 3] = [1.0, 2.0, 3.0];

/// The input geometry of one strip, rebuilt from the recipe.
pub(super) struct Strip {
    /// The strip's input triangles; `None` for the point fixture.
    pub asset: Option<SceneAsset>,
    /// Input primitives (triangles or points) in the strip.
    pub primitives: u64,
    /// The strip's point positions for the point fixture (empty for the mesh fixture).
    pub cloud: Vec<[f32; 3]>,
}

impl Strip {
    /// Original input positions of what the view shows: the triangle vertices or the points.
    pub(super) fn positions(&self) -> &[[f32; 3]] {
        match self.asset.as_ref().and_then(|a| a.meshes.first()) {
            Some(mesh) => &mesh.positions,
            None => &self.cloud,
        }
    }
}

/// Cell rows whose y span `[r * STEP, (r + 1) * STEP]` overlaps strip `k` of the grid whose
/// cells number `cells`.
fn strip_rows(cells: u64, k: u32) -> std::ops::RangeInclusive<u64> {
    let rows = (cells - 1) / WIDTH + 1;
    let h = rows as f64 * STEP / f64::from(STRIPS);
    let (lo, hi) = (f64::from(k) * h, f64::from(k + 1) * h);
    let first = (0..rows)
        .find(|&r| (r + 1) as f64 * STEP >= lo)
        .unwrap_or(rows - 1);
    let last = (0..rows)
        .rev()
        .find(|&r| r as f64 * STEP <= hi)
        .unwrap_or(first);
    first..=last.max(first)
}

/// Strip `k` of the mesh of `m` triangles: every triangle of the overlapping cell rows.
pub(super) fn mesh_strip(m: u64, k: u32) -> Strip {
    let cells = m.div_ceil(2);
    let mut positions = Vec::new();
    for cy in strip_rows(cells, k) {
        for cx in 0..row_cells(cells, cy) {
            for (t, tri) in cell_triangles(cx, cy).iter().enumerate() {
                if 2 * (cy * WIDTH + cx) + t as u64 >= m {
                    continue;
                }
                positions.extend(tri.map(|(x, y)| vertex(x, y)));
            }
        }
    }
    let primitives = positions.len() as u64 / 3;
    let indices = (0..positions.len() as u32).collect();
    let mesh = MeshData {
        positions,
        indices,
        ..MeshData::default()
    };
    Strip {
        asset: Some(SceneAsset::single_mesh(mesh)),
        primitives,
        cloud: Vec::new(),
    }
}

/// Strip `k` of the point fixture of `n` points: bounds of the points of the overlapping rows.
pub(super) fn points_strip(n: u64, k: u32) -> Strip {
    let mut positions = Vec::new();
    for row in strip_rows(n, k) {
        for cx in 0..row_cells(n, row) {
            positions.push(centre(row * WIDTH + cx));
        }
    }
    Strip {
        asset: None,
        primitives: positions.len() as u64,
        cloud: positions,
    }
}

/// The V framing of a strip (yaw 17, pitch 19, vertical field of view 45, fill 0.8) fitted on
/// the projected input points: a deterministic subsample of at most 4096 points (every n-th
/// position) plus the points extreme along the axes and xy diagonals, with near and far from
/// every position's forward depth.
pub(super) fn strip_camera(strip: &Strip) -> CameraDesc {
    let all = strip.positions();
    fit(&fit_sample(all), all, 17.0, 19.0, 45.0, 0.8)
}

/// Pixels the strip's input triangles cover in the CPU oracle rasterization (`coverage > 0`).
pub(super) fn reference_mask(strip: &Strip, cam: &CameraDesc, w: u32, h: u32) -> Vec<bool> {
    let Some(asset) = &strip.asset else {
        return Vec::new();
    };
    let camera = Camera::from_desc(cam);
    let rc = RefCamera {
        view: camera.view(),
        proj: camera.proj(w as f32 / h as f32),
        width: w,
        height: h,
        near: cam.near,
    };
    let light = RefLight {
        dir: LIGHT,
        ambient: 0.25,
        unlit: false,
    };
    rasterize(asset, Mat4::IDENTITY, &rc, &light)
        .coverage
        .iter()
        .map(|&c| c > 0.0)
        .collect()
}

fn clip_poly(pts: &mut Vec<Vec4>, next: &mut Vec<Vec4>, sign: f32, axis: usize, z_near: bool) {
    next.clear();
    if pts.is_empty() {
        return;
    }
    let dist = |p: Vec4| -> f32 {
        if z_near {
            p.z
        } else {
            p.w - sign * p[axis]
        }
    };
    let mut prev = *pts.last().unwrap_or(&Vec4::ZERO);
    let mut dp = dist(prev);
    for &cur in pts.iter() {
        let dc = dist(cur);
        if (dp >= 0.0) != (dc >= 0.0) {
            let t = dp / (dp - dc);
            next.push(prev + (cur - prev) * t);
        }
        if dc >= 0.0 {
            next.push(cur);
        }
        prev = cur;
        dp = dc;
    }
    std::mem::swap(pts, next);
}

/// Exact viewport-clipped vertical pixel span of the full `m`-triangle mesh under `cam`.
pub(super) fn clipped_mesh_height(m: u64, cam: &CameraDesc, w: u32, h: u32) -> f64 {
    let vp = Camera::from_desc(cam).view_proj(w as f32 / h as f32);
    let cells = m.div_ceil(2);
    let rows = (cells - 1) / WIDTH + 1;
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut poly = Vec::with_capacity(12);
    let mut scratch = Vec::with_capacity(12);
    for cy in 0..rows {
        for cx in 0..row_cells(cells, cy) {
            for (t, tri) in cell_triangles(cx, cy).iter().enumerate() {
                if 2 * (cy * WIDTH + cx) + t as u64 >= m {
                    continue;
                }
                poly.clear();
                for &(vx, vy) in tri {
                    let p = vertex(vx, vy);
                    poly.push(vp * Vec3::from(p).extend(1.0));
                }
                clip_poly(&mut poly, &mut scratch, 1.0, 0, false);
                clip_poly(&mut poly, &mut scratch, -1.0, 0, false);
                clip_poly(&mut poly, &mut scratch, 1.0, 1, false);
                clip_poly(&mut poly, &mut scratch, -1.0, 1, false);
                clip_poly(&mut poly, &mut scratch, 1.0, 2, false);
                clip_poly(&mut poly, &mut scratch, 0.0, 2, true);
                for v in &poly {
                    if v.w > 0.0 {
                        let py = (0.5 - f64::from(v.y / v.w) * 0.5) * f64::from(h);
                        min_y = min_y.min(py);
                        max_y = max_y.max(py);
                    }
                }
            }
        }
    }
    if !min_y.is_finite() {
        return 0.0;
    }
    let r0 = (min_y.floor() as i64).clamp(0, i64::from(h) - 1);
    let r1 = (max_y.floor() as i64).clamp(0, i64::from(h) - 1);
    (r1 - r0 + 1).max(0) as f64
}

/// The V high-quality opaque settings at `P = atoms_log2`.
pub fn l_render_desc(width: u32, height: u32, atoms_log2: u32) -> RenderDesc {
    RenderDesc {
        width,
        height,
        mode: ModeDesc::Hq,
        atoms_log2,
        edl: false,
        bloom: false,
        tonemap: TonemapDesc::Identity,
        progressive: false,
        light_dir: LIGHT,
        ambient: 0.25,
        ..RenderDesc::default()
    }
}

/// An engine on `ctx` with one object (`q = 27`, identity script) of the baked `atlas`; the
/// upload has not been settled yet, see [`settle_engine`].
///
/// # Errors
/// Any engine error, including [`pck_gpu::GpuError::Budget`] for the render targets.
pub fn new_engine(
    ctx: GpuContext,
    render: RenderDesc,
    atlas: Arc<Atlas>,
) -> Result<Engine, EngineError> {
    let scene = SceneDesc {
        render,
        ..SceneDesc::default()
    };
    let mut engine = Engine::new(ctx, scene, EngineOptions::default())?;
    engine.add_asset(
        "shape",
        AssetSpec {
            source: AssetSource::Baked(atlas),
            import: pck_core::traits::ImportOptions::default(),
            bake: BakeOptions::default(),
        },
    )?;
    engine.add_object(ObjectDesc {
        name: "shape".into(),
        source: "shape".into(),
        q: Some(27),
        ..ObjectDesc::default()
    })?;
    Ok(engine)
}

/// Steps `engine` until the atlas is uploaded and delivered.
///
/// # Errors
/// An upload refused by the device budget arrives as [`EngineError::Job`] naming the budget
/// error; [`EngineError::Job`] when the asset never becomes ready.
pub fn settle_engine(engine: &mut Engine) -> Result<(), EngineError> {
    if !engine.settle(2_000_000)? || !engine.assets().is_ready("shape") {
        return Err(EngineError::Job("asset `shape` never became ready".into()));
    }
    Ok(())
}

/// [`new_engine`] followed by [`settle_engine`].
///
/// # Errors
/// Any error of the two steps.
pub fn engine_with_atlas(
    ctx: GpuContext,
    render: RenderDesc,
    atlas: Arc<Atlas>,
) -> Result<Engine, EngineError> {
    let mut engine = new_engine(ctx, render, atlas)?;
    settle_engine(&mut engine)?;
    Ok(engine)
}

/// Renders one frame from `cam` and returns the resolved depth (`> 0` where a sample landed).
///
/// # Errors
/// Any engine error.
pub fn render_depth(engine: &mut Engine, cam: &CameraDesc) -> Result<Vec<f32>, EngineError> {
    engine.set_camera(Camera::from_desc(cam));
    engine.frame()?;
    engine.read_resolved_depth()
}
