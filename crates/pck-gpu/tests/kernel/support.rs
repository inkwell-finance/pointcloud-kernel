//! Shared rig of the kernel tests: contexts, camera and rectangle maths, scene and object
//! builders, frame helpers and the flat-square image check.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, dead_code)]

use std::sync::OnceLock;

use glam::{Mat4, Vec3, Vec4};
use pck_core::abi::{GpuGlobals, GpuObject, NONE, OBJ_UNLIT};
use pck_core::isa;
use pck_core::testing::grid_atlas;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::{AtlasHandle, ContextOptions, GpuContext, GpuError, SceneBuffers};

pub const W: u32 = 256;
pub const H: u32 = 256;
pub const COL_A: [f32; 4] = [0.2, 0.5, 0.8, 1.0];
/// Translation that centres the unit square on the optical axis.
pub const T0: [f32; 3] = [-0.5, -0.5, 0.0];
pub const OPAQUE: GroupDesc = GroupDesc {
    blend: Blend::Opaque,
    program: Program::Vm,
};

static CTX: OnceLock<GpuContext> = OnceLock::new();
static CTX_NO64: OnceLock<GpuContext> = OnceLock::new();

pub fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("kernel tests need a hardware GPU adapter: {e}"))
    })
}

pub fn ctx_no64() -> &'static GpuContext {
    CTX_NO64.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions {
            force_no_int64: true,
            ..ContextOptions::default()
        })
        .unwrap_or_else(|e| panic!("kernel tests need a hardware GPU adapter: {e}"))
    })
}

pub fn camera(w: u32, h: u32) -> (Mat4, Mat4) {
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(
        45f32.to_radians(),
        w as f32 / h as f32,
        0.1,
        100.0,
    );
    (view, proj)
}

#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub x0: f32,
    pub x1: f32,
    pub y0: f32,
    pub y1: f32,
}

impl Rect {
    pub fn covers(&self, x: u32, y: u32, margin: f32) -> bool {
        let (x, y) = (x as f32, y as f32);
        x >= self.x0 + margin
            && x + 1.0 <= self.x1 - margin
            && y >= self.y0 + margin
            && y + 1.0 <= self.y1 - margin
    }

    pub fn touches(&self, x: u32, y: u32, margin: f32) -> bool {
        let (x, y) = (x as f32, y as f32);
        x + 1.0 > self.x0 - margin
            && x < self.x1 + margin
            && y + 1.0 > self.y0 - margin
            && y < self.y1 + margin
    }
}

/// Pixel rectangle of the unit square scaled by `s` and translated by `t`.
pub fn rect(w: u32, h: u32, t: [f32; 3], s: f32) -> Rect {
    let (view, proj) = camera(w, h);
    let vp = proj * view;
    let px = |p: [f32; 3]| {
        let c = vp * Vec4::new(p[0], p[1], p[2], 1.0);
        (
            (c.x / c.w * 0.5 + 0.5) * w as f32,
            (0.5 - c.y / c.w * 0.5) * h as f32,
        )
    };
    let a = px(t);
    let b = px([t[0] + s, t[1] + s, t[2]]);
    Rect {
        x0: a.0.min(b.0),
        x1: a.0.max(b.0),
        y0: a.1.min(b.1),
        y1: a.1.max(b.1),
    }
}

pub fn srgb8(c: [f32; 4]) -> [i32; 3] {
    [c[0], c[1], c[2]].map(|v| {
        let s = if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as i32
    })
}

pub fn globals(w: u32, h: u32, objects: u32, spp: f32, budget: u32) -> GpuGlobals {
    let (view, proj) = camera(w, h);
    GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        cam_pos: [0.0, 0.0, 3.0, 0.0],
        viewport: [w as f32, h as f32, proj.y_axis.y * h as f32 * 0.5, 0.1],
        light: [0.0, 0.0, 1.0, 0.2],
        density: [spp, 0.0, 0.01, 1.0],
        counts: [objects, 0, 0, 0],
        caps: [0, budget, 0, 0],
        ..GpuGlobals::default()
    }
}

pub struct Rig {
    pub ctx: &'static GpuContext,
    pub scene: SceneBuffers,
    pub kernel: Kernel,
    pub handle: AtlasHandle,
}

/// `(word base, script length, constant pool base)`.
pub type Prog = (u32, u32, u32);

pub fn op(name: &str) -> &'static isa::OpInfo {
    isa::op_by_name(name).unwrap_or_else(|| panic!("op {name} missing"))
}

pub fn rig_on(ctx: &'static GpuContext, w: u32, h: u32) -> Rig {
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let handle = scene.add_atlas(ctx, &grid_atlas(6, 2)).unwrap();
    let cfg = KernelConfig {
        width: w,
        height: h,
        work_item_capacity: 1 << 14,
        instance_capacity: 1 << 12,
        capture_capacity: 1 << 18,
        ..KernelConfig::default()
    };
    let mut kernel = Kernel::new(ctx, &scene, cfg).unwrap();
    let post = kernel.post_chain_mut();
    assert!(post.set_enabled("edl", false));
    post.typed_mut::<TonemapPass>("tonemap")
        .unwrap()
        .set_mode(TonemapMode::Identity);
    Rig {
        ctx,
        scene,
        kernel,
        handle,
    }
}

impl Rig {
    pub fn const_prog(&mut self, c: [f32; 4]) -> Prog {
        let mut p = Vec::new();
        isa::encode(op("const4"), 2, &[], &c.map(f32::to_bits), &mut p);
        let base = self.scene.add_words(self.ctx, &p).unwrap();
        (base, p.len() as u32, NONE)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn object(
        &self,
        prog: Prog,
        first: u32,
        t: [f32; 3],
        s: f32,
        group: u32,
        q: u32,
    ) -> GpuObject {
        let model = Mat4::from_translation(Vec3::from(t)) * Mat4::from_scale(Vec3::splat(s));
        GpuObject {
            model_a: model.to_cols_array_2d(),
            atlas_a: self.handle.as_abi(),
            atlas_b: self.handle.as_abi(),
            lod: [first, 0, 64, q],
            ids: [NONE, 1, prog.0, prog.1],
            mode: [group, 0, OBJ_UNLIT, NONE],
            ext: [prog.2, 0, 0, 0],
            shade: [s * s / 64.0, s * s / 64.0, 1.0, 1.0],
            bound: [t[0] + 0.5 * s, t[1] + 0.5 * s, t[2], 0.8 * s],
            ..GpuObject::default()
        }
    }

    pub fn flat(&mut self) {
        let p = self.const_prog(COL_A);
        let o = self.object(p, 0, T0, 1.0, 0, 12);
        self.scene.set_objects(self.ctx, &[o]).unwrap();
    }

    pub fn frame_with(
        &mut self,
        mode: RasterMode,
        g: &GpuGlobals,
        groups: &[GroupDesc],
        instances: u32,
    ) -> Result<(), GpuError> {
        let p = FrameParams {
            globals: *g,
            mode,
            groups,
            instance_count: instances,
            progressive: false,
            reset_accumulation: false,
        };
        self.kernel.render(self.ctx, &self.scene, &p).map(|_| ())
    }

    pub fn frame(&mut self, mode: RasterMode, g: &GpuGlobals) {
        self.frame_with(mode, g, &[OPAQUE], 64).unwrap();
    }

    pub fn pixels(&self) -> Vec<u8> {
        self.kernel.read_pixels(self.ctx).unwrap()
    }

    pub fn depth(&self) -> Vec<f32> {
        self.kernel.read_depth(self.ctx).unwrap()
    }
}

/// Inside the rectangle (1 px in) the pixel shows `col` at `depth`; 2 px outside it is empty.
pub fn check_flat(px: &[u8], depth: &[f32], r: Rect, col: [f32; 4], want_depth: f32, what: &str) {
    let want = srgb8(col);
    let (mut inside, mut outside) = (0, 0);
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            if r.covers(x, y, 1.0) {
                inside += 1;
                for c in 0..3 {
                    let got = i32::from(px[i * 4 + c]);
                    assert!(
                        (got - want[c]).abs() <= 1,
                        "{what}: ({x},{y}) ch {c}: {got} vs {}",
                        want[c]
                    );
                }
                assert!(
                    (depth[i] - want_depth).abs() < 1e-4,
                    "{what}: ({x},{y}) depth {}",
                    depth[i]
                );
            } else if !r.touches(x, y, 2.0) {
                outside += 1;
                assert_eq!(
                    &px[i * 4..i * 4 + 3],
                    &[0, 0, 0],
                    "{what}: ({x},{y}) not background"
                );
                assert_eq!(depth[i], 0.0, "{what}: ({x},{y}) depth");
            }
        }
    }
    assert!(
        inside > 8_000 && outside > 40_000,
        "{what}: {inside} {outside}"
    );
}

pub fn flat_globals() -> GpuGlobals {
    globals(W, H, 1, 32.0, 0)
}
