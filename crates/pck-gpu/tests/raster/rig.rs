//! Shared rig of the raster tests: scene, work and target buffers, the CPU mirror and pixel checks.
// Each test file compiles this rig separately and uses only part of it, hence `dead_code`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, dead_code)]

use std::sync::OnceLock;

use glam::{Mat4, Vec3, Vec4};
use pck_core::abi::{
    GpuGlobals, GpuObject, GpuWorkItem, COUNTER_GROUP_BASE, COUNTER_GROUP_COUNT, COUNTER_WORDS,
    GROUP_ROW, ITEM_SAMPLES, NONE, OBJ_UNLIT,
};
use pck_core::atlas::Atlas;
use pck_core::isa::{self, OpInfo};
use pck_core::reference::{eval_ordinal, RefObject};
use pck_core::testing::grid_atlas;
use pck_gpu::passes::raster::{Program, RasterPass, RasterVariant};
use pck_gpu::targets::Targets;
use pck_gpu::work::WorkBuffers;
use pck_gpu::{AtlasHandle, ContextOptions, GpuContext, SceneBuffers, ShaderComposer};

pub const W: u32 = 256;
pub const H: u32 = 256;
pub const Q: u32 = 14;
/// Samples per node for tests that only need modest coverage (at most 4 per pixel).
pub const M_FULL: u32 = 4096;
/// Samples per node for per-pixel coverage assertions (more than 32 per covered pixel).
pub const M_DENSE: u32 = 16384;
pub const CAPTURE_CAP: u32 = 1 << 20;
pub const COL_A: [f32; 4] = [0.2, 0.5, 0.8, 1.0];
pub const COL_B: [f32; 4] = [0.9, 0.3, 0.1, 1.0];

pub static CTX: OnceLock<GpuContext> = OnceLock::new();
pub static CTX_NO64: OnceLock<GpuContext> = OnceLock::new();

pub fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("raster tests need a hardware GPU adapter: {e}"))
    })
}

pub fn ctx_no64() -> &'static GpuContext {
    CTX_NO64.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions {
            force_no_int64: true,
            ..ContextOptions::default()
        })
        .unwrap_or_else(|e| panic!("raster tests need a hardware GPU adapter: {e}"))
    })
}

pub fn op(name: &str) -> &'static OpInfo {
    isa::op_by_name(name).unwrap_or_else(|| panic!("op {name} missing"))
}

/// Camera at (0, 0, 3) looking down -Z, 45 degrees, square viewport.
pub fn camera() -> (Mat4, Mat4) {
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(45f32.to_radians(), 1.0, 0.1, 100.0);
    (view, proj)
}

/// CPU projection with the matrices the shader uses: pixel coordinates and view depth.
pub fn project(vp: &Mat4, p: [f32; 3]) -> (f32, f32, f32) {
    let c = *vp * Vec4::new(p[0], p[1], p[2], 1.0);
    let (nx, ny) = (c.x / c.w, c.y / c.w);
    (
        (nx * 0.5 + 0.5) * W as f32,
        (0.5 - ny * 0.5) * H as f32,
        c.w,
    )
}

/// Pixel-space bounding box of a unit square translated by `t`.
#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub x0: f32,
    pub x1: f32,
    pub y0: f32,
    pub y1: f32,
}

impl Rect {
    /// The whole pixel box lies at least `margin` pixels inside the rectangle.
    pub fn covers(&self, x: u32, y: u32, margin: f32) -> bool {
        let (x, y) = (x as f32, y as f32);
        x >= self.x0 + margin
            && x + 1.0 <= self.x1 - margin
            && y >= self.y0 + margin
            && y + 1.0 <= self.y1 - margin
    }

    /// The pixel box intersects the rectangle grown by `margin` pixels.
    pub fn touches(&self, x: u32, y: u32, margin: f32) -> bool {
        let (x, y) = (x as f32, y as f32);
        x + 1.0 > self.x0 - margin
            && x < self.x1 + margin
            && y + 1.0 > self.y0 - margin
            && y < self.y1 + margin
    }
}

/// `(rect, view depth, linear colour)` of one flat layer.
pub type Layer = (Rect, f32, [f32; 3]);

pub fn srgb8(c: [f32; 3]) -> [u32; 3] {
    c.map(|v| {
        let v = v.clamp(0.0, 1.0);
        let e = if v <= 31_308.0 / 10_000_000.0 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (e * 255.0).round() as u32
    })
}

pub fn unpack(p: u32) -> [u32; 3] {
    [p & 255, (p >> 8) & 255, (p >> 16) & 255]
}

pub fn depth_of(inv: u32) -> f32 {
    f32::from_bits(!inv)
}

pub fn within_ulps(a: f32, b: f32, n: u32) -> bool {
    a.to_bits().abs_diff(b.to_bits()) <= n
}

pub fn full_items(objects: &[u32], m: u32) -> Vec<GpuWorkItem> {
    objects
        .iter()
        .flat_map(|&object| {
            (0..64u32).flat_map(move |node| {
                (0..m.div_ceil(ITEM_SAMPLES)).map(move |c| GpuWorkItem {
                    object,
                    node,
                    tile: c,
                    m,
                })
            })
        })
        .collect()
}

/// Everything a raster test needs: scene, work and target buffers, the pass, the CPU mirror.
pub struct Rig {
    pub ctx: &'static GpuContext,
    pub scene: SceneBuffers,
    pub work: WorkBuffers,
    pub targets: Targets,
    pub raster: RasterPass,
    pub atlas: Atlas,
    pub handle: AtlasHandle,
    pub words: Vec<u32>,
    pub objs: Vec<GpuObject>,
    pub items: u32,
    pub vp: Mat4,
    /// Global flags (`globals.counts.w`) of every following `set_scene`.
    pub flags: u32,
}

/// `(word base, script length, constant pool base)` of an object's program.
pub type Prog = (u32, u32, u32);

impl Rig {
    pub fn new(ctx: &'static GpuContext) -> Self {
        let atlas = grid_atlas(6, 2);
        let mut scene = SceneBuffers::new(ctx).unwrap();
        let handle = scene.add_atlas(ctx, &atlas).unwrap();
        let work = WorkBuffers::new(ctx, 4096, 4096).unwrap();
        let mut targets = Targets::new(ctx, W, H).unwrap();
        targets.ensure_all(ctx).unwrap();
        let mut composer = ShaderComposer::new();
        WorkBuffers::register_modules(&mut composer);
        targets.register_modules(&mut composer);
        let raster = RasterPass::new(ctx, &composer, &scene, &work, &targets, CAPTURE_CAP).unwrap();
        let (view, proj) = camera();
        Self {
            ctx,
            scene,
            work,
            targets,
            raster,
            atlas,
            handle,
            words: Vec::new(),
            objs: Vec::new(),
            items: 0,
            vp: proj * view,
            flags: 0,
        }
    }

    /// Appends `words` to the heap (and its CPU mirror); returns their base.
    pub fn add_words(&mut self, words: &[u32]) -> u32 {
        let base = self.scene.add_words(self.ctx, words).unwrap();
        self.words.resize(base as usize, 0);
        self.words.extend_from_slice(words);
        base
    }

    /// A program that sets the colour register to `c`.
    pub fn const_program(&mut self, c: [f32; 4]) -> Prog {
        let mut p = Vec::new();
        isa::encode(op("const4"), 2, &[], &c.map(f32::to_bits), &mut p);
        let base = self.add_words(&p);
        (base, p.len() as u32, NONE)
    }

    pub fn object(&self, prog: Prog, flags: u32, t: [f32; 3]) -> GpuObject {
        GpuObject {
            model_a: Mat4::from_translation(Vec3::from(t)).to_cols_array_2d(),
            atlas_a: self.handle.as_abi(),
            atlas_b: self.handle.as_abi(),
            lod: [0, 0, 64, Q],
            ids: [NONE, 1, prog.0, prog.1],
            mode: [0, 0, flags, NONE],
            ext: [prog.2, 0, 0, 0],
            shade: [1.0, 1.0, 0.0, 1.0],
            ..GpuObject::default()
        }
    }

    pub fn set_scene(&mut self, objs: Vec<GpuObject>, light: [f32; 4], tol: f32) {
        let (view, proj) = camera();
        let g = GpuGlobals {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            view_proj: self.vp.to_cols_array_2d(),
            cam_pos: [0.0, 0.0, 3.0, 0.0],
            viewport: [W as f32, H as f32, proj.y_axis.y * H as f32 * 0.5, 0.1],
            light,
            density: [0.0, 0.0, tol, 0.0],
            counts: [objs.len() as u32, 0, 0, self.flags],
            budget: [
                self.work.instance_capacity(),
                self.work.block_capacity(),
                CAPTURE_CAP,
                0,
            ],
            ..GpuGlobals::default()
        };
        self.scene.set_objects(self.ctx, &objs).unwrap();
        self.scene.set_globals(self.ctx, &g);
        self.objs = objs;
    }

    pub fn set_items(&mut self, items: &[GpuWorkItem]) {
        let n = items.len() as u32;
        let q = &self.ctx.queue;
        q.write_buffer(self.work.items_buffer(), 0, bytemuck::cast_slice(items));
        let args = [n.min(GROUP_ROW), n.div_ceil(GROUP_ROW), 1u32];
        q.write_buffer(self.work.indirect_buffer(), 0, bytemuck::cast_slice(&args));
        self.items = n;
    }

    /// Clears targets, capture and counters, then runs `passes` on group 0.
    pub fn run(&self, passes: &[(RasterVariant, Program)]) {
        self.run_with(passes, true);
    }

    /// Like [`Rig::run`] but keeps the targets and capture buffer as they are.
    pub fn run_keep(&self, passes: &[(RasterVariant, Program)]) {
        self.run_with(passes, false);
    }

    fn run_with(&self, passes: &[(RasterVariant, Program)], clear: bool) {
        let mut counters = vec![0u32; COUNTER_WORDS as usize];
        counters[COUNTER_GROUP_COUNT as usize] = self.items;
        counters[COUNTER_GROUP_BASE as usize] = 0;
        let q = &self.ctx.queue;
        q.write_buffer(
            self.work.counters_buffer(),
            0,
            bytemuck::cast_slice(&counters),
        );
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        if clear {
            self.targets.clear(&mut enc, false);
            self.raster.clear_capture(&mut enc);
        }
        for &(variant, program) in passes {
            self.raster
                .encode(
                    &mut enc,
                    variant,
                    program,
                    0,
                    &self.scene,
                    &self.work,
                    &self.targets,
                )
                .unwrap();
        }
        q.submit(Some(enc.finish()));
    }

    pub fn cpu_ref(&self, obj: usize) -> RefObject<'_> {
        RefObject {
            object: &self.objs[obj],
            atlas_a: &self.atlas,
            atlas_b: &self.atlas,
            words: &self.words,
        }
    }

    pub fn rect(&self, t: [f32; 3]) -> Rect {
        let a = project(&self.vp, t);
        let b = project(&self.vp, [t[0] + 1.0, t[1] + 1.0, t[2]]);
        Rect {
            x0: a.0.min(b.0),
            x1: a.0.max(b.0),
            y0: a.1.min(b.1),
            y1: a.1.max(b.1),
        }
    }

    pub fn read_words(&self, buf: &wgpu::Buffer, count: usize) -> Vec<u32> {
        let bytes = self.ctx.read_buffer(buf, 0, count as u64 * 4).unwrap();
        bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
    }

    pub fn acc(&self) -> Vec<u32> {
        self.read_words(self.targets.acc_buffer(), (W * H * 5) as usize)
    }

    pub fn vis_bytes(&self) -> Vec<u8> {
        let per = if self.targets.int64() { 8 } else { 4 };
        let size = u64::from(W * H) * per;
        self.ctx
            .read_buffer(self.targets.vis_buffer(), 0, size)
            .unwrap()
    }

    /// The FAST pass sequences available on the device.
    pub fn fast_sequences(&self) -> Vec<Vec<(RasterVariant, Program)>> {
        let mut v = vec![vec![
            (RasterVariant::FastDepth, Program::Vm),
            (RasterVariant::FastColor, Program::Vm),
        ]];
        if self.raster.variants().contains(&RasterVariant::FastU64) {
            v.push(vec![(RasterVariant::FastU64, Program::Vm)]);
        }
        v
    }

    /// Two flat layers: A at z = 0 (depth 3), B at z = 1 (depth 2) overlapping it.
    pub fn two_layers(&mut self, light: [f32; 4]) -> Vec<Layer> {
        let (pa, pb) = (self.const_program(COL_A), self.const_program(COL_B));
        let (ta, tb) = ([0.0, 0.0, 0.0], [-0.6, -0.6, 1.0]);
        let objs = vec![
            self.object(pa, OBJ_UNLIT, ta),
            self.object(pb, OBJ_UNLIT, tb),
        ];
        self.set_scene(objs, light, 0.01);
        self.set_items(&full_items(&[0, 1], M_DENSE));
        vec![
            (self.rect(tb), 2.0, [COL_B[0], COL_B[1], COL_B[2]]),
            (self.rect(ta), 3.0, [COL_A[0], COL_A[1], COL_A[2]]),
        ]
    }

    /// Checks every decidable pixel of the FAST targets against `layers` (nearest first);
    /// returns the number of pixels that had a definite expectation.
    pub fn check_fast(&self, layers: &[Layer], what: &str) -> usize {
        let inv = self.targets.read_inv(self.ctx).unwrap();
        let payload = self.targets.read_payload(self.ctx).unwrap();
        let mut checked = 0;
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                match expectation(layers, x, y) {
                    Expect::Skip => {}
                    Expect::Empty => {
                        assert_eq!((inv[i], payload[i]), (0, 0), "{what}: pixel ({x},{y})");
                        checked += 1;
                    }
                    Expect::Layer(d, c) => {
                        let got = depth_of(inv[i]);
                        assert!(
                            inv[i] != 0 && (got - d).abs() <= 1e-4,
                            "{what}: pixel ({x},{y}) depth {got}, expected {d}"
                        );
                        let (g, e) = (unpack(payload[i]), srgb8(c));
                        let close = g.iter().zip(&e).all(|(a, b)| a.abs_diff(*b) <= 1);
                        assert!(
                            close,
                            "{what}: pixel ({x},{y}) colour {g:?}, expected {e:?}"
                        );
                        assert_eq!(payload[i] >> 24, 255, "{what}: alpha byte at ({x},{y})");
                        checked += 1;
                    }
                }
            }
        }
        checked
    }

    pub fn resolve_hq_depth(&self) -> Vec<f32> {
        use pck_gpu::passes::resolve::{ResolveMode, ResolvePass};
        let resolve = ResolvePass::new(
            self.ctx,
            &ShaderComposer::new(),
            &self.targets,
            self.scene.buffers().globals,
        )
        .unwrap();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        resolve.encode(&mut enc, &self.targets, ResolveMode::Hq);
        self.ctx.queue.submit(Some(enc.finish()));
        self.targets.read_depth(self.ctx).unwrap()
    }
}

pub enum Expect {
    Skip,
    Empty,
    Layer(f32, [f32; 3]),
}

/// What pixel `(x, y)` must show: the nearest layer touching it decides, edge pixels are skipped.
pub fn expectation(layers: &[Layer], x: u32, y: u32) -> Expect {
    for (rect, d, c) in layers {
        if rect.covers(x, y, 2.0) {
            return Expect::Layer(*d, *c);
        }
        if rect.touches(x, y, 2.0) {
            return Expect::Skip;
        }
    }
    Expect::Empty
}

pub fn pixel_matches(pix: u32, fx: f32, fy: f32) -> bool {
    let ok = |g: u32, f: f32| {
        let lo = (f - 1e-3).floor().max(0.0) as u32;
        let hi = ((f + 1e-3).floor() as u32).min(W - 1);
        g >= lo && g <= hi
    };
    ok(pix % W, fx) && ok(pix / W, fy)
}

/// Number of samples of object 0 (all nodes, ordinals `0..m`) the CPU puts inside the viewport.
pub fn cpu_in_view(rig: &Rig, m: u32) -> usize {
    let ro = rig.cpu_ref(0);
    (0..64u32)
        .map(|node| {
            (0..m)
                .filter(|&k| {
                    let p = eval_ordinal(&ro, node, k, 0, false).unwrap();
                    let c = rig.vp * Vec4::new(p.pos[0], p.pos[1], p.pos[2], 1.0);
                    c.w > 0.1 && (c.x / c.w).abs() <= 1.0 && (c.y / c.w).abs() <= 1.0
                })
                .count()
        })
        .sum()
}

pub fn capture_run(rig: &Rig) -> (u32, Vec<pck_gpu::passes::raster::CaptureRecord>) {
    rig.run(&[(RasterVariant::Capture, Program::Vm)]);
    let stats = rig.work.read_stats(rig.ctx).unwrap();
    let recs = rig.raster.read_capture(rig.ctx, stats.valid).unwrap();
    (stats.valid, recs)
}
