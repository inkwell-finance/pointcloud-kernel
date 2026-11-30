//! Real-GPU tests of the kernel's modes: occlusion, additive blending, progressive HQ, proxies,
//! resize, the timestamp profiler and the visible-pixel counter.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::OnceLock;

use glam::{Mat4, Vec3, Vec4};
use pck_core::abi::{GpuGlobals, GpuObject, NONE, OBJ_UNLIT};
use pck_core::isa;
use pck_core::testing::grid_atlas;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::{AtlasHandle, ContextOptions, GpuContext, GpuError, SceneBuffers};

const W: u32 = 256;
const H: u32 = 256;
const COL_A: [f32; 4] = [0.2, 0.5, 0.8, 1.0];
const COL_B: [f32; 4] = [0.9, 0.3, 0.1, 1.0];
const T0: [f32; 3] = [-0.5, -0.5, 0.0];
const OPAQUE: GroupDesc = GroupDesc {
    blend: Blend::Opaque,
    program: Program::Vm,
};
const ADDITIVE: GroupDesc = GroupDesc {
    blend: Blend::Additive,
    program: Program::Vm,
};

static CTX: OnceLock<GpuContext> = OnceLock::new();

fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("kernel tests need a hardware GPU adapter: {e}"))
    })
}

fn camera(w: u32, h: u32) -> (Mat4, Mat4) {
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
struct Rect {
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
}

impl Rect {
    fn covers(&self, x: u32, y: u32, margin: f32) -> bool {
        let (x, y) = (x as f32, y as f32);
        x >= self.x0 + margin
            && x + 1.0 <= self.x1 - margin
            && y >= self.y0 + margin
            && y + 1.0 <= self.y1 - margin
    }

    fn touches(&self, x: u32, y: u32, margin: f32) -> bool {
        let (x, y) = (x as f32, y as f32);
        x + 1.0 > self.x0 - margin
            && x < self.x1 + margin
            && y + 1.0 > self.y0 - margin
            && y < self.y1 + margin
    }
}

fn rect(w: u32, h: u32, t: [f32; 3], s: f32) -> Rect {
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

fn srgb8(c: [f32; 4]) -> [i32; 3] {
    [c[0], c[1], c[2]].map(|v| {
        let s = if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round() as i32
    })
}

fn globals(w: u32, h: u32, objects: u32, spp: f32, budget: u32) -> GpuGlobals {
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

struct Rig {
    ctx: &'static GpuContext,
    scene: SceneBuffers,
    kernel: Kernel,
    handle: AtlasHandle,
}

type Prog = (u32, u32, u32);

fn rig(w: u32, h: u32) -> Rig {
    let ctx = ctx();
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let handle = scene.add_atlas(ctx, &grid_atlas(6, 2)).unwrap();
    let cfg = KernelConfig {
        width: w,
        height: h,
        work_item_capacity: 1 << 14,
        instance_capacity: 1 << 12,
        capture_capacity: 1 << 16,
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
    fn const_prog(&mut self, c: [f32; 4]) -> Prog {
        let op = isa::op_by_name("const4").unwrap();
        let mut p = Vec::new();
        isa::encode(op, 2, &[], &c.map(f32::to_bits), &mut p);
        let base = self.scene.add_words(self.ctx, &p).unwrap();
        (base, p.len() as u32, NONE)
    }

    fn object(
        &self,
        prog: Prog,
        first: u32,
        t: [f32; 3],
        s: f32,
        group: u32,
        blend: u32,
    ) -> GpuObject {
        let model = Mat4::from_translation(Vec3::from(t)) * Mat4::from_scale(Vec3::splat(s));
        GpuObject {
            model_a: model.to_cols_array_2d(),
            atlas_a: self.handle.as_abi(),
            atlas_b: self.handle.as_abi(),
            lod: [first, 0, 64, 12],
            ids: [NONE, 1, prog.0, prog.1],
            mode: [group, blend, OBJ_UNLIT, NONE],
            ext: [prog.2, 0, 0, 0],
            shade: [s * s / 64.0, s * s / 64.0, 1.0, 1.0],
            bound: [t[0] + 0.5 * s, t[1] + 0.5 * s, t[2], 0.8 * s],
            ..GpuObject::default()
        }
    }

    fn set(&mut self, objs: &[GpuObject]) {
        self.scene.set_objects(self.ctx, objs).unwrap();
    }

    fn frame(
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

    fn resolved_covered(&self) -> usize {
        let d = self.kernel.read_resolved_depth(self.ctx).unwrap();
        d.iter().filter(|&&v| v > 0.0).count()
    }
}

fn pixel_at(px: &[u8], w: u32, x: u32, y: u32) -> [i32; 3] {
    let i = ((y * w + x) * 4) as usize;
    [px[i], px[i + 1], px[i + 2]].map(i32::from)
}

#[test]
fn nearer_square_hides_the_far_one_in_both_modes() {
    for mode in [RasterMode::Fast, RasterMode::Hq] {
        let mut r = rig(W, H);
        let (pa, pb) = (r.const_prog(COL_A), r.const_prog(COL_B));
        let near_t = [-0.25, -0.25, 1.0];
        let far = r.object(pa, 0, T0, 1.0, 0, 0);
        let near = r.object(pb, 64, near_t, 1.0, 0, 0);
        r.set(&[far, near]);
        r.frame(mode, &globals(W, H, 2, 32.0, 0), &[OPAQUE], 128)
            .unwrap();
        let (px, depth) = (
            r.kernel.read_pixels(ctx()).unwrap(),
            r.kernel.read_depth(ctx()).unwrap(),
        );
        let (rf, rn) = (rect(W, H, T0, 1.0), rect(W, H, near_t, 1.0));
        let (want_a, want_b) = (srgb8(COL_A), srgb8(COL_B));
        let (mut overlap, mut far_only) = (0, 0);
        for y in 0..H {
            for x in 0..W {
                let (got, d) = (pixel_at(&px, W, x, y), depth[(y * W + x) as usize]);
                if rn.covers(x, y, 1.0) && rf.covers(x, y, 1.0) {
                    overlap += 1;
                    for c in 0..3 {
                        assert!(
                            (got[c] - want_b[c]).abs() <= 1,
                            "{mode:?} ({x},{y}) {got:?}"
                        );
                    }
                    assert!((d - 2.0).abs() < 1e-3, "{mode:?} ({x},{y}) depth {d}");
                } else if rf.covers(x, y, 1.0) && !rn.touches(x, y, 1.0) {
                    far_only += 1;
                    for c in 0..3 {
                        assert!(
                            (got[c] - want_a[c]).abs() <= 1,
                            "{mode:?} ({x},{y}) {got:?}"
                        );
                    }
                    assert!((d - 3.0).abs() < 1e-3, "{mode:?} ({x},{y}) depth {d}");
                }
            }
        }
        assert!(
            overlap > 2_000 && far_only > 1_000,
            "{mode:?}: {overlap} {far_only}"
        );
    }
}

/// Mean linear red inside the square for an additive object with the given energy.
fn additive_mean(energy: f32) -> f64 {
    let mut r = rig(W, H);
    let p = r.const_prog([0.8, 0.4, 0.2, 0.5]);
    let mut o = r.object(p, 0, T0, 1.0, 0, 1);
    o.shade[3] = energy;
    r.set(&[o]);
    r.frame(
        RasterMode::Fast,
        &globals(W, H, 1, 16.0, 0),
        &[ADDITIVE],
        64,
    )
    .unwrap();
    let lin = r.kernel.read_linear(ctx()).unwrap();
    let rc = rect(W, H, T0, 1.0);
    let (mut sum, mut n) = (0.0f64, 0u32);
    for y in 0..H {
        for x in 0..W {
            let v = lin[(y * W + x) as usize];
            if rc.covers(x, y, 3.0) {
                sum += f64::from(v[0]);
                n += 1;
            } else if !rc.touches(x, y, 3.0) {
                assert!(v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0, "({x},{y}) {v:?}");
            }
        }
    }
    sum / f64::from(n)
}

#[test]
fn additive_energy_scales_with_shade_w() {
    let one = additive_mean(1.0);
    let two = additive_mean(2.0);
    assert!(one > 0.0, "{one}");
    let ratio = two / one;
    assert!((ratio - 2.0).abs() < 0.2, "ratio {ratio}");
}

#[test]
fn additive_behind_an_opaque_nearer_square_adds_nothing() {
    let near_t = [-0.5, -0.5, 1.0];
    let mut r = rig(W, H);
    let (pb, pa) = (r.const_prog(COL_B), r.const_prog([0.8, 0.4, 0.2, 0.5]));
    let near = r.object(pb, 0, near_t, 1.0, 0, 0);
    r.set(&[near]);
    r.frame(RasterMode::Fast, &globals(W, H, 1, 16.0, 0), &[OPAQUE], 64)
        .unwrap();
    let base = r.kernel.read_linear(ctx()).unwrap();

    let behind = r.object(pa, 64, T0, 1.0, 1, 1);
    r.set(&[near, behind]);
    r.frame(
        RasterMode::Fast,
        &globals(W, H, 2, 16.0, 0),
        &[OPAQUE, ADDITIVE],
        128,
    )
    .unwrap();
    let both = r.kernel.read_linear(ctx()).unwrap();
    let rc = rect(W, H, T0, 1.0);
    let mut checked = 0;
    for y in 0..H {
        for x in 0..W {
            if rc.covers(x, y, 2.0) {
                checked += 1;
                let i = (y * W + x) as usize;
                for c in 0..3 {
                    assert!(
                        (base[i][c] - both[i][c]).abs() < 1e-3,
                        "({x},{y}) {:?} {:?}",
                        base[i],
                        both[i]
                    );
                }
                assert!(base[i][0] > 0.1);
            }
        }
    }
    assert!(checked > 5_000);
}

#[test]
fn progressive_hq_accumulates_and_resets() {
    let mut r = rig(W, H);
    let p = r.const_prog(COL_A);
    let o = r.object(p, 0, T0, 1.0, 0, 0);
    r.set(&[o]);
    let mut g = globals(W, H, 1, 0.25, 0);
    let mut render = |r: &mut Rig, i: u32, reset: bool| {
        g.counts[2] = i;
        let fp = FrameParams {
            globals: g,
            mode: RasterMode::Hq,
            groups: &[OPAQUE],
            instance_count: 64,
            progressive: true,
            reset_accumulation: reset,
        };
        r.kernel.render(r.ctx, &r.scene, &fp).unwrap();
    };
    render(&mut r, 0, true);
    let first = r.resolved_covered();
    for i in 1..16 {
        render(&mut r, i, false);
    }
    let after = r.resolved_covered();
    assert!(first > 500, "{first}");
    assert!(after >= 3 * first, "first {first}, after 16 frames {after}");
    render(&mut r, 16, true);
    let reset = r.resolved_covered();
    assert!(reset < after / 2, "reset {reset}, accumulated {after}");
}

#[test]
fn proxy_toggle_follows_density_y() {
    let mut r = rig(W, H);
    let p = r.const_prog(COL_A);
    let o = r.object(p, 0, [-0.025, -0.025, 0.0], 0.05, 0, 0);
    r.set(&[o]);
    let mut g = globals(W, H, 1, 16.0, 0);
    g.density[1] = 8.0;
    r.frame(RasterMode::Fast, &g, &[OPAQUE], 64).unwrap();
    let on = r.kernel.stats(ctx()).unwrap();
    assert!(on.proxy > 0, "{on:?}");
    assert!(r.resolved_covered() > 0);
    g.density[1] = 0.0;
    r.frame(RasterMode::Fast, &g, &[OPAQUE], 64).unwrap();
    let off = r.kernel.stats(ctx()).unwrap();
    assert_eq!(off.proxy, 0, "{off:?}");
    assert!(r.resolved_covered() > 0);
}

#[test]
fn resize_keeps_the_square_centred() {
    let mut r = rig(W, H);
    r.set(&[]);
    let p = r.const_prog(COL_A);
    let o = r.object(p, 0, T0, 1.0, 0, 0);
    r.set(&[o]);
    r.kernel.resize(ctx(), &r.scene, 128, 64).unwrap();
    assert_eq!(
        (r.kernel.config().width, r.kernel.config().height),
        (128, 64)
    );
    let err = r
        .frame(RasterMode::Fast, &globals(W, H, 1, 32.0, 0), &[OPAQUE], 64)
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidInput(_)), "{err:?}");
    r.frame(
        RasterMode::Fast,
        &globals(128, 64, 1, 32.0, 0),
        &[OPAQUE],
        64,
    )
    .unwrap();
    assert_eq!(r.kernel.read_pixels(ctx()).unwrap().len(), 128 * 64 * 4);
    let depth = r.kernel.read_resolved_depth(ctx()).unwrap();
    let (mut x0, mut x1, mut y0, mut y1) = (u32::MAX, 0, u32::MAX, 0);
    for y in 0..64u32 {
        for x in 0..128u32 {
            if depth[(y * 128 + x) as usize] > 0.0 {
                (x0, x1, y0, y1) = (x0.min(x), x1.max(x + 1), y0.min(y), y1.max(y + 1));
            }
        }
    }
    let want = rect(128, 64, T0, 1.0);
    let (cx, cy) = ((x0 + x1) as f32 / 2.0, (y0 + y1) as f32 / 2.0);
    assert!(
        (cx - 64.0).abs() <= 2.0 && (cy - 32.0).abs() <= 2.0,
        "centre ({cx},{cy})"
    );
    assert!(
        ((x1 - x0) as f32 - (want.x1 - want.x0)).abs() <= 3.0,
        "{x0}..{x1}"
    );
    assert!(
        ((y1 - y0) as f32 - (want.y1 - want.y0)).abs() <= 3.0,
        "{y0}..{y1}"
    );
}

fn profiled_frame(r: &mut Rig) {
    let mut g = globals(W, H, 1, 32.0, 0);
    g.counts[2] = 0;
    r.frame(RasterMode::Fast, &g, &[OPAQUE], 64).unwrap();
}

#[test]
fn profiler_times_the_frame_stages() {
    let mut r = rig(W, H);
    let p = r.const_prog(COL_A);
    let o = r.object(p, 0, T0, 1.0, 0, 0);
    r.set(&[o]);
    if !r.kernel.profiler().enabled() {
        r.kernel.profiler().set_active(true);
        profiled_frame(&mut r);
        assert!(r.kernel.profiler().drain(ctx()).is_empty());
        return;
    }
    r.kernel.profiler().set_active(true);
    let mut timings = Vec::new();
    for _ in 0..20 {
        profiled_frame(&mut r);
        let _ = ctx().device.poll(wgpu::PollType::wait_indefinitely());
        timings.extend(r.kernel.profiler().harvest(ctx()));
    }
    timings.extend(r.kernel.profiler().drain(ctx()));
    assert_eq!(
        timings.len(),
        20,
        "{} dropped",
        r.kernel.profiler().dropped()
    );
    assert_eq!(r.kernel.profiler().dropped(), 0);
    for t in &timings {
        assert!(
            t.gpu_ms > 0.0 && t.raster_ms > 0.0 && t.raster_ms <= t.gpu_ms,
            "{t:?}"
        );
    }
    for label in ["budget", "raster", "resolve", "post"] {
        assert!(
            timings
                .iter()
                .all(|t| t.spans.iter().any(|(l, _)| l == label)),
            "missing {label}"
        );
    }
    let frames: Vec<u64> = timings.iter().map(|t| t.frame).collect();
    assert!(frames.windows(2).all(|w| w[0] < w[1]), "{frames:?}");

    r.kernel.profiler().set_active(false);
    for _ in 0..3 {
        profiled_frame(&mut r);
    }
    assert!(r.kernel.profiler().harvest(ctx()).is_empty());
    assert!(r.kernel.profiler().drain(ctx()).is_empty());
}

fn profiler_rig() -> Rig {
    let mut r = rig(W, H);
    let p = r.const_prog(COL_A);
    let o = r.object(p, 0, T0, 1.0, 0, 0);
    r.set(&[o]);
    r
}

#[test]
fn profiler_bounded_outstanding_frames_are_all_timed() {
    let mut r = profiler_rig();
    if !r.kernel.profiler().enabled() {
        return;
    }
    r.kernel.profiler().set_active(true);
    let mut timings = Vec::new();
    for _ in 0..100 {
        while r.kernel.profiler().pending() >= 2 {
            let _ = ctx().device.poll(wgpu::PollType::Poll);
            timings.extend(r.kernel.profiler().harvest(ctx()));
            std::thread::yield_now();
        }
        profiled_frame(&mut r);
    }
    timings.extend(r.kernel.profiler().drain(ctx()));
    assert_eq!(timings.len(), 100);
    assert_eq!(r.kernel.profiler().dropped(), 0);
    let frames: Vec<u64> = timings.iter().map(|t| t.frame).collect();
    assert!(frames.windows(2).all(|w| w[0] < w[1]), "{frames:?}");
}

#[test]
fn profiler_over_full_ring_drops_and_counts() {
    let mut r = profiler_rig();
    if !r.kernel.profiler().enabled() {
        return;
    }
    r.kernel.set_profiler_ring(ctx(), 2);
    r.kernel.profiler().set_active(true);
    for _ in 0..10 {
        profiled_frame(&mut r);
    }
    let timings = r.kernel.profiler().drain(ctx());
    let dropped = r.kernel.profiler().dropped();
    assert_eq!(
        timings.len() as u64 + dropped,
        10,
        "{} timed, {dropped} dropped",
        timings.len()
    );
    assert!(!timings.is_empty());
}

#[test]
fn visible_counter_equals_the_resolved_depth_coverage() {
    for mode in [RasterMode::Fast, RasterMode::Hq] {
        let mut r = rig(W, H);
        let p = r.const_prog(COL_A);
        let o = r.object(p, 0, T0, 1.0, 0, 0);
        r.set(&[o]);
        r.frame(mode, &globals(W, H, 1, 32.0, 0), &[OPAQUE], 64)
            .unwrap();
        let s = r.kernel.stats(ctx()).unwrap();
        let covered = r.resolved_covered();
        assert!(covered > 8_000, "{mode:?}: {covered}");
        assert_eq!(s.visible as usize, covered, "{mode:?}");
    }
}
