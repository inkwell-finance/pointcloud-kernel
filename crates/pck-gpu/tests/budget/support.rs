//! Shared rig and CPU mirror of the budget tests: scene and work buffers, object and globals
//! builders, the frame runner, and the CPU mirror of measure, scan and count.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashSet;
use std::sync::OnceLock;

#[path = "../tiles/model.rs"]
mod model;

use glam::{Mat4, Vec3};
use pck_core::abi::{GpuGlobals, GpuObject, MAX_GROUPS, NONE, OBJ_MORPHING};
use pck_core::atlas::Atlas;
use pck_core::testing::grid_atlas;
use pck_gpu::context::{ContextOptions, GpuContext};
use pck_gpu::passes::budget::BudgetPass;
use pck_gpu::scene::{AtlasHandle, SceneBuffers};
use pck_gpu::shader::ShaderComposer;
use pck_gpu::work::{WorkBuffers, WorkStats};

pub const SIZE: u32 = 512;
pub const NEAR: f32 = 0.1;
pub const MASK: u32 = 0x7FFF_FFFF;
pub const FILL: u32 = 0xDEAD_BEEF;

pub fn ctx() -> &'static GpuContext {
    static CTX: OnceLock<GpuContext> = OnceLock::new();
    CTX.get_or_init(
        || match GpuContext::new_blocking(&ContextOptions::default()) {
            Ok(c) => c,
            Err(e) => panic!("no usable GPU adapter for the GPU tests: {e}"),
        },
    )
}

pub struct Rig {
    pub scene: SceneBuffers,
    pub work: WorkBuffers,
    pub pass: BudgetPass,
    pub atlas: Atlas,
    pub handle: AtlasHandle,
}

pub fn rig(item_cap: u32, inst_cap: u32) -> Rig {
    let c = ctx();
    let atlas = grid_atlas(6, 1);
    let mut scene = SceneBuffers::new(c).unwrap();
    let handle = scene.add_atlas(c, &atlas).unwrap();
    let work = WorkBuffers::new(c, item_cap, inst_cap).unwrap();
    let mut composer = ShaderComposer::new();
    WorkBuffers::register_modules(&mut composer);
    let pass = BudgetPass::new(c, &composer, &scene, &work).unwrap();
    Rig {
        scene,
        work,
        pass,
        atlas,
        handle,
    }
}

/// Per-frame settings: `(target_spp, proxy_px, sample_budget, group_count, item_capacity)`.
pub type Cfg = (f32, f32, u32, u32, u32);

/// Camera at (0, 0, 3) looking down -Z.
pub fn camera() -> (Mat4, Mat4) {
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::vulkan::perspective(45f32.to_radians(), 1.0, NEAR, 1.0e4);
    (view, proj)
}

/// Focal length in pixels; the Vulkan projection flips Y, so its `y_axis.y` is negative.
pub fn focal() -> f32 {
    camera().1.y_axis.y.abs() * SIZE as f32 / 2.0
}

pub fn instances(objs: &[GpuObject]) -> u32 {
    objs.iter().map(|o| o.lod[0] + o.lod[2]).max().unwrap_or(0)
}

pub fn globals(r: &Rig, c: Cfg, objs: &[GpuObject]) -> GpuGlobals {
    let (view, proj) = camera();
    GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        viewport: [SIZE as f32, SIZE as f32, focal(), NEAR],
        density: [c.0, c.1, 0.0, 0.0],
        counts: [objs.len() as u32, instances(objs), 0, 0],
        caps: [c.4, c.2, c.3, 0],
        budget: [r.work.instance_capacity(), r.work.block_capacity(), 0, 0],
        ..GpuGlobals::default()
    }
}

/// An object over the grid atlas at `level` with `count` instances starting at `first`.
pub fn obj(r: &Rig, first: u32, level: u32, count: u32, q: u32, group: u32) -> GpuObject {
    let mut o = GpuObject {
        atlas_a: r.handle.as_abi(),
        atlas_b: r.handle.as_abi(),
        lod: [first, level, count, q],
        mode: [group, 0, 0, NONE],
        shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
        ..GpuObject::default()
    };
    at(&mut o, Vec3::ZERO);
    o
}

/// Places the unit square at `t` (model and a covering bound).
pub fn at(o: &mut GpuObject, t: Vec3) {
    o.model_a = Mat4::from_translation(t).to_cols_array_2d();
    o.bound = [t.x + 0.5, t.y + 0.5, t.z, 0.8];
}

pub struct Out {
    pub stats: WorkStats,
    pub req: Vec<f32>,
    pub m: Vec<u32>,
    pub items: Vec<[u32; 4]>,
    pub indirect: Vec<u32>,
}

pub fn rd(buf: &wgpu::Buffer, bytes: u64) -> Vec<u32> {
    if bytes == 0 {
        return Vec::new();
    }
    let raw = ctx().read_buffer(buf, 0, bytes).unwrap();
    raw.chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn run(r: &mut Rig, objs: &[GpuObject], g: &GpuGlobals) -> Out {
    let c = ctx();
    r.scene.set_objects(c, objs).unwrap();
    r.scene.set_globals(c, g);
    let mut enc = c
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    r.work.clear(&mut enc);
    r.pass.encode(&mut enc, &r.scene, &r.work, g.counts[1]);
    c.queue.submit(Some(enc.finish()));
    let stats = r.work.read_stats(c).unwrap();
    let (t, n) = (r.work.instance_capacity(), g.counts[1] as usize);
    let budget = rd(r.work.budget_buffer(), 8 * u64::from(t));
    let shown = u64::from(stats.items.min(g.caps[0]));
    let raw = rd(r.work.items_buffer(), shown * 16);
    Out {
        stats,
        req: budget.iter().take(n).map(|&w| f32::from_bits(w)).collect(),
        m: budget.iter().skip(t as usize).take(n).copied().collect(),
        items: raw
            .chunks_exact(4)
            .map(|w| [w[0], w[1], w[2], w[3]])
            .collect(),
        indirect: rd(r.work.indirect_buffer(), u64::from(MAX_GROUPS) * 12),
    }
}

// ---------------------------------------------------------------- CPU mirror

pub fn cpu_measure(atlas: &Atlas, objs: &[GpuObject], g: &GpuGlobals) -> (Vec<f32>, Vec<bool>) {
    let n = instances(objs) as usize;
    let (mut req, mut proxy) = (vec![0.0f32; n], vec![false; n]);
    let vp = Mat4::from_cols_array_2d(&g.view_proj);
    let view = Mat4::from_cols_array_2d(&g.view);
    let planes = [
        vp.row(3) + vp.row(0),
        vp.row(3) - vp.row(0),
        vp.row(3) + vp.row(1),
        vp.row(3) - vp.row(1),
        vp.row(2),
        vp.row(3) - vp.row(2),
    ];
    for o in objs {
        let two_m = 2u32 << o.atlas_a[3];
        let offset = two_m - (two_m >> o.lod[1]);
        let model = Mat4::from_cols_array_2d(&o.model_a);
        let scale = [model.x_axis, model.y_axis, model.z_axis]
            .iter()
            .map(|a| a.truncate().length())
            .fold(0.0f32, f32::max);
        let morphing = o.mode[2] & OBJ_MORPHING != 0;
        for k in 0..o.lod[2] {
            let node = &atlas.atoms[(offset + k) as usize];
            let (center, radius) = if morphing {
                (Vec3::new(o.bound[0], o.bound[1], o.bound[2]), o.bound[3])
            } else {
                (
                    model.transform_point3(Vec3::from(node.center)),
                    node.radius * scale + o.anim[3],
                )
            };
            let outside = planes
                .iter()
                .any(|p| (p.truncate().dot(center) + p.w) / p.truncate().length() < -radius);
            if outside {
                continue;
            }
            let i = (o.lod[0] + k) as usize;
            let d = (-(view * center.extend(1.0)).z).max(NEAR);
            let area = if morphing {
                o.shade[0].max(o.shade[1])
            } else {
                o.shade[0]
            };
            let ratio = g.viewport[2] / d;
            let cap = 2f32.powi((o.lod[1] + o.lod[3]).min(24) as i32);
            let want = g.density[0] * area * 2f32.powi(o.lod[1] as i32) * ratio * ratio * o.anim[2];
            req[i] = want.min(cap);
            proxy[i] = !morphing && g.density[1] > 0.0 && radius * ratio < g.density[1];
        }
    }
    (req, proxy)
}

pub struct Scan {
    pub scale: f32,
    pub issued: u32,
    pub m: Vec<u32>,
}

pub fn cpu_scan(req: &[f32], budget: u32) -> Scan {
    let sums: Vec<f32> = req.chunks(64).map(|c| c.iter().sum::<f32>()).collect();
    let total: f32 = sums.iter().sum();
    let scale = if budget == 0 || total <= 0.0 {
        1.0
    } else {
        (budget as f32 * (1.0 - 1.0 / 4096.0) / total).min(1.0)
    };
    let (mut int, mut frac) = (0u32, 0.0f32);
    let mut m = Vec::with_capacity(req.len());
    for (chunk, s) in req.chunks(64).zip(&sums) {
        let base = frac;
        let sb = s * scale;
        frac += sb.fract();
        int += sb.floor() as u32 + frac.floor() as u32;
        frac = frac.fract();
        let mut q0 = 0.0f32;
        for r in chunk {
            let q1 = q0 + r;
            let hi = (base + q1 * scale).floor() as u32;
            m.push(hi.saturating_sub((base + q0 * scale).floor() as u32));
            q0 = q1;
        }
    }
    Scan {
        scale,
        issued: int,
        m,
    }
}

pub fn rel(a: f32, b: f32) -> f32 {
    (a - b).abs() / a.abs().max(b.abs()).max(1e-30)
}

pub fn assert_req_matches(out: &Out, cpu: &[f32]) {
    assert_eq!(out.req.len(), cpu.len());
    for (i, (a, b)) in out.req.iter().zip(cpu).enumerate() {
        assert!(rel(*a, *b) < 1e-4, "req[{i}]: gpu {a} cpu {b}");
    }
}

pub fn assert_m_matches(out: &Out, cpu: &Scan) {
    for (i, (a, b)) in out.m.iter().zip(&cpu.m).enumerate() {
        assert!(
            (i64::from(a & MASK) - i64::from(*b)).abs() <= 1,
            "m[{i}]: gpu {a} cpu {b}"
        );
    }
}

pub fn counts_of(out: &Out, objs: &[GpuObject]) -> Vec<u32> {
    let mut per = vec![0u32; out.m.len()];
    for ob in objs {
        for k in 0..ob.lod[2] {
            let i = (ob.lod[0] + k) as usize;
            per[i] = model::item_count(out.m[i] & MASK, ob.lod[1]);
        }
    }
    per
}

pub fn sum_m(out: &Out) -> u64 {
    out.m.iter().map(|&w| u64::from(w & MASK)).sum()
}

/// Every written item is valid, unique, in its group's range; returns items per instance.
pub fn check_items(out: &Out, objs: &[GpuObject]) -> Vec<u32> {
    let mut per = vec![0u32; out.m.len()];
    let mut seen = HashSet::new();
    for (idx, it) in out.items.iter().enumerate() {
        let o = (it[0] & MASK) as usize;
        let ob = &objs[o];
        assert!(it[1] < ob.lod[2], "node {} out of object {o}", it[1]);
        let i = (ob.lod[0] + it[1]) as usize;
        let m = out.m[i] & MASK;
        assert_eq!(it[3], m, "item m of instance {i}");
        let tiles = model::item_count(m, ob.lod[1]);
        assert!(it[2] < tiles, "tile {} of {tiles}", it[2]);
        assert_eq!(it[0] >> 31, out.m[i] >> 31, "proxy flag of instance {i}");
        assert!(seen.insert((o, it[1], it[2])), "duplicate item {it:?}");
        let g = ob.mode[0] as usize;
        let (base, count) = (out.stats.group_bases[g], out.stats.group_counts[g]);
        assert!(
            (base..base + count).contains(&(idx as u32)),
            "item {idx} outside group {g}"
        );
        per[i] += 1;
    }
    per
}

/// Without overflow: exactly `RB * IB` items per instance, tiles `0..RB * IB`.
pub fn check_complete(out: &Out, objs: &[GpuObject]) {
    let per = check_items(out, objs);
    assert_eq!(per, counts_of(out, objs));
    let total: u32 = per.iter().sum();
    assert_eq!(total, out.stats.items);
    assert_eq!(out.stats.overflow, 0);
    assert_eq!(out.stats.group_counts.iter().sum::<u32>(), total);
    let mut got: Vec<_> = out
        .items
        .iter()
        .map(|i| (i[0] & MASK, i[1], i[2]))
        .collect();
    let mut want = Vec::new();
    for (o, ob) in objs.iter().enumerate() {
        for k in 0..ob.lod[2] {
            let m = out.m[(ob.lod[0] + k) as usize] & MASK;
            want.extend((0..model::item_count(m, ob.lod[1])).map(|n| (o as u32, k, n)));
        }
    }
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want);
}
