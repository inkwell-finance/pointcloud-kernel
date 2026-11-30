//! Real-GPU test of the exact (error-diffused) sample budget against the per-node rounding
//! baseline (`GLOBAL_ROUNDED_BUDGET`): the baseline's documented counterexample.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::OnceLock;

use glam::{Mat4, Vec3};
use pck_core::abi::{GpuGlobals, GpuObject, GLOBAL_ROUNDED_BUDGET, NONE};
use pck_core::atlas::Atlas;
use pck_core::testing::grid_atlas;
use pck_gpu::context::{ContextOptions, GpuContext};
use pck_gpu::passes::budget::BudgetPass;
use pck_gpu::scene::{AtlasHandle, SceneBuffers};
use pck_gpu::shader::ShaderComposer;
use pck_gpu::work::{WorkBuffers, WorkStats};

const SIZE: u32 = 512;
const NEAR: f32 = 0.1;
const OBJECTS: u32 = 63;
const INSTANCES: u32 = OBJECTS * 64;

fn ctx() -> &'static GpuContext {
    static CTX: OnceLock<GpuContext> = OnceLock::new();
    CTX.get_or_init(
        || match GpuContext::new_blocking(&ContextOptions::default()) {
            Ok(c) => c,
            Err(e) => panic!("no usable GPU adapter for the GPU tests: {e}"),
        },
    )
}

struct Rig {
    scene: SceneBuffers,
    work: WorkBuffers,
    pass: BudgetPass,
    _atlas: Atlas,
    handle: AtlasHandle,
}

fn rig() -> Rig {
    let c = ctx();
    let atlas = grid_atlas(6, 1);
    let mut scene = SceneBuffers::new(c).unwrap();
    let handle = scene.add_atlas(c, &atlas).unwrap();
    let work = WorkBuffers::new(c, 4096, INSTANCES).unwrap();
    let mut composer = ShaderComposer::new();
    WorkBuffers::register_modules(&mut composer);
    let pass = BudgetPass::new(c, &composer, &scene, &work).unwrap();
    Rig {
        scene,
        work,
        pass,
        _atlas: atlas,
        handle,
    }
}

fn camera() -> (Mat4, Mat4) {
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::vulkan::perspective(45f32.to_radians(), 1.0, NEAR, 1.0e4);
    (view, proj)
}

fn focal() -> f32 {
    camera().1.y_axis.y.abs() * SIZE as f32 / 2.0
}

/// 63 level-0 objects of 64 nodes each, every node requesting `per_node` samples.
fn objects(r: &Rig, per_node: f32) -> Vec<GpuObject> {
    let base = 1.0 / 64.0 * (focal() / 3.0).powi(2);
    (0..OBJECTS)
        .map(|k| {
            let mut o = GpuObject {
                atlas_a: r.handle.as_abi(),
                atlas_b: r.handle.as_abi(),
                lod: [64 * k, 0, 64, 12],
                mode: [0, 0, 0, NONE],
                shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
                anim: [0.0, 0.0, per_node / base, 0.0],
                ..GpuObject::default()
            };
            o.model_a = Mat4::IDENTITY.to_cols_array_2d();
            o.bound = [0.5, 0.5, 0.0, 0.8];
            o
        })
        .collect()
}

/// Runs measure..count with an unlimited budget (`scale = 1`) and returns the stats.
fn run(r: &mut Rig, objs: &[GpuObject], flags: u32) -> WorkStats {
    let c = ctx();
    let (view, proj) = camera();
    let g = GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        viewport: [SIZE as f32, SIZE as f32, focal(), NEAR],
        density: [1.0, 0.0, 0.0, 0.0],
        counts: [objs.len() as u32, INSTANCES, 0, flags],
        caps: [4096, 0, 1, 0],
        budget: [r.work.instance_capacity(), r.work.block_capacity(), 0, 0],
        ..GpuGlobals::default()
    };
    r.scene.set_objects(c, objs).unwrap();
    r.scene.set_globals(c, &g);
    let mut enc = c
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    r.work.clear(&mut enc);
    r.pass.encode(&mut enc, &r.scene, &r.work, g.counts[1]);
    c.queue.submit(Some(enc.finish()));
    r.work.read_stats(c).unwrap()
}

#[test]
fn rounded_budget_loses_small_requests_and_overshoots_large_ones() {
    let mut r = rig();
    // Case 1: every instance requests 0.4 of a sample.
    let objs = objects(&r, 0.4);
    let exact = run(&mut r, &objs, 0);
    let total = f64::from(exact.requested);
    assert!(
        (total / (0.4 * f64::from(INSTANCES)) - 1.0).abs() < 1e-3,
        "{total}"
    );
    assert_eq!(exact.scale, 1.0);
    assert!(
        (f64::from(exact.issued) - total.floor()).abs() <= 1.0,
        "exact issued {} of {total}",
        exact.issued
    );
    assert!(exact.issued > 1500, "exact issued {}", exact.issued);
    let rounded = run(&mut r, &objs, GLOBAL_ROUNDED_BUDGET);
    assert_eq!(rounded.scale, 1.0);
    assert_eq!(rounded.issued, 0, "0.4 rounds to 0 for every node");

    // Case 2: every instance requests 0.6 of a sample.
    let objs = objects(&r, 0.6);
    let exact = run(&mut r, &objs, 0);
    let total = f64::from(exact.requested);
    assert!(
        (total / (0.6 * f64::from(INSTANCES)) - 1.0).abs() < 1e-3,
        "{total}"
    );
    assert!(
        (f64::from(exact.issued) - total.floor()).abs() <= 1.0,
        "exact issued {} of {total}",
        exact.issued
    );
    let rounded = run(&mut r, &objs, GLOBAL_ROUNDED_BUDGET);
    assert_eq!(
        rounded.issued, INSTANCES,
        "0.6 rounds to 1 for every node: over budget by two thirds"
    );
}
