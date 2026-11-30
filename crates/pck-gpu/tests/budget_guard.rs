//! Real-GPU test that forced work-item overflow never writes past the item capacity: the guard
//! words behind the item array stay intact, and the guard readback really reads them.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::OnceLock;

use glam::Vec3;
use pck_core::abi::{GpuGlobals, GpuObject, NONE};
use pck_core::testing::grid_atlas;
use pck_gpu::context::{ContextOptions, GpuContext};
use pck_gpu::passes::budget::BudgetPass;
use pck_gpu::scene::SceneBuffers;
use pck_gpu::shader::ShaderComposer;
use pck_gpu::work::{WorkBuffers, GUARD_WORD, WORK_GUARD_WORDS};

const SIZE: f32 = 512.0;
const CAPACITY: u32 = 64;

fn ctx() -> &'static GpuContext {
    static CTX: OnceLock<GpuContext> = OnceLock::new();
    CTX.get_or_init(
        || match GpuContext::new_blocking(&ContextOptions::default()) {
            Ok(c) => c,
            Err(e) => panic!("no usable GPU adapter for the GPU tests: {e}"),
        },
    )
}

#[test]
fn overflow_never_touches_the_guard_words() {
    let c = ctx();
    let mut scene = SceneBuffers::new(c).unwrap();
    let handle = scene.add_atlas(c, &grid_atlas(6, 1)).unwrap();
    let work = WorkBuffers::new(c, CAPACITY, 64).unwrap();
    let mut composer = ShaderComposer::new();
    WorkBuffers::register_modules(&mut composer);
    let pass = BudgetPass::new(c, &composer, &scene, &work).unwrap();

    // 64 single-leaf nodes each wanting about 2650 samples: one residue, 2650 iterations in
    // blocks of 16 x 128, so 2 tiles per node, 128 items against 64 slots.
    let obj = GpuObject {
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [0, 0, 64, 12],
        mode: [0, 0, 0, NONE],
        shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
        bound: [0.5, 0.5, 0.0, 0.8],
        ..GpuObject::default()
    };
    scene.set_objects(c, &[obj]).unwrap();
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::vulkan::perspective(45f32.to_radians(), 1.0, 0.1, 1.0e4);
    let g = GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        viewport: [SIZE, SIZE, proj.y_axis.y.abs() * SIZE / 2.0, 0.1],
        density: [4.0, 0.0, 0.0, 0.0],
        counts: [1, 64, 0, 0],
        caps: [CAPACITY, 0, 1, 0],
        budget: [work.instance_capacity(), work.block_capacity(), 0, 0],
        ..GpuGlobals::default()
    };
    scene.set_globals(c, &g);
    assert_eq!(
        work.read_guard(c).unwrap(),
        vec![GUARD_WORD; WORK_GUARD_WORDS]
    );

    let mut enc = c
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    work.clear(&mut enc);
    pass.encode(&mut enc, &scene, &work, 64);
    c.queue.submit(Some(enc.finish()));

    let stats = work.read_stats(c).unwrap();
    assert!(stats.overflow > 0, "no overflow was forced: {stats:?}");
    assert_eq!(stats.items, CAPACITY);
    assert_eq!(stats.overflow, 128 - CAPACITY);
    let guard = work.read_guard(c).unwrap();
    assert_eq!(guard.len(), WORK_GUARD_WORDS);
    assert!(
        guard.iter().all(|&w| w == GUARD_WORD),
        "guard overwritten: {guard:x?}"
    );

    // Mutation check: the readback must observe a changed guard word.
    let offset = u64::from(CAPACITY) * 16 + 4 * 17;
    c.queue
        .write_buffer(work.items_buffer(), offset, &0x1234_5678u32.to_le_bytes());
    let guard = work.read_guard(c).unwrap();
    assert_eq!(guard[17], 0x1234_5678);
    assert_eq!(guard.iter().filter(|&&w| w != GUARD_WORD).count(), 1);
}
