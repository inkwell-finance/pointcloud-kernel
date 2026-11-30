//! Real-GPU ablation of the Owen-scrambled sample order against the independent hashed baseline
//! (`GLOBAL_HASHED_SAMPLER`): at the same budget the stratified order leaves far fewer holes.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::OnceLock;

use glam::{Mat4, Vec3, Vec4};
use pck_core::abi::{GpuGlobals, GpuObject, GLOBAL_HASHED_SAMPLER, NONE, OBJ_UNLIT};
use pck_core::isa;
use pck_core::testing::grid_atlas;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::{ContextOptions, GpuContext, SceneBuffers};

const W: u32 = 256;
const H: u32 = 256;
const COL: [f32; 4] = [0.2, 0.5, 0.8, 1.0];
/// Translation that centres the unit square on the optical axis.
const T0: [f32; 3] = [-0.5, -0.5, 0.0];
const OPAQUE: GroupDesc = GroupDesc {
    blend: Blend::Opaque,
    program: Program::Vm,
};

fn ctx() -> &'static GpuContext {
    static CTX: OnceLock<GpuContext> = OnceLock::new();
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("ablation tests need a hardware GPU adapter: {e}"))
    })
}

fn camera() -> (Mat4, Mat4) {
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(
        45f32.to_radians(),
        W as f32 / H as f32,
        0.1,
        100.0,
    );
    (view, proj)
}

/// Pixel rectangle `(x0, x1, y0, y1)` of the unit square at `T0`.
fn square_rect() -> (f32, f32, f32, f32) {
    let (view, proj) = camera();
    let vp = proj * view;
    let px = |p: [f32; 3]| {
        let c = vp * Vec4::new(p[0], p[1], p[2], 1.0);
        (
            (c.x / c.w * 0.5 + 0.5) * W as f32,
            (0.5 - c.y / c.w * 0.5) * H as f32,
        )
    };
    let a = px(T0);
    let b = px([T0[0] + 1.0, T0[1] + 1.0, T0[2]]);
    (a.0.min(b.0), a.0.max(b.0), a.1.min(b.1), a.1.max(b.1))
}

fn globals(budget: u32, flags: u32, frame: u32, seed: u32) -> GpuGlobals {
    let (view, proj) = camera();
    GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        cam_pos: [0.0, 0.0, 3.0, 0.0],
        viewport: [W as f32, H as f32, proj.y_axis.y * H as f32 * 0.5, 0.1],
        light: [0.0, 0.0, 1.0, 0.2],
        density: [32.0, 0.0, 0.01, 1.0],
        counts: [1, 0, frame, flags],
        caps: [0, budget, 0, seed],
        ..GpuGlobals::default()
    }
}

fn make_rig(c: &GpuContext) -> (SceneBuffers, Kernel) {
    let mut scene = SceneBuffers::new(c).unwrap();
    let handle = scene.add_atlas(c, &grid_atlas(6, 2)).unwrap();
    let mut words = Vec::new();
    isa::encode(
        isa::op_by_name("const4").unwrap(),
        2,
        &[],
        &COL.map(f32::to_bits),
        &mut words,
    );
    let base = scene.add_words(c, &words).unwrap();
    let object = GpuObject {
        model_a: Mat4::from_translation(Vec3::from(T0)).to_cols_array_2d(),
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [0, 0, 64, 12],
        ids: [NONE, 1, base, words.len() as u32],
        mode: [0, 0, OBJ_UNLIT, NONE],
        ext: [NONE, 0, 0, 0],
        shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
        bound: [T0[0] + 0.5, T0[1] + 0.5, T0[2], 0.8],
        ..GpuObject::default()
    };
    scene.set_objects(c, &[object]).unwrap();
    let cfg = KernelConfig {
        width: W,
        height: H,
        work_item_capacity: 1 << 14,
        instance_capacity: 1 << 12,
        capture_capacity: 1 << 18,
        ..KernelConfig::default()
    };
    let mut kernel = Kernel::new(c, &scene, cfg).unwrap();
    let post = kernel.post_chain_mut();
    assert!(post.set_enabled("hole_fill", false));
    assert!(post.set_enabled("edl", false));
    post.typed_mut::<TonemapPass>("tonemap")
        .unwrap()
        .set_mode(TonemapMode::Identity);
    (scene, kernel)
}

/// Renders the constant-colour square with `budget` samples and returns the fraction of
/// pixels inside the square (2 px border excluded) whose resolved depth is 0.
fn hole_fraction(
    c: &GpuContext,
    scene: &SceneBuffers,
    kernel: &mut Kernel,
    budget: u32,
    flags: u32,
    frame: u32,
    seed: u32,
) -> f64 {
    let params = FrameParams {
        globals: globals(budget, flags, frame, seed),
        mode: RasterMode::Fast,
        groups: &[OPAQUE],
        instance_count: 64,
        progressive: true,
        reset_accumulation: true,
    };
    kernel.render(c, scene, &params).unwrap();
    let issued = kernel.stats(c).unwrap().issued;
    assert!(
        issued <= budget && issued + 100 >= budget,
        "issued {issued} of {budget}"
    );
    let depth = kernel.read_depth(c).unwrap();
    assert!(c.take_device_error().is_none());
    let (x0, x1, y0, y1) = square_rect();
    let (mut inside, mut holes) = (0u32, 0u32);
    for y in 0..H {
        for x in 0..W {
            let (fx, fy) = (x as f32, y as f32);
            if fx >= x0 + 2.0 && fx + 1.0 <= x1 - 2.0 && fy >= y0 + 2.0 && fy + 1.0 <= y1 - 2.0 {
                inside += 1;
                holes += u32::from(depth[(y * W + x) as usize] == 0.0);
            }
        }
    }
    assert!(inside > 8000, "square covers only {inside} pixels");
    f64::from(holes) / f64::from(inside)
}

#[test]
fn owen_order_leaves_at_most_half_the_holes_of_hashed_sampling() {
    let c = ctx();
    let (scene, mut kernel) = make_rig(c);
    let (x0, x1, y0, y1) = square_rect();
    let budget = (2.0 * (x1 - x0) * (y1 - y0)).round() as u32;
    for (frame, seed) in [(1, 11), (2, 0xBEEF), (3, 0x1234_5678)] {
        let owen = hole_fraction(c, &scene, &mut kernel, budget, 0, frame, seed);
        let hashed = hole_fraction(
            c,
            &scene,
            &mut kernel,
            budget,
            GLOBAL_HASHED_SAMPLER,
            frame,
            seed,
        );
        eprintln!("seed {seed:#x}: hole fraction owen {owen:.4} hashed {hashed:.4}");
        assert!(hashed > 0.05, "hashed baseline too good: {hashed}");
        assert!(
            owen <= 0.5 * hashed,
            "seed {seed:#x}: owen {owen} hashed {hashed}"
        );
    }
}
