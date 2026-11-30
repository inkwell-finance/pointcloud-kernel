//! Real-GPU tests for Phase 2B: true HDR opaque fast path (`RGB9E5` + `BloomPass`),
//! lazy built-ins & single-variant JIT, bounded `JitPool` epoch cancellation, bounded LRU
//! `JitCache` eviction, O(1) visibility-ID `Kernel::pick_at`, and 1080p VRAM budget invariants.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use glam::{Mat4, Vec3};
use pck_core::abi::{GpuGlobals, GpuObject, NONE, OBJ_UNLIT};
use pck_core::isa::{self, OpInfo};
use pck_core::math::{pack_rgb9e5, unpack_rgb9e5};
use pck_core::testing::grid_atlas;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::{CaptureRecord, Program, RasterVariant};
use pck_gpu::post::bloom::BloomPass;
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::{ContextOptions, GpuContext, MathProfile, SceneBuffers};

const MIB: u64 = 1 << 20;

fn ctx() -> &'static GpuContext {
    static C: OnceLock<GpuContext> = OnceLock::new();
    C.get_or_init(|| GpuContext::new_blocking(&ContextOptions::default()).unwrap())
}

fn ctx_no64() -> &'static GpuContext {
    static C: OnceLock<GpuContext> = OnceLock::new();
    C.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions {
            force_no_int64: true,
            ..ContextOptions::default()
        })
        .unwrap()
    })
}

fn op(name: &str) -> &'static OpInfo {
    isa::op_by_name(name).unwrap_or_else(|| panic!("missing op {name}"))
}

fn globals(w: u32, h: u32, objects: u32, spp: f32) -> GpuGlobals {
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(
        45f32.to_radians(),
        w as f32 / h as f32,
        0.1,
        100.0,
    );
    GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        cam_pos: [0.0, 0.0, 3.0, 0.0],
        viewport: [w as f32, h as f32, proj.y_axis.y * h as f32 * 0.5, 0.1],
        light: [0.0, 0.0, 1.0, 0.2],
        density: [spp, 0.0, 0.01, 1.0],
        counts: [objects, 0, 0, 0],
        ..GpuGlobals::default()
    }
}

fn const_prog(c: [f32; 4]) -> Vec<u32> {
    let mut p = Vec::new();
    isa::encode(op("const4"), 2, &[], &c.map(f32::to_bits), &mut p);
    p
}

fn small_cfg(w: u32, h: u32, profile: MathProfile) -> KernelConfig {
    KernelConfig {
        width: w,
        height: h,
        work_item_capacity: 1 << 15,
        instance_capacity: 1 << 10,
        capture_capacity: 1 << 18,
        math_profile: profile,
    }
}

fn fp<'a>(
    globals: GpuGlobals,
    mode: RasterMode,
    groups: &'a [GroupDesc],
    instances: u32,
) -> FrameParams<'a> {
    FrameParams {
        globals,
        mode,
        groups,
        instance_count: instances,
        progressive: false,
        reset_accumulation: false,
    }
}

fn winning_object(
    records: &[CaptureRecord],
    width: u32,
    x: u32,
    y: u32,
    radius: u32,
) -> Option<u32> {
    let limit = i64::from(radius) * i64::from(radius);
    records
        .iter()
        .filter_map(|r| {
            let dx = i64::from(r.pix % width) - i64::from(x);
            let dy = i64::from(r.pix / width) - i64::from(y);
            let d2 = dx * dx + dy * dy;
            (d2 <= limit).then_some((d2, r.depth_bits & 0xFFFF_FFFE, r.object, r.leaf, r.j))
        })
        .min()
        .map(|(_, _, obj, _, _)| obj)
}

fn make_obj(
    handle: pck_gpu::AtlasHandle,
    prog: (u32, u32, u32),
    first: u32,
    t: [f32; 3],
    s: f32,
) -> GpuObject {
    let model = Mat4::from_translation(Vec3::from(t)) * Mat4::from_scale(Vec3::splat(s));
    GpuObject {
        model_a: model.to_cols_array_2d(),
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [first, 0, 64, 12],
        ids: [NONE, 1, prog.0, prog.1],
        mode: [0, 0, OBJ_UNLIT, NONE],
        ext: [prog.2, 0, 0, 0],
        shade: [s * s / 64.0, s * s / 64.0, 1.0, 1.0],
        bound: [t[0] + 0.5 * s, t[1] + 0.5 * s, t[2], 0.8 * s],
        ..GpuObject::default()
    }
}

fn opaque(program: Program) -> [GroupDesc; 1] {
    [GroupDesc {
        blend: Blend::Opaque,
        program,
    }]
}

#[test]
fn hdr_opaque_fast_path_preserves_radiance_and_triggers_bloom() {
    let (w, h) = (128u32, 128u32);
    let center = (h / 2 * w + w / 2) as usize;
    for c in [ctx(), ctx_no64()] {
        let mut scene = SceneBuffers::new(c).unwrap();
        let handle = scene.add_atlas(c, &grid_atlas(6, 2)).unwrap();
        let hdr_col = [6.0f32, 2.0, 0.5, 1.0];
        let sdr_col = [0.5f32, 0.5, 0.5, 1.0];
        let clamp_col = [-2.0f32, 100_000.0, 0.0, 1.0];
        let add_p = |s: &mut SceneBuffers, col| {
            let p = const_prog(col);
            (s.add_words(c, &p).unwrap(), p.len() as u32, NONE)
        };
        let (p_hdr, p_sdr, p_clamp) = (
            add_p(&mut scene, hdr_col),
            add_p(&mut scene, sdr_col),
            add_p(&mut scene, clamp_col),
        );

        let mut kernel = Kernel::new(c, &scene, small_cfg(w, h, MathProfile::FastGpu)).unwrap();
        let post = kernel.post_chain_mut();
        assert!(post.set_enabled("edl", false));
        assert!(post.set_enabled("hole_fill", false));
        assert!(post.set_enabled("bloom", true));
        let bloom = post.typed_mut::<BloomPass>("bloom").unwrap();
        bloom.set_threshold(1.0);
        bloom.set_strength(0.5);
        bloom.set_radius(6);
        post.typed_mut::<TonemapPass>("tonemap")
            .unwrap()
            .set_mode(TonemapMode::Identity);

        let vm = opaque(Program::Vm);
        let frame = fp(globals(w, h, 1, 32.0), RasterMode::Fast, &vm, 64);

        // Emissive HDR square: radiance > 1.0 survives FAST + triggers BloomPass halo.
        scene
            .set_objects(c, &[make_obj(handle, p_hdr, 0, [-0.25, -0.25, 0.0], 0.5)])
            .unwrap();
        kernel.render(c, &scene, &frame).unwrap();
        let want_pack = pack_rgb9e5([hdr_col[0], hdr_col[1], hdr_col[2]]);
        assert_eq!(kernel.targets().read_payload(c).unwrap()[center], want_pack);
        let resolved = kernel.read_resolved_color(c).unwrap()[center];
        let want_lin = unpack_rgb9e5(want_pack, 255);
        for ch in 0..3 {
            assert!((resolved[ch] - want_lin[ch]).abs() < 0.02);
        }
        let halo_max = kernel
            .read_linear(c)
            .unwrap()
            .iter()
            .zip(&kernel.read_resolved_depth(c).unwrap())
            .filter(|(_, &d)| d == 0.0)
            .map(|(px, _)| px[0])
            .fold(0.0f32, f32::max);
        assert!(halo_max > 0.05, "HDR opaque must bloom, halo={halo_max}");

        // SDR square below threshold 1.0 -> zero bloom halo on background.
        scene
            .set_objects(c, &[make_obj(handle, p_sdr, 0, [-0.25, -0.25, 0.0], 0.5)])
            .unwrap();
        kernel.render(c, &scene, &frame).unwrap();
        let sdr_halo = kernel
            .read_linear(c)
            .unwrap()
            .iter()
            .zip(&kernel.read_resolved_depth(c).unwrap())
            .filter(|(_, &d)| d == 0.0)
            .map(|(px, _)| px[0])
            .fold(0.0f32, f32::max);
        assert!(sdr_halo < 1e-4, "SDR surface leaked bloom={sdr_halo}");

        // Negative & >65408 clamp matches CPU `pack_rgb9e5` bit-for-bit.
        scene
            .set_objects(c, &[make_obj(handle, p_clamp, 0, [-0.25, -0.25, 0.0], 0.5)])
            .unwrap();
        kernel.render(c, &scene, &frame).unwrap();
        assert_eq!(
            kernel.targets().read_payload(c).unwrap()[center],
            pack_rgb9e5([-2.0, 100_000.0, 0.0])
        );
        assert!(c.take_device_error().is_none());
    }
}

#[test]
fn lazy_builtins_single_variant_jit_and_lru_eviction() {
    let c = ctx();
    let mut scene = SceneBuffers::new(c).unwrap();
    let handle = scene.add_atlas(c, &grid_atlas(6, 2)).unwrap();
    let mk = |s: &mut SceneBuffers, rgb: [f32; 4]| {
        let p = const_prog(rgb);
        let base = s.add_words(c, &p).unwrap();
        let hash = isa::shape_hash(&p) ^ (u64::from(rgb[0].to_bits()) << 1);
        let body = isa::wgsl_jit_staged(&p).unwrap();
        let obj = make_obj(
            handle,
            (base, p.len() as u32, NONE),
            0,
            [-0.5, -0.5, 0.0],
            1.0,
        );
        (obj, hash, body)
    };
    let (obj1, h1, body1) = mk(&mut scene, [0.2, 0.4, 0.8, 1.0]);
    let (_, h2, body2) = mk(&mut scene, [0.8, 0.3, 0.1, 1.0]);
    let (_, h3, body3) = mk(&mut scene, [0.1, 0.9, 0.3, 1.0]);
    scene.set_objects(c, &[obj1]).unwrap();

    let mut kernel = Kernel::new(c, &scene, small_cfg(64, 64, MathProfile::FastGpu)).unwrap();
    assert_eq!(kernel.builtin_pipeline_count(), 0);
    assert_eq!(kernel.jit_compiled_count(), 0);
    assert_eq!(kernel.jit_pipeline_count(), 0);

    let int64 = c.caps.int64_atomics;
    let fast_vars = kernel.needed_variants_for(RasterMode::Fast, true, false);
    assert_eq!(fast_vars.len(), if int64 { 1 } else { 2 });
    assert_eq!(
        kernel.needed_variants_for(RasterMode::Hq, true, true),
        vec![
            RasterVariant::HqDepth,
            RasterVariant::HqColor,
            RasterVariant::Additive
        ]
    );
    assert!(kernel
        .needed_variants_for(RasterMode::Fast, false, false)
        .is_empty());

    let vm = opaque(Program::Vm);
    kernel
        .render(
            c,
            &scene,
            &fp(globals(64, 64, 1, 16.0), RasterMode::Fast, &vm, 64),
        )
        .unwrap();
    assert_eq!(kernel.builtin_pipeline_count(), fast_vars.len());

    // Single-variant JIT compiles 1 pipeline (not 7!).
    let single = if int64 {
        RasterVariant::FastU64
    } else {
        RasterVariant::FastDepth
    };
    kernel
        .add_program_variants_blocking(h1, body1, &[single])
        .unwrap();
    assert_eq!(kernel.jit_compiled_count(), 1);
    assert!(kernel.has_program_for(h1, &[single]));
    assert!(!kernel.has_program_for(h1, &[RasterVariant::HqDepth]));

    // Bounded LRU eviction: cap = 2, insert h2, touch h1 via render, insert h3 -> h2 evicted.
    kernel.set_max_jit_pipelines(2);
    kernel
        .add_program_variants_blocking(h2, body2, &[single])
        .unwrap();
    assert_eq!(
        (kernel.jit_pipeline_count(), kernel.jit_evictions()),
        (2, 0)
    );
    if int64 {
        let g1 = opaque(Program::Jit(h1));
        kernel
            .render(
                c,
                &scene,
                &fp(globals(64, 64, 1, 16.0), RasterMode::Fast, &g1, 64),
            )
            .unwrap();
    }
    kernel
        .add_program_variants_blocking(h3, body3, &[single])
        .unwrap();
    assert_eq!(
        (kernel.jit_evictions(), kernel.jit_pipeline_count()),
        (1, 2)
    );
    assert!(kernel.has_program(h3));
    if int64 {
        assert!(kernel.has_program(h1) && !kernel.has_program(h2));
    }
    assert!(c.take_device_error().is_none());
}

#[test]
fn jit_pool_epoch_cancellation_on_set_math_profile() {
    let c = ctx();
    let mut scene = SceneBuffers::new(c).unwrap();
    let handle = scene.add_atlas(c, &grid_atlas(6, 2)).unwrap();
    let mut prog = Vec::new();
    isa::encode(
        op("const4"),
        17,
        &[],
        &[0.0f32, 0.0, 1.0, 0.0].map(f32::to_bits),
        &mut prog,
    );
    isa::encode(
        op("const4"),
        18,
        &[],
        &[std::f32::consts::FRAC_PI_4; 4].map(f32::to_bits),
        &mut prog,
    );
    isa::encode(op("rotate"), 19, &[8, 17, 18], &[], &mut prog);
    isa::encode(op("abs"), 20, &[19], &[], &mut prog);
    isa::encode(
        op("const4"),
        21,
        &[],
        &[10.0f32, 0.0, 0.0, 1.0].map(f32::to_bits),
        &mut prog,
    );
    isa::encode(op("mul"), 2, &[20, 21], &[], &mut prog);
    let base = scene.add_words(c, &prog).unwrap();
    let mut obj = make_obj(
        handle,
        (base, prog.len() as u32, NONE),
        0,
        [-0.5, -0.5, 0.0],
        1.0,
    );
    obj.params[0] = [1.0e6, 1.0e6, 0.0, 1.0];
    scene.set_objects(c, &[obj]).unwrap();
    let body = isa::wgsl_jit_staged(&prog).unwrap();

    let mut kernel = Kernel::new(c, &scene, small_cfg(64, 64, MathProfile::FastGpu)).unwrap();
    let post = kernel.post_chain_mut();
    assert!(post.set_enabled("edl", false));
    assert!(post.set_enabled("hole_fill", false));
    post.typed_mut::<TonemapPass>("tonemap")
        .unwrap()
        .set_mode(TonemapMode::Identity);

    let vars = kernel.needed_variants_for(RasterMode::Fast, true, false);
    let hashes: Vec<u64> = (1..=6u64).map(|k| 0xABC0_0000 + k).collect();
    for &h in &hashes {
        kernel.request_program_variants(h, body.clone(), &vars);
    }
    kernel
        .set_math_profile(c, &scene, MathProfile::StrictDeterministic)
        .unwrap();
    let start = Instant::now();
    while !hashes.iter().all(|&h| kernel.has_program_for(h, &vars)) {
        for (_, r) in kernel.poll_programs() {
            r.unwrap();
        }
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(2));
    }
    let g = opaque(Program::Jit(hashes[5]));
    kernel
        .render(
            c,
            &scene,
            &fp(globals(64, 64, 1, 32.0), RasterMode::Fast, &g, 64),
        )
        .unwrap();
    let red = kernel.read_linear(c).unwrap()[32 * 64 + 32][0];
    assert!((red - 0.309).abs() < 0.02, "expected strict red, got {red}");
    assert!(c.take_device_error().is_none());
}

#[test]
fn pick_at_matches_capture_across_all_modes_ties_holes_and_preserves_1080p_vram() {
    let (w, h) = (128u32, 128u32);
    for c in [ctx(), ctx_no64()] {
        let mut scene = SceneBuffers::new(c).unwrap();
        let handle = scene.add_atlas(c, &grid_atlas(6, 2)).unwrap();
        let p0 = const_prog([0.2, 0.5, 0.8, 1.0]);
        let p1 = const_prog([0.9, 0.2, 0.1, 1.0]);
        let (b0, b1) = (
            scene.add_words(c, &p0).unwrap(),
            scene.add_words(c, &p1).unwrap(),
        );
        // Obj 0: back square (d=3); Obj 1: front centre square (d=2); Obj 2: coplanar tie with 0.
        let objs = vec![
            make_obj(
                handle,
                (b0, p0.len() as u32, NONE),
                0,
                [-0.5, -0.5, 0.0],
                1.0,
            ),
            make_obj(
                handle,
                (b1, p1.len() as u32, NONE),
                64,
                [-0.15, -0.15, 1.0],
                0.3,
            ),
            make_obj(
                handle,
                (b1, p1.len() as u32, NONE),
                128,
                [-0.5, -0.5, 0.0],
                1.0,
            ),
        ];
        scene.set_objects(c, &objs).unwrap();
        let mut kernel = Kernel::new(c, &scene, small_cfg(w, h, MathProfile::FastGpu)).unwrap();
        let hash = isa::shape_hash(&p0);
        kernel
            .add_program_blocking(hash, &isa::wgsl_jit_staged(&p0).unwrap())
            .unwrap();

        let vm = opaque(Program::Vm);
        for mode in [RasterMode::Fast, RasterMode::Hq] {
            let frame = fp(globals(w, h, 3, 24.0), mode, &vm, 192);
            let recs = kernel.capture(c, &scene, &frame).unwrap();
            kernel.render(c, &scene, &frame).unwrap();
            for &(px, py, r) in &[
                (64u32, 64u32, 0u32),
                (64, 64, 3),
                (44, 64, 0),
                (44, 64, 3),
                (4, 4, 0),
                (4, 4, 3),
            ] {
                assert_eq!(
                    kernel.pick_at(c, &scene, &vm, mode, px, py, r).unwrap(),
                    winning_object(&recs, w, px, py, r),
                    "int64={} {mode:?} ({px},{py}) r={r}",
                    c.caps.int64_atomics
                );
            }
            assert_eq!(
                kernel.pick_at(c, &scene, &vm, mode, 64, 64, 0).unwrap(),
                Some(1)
            );
            assert_eq!(
                kernel.pick_at(c, &scene, &vm, mode, 44, 64, 0).unwrap(),
                Some(0)
            );
            assert_eq!(kernel.pick_at(c, &scene, &vm, mode, w, 0, 3).unwrap(), None);
            assert_eq!(kernel.pick_at(c, &scene, &vm, mode, 0, h, 3).unwrap(), None);
            assert_eq!(
                kernel.pick_at(c, &scene, &[], mode, 64, 64, 3).unwrap(),
                None
            );
            let edge_x = (0..w)
                .find(|&x| winning_object(&recs, w, x, 64, 0).is_some())
                .unwrap();
            let near_x = edge_x.saturating_sub(2);
            assert_eq!(
                kernel.pick_at(c, &scene, &vm, mode, near_x, 64, 0).unwrap(),
                None
            );
            assert_eq!(
                kernel.pick_at(c, &scene, &vm, mode, near_x, 64, 3).unwrap(),
                winning_object(&recs, w, near_x, 64, 3)
            );
        }

        // Staged JIT group with pick_at.
        scene
            .set_objects(
                c,
                &[make_obj(
                    handle,
                    (b0, p0.len() as u32, NONE),
                    0,
                    [-0.4, -0.4, 0.0],
                    0.8,
                )],
            )
            .unwrap();
        let jit = opaque(Program::Jit(hash));
        kernel
            .render(
                c,
                &scene,
                &fp(globals(w, h, 1, 24.0), RasterMode::Fast, &jit, 64),
            )
            .unwrap();
        assert_eq!(
            kernel
                .pick_at(c, &scene, &jit, RasterMode::Fast, 64, 64, 3)
                .unwrap(),
            Some(0)
        );
        assert!(c.take_device_error().is_none());
    }

    // Hard 1080p idle VRAM invariant + < 1 KiB lazy pick allocation.
    let priv_ctx = GpuContext::new_blocking(&ContextOptions {
        memory_budget_bytes: Some(85 * MIB),
        ..ContextOptions::default()
    })
    .unwrap();
    let mut scene = SceneBuffers::new(&priv_ctx).unwrap();
    let handle = scene.add_atlas(&priv_ctx, &grid_atlas(6, 2)).unwrap();
    let p = const_prog([0.4, 0.6, 0.8, 1.0]);
    let base = scene.add_words(&priv_ctx, &p).unwrap();
    scene
        .set_objects(
            &priv_ctx,
            &[make_obj(
                handle,
                (base, p.len() as u32, NONE),
                0,
                [-0.5, -0.5, 0.0],
                1.0,
            )],
        )
        .unwrap();
    let mut kernel = Kernel::new(&priv_ctx, &scene, KernelConfig::default()).unwrap();
    assert!(kernel.post_chain_mut().set_enabled("edl", false));
    assert!(kernel.post_chain_mut().set_enabled("hole_fill", false));
    let vm = opaque(Program::Vm);
    let frame = fp(globals(1920, 1080, 1, 8.0), RasterMode::Fast, &vm, 64);
    for _ in 0..3 {
        kernel.render(&priv_ctx, &scene, &frame).unwrap();
    }
    let live_idle = priv_ctx.ledger.live_bytes();
    if priv_ctx.caps.int64_atomics {
        assert!(live_idle <= 80_000_000, "1080p idle live={live_idle}");
        assert_eq!(kernel.frame_command_counts().clears_and_copies, 2);
    }
    assert_eq!(
        kernel.read_pixels(&priv_ctx).unwrap().len(),
        1920 * 1080 * 4
    );
    assert!(priv_ctx.ledger.peak_bytes() <= 85 * MIB);

    assert_eq!(
        kernel
            .pick_at(&priv_ctx, &scene, &vm, RasterMode::Fast, 960, 540, 3)
            .unwrap(),
        Some(0)
    );
    let after_pick = priv_ctx.ledger.live_bytes();
    assert!(
        after_pick - live_idle < 1024,
        "lazy pick VRAM {} B",
        after_pick - live_idle
    );
    assert_eq!(
        kernel
            .pick_at(&priv_ctx, &scene, &vm, RasterMode::Fast, 960, 540, 3)
            .unwrap(),
        Some(0)
    );
    assert_eq!(priv_ctx.ledger.live_bytes(), after_pick);
    assert!(priv_ctx.ledger.peak_bytes() <= 85 * MIB);
    assert!(priv_ctx.take_device_error().is_none());
}
