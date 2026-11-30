//! Regression tests for M4b Features #34 (Lazy VRAM & Dead Clear Elimination) and #39
//! (Post-Bloom Border Darkening Fix).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::{GpuGlobals, GpuObject, NONE, OBJ_UNLIT};
use pck_core::glam::{Mat4, Vec3};
use pck_core::isa;
use pck_core::testing::grid_atlas;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::post::bloom::BloomPass;
use pck_gpu::post::hole_fill::HoleFillPass;
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::post::{PostChain, PostFrame, PostIo, PostPass};
use pck_gpu::targets::Targets;
use pck_gpu::{ContextOptions, GpuContext, GpuError, SceneBuffers, ShaderComposer};

const MIB: u64 = 1 << 20;

fn private_ctx(budget: Option<u64>) -> GpuContext {
    GpuContext::new_blocking(&ContextOptions {
        memory_budget_bytes: budget,
        ..ContextOptions::default()
    })
    .unwrap_or_else(|e| panic!("M4b tests need a hardware GPU adapter: {e}"))
}

fn camera(w: u32, h: u32) -> (Mat4, Mat4) {
    let view = pck_core::glam::camera::rh::view::look_at_mat4(
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::ZERO,
        Vec3::Y,
    );
    let proj = pck_core::glam::camera::rh::proj::directx::perspective(
        45f32.to_radians(),
        w as f32 / h as f32,
        0.1,
        100.0,
    );
    (view, proj)
}

fn globals(w: u32, h: u32, objects: u32, spp: f32) -> GpuGlobals {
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
        ..GpuGlobals::default()
    }
}

fn setup_square_scene(ctx: &GpuContext, blend: u32) -> (SceneBuffers, GpuObject) {
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let handle = scene.add_atlas(ctx, &grid_atlas(6, 2)).unwrap();
    let op = isa::op_by_name("const4").unwrap();
    let mut prog = Vec::new();
    isa::encode(
        op,
        2,
        &[],
        &[0.4f32, 0.6, 0.8, 1.0].map(f32::to_bits),
        &mut prog,
    );
    let base = scene.add_words(ctx, &prog).unwrap();
    let model = Mat4::from_translation(Vec3::new(-0.5, -0.5, 0.0));
    let obj = GpuObject {
        model_a: model.to_cols_array_2d(),
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [0, 0, 64, 12],
        ids: [NONE, 1, base, prog.len() as u32],
        mode: [0, blend, OBJ_UNLIT, NONE],
        shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
        bound: [0.0, 0.0, 0.0, 0.8],
        ..GpuObject::default()
    };
    scene.set_objects(ctx, &[obj]).unwrap();
    (scene, obj)
}

#[test]
fn idle_1080p_fast_opaque_vram_stays_under_85mib_and_skips_dead_clears() {
    let ctx = private_ctx(Some(85 * MIB));
    let (scene, _obj) = setup_square_scene(&ctx, 0);
    let mut kernel = Kernel::new(&ctx, &scene, KernelConfig::default()).unwrap();
    let post = kernel.post_chain_mut();
    assert!(post.set_enabled("edl", false));
    assert!(post.set_enabled("hole_fill", false));

    assert!(
        ctx.ledger.live_bytes() <= 85 * MIB,
        "idle 1080p live_bytes={} exceeds 85 MiB",
        ctx.ledger.live_bytes()
    );
    assert!(!kernel.targets().has_acc());
    assert!(!kernel.targets().has_energy());
    assert!(!kernel.targets().has_ref_depth());

    let fp = FrameParams {
        globals: globals(1920, 1080, 1, 8.0),
        mode: RasterMode::Fast,
        groups: &[GroupDesc {
            blend: Blend::Opaque,
            program: Program::Vm,
        }],
        instance_count: 64,
        progressive: false,
        reset_accumulation: false,
    };
    for _ in 0..3 {
        kernel.render(&ctx, &scene, &fp).unwrap();
    }

    let live = ctx.ledger.live_bytes();
    let peak = ctx.ledger.peak_bytes();
    assert!(live <= 85 * MIB, "1080p Fast opaque live={live} > 85 MiB");
    assert!(peak <= 85 * MIB, "1080p Fast opaque peak={peak} > 85 MiB");

    if ctx.caps.int64_atomics {
        assert!(
            live <= 80_000_000,
            "expected ~77.3 MB 1080p Engine VRAM, got {live}"
        );
        assert!(!kernel.targets().has_acc());
        assert_eq!(kernel.frame_command_counts().clears_and_copies, 2);
    }
    assert!(!kernel.targets().has_energy());
    assert!(!kernel.targets().has_ref_depth());

    let report = ctx.ledger.report();
    for forbidden in [
        "targets energy",
        "targets ref_depth",
        "accumulate history",
        "bloom scratch",
        "post scratch",
        "post linear",
        "post depth",
        "post color 1",
    ] {
        assert!(
            report.iter().all(|(l, _)| !l.starts_with(forbidden)),
            "unexpected lazy allocation {forbidden} in {report:?}"
        );
    }

    assert_eq!(kernel.read_pixels(&ctx).unwrap().len(), 1920 * 1080 * 4);
    assert_eq!(kernel.read_linear(&ctx).unwrap().len(), 1920 * 1080);
    assert_eq!(kernel.read_depth(&ctx).unwrap().len(), 1920 * 1080);
    assert!(ctx.ledger.peak_bytes() <= 85 * MIB);
    assert!(ctx.take_device_error().is_none());
}

#[test]
fn lazy_targets_and_post_passes_allocate_on_demand_and_free_on_disable() {
    let ctx = private_ctx(None);
    let (mut scene, mut obj) = setup_square_scene(&ctx, 0);
    let cfg = KernelConfig {
        width: 128,
        height: 128,
        work_item_capacity: 1 << 12,
        instance_capacity: 1 << 10,
        capture_capacity: 1 << 12,
        ..KernelConfig::default()
    };
    let mut kernel = Kernel::new(&ctx, &scene, cfg).unwrap();
    let post = kernel.post_chain_mut();
    assert!(post.set_enabled("edl", false));
    assert!(post.set_enabled("hole_fill", false));
    post.typed_mut::<TonemapPass>("tonemap")
        .unwrap()
        .set_mode(TonemapMode::Identity);

    let g = globals(128, 128, 1, 8.0);
    let opaque = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Vm,
    }];
    let count_prefix = |prefix: &str| {
        ctx.ledger
            .report()
            .iter()
            .filter(|(l, _)| l.starts_with(prefix))
            .count()
    };

    // Fast opaque: no energy/ref_depth, and no acc when int64 is enabled.
    kernel
        .render(
            &ctx,
            &scene,
            &FrameParams {
                globals: g,
                mode: RasterMode::Fast,
                groups: &opaque,
                instance_count: 64,
                progressive: false,
                reset_accumulation: false,
            },
        )
        .unwrap();
    assert!(!kernel.targets().has_energy());
    assert!(!kernel.targets().has_ref_depth());
    assert_eq!(count_prefix("accumulate history"), 0);
    assert_eq!(count_prefix("bloom scratch"), 0);
    assert_eq!(count_prefix("post scratch color"), 0);

    // HQ non-progressive allocates acc, not ref_depth.
    kernel
        .render(
            &ctx,
            &scene,
            &FrameParams {
                globals: g,
                mode: RasterMode::Hq,
                groups: &opaque,
                instance_count: 64,
                progressive: false,
                reset_accumulation: false,
            },
        )
        .unwrap();
    assert!(kernel.targets().has_acc());
    assert!(!kernel.targets().has_ref_depth());

    // Additive group allocates energy.
    obj.mode[1] = 1;
    scene.set_objects(&ctx, &[obj]).unwrap();
    kernel
        .render(
            &ctx,
            &scene,
            &FrameParams {
                globals: g,
                mode: RasterMode::Fast,
                groups: &[GroupDesc {
                    blend: Blend::Additive,
                    program: Program::Vm,
                }],
                instance_count: 64,
                progressive: false,
                reset_accumulation: false,
            },
        )
        .unwrap();
    assert!(kernel.targets().has_energy());

    // Progressive HQ allocates ref_depth.
    obj.mode[1] = 0;
    scene.set_objects(&ctx, &[obj]).unwrap();
    kernel
        .render(
            &ctx,
            &scene,
            &FrameParams {
                globals: g,
                mode: RasterMode::Hq,
                groups: &opaque,
                instance_count: 64,
                progressive: true,
                reset_accumulation: true,
            },
        )
        .unwrap();
    assert!(kernel.targets().has_ref_depth());

    // Bloom allocates on enable and frees on disable.
    assert!(kernel.post_chain_mut().set_enabled("bloom", true));
    let fp = FrameParams {
        globals: g,
        mode: RasterMode::Fast,
        groups: &opaque,
        instance_count: 64,
        progressive: false,
        reset_accumulation: false,
    };
    kernel.render(&ctx, &scene, &fp).unwrap();
    assert_eq!(count_prefix("bloom scratch"), 2);
    assert!(kernel.post_chain_mut().set_enabled("bloom", false));
    assert_eq!(count_prefix("bloom scratch"), 0);

    // Accumulate allocates on enable and frees on disable.
    assert!(kernel.post_chain_mut().set_enabled("accumulate", true));
    kernel.render(&ctx, &scene, &fp).unwrap();
    assert_eq!(count_prefix("accumulate history"), 2);
    assert!(kernel.post_chain_mut().set_enabled("accumulate", false));
    assert_eq!(count_prefix("accumulate history"), 0);

    // HoleFill allocates 0 scratch for 1 iter, 1 for 2 iters, 2 for 3 iters, 0 when disabled.
    assert!(kernel.post_chain_mut().set_enabled("hole_fill", true));
    kernel
        .post_chain_mut()
        .typed_mut::<HoleFillPass>("hole_fill")
        .unwrap()
        .set_iterations(1);
    kernel.render(&ctx, &scene, &fp).unwrap();
    assert_eq!(count_prefix("post scratch color"), 0);

    kernel
        .post_chain_mut()
        .typed_mut::<HoleFillPass>("hole_fill")
        .unwrap()
        .set_iterations(2);
    kernel.render(&ctx, &scene, &fp).unwrap();
    assert_eq!(count_prefix("post scratch color"), 1);

    kernel
        .post_chain_mut()
        .typed_mut::<HoleFillPass>("hole_fill")
        .unwrap()
        .set_iterations(3);
    kernel.render(&ctx, &scene, &fp).unwrap();
    assert_eq!(count_prefix("post scratch color"), 2);

    assert!(kernel.post_chain_mut().set_enabled("hole_fill", false));
    assert_eq!(count_prefix("post scratch color"), 0);
    assert!(ctx.take_device_error().is_none());
}

fn upload_uniform_tex(
    ctx: &GpuContext,
    w: u32,
    h: u32,
    color: [f32; 4],
) -> (wgpu::TextureView, wgpu::TextureView) {
    let f16_one = |v: f32| -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        let man = b & 0x7f_ffff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | ((man + 0x1000) >> 13) as u16
        }
    };
    let n = (w * h) as usize;
    let c_bytes: Vec<u8> = (0..n)
        .flat_map(|_| color.iter().flat_map(|v| f16_one(*v).to_le_bytes()))
        .collect();
    let d_bytes: Vec<u8> = vec![2.0f32; n]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let make = |format, bytes: &[u8], bpp: u32| {
        let size = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom uniform src"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * bpp),
                rows_per_image: Some(h),
            },
            size,
        );
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    };
    (
        make(wgpu::TextureFormat::Rgba16Float, &c_bytes, 8),
        make(wgpu::TextureFormat::R32Float, &d_bytes, 4),
    )
}

#[test]
fn bloom_border_and_corner_pixels_have_uniform_brightness() {
    let ctx = private_ctx(None);
    let (w, h) = (32u32, 32u32);
    let mut composer = ShaderComposer::new();
    PostIo::register_modules(&mut composer);

    for (label, input, threshold, strength, expected) in [
        ("white", [2.0f32, 2.0, 2.0, 1.0], 0.0f32, 0.5f32, 3.0f32),
        ("midgray", [0.5f32, 0.5, 0.5, 1.0], 0.0f32, 0.5f32, 0.75f32),
    ] {
        let mut chain = PostChain::new(&ctx, &composer, w, h).unwrap();
        let mut bloom = BloomPass::new(&ctx, &composer, w, h).unwrap();
        bloom.set_enabled(true);
        bloom.set_threshold(threshold);
        bloom.set_strength(strength);
        bloom.set_radius(6);
        chain.push(Box::new(bloom));

        let (cv, dv) = upload_uniform_tex(&ctx, w, h, input);
        let globals_buf = ctx
            .create_buffer(
                "bloom uniform globals",
                std::mem::size_of::<GpuGlobals>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )
            .unwrap();
        let energy_buf = ctx
            .create_buffer(
                "bloom uniform energy",
                u64::from(w * h) * 16,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .unwrap();
        let frame = PostFrame {
            ctx: &ctx,
            globals: &globals_buf,
            energy: &energy_buf,
            width: w,
            height: h,
            frame: 0,
        };

        // Run two frames to also exercise cached BloomPass::blurred_bind reuse.
        for _ in 0..2 {
            let mut enc = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            chain.encode(&frame, &cv, &dv, &mut enc).unwrap();
            ctx.queue.submit(Some(enc.finish()));
        }

        let lin = chain.read_linear(&ctx).unwrap();
        let center = lin[((h / 2) * w + (w / 2)) as usize];
        let corner_tl = lin[0];
        let corner_br = lin[(w * h - 1) as usize];
        let edge_top = lin[(w / 2) as usize];
        let edge_left = lin[((h / 2) * w) as usize];
        for (name, px) in [
            ("center", center),
            ("corner_tl", corner_tl),
            ("corner_br", corner_br),
            ("edge_top", edge_top),
            ("edge_left", edge_left),
        ] {
            for c in 0..3 {
                assert!(
                    (px[c] - expected).abs() < 5e-3,
                    "{label} {name} ch {c}: got {}, expected {expected}",
                    px[c]
                );
                assert!(
                    (px[c] - center[c]).abs() < 1e-3,
                    "{label} {name} ch {c}: {} != center {}",
                    px[c],
                    center[c]
                );
            }
        }
    }
    assert!(ctx.take_device_error().is_none());
}

#[test]
fn targets_ensure_for_rolls_back_atomically_on_partial_budget_failure() {
    let (w, h) = (64u32, 64u32);
    let pixels = u64::from(w * h);
    let base = {
        let probe = private_ctx(None);
        let _t = Targets::new(&probe, w, h).unwrap();
        probe.ledger.live_bytes()
    };

    // Budget permits `acc` (pixels * 20) but rejects `energy` (pixels * 16).
    let ctx = private_ctx(Some(base + pixels * 20));
    let mut targets = Targets::new(&ctx, w, h).unwrap();
    let gen0 = targets.generation();

    let err = targets.ensure_for(&ctx, true, true, false).unwrap_err();
    assert!(
        matches!(err, GpuError::Budget { .. }),
        "expected Budget error, got {err}"
    );
    assert!(!targets.has_acc(), "partial acc allocation must roll back");
    assert!(!targets.has_energy());
    assert!(!targets.has_ref_depth());
    assert_eq!(targets.generation(), gen0);
    assert_eq!(ctx.ledger.live_bytes(), base);

    let ensured = targets.ensure_for(&ctx, true, false, false).unwrap();
    assert!(ensured.acc_allocated);
    assert!(!ensured.energy_allocated);
    assert!(!ensured.ref_depth_allocated);
    assert!(targets.has_acc());
    assert_eq!(targets.generation(), gen0 + 1);
    assert!(ctx.take_device_error().is_none());
}
