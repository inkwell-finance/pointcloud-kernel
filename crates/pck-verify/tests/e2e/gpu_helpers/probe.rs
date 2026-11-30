//! GPU probe, CPU-oracle comparison, and low-level Kernel test helpers.
#![allow(dead_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use glam::Mat4;
use pck_bake::{bake_asset, BakeOptions};
use pck_core::abi::{GpuAtom, GpuFragment, GpuGlobals, GpuObject, GpuPrim, NONE};
use pck_core::asset::SceneAsset;
use pck_core::atlas::Atlas;
use pck_core::math::{pack_rgba8, Aabb};
use pck_core::reference::{eval_ordinal, RefObject};
use pck_core::traits::ImportOptions;
use pck_engine::assets::{AssetSource, AssetSpec};
use pck_engine::camera::Camera;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::scene::{
    AssetDesc, CameraDesc, ModeDesc, ObjectDesc, RenderDesc, SceneDesc, TonemapDesc,
};
use pck_gpu::passes::raster::Program;
use pck_gpu::records::{GpuPointEval, GpuProbeQuery, PROBE_ORDINAL};
use pck_gpu::scene::SceneBuffers;
use pck_gpu::{Blend, ContextOptions, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_io::Registry;

use crate::e2e::fixtures::synthetic_atlas_with_empty_leaf;
use crate::e2e::{
    eval_against_oracle, gpu_ctx, non_black_pixel_count, object_model_matrix, settle_engine,
    simple_object, single_asset_scene, test_render, TempDir,
};

pub(crate) fn render_single_mesh_and_check_oracle(
    asset: SceneAsset,
    obj: ObjectDesc,
    cam: CameraDesc,
    mut render: RenderDesc,
    unlit: bool,
    min_psnr: f64,
    min_iou: f64,
) {
    let scale = obj.scale;
    render.tonemap = TonemapDesc::Identity;
    let model = object_model_matrix(obj.position, obj.rotation, obj.scale);
    let tmp = TempDir::new("oracle");
    let ply = tmp.join("mesh.ply");
    Registry::with_defaults().export(&asset, &ply).unwrap();
    let scene = single_asset_scene(
        AssetDesc {
            path: Some(ply.to_string_lossy().into_owned()),
            ..AssetDesc::default()
        },
        obj,
        cam,
        render,
    );
    let mut engine = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    engine.render().unwrap();
    let m = eval_against_oracle(&asset, model, &engine, unlit);
    assert!(
        m.g_pixels > 100,
        "scale={scale:?} reference empty: {}",
        m.g_pixels
    );
    assert!(
        m.iou >= min_iou,
        "scale={scale:?} iou={} < {min_iou} (psnr={})",
        m.iou,
        m.psnr_db
    );
    assert!(
        m.psnr_db >= min_psnr,
        "scale={scale:?} psnr={} < {min_psnr} (iou={})",
        m.psnr_db,
        m.iou
    );
}

pub(crate) fn read_engine_words(engine: &Engine) -> Vec<u32> {
    let used = engine.scene_buffers().used().words;
    if used == 0 {
        return Vec::new();
    }
    let bytes = engine
        .ctx()
        .read_buffer(engine.scene_buffers().buffers().words, 0, used * 4)
        .unwrap();
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

pub(crate) fn compare_cpu_ref_and_gpu_probe(
    engine: &mut Engine,
    atlas: &Atlas,
    words: &[u32],
    count: u32,
    tol: f32,
) {
    let gpu_obj = engine.gpu_objects()[0];
    let queries: Vec<GpuProbeQuery> = (0..count)
        .map(|k| GpuProbeQuery {
            object: 0,
            a: 0,
            b: k,
            flags: PROBE_ORDINAL,
        })
        .collect();
    let gpu = engine.probe(&queries).unwrap();
    let ref_obj = RefObject {
        object: &gpu_obj,
        atlas_a: atlas,
        atlas_b: atlas,
        words,
    };
    for (k, g) in gpu.iter().enumerate() {
        assert_eq!(g.valid, 1, "probe {k} invalid");
        let c = eval_ordinal(&ref_obj, 0, k as u32, 0, false).unwrap();
        for i in 0..3 {
            assert!(
                (g.pos[i] - c.pos[i]).abs() <= tol,
                "k={k} pos[{i}] gpu={} cpu={}",
                g.pos[i],
                c.pos[i]
            );
            assert!(
                (g.normal[i] - c.normal[i]).abs() <= tol,
                "k={k} normal[{i}] gpu={} cpu={}",
                g.normal[i],
                c.normal[i]
            );
        }
    }
}

pub(crate) fn probe_script_with_cpu_parity(
    script_src: &str,
    count: u32,
    tol: f32,
) -> Vec<GpuPointEval> {
    let mesh = Registry::with_defaults()
        .import_uri("proc:octahedron", &ImportOptions::default())
        .unwrap();
    let atlas = Arc::new(
        bake_asset(
            &mesh,
            &BakeOptions {
                atoms_log2: 6,
                ..BakeOptions::default()
            },
        )
        .unwrap(),
    );
    let mut eng = Engine::new(
        gpu_ctx(ContextOptions::default()),
        SceneDesc {
            render: RenderDesc {
                atoms_log2: 6,
                ..test_render(64, 64, ModeDesc::Hq)
            },
            ..SceneDesc::default()
        },
        EngineOptions::default(),
    )
    .unwrap();
    eng.add_asset(
        "a",
        AssetSpec {
            source: AssetSource::Baked(Arc::clone(&atlas)),
            import: Default::default(),
            bake: Default::default(),
        },
    )
    .unwrap();
    eng.add_object(ObjectDesc {
        script: Some(script_src.to_string()),
        ..simple_object("p", "a", 6)
    })
    .unwrap();
    assert!(eng.settle(20_000).unwrap());
    eng.render().unwrap();
    let words = read_engine_words(&eng);
    compare_cpu_ref_and_gpu_probe(&mut eng, &atlas, &words, count, tol);
    let queries: Vec<GpuProbeQuery> = (0..count)
        .map(|k| GpuProbeQuery {
            object: 0,
            a: 0,
            b: k,
            flags: PROBE_ORDINAL,
        })
        .collect();
    eng.probe(&queries).unwrap()
}

pub(crate) fn verify_synthetic_oob_lod_clamped() {
    let ctx = gpu_ctx(ContextOptions::default());
    let mut sb = SceneBuffers::new(&ctx).unwrap();
    let atlas = synthetic_atlas_with_empty_leaf();
    let h = sb.add_atlas(&ctx, &atlas).unwrap();
    let mut obj = GpuObject::default();
    obj.model_a = Mat4::IDENTITY.to_cols_array_2d();
    obj.model_b = obj.model_a;
    obj.atlas_a = [h.prim_base, h.frag_base, h.atom_base, atlas.atoms_log2];
    obj.atlas_b = obj.atlas_a;
    obj.ids = [NONE, 17, 0, 0];
    obj.lod = [0, 40, 1, 10];
    obj.mode = [0, 0, 0, NONE];
    obj.ext = [NONE, 0, 0, 0];
    obj.shade = [1.0; 4];
    obj.bound = [0.0, 0.0, 0.0, 1.0];
    sb.set_objects(&ctx, &[obj]).unwrap();
    let mut kernel = Kernel::new(
        &ctx,
        &sb,
        KernelConfig {
            width: 64,
            height: 64,
            ..KernelConfig::default()
        },
    )
    .unwrap();
    let mut globals = GpuGlobals::default();
    Camera::from_desc(&CameraDesc::default()).fill_globals(&mut globals, 64, 64);
    globals.light = [0.0, 0.0, 1.0, 1.0];
    globals.density = [4.0, 0.0, 0.01, 0.0];
    globals.counts = [1, 1, 0, 0];
    globals.caps = [0, 64 * 64, 1, 17];
    let params = FrameParams {
        globals,
        mode: RasterMode::Fast,
        groups: &[GroupDesc {
            blend: Blend::Opaque,
            program: Program::Vm,
        }],
        instance_count: 1,
        progressive: false,
        reset_accumulation: true,
    };
    kernel.render(&ctx, &sb, &params).unwrap();
    let px = kernel.read_pixels(&ctx).unwrap();
    assert!(
        non_black_pixel_count(&px, 10) > 50,
        "clamped lod.y=40 rendered too few pixels"
    );
    let cap = kernel.capture(&ctx, &sb, &params).unwrap();
    assert!(!cap.is_empty(), "capture for clamped lod.y=40 was empty");
    assert!(
        cap.iter().all(|r| r.leaf < 4),
        "unclamped lod.y=40 read OOB leaf >= 4: max_leaf={}",
        cap.iter().map(|r| r.leaf).max().unwrap_or(0)
    );
    assert!(ctx.take_device_error().is_none());
}

pub(crate) fn render_legacy_kernel_triangle() -> Vec<u8> {
    let ctx = gpu_ctx(ContextOptions::default());
    let mut scene = SceneBuffers::new(&ctx).unwrap();
    let prim = GpuPrim {
        p0: [-0.8, -0.8, 0.0],
        c0: pack_rgba8([255, 64, 32, 255]),
        e1: [1.6, 0.0, 0.0],
        c1: pack_rgba8([255, 64, 32, 255]),
        e2: [0.0, 1.6, 0.0],
        c2: pack_rgba8([255, 64, 32, 255]),
        n0: 0x8000_8000,
        n1: 0x8000_8000,
        n2: 0x8000_8000,
        flags: 0,
    };
    let frag = GpuFragment {
        prim: 0,
        s0: 0.0,
        s1: 1.0,
        cdf_end: 1.0,
    };
    let atom = GpuAtom {
        center: [0.0, 0.0, 0.0],
        radius: 1.5,
        frag_start: 0,
        frag_count: 1,
        proxy_prim: 0,
        cone: 0,
    };
    let atlas = Atlas {
        prims: vec![prim],
        fragments: vec![frag],
        atoms: vec![atom],
        atoms_log2: 0,
        bounds: Aabb {
            min: [-0.8, -0.8, -0.01],
            max: [0.8, 0.8, 0.01],
        },
        total_area: 1.28,
        content_hash: 0xABCD,
    };
    let handle = scene.add_atlas(&ctx, &atlas).unwrap();
    let mut obj = GpuObject::default();
    obj.model_a = Mat4::IDENTITY.to_cols_array_2d();
    obj.model_b = obj.model_a;
    obj.atlas_a = [handle.prim_base, handle.frag_base, handle.atom_base, 0];
    obj.atlas_b = obj.atlas_a;
    obj.ids = [NONE, 17, 0, 0];
    obj.lod = [0, 0, 1, 12];
    obj.mode = [0, 0, 0, NONE];
    obj.ext = [NONE, 0, 0, 0];
    obj.shade = [1.0, 1.0, 1.0, 1.0];
    obj.bound = [0.0, 0.0, 0.0, 1.5];
    scene.set_objects(&ctx, &[obj]).unwrap();
    let mut kernel = Kernel::new(
        &ctx,
        &scene,
        KernelConfig {
            width: 64,
            height: 64,
            ..KernelConfig::default()
        },
    )
    .unwrap();
    let mut globals = GpuGlobals::default();
    Camera::from_desc(&CameraDesc::default()).fill_globals(&mut globals, 64, 64);
    globals.light = [0.0, 0.0, 1.0, 1.0];
    globals.density = [4.0, 0.0, 0.01, 0.0];
    globals.counts = [1, 1, 0, 0];
    globals.caps = [0, 64 * 64 * 4, 1, 17];
    let groups = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Vm,
    }];
    kernel
        .render(
            &ctx,
            &scene,
            &FrameParams {
                globals,
                mode: RasterMode::Fast,
                groups: &groups,
                instance_count: 1,
                progressive: false,
                reset_accumulation: true,
            },
        )
        .unwrap();
    let px = kernel.read_pixels(&ctx).unwrap();
    assert!(non_black_pixel_count(&px, 20) > 100);
    px
}
