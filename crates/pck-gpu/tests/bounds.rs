//! Real-GPU bounds tests: `lod.y >= 32` / `> atoms_log2` clamping (#16) and empty-leaf
//! `frag_count == 0` guards (#17).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::OnceLock;

use glam::{Mat4, Vec3};
use pck_core::abi::{GpuGlobals, GpuObject, NONE, OBJ_MORPHING, OBJ_UNLIT};
use pck_core::testing::grid_atlas;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::probe::Probe;
use pck_gpu::records::{GpuProbeQuery, PROBE_ORDINAL, PROBE_PROXY};
use pck_gpu::{ContextOptions, GpuContext, SceneBuffers, ShaderComposer};

fn ctx() -> &'static GpuContext {
    static CTX: OnceLock<GpuContext> = OnceLock::new();
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("bounds tests need a hardware GPU adapter: {e}"))
    })
}

fn globals(w: u32, h: u32, objs: &[GpuObject], inst_count: u32) -> GpuGlobals {
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(45f32.to_radians(), 1.0, 0.1, 100.0);
    GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        cam_pos: [0.0, 0.0, 3.0, 0.0],
        viewport: [w as f32, h as f32, proj.y_axis.y * h as f32 * 0.5, 0.1],
        light: [0.0, 0.0, 1.0, 0.2],
        density: [16.0, 0.0, 0.01, 1.0],
        counts: [objs.len() as u32, inst_count, 0, 0],
        caps: [1 << 14, 1 << 16, 1, 0],
        ..GpuGlobals::default()
    }
}

#[test]
fn lod_y_above_31_and_atoms_log2_are_clamped_cleanly() {
    let c = ctx();
    let atlas = grid_atlas(4, 1);
    let mut scene = SceneBuffers::new(c).unwrap();
    let handle = scene.add_atlas(c, &atlas).unwrap();
    let make = |first: u32, level: u32| GpuObject {
        model_a: Mat4::from_translation(Vec3::new(-0.5, -0.5, 0.0)).to_cols_array_2d(),
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [first, level, 1, 8],
        ids: [NONE, 7, 0, 0],
        mode: [0, 0, OBJ_UNLIT, NONE],
        ext: [NONE, 0, 0, 0],
        shade: [1.0 / 16.0, 1.0 / 16.0, 1.0, 1.0],
        bound: [0.0, 0.0, 0.0, 0.8],
        ..GpuObject::default()
    };
    let objs = [make(0, 4), make(1, 32), make(2, 20)];
    scene.set_objects(c, &objs).unwrap();
    scene.set_globals(c, &globals(64, 64, &objs, 3));

    let composer = ShaderComposer::new();
    let probe = Probe::new(c, &scene, &composer).unwrap();
    let mut queries = Vec::new();
    for obj in 0..3u32 {
        for flags in [PROBE_ORDINAL, PROBE_ORDINAL | PROBE_PROXY] {
            for k in 0..8u32 {
                queries.push(GpuProbeQuery {
                    object: obj,
                    a: 0,
                    b: k,
                    flags,
                });
            }
        }
    }
    let res = probe.run(c, &scene, &queries).unwrap();
    assert!(c.take_device_error().is_none());
    assert_eq!(res.len(), 48);
    for idx in 0..16 {
        let r_ref = &res[idx];
        let r_32 = &res[16 + idx];
        let r_20 = &res[32 + idx];
        assert_eq!(r_ref.valid, 1);
        assert_eq!((r_32.valid, r_32.leaf, r_32.j), (1, r_ref.leaf, r_ref.j));
        assert_eq!((r_20.valid, r_20.leaf, r_20.j), (1, r_ref.leaf, r_ref.j));
        assert_eq!(r_32.pos.map(f32::to_bits), r_ref.pos.map(f32::to_bits));
        assert_eq!(r_20.pos.map(f32::to_bits), r_ref.pos.map(f32::to_bits));
    }

    let cfg = KernelConfig {
        width: 64,
        height: 64,
        work_item_capacity: 1 << 12,
        instance_capacity: 64,
        capture_capacity: 1 << 14,
        ..KernelConfig::default()
    };
    let mut kernel = Kernel::new(c, &scene, cfg).unwrap();
    let groups = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Vm,
    }];
    let params = FrameParams {
        globals: globals(64, 64, &objs, 3),
        mode: RasterMode::Fast,
        groups: &groups,
        instance_count: 3,
        progressive: false,
        reset_accumulation: true,
    };
    kernel.render(c, &scene, &params).unwrap();
    let depth = kernel.read_resolved_depth(c).unwrap();
    assert!(c.take_device_error().is_none());
    assert!(depth.iter().any(|&d| d > 0.0));
}

#[test]
fn empty_leaf_returns_invalid_without_oob_read() {
    let c = ctx();
    let mut a_empty = grid_atlas(2, 1);
    let past_end = a_empty.fragments.len() as u32;
    a_empty.atoms[0].frag_start = past_end;
    a_empty.atoms[0].frag_count = 0;

    let b_full = grid_atlas(2, 1);
    let mut b_empty = grid_atlas(2, 1);
    b_empty.atoms[1].frag_start = b_empty.fragments.len() as u32;
    b_empty.atoms[1].frag_count = 0;

    let mut all_empty = grid_atlas(2, 1);
    for leaf in 0..4 {
        all_empty.atoms[leaf].frag_start = past_end;
        all_empty.atoms[leaf].frag_count = 0;
    }

    let mut scene = SceneBuffers::new(c).unwrap();
    let h_a = scene.add_atlas(c, &a_empty).unwrap();
    let h_bf = scene.add_atlas(c, &b_full).unwrap();
    let h_be = scene.add_atlas(c, &b_empty).unwrap();

    let obj0 = GpuObject {
        model_a: Mat4::from_translation(Vec3::new(-0.5, -0.5, 0.0)).to_cols_array_2d(),
        atlas_a: h_a.as_abi(),
        atlas_b: h_a.as_abi(),
        lod: [0, 0, 4, 4],
        ids: [NONE, 1, 0, 0],
        mode: [0, 0, OBJ_UNLIT, NONE],
        ext: [NONE, 0, 0, 0],
        shade: [1.0 / 4.0, 1.0 / 4.0, 1.0, 1.0],
        bound: [0.0, 0.0, 0.0, 0.8],
        ..GpuObject::default()
    };
    let obj1 = GpuObject {
        model_a: Mat4::from_translation(Vec3::new(-0.5, -0.5, 0.0)).to_cols_array_2d(),
        model_b: Mat4::from_translation(Vec3::new(-0.5, -0.5, 0.0)).to_cols_array_2d(),
        atlas_a: h_bf.as_abi(),
        atlas_b: h_be.as_abi(),
        lod: [4, 0, 4, 4],
        ids: [NONE, 2, 0, 0],
        mode: [0, 0, OBJ_UNLIT | OBJ_MORPHING, NONE],
        ext: [NONE, 0, 0, 0],
        shade: [1.0 / 4.0, 1.0 / 4.0, 1.0, 1.0],
        bound: [0.0, 0.0, 0.0, 0.8],
        ..GpuObject::default()
    };
    let objs = [obj0, obj1];
    scene.set_objects(c, &objs).unwrap();
    scene.set_globals(c, &globals(64, 64, &objs, 8));

    let probe = Probe::new(c, &scene, &ShaderComposer::new()).unwrap();
    let queries = [
        // Object 0, leaf 0 (A empty) -> valid == 0
        GpuProbeQuery {
            object: 0,
            a: 0,
            b: 0,
            flags: 0,
        },
        GpuProbeQuery {
            object: 0,
            a: 0,
            b: 3,
            flags: 0,
        },
        // Object 0, leaf 1 (non-empty) -> valid == 1
        GpuProbeQuery {
            object: 0,
            a: 1,
            b: 0,
            flags: 0,
        },
        // Object 1, leaf 1 (morphing, B empty) -> valid == 0
        GpuProbeQuery {
            object: 1,
            a: 1,
            b: 0,
            flags: 0,
        },
        GpuProbeQuery {
            object: 1,
            a: 1,
            b: 2,
            flags: 0,
        },
        // Object 1, leaf 0 (morphing, both non-empty) -> valid == 1
        GpuProbeQuery {
            object: 1,
            a: 0,
            b: 0,
            flags: 0,
        },
    ];
    let res = probe.run(c, &scene, &queries).unwrap();
    assert!(c.take_device_error().is_none());
    assert_eq!(res[0].valid, 0, "empty leaf A should be invalid");
    assert_eq!(res[1].valid, 0, "empty leaf A should be invalid");
    assert_eq!(res[2].valid, 1, "non-empty leaf A should be valid");
    assert_eq!(res[3].valid, 0, "morphing empty leaf B should be invalid");
    assert_eq!(res[4].valid, 0, "morphing empty leaf B should be invalid");
    assert_eq!(res[5].valid, 1, "morphing non-empty leaf should be valid");

    // Rasterizing an object whose leaves are all empty produces zero rendered pixels cleanly.
    let mut empty_scene = SceneBuffers::new(c).unwrap();
    let h_only = empty_scene.add_atlas(c, &all_empty).unwrap();
    let empty_obj = GpuObject {
        atlas_a: h_only.as_abi(),
        atlas_b: h_only.as_abi(),
        lod: [0, 0, 4, 4],
        ids: [NONE, 3, 0, 0],
        mode: [0, 0, OBJ_UNLIT, NONE],
        ext: [NONE, 0, 0, 0],
        shade: [1.0 / 4.0, 1.0 / 4.0, 1.0, 1.0],
        bound: [0.0, 0.0, 0.0, 0.8],
        ..GpuObject::default()
    };
    empty_scene.set_objects(c, &[empty_obj]).unwrap();
    let cfg = KernelConfig {
        width: 64,
        height: 64,
        work_item_capacity: 1 << 12,
        instance_capacity: 64,
        capture_capacity: 1 << 12,
        ..KernelConfig::default()
    };
    let mut kernel = Kernel::new(c, &empty_scene, cfg).unwrap();
    let groups = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Vm,
    }];
    let params = FrameParams {
        globals: globals(64, 64, &[empty_obj], 4),
        mode: RasterMode::Fast,
        groups: &groups,
        instance_count: 4,
        progressive: false,
        reset_accumulation: true,
    };
    kernel.render(c, &empty_scene, &params).unwrap();
    let depth = kernel.read_resolved_depth(c).unwrap();
    assert!(c.take_device_error().is_none());
    assert!(depth.iter().all(|&d| d == 0.0));
}
