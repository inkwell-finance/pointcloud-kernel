//! Shared GPU helper builders for Tier 5 adversarial E2E tests.
#![allow(dead_code)]

use std::fmt::Display;

use glam::{Mat4, Vec3};
use pck_core::abi::{GpuGlobals, GpuObject, GpuPrim, NONE, OBJ_UNLIT};
use pck_core::atlas::Atlas;
use pck_core::math::{normal_matrix_3x4, oct_encode, Aabb};
use pck_core::MathProfile;
use pck_engine::camera::Camera;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::{AtlasHandle, GpuContext, SceneBuffers};

pub(crate) fn ok<T, E: Display>(res: Result<T, E>, ctx: &str) -> Result<T, String> {
    res.map_err(|e| format!("{ctx}: {e}"))
}

pub(crate) fn prim(
    p0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
    col: u32,
    n: [f32; 3],
    flags: u32,
) -> GpuPrim {
    let ne = oct_encode(n);
    GpuPrim {
        p0,
        c0: col,
        e1,
        c1: col,
        e2,
        c2: col,
        n0: ne,
        n1: ne,
        n2: ne,
        flags,
    }
}

pub(crate) fn test_globals(width: u32, height: u32, eye_z: f32, density: f32) -> GpuGlobals {
    let mut g = GpuGlobals {
        cam_pos: [0.0, 0.0, eye_z, 0.0],
        light: [0.0, 0.0, 1.0, 0.2],
        density: [density, 0.0, 0.01, 1.0],
        counts: [1, 0, 0, 0],
        ..GpuGlobals::default()
    };
    Camera {
        eye: Vec3::new(0.0, 0.0, eye_z),
        target: Vec3::ZERO,
        up: Vec3::Y,
        fov_y_deg: 45.0,
        near: 0.1,
        far: 100.0,
    }
    .fill_globals(&mut g, width, height);
    g
}

pub(crate) fn make_obj(h: AtlasHandle, inst: u32, q: u32, area: f32, bound_r: f32) -> GpuObject {
    GpuObject {
        model_a: Mat4::IDENTITY.to_cols_array_2d(),
        norm_a: normal_matrix_3x4(&Mat4::IDENTITY),
        atlas_a: h.as_abi(),
        atlas_b: h.as_abi(),
        lod: [0, 0, inst, q],
        ids: [NONE, 1, 0, 0],
        mode: [0, 0, OBJ_UNLIT, NONE],
        shade: [area, area, 1.0, 1.0],
        bound: [0.0, 0.0, 0.0, bound_r],
        ..GpuObject::default()
    }
}

pub(crate) fn small_kernel(
    ctx: &GpuContext,
    scene: &SceneBuffers,
    size: u32,
    math_profile: MathProfile,
) -> Result<Kernel, String> {
    let cfg = KernelConfig {
        width: size,
        height: size,
        math_profile,
        work_item_capacity: 1 << 12,
        instance_capacity: 64,
        capture_capacity: 1 << 14,
    };
    ok(Kernel::new(ctx, scene, cfg), "kernel")
}

pub(crate) fn render_one(
    kernel: &mut Kernel,
    ctx: &GpuContext,
    scene: &SceneBuffers,
    globals: GpuGlobals,
    blend: Blend,
    mode: RasterMode,
    instance_count: u32,
) -> Result<(), String> {
    let groups = [GroupDesc {
        blend,
        program: Program::Unscripted,
    }];
    let params = FrameParams {
        globals,
        groups: &groups,
        instance_count,
        mode,
        progressive: false,
        reset_accumulation: false,
    };
    let _ = ok(kernel.render(ctx, scene, &params), "render")?;
    Ok(())
}

pub(crate) fn single_leaf_atlas(prims: Vec<GpuPrim>) -> Atlas {
    let mut b = Aabb::EMPTY;
    let mut frags = Vec::with_capacity(prims.len());
    for (i, p) in prims.iter().enumerate() {
        b.expand(p.p0);
        b.expand([p.p0[0] + p.e1[0], p.p0[1] + p.e1[1], p.p0[2] + p.e1[2]]);
        b.expand([p.p0[0] + p.e2[0], p.p0[1] + p.e2[1], p.p0[2] + p.e2[2]]);
        frags.push(pck_core::abi::GpuFragment {
            prim: i as u32,
            s0: 0.0,
            s1: 1.0,
            cdf_end: (i + 1) as f32 / prims.len() as f32,
        });
    }
    let c = b.center();
    let r = b.radius().max(1e-4);
    let mut all_prims = prims.clone();
    all_prims.push(GpuPrim {
        p0: c,
        c0: prims[0].c0,
        e1: [r, 0.0, 0.0],
        c1: 0,
        e2: [0.0, r, 0.0],
        c2: 0,
        n0: prims[0].n0,
        n1: 0,
        n2: 0,
        flags: prims[0].flags,
    });
    Atlas {
        prims: all_prims,
        fragments: frags,
        atoms: vec![pck_core::abi::GpuAtom {
            center: c,
            radius: r,
            frag_start: 0,
            frag_count: prims.len() as u32,
            proxy_prim: prims.len() as u32,
            cone: NONE,
        }],
        atoms_log2: 0,
        bounds: b,
        total_area: 2.56,
        content_hash: 0,
    }
}

pub(crate) fn quad_atlas(col: u32, flags: u32) -> Atlas {
    let n = [0.0, 0.0, 1.0];
    single_leaf_atlas(vec![
        prim(
            [-0.8, -0.8, 0.0],
            [1.6, 0.0, 0.0],
            [0.0, 1.6, 0.0],
            col,
            n,
            flags,
        ),
        prim(
            [0.8, 0.8, 0.0],
            [-1.6, 0.0, 0.0],
            [0.0, -1.6, 0.0],
            col,
            n,
            flags,
        ),
    ])
}
