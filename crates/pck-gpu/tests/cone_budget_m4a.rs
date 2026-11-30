//! Regression tests for M4a Features #30 (`GpuAtom::cone` backface culling) and #33
//! (parallel `budget.wgsl` scan/count/emit across > 256 blocks).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::OnceLock;

use glam::{Mat4, Vec3};
use pck_core::abi::{
    GpuGlobals, GpuObject, BLEND_ADDITIVE, MAX_GROUPS, NONE, OBJ_MORPHING, OBJ_TWO_SIDED,
};
use pck_core::atlas::Atlas;
use pck_core::math::{normal_matrix_3x4, oct_encode};
use pck_core::testing::grid_atlas;
use pck_gpu::context::{ContextOptions, GpuContext};
use pck_gpu::passes::budget::BudgetPass;
use pck_gpu::scene::SceneBuffers;
use pck_gpu::shader::ShaderComposer;
use pck_gpu::work::{WorkBuffers, WorkStats, GUARD_WORD, WORK_GUARD_WORDS};

const SIZE: u32 = 512;
const NEAR: f32 = 0.1;
const MASK: u32 = 0x7FFF_FFFF;

fn ctx() -> &'static GpuContext {
    static CTX: OnceLock<GpuContext> = OnceLock::new();
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("GPU adapter required: {e}"))
    })
}

fn pack_cone(normal: [f32; 3], cos_min: f32) -> u32 {
    let l = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    let n = [normal[0] / l, normal[1] / l, normal[2] / l];
    let e = oct_encode(n);
    let q12 = |q: u32| ((f64::from(q & 0xFFFF) * 4095.0 / 65535.0).round() as u32).min(4095);
    let packed = q12(e) | (q12(e >> 16) << 12);
    let mut cos8 = (f64::from(cos_min.clamp(0.0, 1.0)) * 255.0).round() as u32;
    if packed == 0x00FF_FFFF {
        cos8 = cos8.min(254);
    }
    packed | (cos8 << 24)
}

fn cone_atlas(normal: [f32; 3], cos_min: f32, radius: f32) -> Atlas {
    let mut atlas = grid_atlas(1, 1);
    atlas.atoms[0].center = [0.0, 0.0, 0.0];
    atlas.atoms[0].radius = radius;
    atlas.atoms[0].cone = pack_cone(normal, cos_min);
    atlas
}

fn persp_camera(eye: Vec3, target: Vec3) -> (Mat4, Mat4) {
    let view = glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
    let proj = glam::camera::rh::proj::vulkan::perspective(45f32.to_radians(), 1.0, NEAR, 1.0e4);
    (view, proj)
}

fn ortho_camera(eye: Vec3, target: Vec3) -> (Mat4, Mat4) {
    let view = glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
    let proj = glam::camera::rh::proj::vulkan::orthographic(-4.0, 4.0, -4.0, 4.0, NEAR, 1.0e4);
    (view, proj)
}

fn run_budget(
    scene: &mut SceneBuffers,
    work: &WorkBuffers,
    pass: &BudgetPass,
    objs: &[GpuObject],
    cam: (Mat4, Mat4, Vec3),
    caps: (u32, u32, u32),
) -> (WorkStats, Vec<f32>, Vec<u32>) {
    let (view, proj, eye) = cam;
    let (sample_budget, group_count, item_cap) = caps;
    let c = ctx();
    let n = objs.iter().map(|o| o.lod[0] + o.lod[2]).max().unwrap_or(0);
    let focal = if proj.w_axis.w == 0.0 {
        proj.y_axis.y.abs() * SIZE as f32 / 2.0
    } else {
        SIZE as f32 * 0.125
    };
    let g = GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        cam_pos: [eye.x, eye.y, eye.z, 0.0],
        viewport: [SIZE as f32, SIZE as f32, focal, NEAR],
        density: [4.0, 0.0, 0.0, 0.0],
        counts: [objs.len() as u32, n, 0, 0],
        caps: [item_cap, sample_budget, group_count, 0],
        budget: [work.instance_capacity(), work.block_capacity(), 0, 0],
        ..GpuGlobals::default()
    };
    scene.set_objects(c, objs).unwrap();
    scene.set_globals(c, &g);
    let mut enc = c
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    work.clear(&mut enc);
    pass.encode(&mut enc, scene, work, n);
    c.queue.submit(Some(enc.finish()));
    let stats = work.read_stats(c).unwrap();
    let t = work.instance_capacity();
    let bytes = c
        .read_buffer(work.budget_buffer(), 0, 8 * u64::from(t))
        .unwrap();
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let req = words
        .iter()
        .take(n as usize)
        .map(|&w| f32::from_bits(w))
        .collect();
    let m = words
        .iter()
        .skip(t as usize)
        .take(n as usize)
        .copied()
        .collect();
    (stats, req, m)
}

fn cone_obj(handle: pck_gpu::scene::AtlasHandle, first: u32, model: Mat4) -> GpuObject {
    GpuObject {
        model_a: model.to_cols_array_2d(),
        norm_a: normal_matrix_3x4(&model),
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [first, 0, 1, 12],
        mode: [0, 0, 0, NONE],
        shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
        bound: [0.0, 0.0, 0.0, 0.5],
        ..GpuObject::default()
    }
}

#[test]
fn cone_culling_front_back_and_eligibility_guards() {
    let c = ctx();
    let mut scene = SceneBuffers::new(c).unwrap();
    let h_front = scene
        .add_atlas(c, &cone_atlas([0.0, 0.0, 1.0], 0.96, 0.1))
        .unwrap();
    let h_back = scene
        .add_atlas(c, &cone_atlas([0.0, 0.0, -1.0], 0.96, 0.1))
        .unwrap();
    let mut a_none = cone_atlas([0.0, 0.0, -1.0], 0.96, 0.1);
    a_none.atoms[0].cone = NONE;
    let h_none = scene.add_atlas(c, &a_none).unwrap();
    let mut a_cos0 = cone_atlas([0.0, 0.0, -1.0], 0.96, 0.1);
    a_cos0.atoms[0].cone = 0;
    let h_cos0 = scene.add_atlas(c, &a_cos0).unwrap();

    let work = WorkBuffers::new(c, 4096, 64).unwrap();
    let mut composer = ShaderComposer::new();
    WorkBuffers::register_modules(&mut composer);
    let pass = BudgetPass::new(c, &composer, &scene, &work).unwrap();

    let id = Mat4::IDENTITY;
    let mut two_sided = cone_obj(h_back, 2, id);
    two_sided.mode[2] = OBJ_TWO_SIDED;
    let mut morphing = cone_obj(h_back, 3, id);
    morphing.mode[2] = OBJ_MORPHING;
    let mut additive = cone_obj(h_back, 4, id);
    additive.mode[1] = BLEND_ADDITIVE;
    let mut scripted = cone_obj(h_back, 5, id);
    scripted.ids[3] = 1;
    let mut displaced = cone_obj(h_back, 6, id);
    displaced.anim[3] = 0.1;

    let objs = [
        cone_obj(h_front, 0, id),
        cone_obj(h_back, 1, id),
        two_sided,
        morphing,
        additive,
        scripted,
        displaced,
        cone_obj(h_none, 7, id),
        cone_obj(h_cos0, 8, id),
    ];
    let eye = Vec3::new(0.0, 0.0, 3.0);
    let (view, proj) = persp_camera(eye, Vec3::ZERO);
    let (_, req, _) = run_budget(
        &mut scene,
        &work,
        &pass,
        &objs,
        (view, proj, eye),
        (0, 1, 4096),
    );
    assert!(req[0] > 0.0, "front cone must survive: {req:?}");
    assert_eq!(req[1], 0.0, "back opaque unscripted cone must cull");
    for (idx, label) in [
        (2, "OBJ_TWO_SIDED"),
        (3, "OBJ_MORPHING"),
        (4, "BLEND_ADDITIVE"),
        (5, "scripted"),
        (6, "displaced"),
        (7, "cone == NONE"),
        (8, "cos8 == 0"),
    ] {
        assert!(req[idx] > 0.0, "{label} must bypass cone culling: {req:?}");
    }
}

#[test]
fn cone_culling_handles_non_uniform_scale_reflection_near_field_ortho_and_silhouette() {
    let c = ctx();
    let mut scene = SceneBuffers::new(c).unwrap();
    let work = WorkBuffers::new(c, 4096, 64).unwrap();
    let mut composer = ShaderComposer::new();
    WorkBuffers::register_modules(&mut composer);
    let pass = BudgetPass::new(c, &composer, &scene, &work).unwrap();

    // 1. Extreme non-uniform scale [0.05, 1.0, 20.0]:
    //    (a) local front cone [0, 0.6, 0.8] with eye (0, -2.0, 35.0) -> d_l = (0, -2.0, 1.75), dot > 0 (survives)
    //    (b) local back cone [0, -0.6, -0.8] with eye (0, 0.5, 25.0) -> d_l = (0, 0.5, 1.25), dot = -0.966 (culled,
    //        even though naive world-space normal dot is only -0.086!)
    let h_nu_front = scene
        .add_atlas(c, &cone_atlas([0.0, 0.6, 0.8], 0.96, 0.01))
        .unwrap();
    let h_nu_back = scene
        .add_atlas(c, &cone_atlas([0.0, -0.6, -0.8], 0.96, 0.01))
        .unwrap();
    let nu_scale = Mat4::from_scale(Vec3::new(0.05, 1.0, 20.0));
    let eye_nu_f = Vec3::new(0.0, -2.0, 35.0);
    let (v_nuf, p_nuf) = persp_camera(eye_nu_f, Vec3::ZERO);
    let (_, req_nuf, _) = run_budget(
        &mut scene,
        &work,
        &pass,
        &[cone_obj(h_nu_front, 0, nu_scale)],
        (v_nuf, p_nuf, eye_nu_f),
        (0, 1, 4096),
    );
    assert!(
        req_nuf[0] > 0.0,
        "non-uniform front cone falsely culled: {req_nuf:?}"
    );
    let eye_nu_b = Vec3::new(0.0, 0.5, 25.0);
    let (v_nub, p_nub) = persp_camera(eye_nu_b, Vec3::ZERO);
    let (_, req_nub, _) = run_budget(
        &mut scene,
        &work,
        &pass,
        &[cone_obj(h_nu_back, 0, nu_scale)],
        (v_nub, p_nub, eye_nu_b),
        (0, 1, 4096),
    );
    assert_eq!(req_nub[0], 0.0, "non-uniform back cone not culled");

    // 2. Negative-determinant reflection [-1.0, 1.0, 1.0]: camera at (+3, 0, 0).
    let h_neg_x = scene
        .add_atlas(c, &cone_atlas([-1.0, 0.0, 0.0], 0.98, 0.05))
        .unwrap();
    let h_pos_x = scene
        .add_atlas(c, &cone_atlas([1.0, 0.0, 0.0], 0.98, 0.05))
        .unwrap();
    let refl = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    let eye_x = Vec3::new(3.0, 0.0, 0.0);
    let (v_x, p_x) = persp_camera(eye_x, Vec3::ZERO);
    let (_, req_x, _) = run_budget(
        &mut scene,
        &work,
        &pass,
        &[cone_obj(h_neg_x, 0, refl), cone_obj(h_pos_x, 1, refl)],
        (v_x, p_x, eye_x),
        (0, 1, 4096),
    );
    assert!(req_x[0] > 0.0, "reflected front cone falsely culled");
    assert_eq!(req_x[1], 0.0, "reflected back cone not culled");

    // 3. Near-field camera inside bounding sphere (dl = 0.2 <= local_radius = 0.5).
    let h_near = scene
        .add_atlas(c, &cone_atlas([0.0, 0.0, -1.0], 0.99, 0.5))
        .unwrap();
    let eye_near = Vec3::new(0.0, 0.0, 0.2);
    let (v_near, p_near) = persp_camera(eye_near, Vec3::new(0.0, 0.0, -1.0));
    let (_, req_near, _) = run_budget(
        &mut scene,
        &work,
        &pass,
        &[cone_obj(h_near, 0, Mat4::IDENTITY)],
        (v_near, p_near, eye_near),
        (0, 1, 4096),
    );
    assert!(req_near[0] > 0.0, "near-field inside sphere must not cull");

    // 4. Orthographic camera + 5. Near-silhouette cos8 == 255 grazing margin.
    let h_ortho_f = scene
        .add_atlas(c, &cone_atlas([0.0, 0.0, 1.0], 0.98, 0.05))
        .unwrap();
    let h_ortho_b = scene
        .add_atlas(c, &cone_atlas([0.0, 0.0, -1.0], 0.98, 0.05))
        .unwrap();
    let h_sil = scene
        .add_atlas(c, &cone_atlas([0.0, 1.0, -0.05], 1.0, 0.0))
        .unwrap();
    let eye_o = Vec3::new(0.0, 0.0, 3.0);
    let (v_o, p_o) = ortho_camera(eye_o, Vec3::ZERO);
    let (_, req_o, _) = run_budget(
        &mut scene,
        &work,
        &pass,
        &[
            cone_obj(h_ortho_f, 0, Mat4::IDENTITY),
            cone_obj(h_ortho_b, 1, Mat4::IDENTITY),
            cone_obj(h_sil, 2, Mat4::IDENTITY),
        ],
        (v_o, p_o, eye_o),
        (0, 1, 4096),
    );
    assert!(req_o[0] > 0.0, "ortho front cone must survive");
    assert_eq!(req_o[1], 0.0, "ortho back cone must cull");
    assert!(
        req_o[2] > 0.0,
        "near-silhouette cos8=255 must not over-cull"
    );
}

#[test]
fn multi_tile_budget_stress_over_256_blocks_and_overflow() {
    let c = ctx();
    const TOTAL_INST: u32 = 20_000; // 313 blocks > 256 scan tile width
    const ITEM_CAP: u32 = 4_096;
    let mut scene = SceneBuffers::new(c).unwrap();
    let atlas = grid_atlas(6, 1);
    let handle = scene.add_atlas(c, &atlas).unwrap();
    let work = WorkBuffers::new(c, ITEM_CAP, TOTAL_INST).unwrap();
    let mut composer = ShaderComposer::new();
    WorkBuffers::register_modules(&mut composer);
    let pass = BudgetPass::new(c, &composer, &scene, &work).unwrap();

    let eye = Vec3::new(0.0, 0.0, 3.0);
    let (view, proj) = persp_camera(eye, Vec3::ZERO);
    let focal = proj.y_axis.y.abs() * SIZE as f32 / 2.0;
    let base = (1.0 / 64.0) * (focal / 3.0).powi(2);

    let mut objs = Vec::new();
    let mut head = GpuObject {
        model_a: Mat4::IDENTITY.to_cols_array_2d(),
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [0, 0, 64, 16],
        mode: [0, 0, 0, NONE],
        shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
        bound: [0.5, 0.5, 0.0, 0.8],
        ..GpuObject::default()
    };
    head.anim[2] = 15_625.0 / base;
    objs.push(head);

    let mut first = 64u32;
    let mut grp = 1u32;
    while first < TOTAL_INST {
        let count = (TOTAL_INST - first).min(64);
        let mut o = GpuObject {
            model_a: Mat4::IDENTITY.to_cols_array_2d(),
            atlas_a: handle.as_abi(),
            atlas_b: handle.as_abi(),
            lod: [first, 0, count, 16],
            mode: [grp % 4, 0, 0, NONE],
            shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
            bound: [0.5, 0.5, 0.0, 0.8],
            ..GpuObject::default()
        };
        o.anim[2] = 0.0125 / base;
        objs.push(o);
        first += count;
        grp += 1;
    }

    // Unlimited budget with no overflow:
    let (stats, req, m) = run_budget(
        &mut scene,
        &work,
        &pass,
        &objs,
        (view, proj, eye),
        (0, MAX_GROUPS, ITEM_CAP),
    );
    let sum_m: u64 = m.iter().map(|&w| u64::from(w & MASK)).sum();
    assert_eq!(
        sum_m,
        u64::from(stats.issued),
        "sum_m must match issued bit-for-bit"
    );
    let tail_m: u64 = m[64..].iter().map(|&w| u64::from(w & MASK)).sum();
    let tail_req: f64 = req[64..].iter().map(|&x| f64::from(x)).sum();
    assert!(
        (tail_req - 19_936.0 * 0.05).abs() < 5.0,
        "tail_req={tail_req}"
    );
    assert!(
        (950..=1050).contains(&tail_m),
        "tail error-diffusion drifted across 313 blocks: {tail_m}"
    );
    let demanded = stats.items;
    assert_eq!(stats.overflow, 0);

    // Forced overflow across > 256 blocks + guard-word check:
    let ov_cap = demanded / 2;
    let (stats_ov, _, m_ov) = run_budget(
        &mut scene,
        &work,
        &pass,
        &objs,
        (view, proj, eye),
        (0, MAX_GROUPS, ov_cap),
    );
    let sum_ov: u64 = m_ov.iter().map(|&w| u64::from(w & MASK)).sum();
    assert_eq!(sum_ov, u64::from(stats_ov.issued));
    assert_eq!(stats_ov.items, ov_cap);
    assert_eq!(stats_ov.overflow, demanded - ov_cap);
    let guard = work.read_guard(c).unwrap();
    assert_eq!(guard.len(), WORK_GUARD_WORDS);
    assert!(guard.iter().all(|&w| w == GUARD_WORD));

    // Capped sample budget across > 256 blocks:
    let (stats2, _, m2) = run_budget(
        &mut scene,
        &work,
        &pass,
        &objs,
        (view, proj, eye),
        (250_000, MAX_GROUPS, ITEM_CAP),
    );
    let sum_m2: u64 = m2.iter().map(|&w| u64::from(w & MASK)).sum();
    assert!(stats2.issued <= 250_000);
    assert_eq!(sum_m2, u64::from(stats2.issued));
    assert_eq!(
        work.read_guard(c).unwrap(),
        vec![GUARD_WORD; WORK_GUARD_WORDS]
    );
}

#[test]
fn hillis_steele_zero_request_never_underflows_on_f32_non_associativity() {
    let c = ctx();
    let mut scene = SceneBuffers::new(c).unwrap();
    let atlas = grid_atlas(1, 1);
    let handle = scene.add_atlas(c, &atlas).unwrap();
    let work = WorkBuffers::new(c, 4096, 512).unwrap();
    let mut composer = ShaderComposer::new();
    WorkBuffers::register_modules(&mut composer);
    let pass = BudgetPass::new(c, &composer, &scene, &work).unwrap();

    let eye = Vec3::new(0.0, 0.0, 3.0);
    let (view, proj) = persp_camera(eye, Vec3::ZERO);
    let focal = proj.y_axis.y.abs() * SIZE as f32 / 2.0;
    let base = 4.0 * (1.0 / 64.0) * (focal / 3.0).powi(2);

    let mut objs = Vec::with_capacity(512);
    for i in 0..512u32 {
        let mut o = GpuObject {
            model_a: Mat4::IDENTITY.to_cols_array_2d(),
            atlas_a: handle.as_abi(),
            atlas_b: handle.as_abi(),
            lod: [i, 0, 1, 16],
            mode: [0, 0, 0, NONE],
            shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
            bound: [0.5, 0.5, 0.0, 0.8],
            ..GpuObject::default()
        };
        let active = (i % 64) < 28 || (i % 7) == 0;
        o.anim[2] = if active {
            (1787.137 + (i % 64) as f32 * 0.371) / base
        } else {
            0.0
        };
        objs.push(o);
    }

    for sample_budget in [0u32, 300_000] {
        let (stats, req, m) = run_budget(
            &mut scene,
            &work,
            &pass,
            &objs,
            (view, proj, eye),
            (sample_budget, 1, 4096),
        );
        let sum_m: u64 = m.iter().map(|&w| u64::from(w & MASK)).sum();
        assert_eq!(sum_m, u64::from(stats.issued));
        assert_eq!(stats.overflow, 0);
        for (i, (&r, &w)) in req.iter().zip(&m).enumerate() {
            let count = w & MASK;
            if r == 0.0 {
                assert_eq!(count, 0, "zero-request instance {i} underflowed to {count}");
            } else {
                assert!(count < 10_000, "instance {i} count exploded to {count}");
            }
        }
    }
}
