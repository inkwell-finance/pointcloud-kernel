//! Tier 1 E2E GPU tests (F5–F8): Owen sampler, normals, ISA parity, cone culling, VRAM, pacing.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::time::Instant;

use crate::e2e::gpu_helpers::{
    probe_script_with_cpu_parity, render_legacy_kernel_triangle,
    render_single_mesh_and_check_oracle, render_srgb_pair_center_code,
    verify_profiler_and_bloom_border,
};
use crate::e2e::{
    eval_against_oracle, gpu_ctx, non_black_pixel_count, object_model_matrix, proc_asset,
    psnr_rgba, settle_engine, simple_object, single_asset_scene, test_render, unit_cube_mesh,
    TempDir,
};
use pck_core::asset::SceneAsset;
use pck_core::isa::{exec, op_by_name};
use pck_core::traits::ImportOptions;
use pck_engine::engine::EngineOptions;
use pck_engine::scene::{
    BudgetDesc, CameraDesc, ExecDesc, ModeDesc, ObjectDesc, RenderDesc, SamplerDesc, TonemapDesc,
};
use pck_gpu::records::{GpuProbeQuery, PROBE_ORDINAL};
use pck_gpu::ContextOptions;
use pck_io::Registry;
use pck_verify::suite::{v, SuiteOptions};
use pck_verify::verify::srgb_patch_code;
use pck_verify::workloads::{workload_d, workload_r};

#[test]
fn t1_f5_01_owen_sampler_leaf_coherence_and_seed_decorrelation() {
    let mut obj = simple_object("s", "a", 8);
    obj.level = Some(10);
    obj.two_sided = true;
    let mut render = test_render(192, 192, ModeDesc::Hq);
    render.progressive = true;
    render.target_spp = Some(16.0);
    render.sample_budget = Some(12_288);
    let scene = single_asset_scene(
        proc_asset("sphere?segments=16&rings=8"),
        obj,
        CameraDesc::default(),
        render,
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    let q0: Vec<GpuProbeQuery> = (0..256u32)
        .map(|k| GpuProbeQuery {
            object: 0,
            a: 0,
            b: k,
            flags: PROBE_ORDINAL,
        })
        .collect();
    let e0 = eng.probe(&q0).unwrap();
    let leaves0: BTreeSet<u32> = e0.iter().map(|e| e.leaf).collect();
    assert!(
        leaves0.len() >= 128,
        "expected stratified leaf coverage, got {}",
        leaves0.len()
    );
    let c0: BTreeSet<(u32, u32)> = eng
        .capture()
        .unwrap()
        .into_iter()
        .map(|r| (r.leaf, r.j))
        .collect();
    eng.set_render(RenderDesc {
        seed: 29,
        ..eng.scene().render.clone()
    })
    .unwrap();
    let c1: BTreeSet<(u32, u32)> = eng
        .capture()
        .unwrap()
        .into_iter()
        .map(|r| (r.leaf, r.j))
        .collect();
    let diffs = c0.difference(&c1).count();
    assert!(
        diffs > 200,
        "seed change did not decorrelate ordinals: {diffs}"
    );
}

#[test]
fn t1_f5_02_high_q_sweep_10_to_31_renders_valid_samples() {
    let mut ref_q22 = None;
    for q in [22u32, 10, 15, 25, 28, 31] {
        let mut obj = simple_object("s", "a", q);
        obj.level = Some(6);
        let render = RenderDesc {
            atoms_log2: 10,
            ..test_render(128, 128, ModeDesc::Fast)
        };
        let scene = single_asset_scene(proc_asset("sphere"), obj, CameraDesc::default(), render);
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            scene,
            EngineOptions::default(),
        );
        eng.render().unwrap();
        let st = eng.stats().unwrap();
        assert!(
            st.samples_issued > 0 && st.frame.visible > 100,
            "q={q} vis={}",
            st.frame.visible
        );
        let lin = eng.read_linear().unwrap();
        if q == 22 {
            ref_q22 = Some(lin);
        } else if q >= 25 {
            let p = psnr_rgba(ref_q22.as_ref().unwrap(), &lin);
            assert!(p >= 25.0, "high-q={q} diverged from q=22: psnr={p:.2} dB");
        }
    }
}

#[test]
fn t1_f5_03_non_uniform_scale_and_rotation_normals_match_oracle() {
    let asset = Registry::with_defaults()
        .import_uri("proc:octahedron?radius=1.0", &ImportOptions::default())
        .unwrap();
    let mut obj = simple_object("c", "a", 14);
    obj.scale = [2.0, 0.5, 1.0];
    obj.rotation = [15.0, 30.0, 45.0];
    let cam = CameraDesc {
        eye: [0.0, 0.0, 3.2],
        ..CameraDesc::default()
    };
    let render = RenderDesc {
        atoms_log2: 10,
        tonemap: TonemapDesc::Identity,
        ..test_render(512, 512, ModeDesc::Hq)
    };
    render_single_mesh_and_check_oracle(
        asset,
        obj.clone(),
        cam.clone(),
        render.clone(),
        false,
        35.0,
        0.95,
    );

    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        single_asset_scene(
            proc_asset("octahedron?radius=1.0"),
            obj.clone(),
            cam,
            render,
        ),
        EngineOptions::default(),
    );
    let queries: Vec<GpuProbeQuery> = (0..16u32)
        .map(|k| GpuProbeQuery {
            object: 0,
            a: 0,
            b: k,
            flags: PROBE_ORDINAL,
        })
        .collect();
    let evals = eng.probe(&queries).unwrap();
    let m = object_model_matrix(obj.position, obj.rotation, obj.scale);
    let m_inv = m.inverse();
    let norm_m = m_inv.transpose();
    for (k, g) in evals.iter().enumerate() {
        assert_eq!(g.valid, 1, "probe {k} invalid");
        let lp = m_inv.transform_point3(glam::Vec3::from(g.pos));
        let ln = glam::Vec3::new(lp.x.signum(), lp.y.signum(), lp.z.signum()).normalize();
        let want_n = norm_m.transform_vector3(ln).normalize();
        for i in 0..3 {
            assert!(
                (g.normal[i] - want_n[i]).abs() < 1e-4,
                "k={k} normal[{i}] gpu={} expected={}",
                g.normal[i],
                want_n[i]
            );
        }
    }
}

#[test]
fn t1_f5_04_isa_opcodes_gpu_probe_vs_cpu_vm_parity() {
    let src = "point {\n\
        let x = a.pos.x + 1.5;\n\
        let y = mod(abs(x) * 7.0, 2.5);\n\
        let z = tanh(atan2(a.pos.y, x));\n\
        pos = vec3(x, y, z) * 0.25;\n\
    }";
    let compiled = pck_script::compile(src).unwrap();
    let mut regs = [[0.0f32; 4]; 32];
    regs[0] = [0.25, 0.5, 0.0, 1.0];
    exec(&compiled.point.code, &mut regs, &compiled.point.pool).unwrap();
    assert!(regs[0].iter().all(|v| v.is_finite()));
    assert!(op_by_name("mod").is_some() && op_by_name("tanh").is_some());
    let evals = probe_script_with_cpu_parity(src, 16, 1e-4);
    assert_eq!(evals[0].valid, 1);
}

#[test]
fn t1_f5_05_default_profile_passes_conformance_v_quick() {
    let tmp = TempDir::new("t1_f5_05");
    let report = v::run(&SuiteOptions {
        width: 1920,
        height: 1080,
        quick: true,
        write_images: false,
        ..SuiteOptions::new(tmp.path().to_path_buf())
    })
    .unwrap();
    assert!(
        report.passed(),
        "default profile V quick failed:\n{}",
        report.to_text()
    );
}

#[test]
fn t1_f6_02_srgb_patches_and_50_50_mix_match_codes() {
    for code in [0u8, 10, 11, 32, 64, 128, 200, 255] {
        let got = render_srgb_pair_center_code(code, code);
        assert!(got.abs_diff(code) <= 1, "patch code {code} -> {got}");
    }
    let mix = render_srgb_pair_center_code(0, 255);
    assert!(
        mix.abs_diff(srgb_patch_code(0.5)) <= 2,
        "50:50 mix got {mix}"
    );
}

#[test]
fn t1_f6_04_legacy_flags_zero_prim_renders_in_kernel() {
    let px = render_legacy_kernel_triangle();
    assert!(non_black_pixel_count(&px, 10) > 100);
}

#[test]
fn t1_f7_01_cone_culling_reduces_issued_samples_vs_two_sided() {
    let build = |two_sided: bool| {
        let mut obj = simple_object("s", "a", 10);
        obj.two_sided = two_sided;
        let render = RenderDesc {
            sampler: SamplerDesc::Owen,
            budget: BudgetDesc::Exact,
            sample_budget: Some(500_000),
            ..test_render(192, 192, ModeDesc::Fast)
        };
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            single_asset_scene(
                proc_asset("sphere?segments=32&rings=16"),
                obj,
                CameraDesc::default(),
                render,
            ),
            EngineOptions::default(),
        );
        eng.render().unwrap();
        let st = eng.stats().unwrap();
        let px = eng.read_pixels().unwrap();
        (st.samples_issued, px)
    };
    let (single_issued, px_single) = build(false);
    let (two_issued, px_two) = build(true);
    assert!(single_issued > 0 && two_issued > 0);
    assert!(
        single_issued < two_issued,
        "expected cone culling single_issued={single_issued} < two_issued={two_issued}"
    );
    assert!(non_black_pixel_count(&px_single, 10) > 500);
    assert!(non_black_pixel_count(&px_two, 10) > 500);
}

#[test]
fn t1_f7_02_unscripted_fast_path_matches_empty_point_script() {
    let run = |script: Option<&str>| {
        let mut obj = simple_object("s", "a", 10);
        obj.script = script.map(str::to_string);
        let mut eng = settle_engine(
            gpu_ctx(ContextOptions::default()),
            single_asset_scene(
                proc_asset("torus"),
                obj,
                CameraDesc::default(),
                test_render(128, 128, ModeDesc::Fast),
            ),
            EngineOptions::default(),
        );
        eng.render().unwrap();
        eng.read_linear().unwrap()
    };
    let a = run(None);
    let b = run(Some("point {}"));
    assert!(
        psnr_rgba(&a, &b) >= 48.0,
        "unscripted fast path diverged from empty point script"
    );
}

#[test]
fn t1_f7_03_fast_early_z_matches_reference_depth_and_color() {
    let asset = SceneAsset::single_mesh(unit_cube_mesh([180, 210, 240, 255]));
    render_single_mesh_and_check_oracle(
        asset,
        simple_object("c", "a", 12),
        CameraDesc {
            eye: [0.0, 0.0, 4.5],
            ..CameraDesc::default()
        },
        RenderDesc {
            atoms_log2: 10,
            target_spp: Some(8.0),
            budget_per_pixel: Some(16.0),
            ..test_render(512, 512, ModeDesc::Fast)
        },
        false,
        28.0,
        0.95,
    );
}

#[test]
fn t1_f7_04_multi_object_64_parallel_budget_hits_all_objects() {
    let tmp = TempDir::new("t1_f7_04");
    let w = workload_d(tmp.path(), 64, 320, 180, 5).unwrap();
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        w.scene,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let st = eng.stats().unwrap();
    assert_eq!(st.visible_objects, 64);
    let cap = eng.capture().unwrap();
    let hit_objs: BTreeSet<u32> = cap.iter().map(|r| r.object).collect();
    assert_eq!(hit_objs.len(), 64, "all 64 objects must receive samples");
}

#[test]
fn t1_f7_05_workload_r_jit_q22_renders_cleanly() {
    let tmp = TempDir::new("t1_f7_05");
    let mut w = workload_r(tmp.path(), 320, 180, 22).unwrap();
    w.scene.render.exec = ExecDesc::Jit;
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        w.scene,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let st = eng.stats().unwrap();
    assert!(st.samples_issued > 10_000 && st.frame.visible > 1000);
}

#[test]
fn t1_f8_01_fast_opaque_1080p_idle_vram_within_85mib() {
    let render = RenderDesc {
        width: 1920,
        height: 1080,
        mode: ModeDesc::Fast,
        atoms_log2: 10,
        edl: false,
        bloom: false,
        hole_fill: false,
        progressive: false,
        ..RenderDesc::default()
    };
    let scene = single_asset_scene(
        proc_asset("octahedron"),
        simple_object("o", "a", 8),
        CameraDesc::default(),
        render,
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions {
            memory_budget_bytes: Some(85 << 20),
            ..ContextOptions::default()
        }),
        scene,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    let peak = eng.ctx().ledger.peak_bytes();
    assert!(
        peak <= 85 << 20,
        "1080p fast opaque peak VRAM {} MiB > 85 MiB",
        peak as f64 / (1024.0 * 1024.0)
    );
}

#[test]
fn t1_f8_02_kernel_resize_preserves_output_within_5ms() {
    let scene = single_asset_scene(
        proc_asset("sphere"),
        simple_object("s", "a", 10),
        CameraDesc::default(),
        test_render(320, 180, ModeDesc::Fast),
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    eng.render().unwrap();
    for (w, h) in [(640, 360), (1280, 720), (320, 180)] {
        let mut r = eng.scene().render.clone();
        r.width = w;
        r.height = h;
        let t0 = Instant::now();
        eng.set_render(r).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(ms <= 5.0, "resize to {w}x{h} took {ms:.2}ms > 5.0ms");
        eng.render().unwrap();
        assert_eq!(eng.read_pixels().unwrap().len(), (w * h * 4) as usize);
    }
}

#[test]
fn t1_f8_03_progressive_static_unpaused_converges_monotonically() {
    let mut render = test_render(160, 120, ModeDesc::Hq);
    render.progressive = true;
    render.tonemap = TonemapDesc::Identity;
    render.sample_budget = Some(4096);
    let scene = single_asset_scene(
        proc_asset("sphere?segments=24&rings=12"),
        ObjectDesc {
            script: Some("timeline { loop { await \"never\"; } }".into()),
            ..simple_object("s", "a", 14)
        },
        CameraDesc::default(),
        render,
    );
    let mut eng = settle_engine(
        gpu_ctx(ContextOptions::default()),
        scene,
        EngineOptions::default(),
    );
    let oracle_asset = Registry::with_defaults()
        .import_uri(
            "proc:sphere?segments=24&rings=12",
            &ImportOptions::default(),
        )
        .unwrap();
    eng.step(1.0 / 60.0).unwrap();
    eng.render().unwrap();
    let p1 = eval_against_oracle(&oracle_asset, glam::Mat4::IDENTITY, &eng, false).psnr_db;
    for _ in 1..16 {
        eng.step(1.0 / 60.0).unwrap();
        eng.render().unwrap();
    }
    let p16 = eval_against_oracle(&oracle_asset, glam::Mat4::IDENTITY, &eng, false).psnr_db;
    assert!(
        p16 > p1 + 1.5,
        "static unpaused progressive did not accumulate: p1={p1:.2} -> p16={p16:.2}"
    );
}

#[test]
fn t1_f8_05_profiler_disjoint_timestamps_and_bloom_border() {
    verify_profiler_and_bloom_border(1);
}
