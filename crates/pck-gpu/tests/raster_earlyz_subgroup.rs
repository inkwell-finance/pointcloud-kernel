//! Regression tests for M4a Feature #32: naga subgroup validation, subgroup coalescing
//! parity, early-Z occlusion/ties, and the `program_len == 0` unscripted fast path.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "raster/rig.rs"]
mod rig;

use std::sync::OnceLock;

use glam::{Mat4, Vec3};
use pck_core::abi::{GpuObject, GpuWorkItem, NONE, OBJ_MORPHING, OBJ_UNLIT};
use pck_core::testing::build_atlas;
use pck_gpu::passes::raster::{Program, RasterPass, RasterVariant};
use pck_gpu::probe::Probe;
use pck_gpu::records::GpuProbeQuery;
use pck_gpu::targets::Targets;
use pck_gpu::work::WorkBuffers;
use pck_gpu::{ContextOptions, GpuContext, SceneBuffers, ShaderComposer};
use rig::*;

fn ctx_no_sg() -> &'static GpuContext {
    static C: OnceLock<GpuContext> = OnceLock::new();
    C.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions {
            force_no_subgroups: true,
            ..ContextOptions::default()
        })
        .unwrap_or_else(|e| panic!("GPU adapter required: {e}"))
    })
}

fn ctx_no64_no_sg() -> &'static GpuContext {
    static C: OnceLock<GpuContext> = OnceLock::new();
    C.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions {
            force_no_int64: true,
            force_no_subgroups: true,
            ..ContextOptions::default()
        })
        .unwrap_or_else(|e| panic!("GPU adapter required: {e}"))
    })
}

fn validate_wgsl(source: &str, caps: naga::valid::Capabilities, label: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{label}: WGSL parse failed:\n{}", e.emit_to_string(source)));
    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: naga validation failed: {e:?}"));
}

#[test]
fn naga_validates_all_raster_variants_with_and_without_subgroups() {
    use naga::valid::Capabilities;
    for (subgroups, int64, define) in [
        (false, true, "FAST_U64"),
        (true, true, "FAST_U64_SG"),
        (false, true, "FAST_DEPTH"),
        (true, true, "FAST_DEPTH"),
        (false, false, "FAST_DEPTH"),
        (true, false, "FAST_DEPTH"),
        (false, false, "FAST_COLOR"),
        (true, false, "FAST_COLOR"),
        (false, true, "FAST_COLOR_64"),
        (true, true, "FAST_COLOR_64_SG"),
        (false, true, "HQ_DEPTH"),
        (true, true, "HQ_DEPTH"),
        (false, false, "HQ_COLOR"),
        (true, false, "HQ_COLOR"),
        (false, false, "ADDITIVE"),
        (true, false, "ADDITIVE"),
        (false, false, "CAPTURE"),
        (true, false, "CAPTURE"),
        (false, true, "PICK_FAST"),
        (true, true, "PICK_FAST"),
        (false, false, "PICK_HQ"),
        (true, false, "PICK_HQ"),
    ] {
        let mut composer = ShaderComposer::new();
        WorkBuffers::register_modules(&mut composer);
        composer.add_module("targets", include_str!("../src/shaders/targets.wgsl"));
        composer.add_module("raster", include_str!("../src/shaders/raster.wgsl"));
        if int64 {
            composer.define("INT64");
        }
        if subgroups {
            composer.define("SUBGROUPS");
        }
        if define == "CAPTURE" {
            composer.define("NO_TARGETS");
        } else if define == "PICK_FAST" || define == "PICK_HQ" {
            composer.define("PICK");
            composer.define("NO_TARGETS");
            composer.define(if int64 { "PICK_INT64" } else { "PICK_U32" });
        }
        composer.define(define);
        let src = composer.compose("raster").unwrap();
        let mut caps = Capabilities::empty();
        if int64 {
            caps |= Capabilities::SHADER_INT64 | Capabilities::SHADER_INT64_ATOMIC_MIN_MAX;
        }
        if subgroups {
            caps |= Capabilities::SUBGROUP;
        }
        validate_wgsl(&src, caps, &format!("sg={subgroups} i64={int64} {define}"));
    }
}

fn setup_parity_scene(rig: &mut Rig, kind: u32) {
    let (pa, pb) = (rig.const_program(COL_A), rig.const_program(COL_B));
    let objs = match kind {
        // Overlapping layers + exact depth tie.
        0 => vec![
            rig.object(pa, OBJ_UNLIT, [0.0, 0.0, 0.0]),
            rig.object(pb, OBJ_UNLIT, [-0.6, -0.6, 1.0]),
            rig.object(pb, OBJ_UNLIT, [0.0, 0.0, 0.0]),
        ],
        // High-contention sub-pixel overlap (all samples land in pixel (128, 128)).
        1 => {
            let tiny = |z: f32| {
                (Mat4::from_translation(Vec3::new(0.001, -0.0015, z))
                    * Mat4::from_scale(Vec3::splat(0.0005)))
                .to_cols_array_2d()
            };
            let mut a = rig.object(pa, OBJ_UNLIT, [0.0; 3]);
            a.model_a = tiny(0.0);
            let mut b = rig.object(pb, OBJ_UNLIT, [0.0; 3]);
            b.model_a = tiny(0.0);
            let mut c = rig.object(pa, OBJ_UNLIT, [0.0; 3]);
            c.model_a = tiny(0.5);
            vec![a, b, c]
        }
        // Wide quad covering > 8 pixels per subgroup with lighting.
        _ => {
            let mut big = rig.object(pa, 0, [-1.0, -1.0, 0.5]);
            big.model_a = (Mat4::from_translation(Vec3::new(-1.0, -1.0, 0.5))
                * Mat4::from_scale(Vec3::splat(2.0)))
            .to_cols_array_2d();
            big.norm_a = pck_core::math::normal_matrix_3x4(&Mat4::from_cols_array_2d(&big.model_a));
            vec![big]
        }
    };
    let idx: Vec<u32> = (0..objs.len() as u32).collect();
    rig.set_scene(objs, [0.3, 0.4, 0.85, 0.2], 0.02);
    rig.set_items(&full_items(&idx, M_DENSE));
}

#[test]
fn subgroup_coalescing_matches_non_subgroup_bitwise() {
    let sg = ctx();
    let nosg = ctx_no_sg();
    assert!(!nosg.caps.subgroups);

    for kind in [0u32, 1, 2] {
        if sg.caps.int64_atomics {
            let mut r_sg = Rig::new(sg);
            let mut r_no = Rig::new(nosg);
            setup_parity_scene(&mut r_sg, kind);
            setup_parity_scene(&mut r_no, kind);

            r_sg.run(&[(RasterVariant::FastU64, Program::Vm)]);
            r_no.run(&[(RasterVariant::FastU64, Program::Vm)]);
            assert_eq!(r_sg.vis_bytes(), r_no.vis_bytes(), "FastU64 kind={kind}");

            let fd_fc = [
                (RasterVariant::FastDepth, Program::Vm),
                (RasterVariant::FastColor, Program::Vm),
            ];
            r_sg.run(&fd_fc);
            r_no.run(&fd_fc);
            assert_eq!(
                r_sg.vis_bytes(),
                r_no.vis_bytes(),
                "FastDepth+Color64 kind={kind}"
            );

            let hq = [
                (RasterVariant::HqDepth, Program::Vm),
                (RasterVariant::HqColor, Program::Vm),
            ];
            r_sg.run(&hq);
            r_no.run(&hq);
            assert_eq!(r_sg.vis_bytes(), r_no.vis_bytes(), "HqDepth kind={kind}");
            assert_eq!(r_sg.acc(), r_no.acc(), "HqColor kind={kind}");
        }

        // Portable 32-bit path (FastDepth + FastColor into acc).
        let mut p_sg = Rig::new(ctx_no64());
        let mut p_no = Rig::new(ctx_no64_no_sg());
        setup_parity_scene(&mut p_sg, kind);
        setup_parity_scene(&mut p_no, kind);
        let fd_fc = [
            (RasterVariant::FastDepth, Program::Vm),
            (RasterVariant::FastColor, Program::Vm),
        ];
        p_sg.run(&fd_fc);
        p_no.run(&fd_fc);
        assert_eq!(
            p_sg.vis_bytes(),
            p_no.vis_bytes(),
            "Portable FastDepth kind={kind}"
        );
        assert_eq!(p_sg.acc(), p_no.acc(), "Portable FastColor kind={kind}");
    }
}

#[test]
fn early_z_prevents_occluded_overwrites_and_preserves_ties() {
    for c in [ctx(), ctx_no64()] {
        let mut rig = Rig::new(c);
        let (pa, pb) = (rig.const_program(COL_A), rig.const_program(COL_B));
        let objs = vec![
            rig.object(pb, OBJ_UNLIT, [-0.6, -0.6, 1.0]), // front (d=2)
            rig.object(pa, OBJ_UNLIT, [0.0, 0.0, 0.0]),   // back (d=3)
            rig.object(pb, OBJ_UNLIT, [0.0, 0.0, 0.0]), // tie with back: RGB9E5(COL_A) > RGB9E5(COL_B)
        ];
        let layers = vec![
            (
                rig.rect([-0.6, -0.6, 1.0]),
                2.0,
                [COL_B[0], COL_B[1], COL_B[2]],
            ),
            (
                rig.rect([0.0, 0.0, 0.0]),
                3.0,
                [COL_A[0], COL_A[1], COL_A[2]],
            ),
        ];
        rig.set_scene(objs, [0.0, 0.0, 1.0, 0.2], 0.01);
        rig.set_items(&full_items(&[0, 1, 2], M_DENSE));
        for seq in rig.fast_sequences() {
            rig.run(&seq);
            assert!(rig.check_fast(&layers, &format!("early_z {seq:?}")) > 500);
        }
    }
}

#[test]
fn unscripted_fast_path_matches_halt_script_bitwise() {
    let mut rig_u = Rig::new(ctx());
    let mut rig_h = Rig::new(ctx());
    let mut halt_words = Vec::new();
    pck_core::isa::encode(op("halt"), 0, &[], &[], &mut halt_words);
    let base = rig_h.add_words(&halt_words);
    let halt_prog = (base, halt_words.len() as u32, NONE);
    let unscripted_prog = (0u32, 0u32, NONE);

    for flags in [0u32, OBJ_MORPHING] {
        let mut obj_u = rig_u.object(unscripted_prog, flags, [-0.2, -0.2, 0.0]);
        obj_u.shade[2] = 2.0;
        let mut obj_h = rig_h.object(halt_prog, flags, [-0.2, -0.2, 0.0]);
        obj_h.shade[2] = 2.0;
        rig_u.set_scene(vec![obj_u], [0.2, 0.3, 0.9, 0.2], 0.01);
        rig_h.set_scene(vec![obj_h], [0.2, 0.3, 0.9, 0.2], 0.01);
        rig_u.set_items(&full_items(&[0], M_FULL));
        rig_h.set_items(&full_items(&[0], M_FULL));

        for seq in rig_u.fast_sequences() {
            rig_u.run(&seq);
            rig_h.run(&seq);
            assert_eq!(
                rig_u.vis_bytes(),
                rig_h.vis_bytes(),
                "flags={flags} seq={seq:?}"
            );
        }
        let (vu, mut ru) = capture_run(&rig_u);
        let (vh, mut rh) = capture_run(&rig_h);
        assert_eq!(vu, vh);
        ru.sort_by_key(|r| (r.object, r.leaf, r.j));
        rh.sort_by_key(|r| (r.object, r.leaf, r.j));
        assert_eq!(ru, rh);
    }

    // Empty leaf + unscripted fast path must return invalid without touching buffers.
    let empty_atlas = build_atlas(Vec::new(), &[vec![]]);
    let mut scene = SceneBuffers::new(ctx()).unwrap();
    let h_empty = scene.add_atlas(ctx(), &empty_atlas).unwrap();
    let work = WorkBuffers::new(ctx(), 64, 64).unwrap();
    let targets = Targets::new(ctx(), 64, 64).unwrap();
    let mut composer = ShaderComposer::new();
    WorkBuffers::register_modules(&mut composer);
    targets.register_modules(&mut composer);
    let raster = RasterPass::new(ctx(), &composer, &scene, &work, &targets, 64).unwrap();
    let mut empty_obj = GpuObject {
        atlas_a: h_empty.as_abi(),
        atlas_b: h_empty.as_abi(),
        lod: [0, 0, 1, 2],
        ids: [NONE, 1, 0, 0],
        ..GpuObject::default()
    };
    empty_obj.mode[2] = OBJ_UNLIT;
    scene.set_objects(ctx(), &[empty_obj]).unwrap();
    let items = [GpuWorkItem {
        object: 0,
        node: 0,
        tile: 0,
        m: 16,
    }];
    ctx()
        .queue
        .write_buffer(work.items_buffer(), 0, bytemuck::cast_slice(&items));
    let mut counters = vec![0u32; pck_core::abi::COUNTER_WORDS as usize];
    counters[pck_core::abi::COUNTER_GROUP_COUNT as usize] = 1;
    ctx()
        .queue
        .write_buffer(work.counters_buffer(), 0, bytemuck::cast_slice(&counters));
    ctx().queue.write_buffer(
        work.indirect_buffer(),
        0,
        bytemuck::cast_slice(&[1u32, 1, 1]),
    );
    let mut enc = ctx()
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    targets.clear(&mut enc, false);
    raster.clear_capture(&mut enc);
    raster
        .encode(
            &mut enc,
            RasterVariant::Capture,
            Program::Vm,
            0,
            &scene,
            &work,
            &targets,
        )
        .unwrap();
    ctx().queue.submit(Some(enc.finish()));
    assert_eq!(work.read_stats(ctx()).unwrap().valid, 0);

    // Probe empty leaf and cardinal normals under program_len == 0 vs halt script.
    let probe = Probe::new(ctx(), &scene, &ShaderComposer::new()).unwrap();
    let res = probe
        .run(
            ctx(),
            &scene,
            &[GpuProbeQuery {
                object: 0,
                a: 0,
                b: 0,
                flags: 0,
            }],
        )
        .unwrap();
    assert_eq!(res[0].valid, 0);

    for axis in [[1.0f32, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]] {
        let mut prim = pck_core::testing::tri_prim(
            [0.0; 3],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            pck_core::testing::rgb_colors(),
        );
        let enc_n = pck_core::math::oct_encode(axis);
        prim.n0 = enc_n;
        prim.n1 = enc_n;
        prim.n2 = enc_n;
        let card_atlas = build_atlas(vec![prim], &[vec![(0, 0.0, 1.0, 1.0)]]);
        let mut s2 = SceneBuffers::new(ctx()).unwrap();
        let hc = s2.add_atlas(ctx(), &card_atlas).unwrap();
        let wbase = s2.add_words(ctx(), &halt_words).unwrap();
        let obj0 = GpuObject {
            atlas_a: hc.as_abi(),
            atlas_b: hc.as_abi(),
            lod: [0, 0, 1, 2],
            ids: [NONE, 1, 0, 0],
            ..GpuObject::default()
        };
        let obj1 = GpuObject {
            ids: [NONE, 1, wbase, halt_words.len() as u32],
            ..obj0
        };
        s2.set_objects(ctx(), &[obj0, obj1]).unwrap();
        s2.set_globals(ctx(), &pck_core::abi::GpuGlobals::default());
        let p2 = Probe::new(ctx(), &s2, &ShaderComposer::new()).unwrap();
        let out = p2
            .run(
                ctx(),
                &s2,
                &[
                    GpuProbeQuery {
                        object: 0,
                        a: 0,
                        b: 0,
                        flags: 0,
                    },
                    GpuProbeQuery {
                        object: 1,
                        a: 0,
                        b: 0,
                        flags: 0,
                    },
                ],
            )
            .unwrap();
        assert_eq!(out[0].normal, axis);
        assert_eq!(out[0].normal, out[1].normal);
    }
}
