//! Real-GPU Probe conformance tests for M3a (#24 owen_permute, #25 branchless q > 24 &
//! high-q leaf_uv / u_point < 1.0, and #31 PRIM_LINEAR_RGB9E5 vs legacy flags == 0).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::{GpuGlobals, GpuObject, GpuPrim, GLOBAL_PROGRESSIVE, NONE, PRIM_SURFEL};
use pck_core::atlas::Atlas;
use pck_core::hash::pcg3d;
use pck_core::isa;
use pck_core::math::{oct_encode, pack_prim_linear_flags, pack_rgb9e5, pack_rgba8};
use pck_core::reference::{eval_address, eval_ordinal_with, PointEval, RefObject};
use pck_core::testing::{build_atlas, grid_atlas};
use pck_gpu::probe::Probe;
use pck_gpu::records::{GpuPointEval, GpuProbeQuery, PROBE_ORDINAL};
use pck_gpu::{ContextOptions, GpuContext, SceneBuffers, ShaderComposer};

static CTX: std::sync::OnceLock<GpuContext> = std::sync::OnceLock::new();

fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("M3a GPU tests need a hardware GPU adapter: {e}"))
    })
}

fn near(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol * b.abs().max(1.0)
}

fn assert_point_match(g: &GpuPointEval, c: &PointEval, what: &str) {
    assert_eq!(g.leaf, c.leaf, "{what}: leaf");
    assert_eq!(g.j, c.j, "{what}: j");
    assert_eq!(g.ident_leaf, c.ident_leaf, "{what}: ident_leaf");
    assert_eq!(g.valid, 1, "{what}: valid");
    for (i, (&ga, &ca)) in g.pos.iter().zip(&c.pos).enumerate() {
        assert!(near(ga, ca, 1e-5), "{what}: pos[{i}] gpu={ga} cpu={ca}");
    }
    for (i, (&ga, &ca)) in g.normal.iter().zip(&c.normal).enumerate() {
        assert!(near(ga, ca, 1e-5), "{what}: normal[{i}] gpu={ga} cpu={ca}");
    }
    for (i, (&ga, &ca)) in g.color.iter().zip(&c.color).enumerate() {
        assert!(near(ga, ca, 1e-5), "{what}: color[{i}] gpu={ga} cpu={ca}");
    }
    let cseed = [c.seed.dir[0], c.seed.dir[1], c.seed.dir[2], c.seed.w];
    for (i, (&ga, &ca)) in g.seed.iter().zip(&cseed).enumerate() {
        assert!(near(ga, ca, 1e-5), "{what}: seed[{i}] gpu={ga} cpu={ca}");
    }
}

#[test]
fn gpu_probe_owen_permute_and_branchless_select_logical_parity() {
    let ctx = ctx();
    let atlas = grid_atlas(8, 1);
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let hd = scene.add_atlas(ctx, &atlas).unwrap();
    let base = scene.add_words(ctx, &[0]).unwrap();
    let words = vec![0u32; base as usize + 1];

    let qs_q = [10u32, 22, 25, 28, 31];
    let objs: Vec<GpuObject> = qs_q
        .iter()
        .enumerate()
        .map(|(idx, &q)| GpuObject {
            atlas_a: hd.as_abi(),
            atlas_b: hd.as_abi(),
            lod: [0, 8, 1, q],
            ids: [NONE, 100 + idx as u32, 0, 0],
            ..GpuObject::default()
        })
        .collect();
    scene.set_objects(ctx, &objs).unwrap();

    let probe = Probe::new(ctx, &scene, &ShaderComposer::new()).unwrap();
    for (frame, cap_seed) in [(0u32, 0u32), (17, 0xDEAD_BEEF), (513, 0x9E37_79B9)] {
        let mut globals = GpuGlobals::default();
        globals.counts[2] = frame;
        globals.counts[3] = GLOBAL_PROGRESSIVE;
        globals.caps[3] = cap_seed;
        scene.set_globals(ctx, &globals);

        let mut queries = Vec::new();
        for obj_i in 0..objs.len() as u32 {
            for k in [0u32, 1, 2, 3, 17, 255, 256, 4095, 1 << 20] {
                queries.push(GpuProbeQuery {
                    object: obj_i,
                    a: 0,
                    b: k,
                    flags: PROBE_ORDINAL,
                });
            }
        }
        let gpu = probe.run(ctx, &scene, &queries).unwrap();
        assert_eq!(gpu.len(), queries.len());
        for (g, qy) in gpu.iter().zip(&queries) {
            let ro = RefObject {
                object: &objs[qy.object as usize],
                atlas_a: &atlas,
                atlas_b: &atlas,
                words: &words,
            };
            let scramble = pcg3d([frame, qy.a ^ qy.object.wrapping_mul(0x9E37_79B9), cap_seed])[0];
            let cpu = eval_ordinal_with(&ro, qy.a, qy.b, scramble, false, false).unwrap();
            assert_point_match(
                g,
                &cpu,
                &format!(
                    "frame={frame} q={} k={}",
                    objs[qy.object as usize].lod[3], qy.b
                ),
            );
        }
    }
}

#[test]
fn gpu_probe_high_q_leaf_uv_and_u_point_below_one() {
    let ctx = ctx();
    let atlas = grid_atlas(2, 0);
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let hd = scene.add_atlas(ctx, &atlas).unwrap();

    let mov_op = isa::op_by_name("mov").unwrap();
    let mut prog = Vec::new();
    isa::encode(mov_op, 2, &[7], &[], &mut prog);
    let base = scene.add_words(ctx, &prog).unwrap();
    let mut words = vec![0u32; base as usize];
    words.extend_from_slice(&prog);

    let obj = GpuObject {
        atlas_a: hd.as_abi(),
        atlas_b: hd.as_abi(),
        lod: [0, 0, 1, 31],
        ids: [NONE, 33, base, prog.len() as u32],
        ..GpuObject::default()
    };
    scene.set_objects(ctx, &[obj]).unwrap();
    scene.set_globals(ctx, &GpuGlobals::default());

    let probe = Probe::new(ctx, &scene, &ShaderComposer::new()).unwrap();
    let js = [
        0u32,
        1,
        0x4000_0000,
        0x5555_5555,
        0x7FFF_FFFE,
        (1u32 << 31) - 1,
    ];
    let queries: Vec<GpuProbeQuery> = js
        .iter()
        .map(|&j| GpuProbeQuery {
            object: 0,
            a: 1,
            b: j,
            flags: 0,
        })
        .collect();
    let gpu = probe.run(ctx, &scene, &queries).unwrap();
    let ro = RefObject {
        object: &obj,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &words,
    };
    for (g, qy) in gpu.iter().zip(&queries) {
        let cpu = eval_address(&ro, qy.a, qy.b, None).unwrap();
        assert_point_match(g, &cpu, &format!("j={:#x}", qy.b));
        assert!(g.color[3] < 1.0, "GPU u_point reached 1.0 at j={:#x}", qy.b);
    }
}

#[test]
fn gpu_probe_prim_linear_rgb9e5_and_legacy_srgb8_parity() {
    let ctx = ctx();
    let n = oct_encode([0.0, 0.0, 1.0]);
    let linear_tri = GpuPrim {
        p0: [0.0, 0.0, 0.0],
        c0: pack_rgb9e5([0.5, 0.125, 2.0]),
        e1: [1.0, 0.0, 0.0],
        c1: pack_rgb9e5([0.25, 0.75, 0.0]),
        e2: [0.0, 1.0, 0.0],
        c2: pack_rgb9e5([0.0, 0.5, 1.0]),
        n0: n,
        n1: n,
        n2: n,
        flags: pack_prim_linear_flags([64, 128, 255]),
    };
    let linear_surfel = GpuPrim {
        p0: [2.0, 0.0, 0.0],
        c0: pack_rgb9e5([0.75, 0.25, 0.5]),
        e1: [0.5, 0.0, 0.0],
        c1: 0,
        e2: [0.0, 0.5, 0.0],
        c2: 0,
        n0: n,
        n1: n,
        n2: n,
        flags: pack_prim_linear_flags([192, 0, 0]),
    };
    let leg_c = pack_rgba8([188, 64, 11, 140]);
    let legacy_tri = GpuPrim {
        p0: [4.0, 0.0, 0.0],
        c0: leg_c,
        e1: [1.0, 0.0, 0.0],
        c1: leg_c,
        e2: [0.0, 1.0, 0.0],
        c2: leg_c,
        n0: n,
        n1: n,
        n2: n,
        flags: 0,
    };
    let atlas: Atlas = build_atlas(
        vec![linear_tri, linear_surfel, legacy_tri],
        &[
            vec![(0, 0.0, 1.0, 1.0)],
            vec![(1 | PRIM_SURFEL, 0.0, 1.0, 1.0)],
            vec![(2, 0.0, 1.0, 1.0)],
            vec![(0, 0.0, 1.0, 1.0)],
        ],
    );
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let hd = scene.add_atlas(ctx, &atlas).unwrap();
    let obj = GpuObject {
        atlas_a: hd.as_abi(),
        atlas_b: hd.as_abi(),
        lod: [0, 0, 1, 6],
        ids: [NONE, 17, 0, 0],
        ..GpuObject::default()
    };
    scene.set_objects(ctx, &[obj]).unwrap();
    scene.set_globals(ctx, &GpuGlobals::default());

    let probe = Probe::new(ctx, &scene, &ShaderComposer::new()).unwrap();
    let mut queries = Vec::new();
    for leaf in 0..3u32 {
        for j in 0..16u32 {
            queries.push(GpuProbeQuery {
                object: 0,
                a: leaf,
                b: j,
                flags: 0,
            });
        }
    }
    let gpu = probe.run(ctx, &scene, &queries).unwrap();
    let ro = RefObject {
        object: &obj,
        atlas_a: &atlas,
        atlas_b: &atlas,
        words: &[],
    };
    for (g, qy) in gpu.iter().zip(&queries) {
        let cpu = eval_address(&ro, qy.a, qy.b, None).unwrap();
        assert_point_match(g, &cpu, &format!("leaf={} j={}", qy.a, qy.b));
    }
}
