//! Real-GPU tests of the opaque raster variants: capture against the CPU reference, FAST and HQ
//! resolve inputs, occlusion, lighting and the specialized (JIT) pipelines.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "raster/rig.rs"]
mod rig;

use std::collections::HashSet;

use pck_core::abi::{GpuWorkItem, OBJ_TWO_SIDED, OBJ_UNLIT};
use pck_core::isa;
use pck_core::reference::eval_address;
use pck_gpu::passes::raster::{Program, RasterVariant};
use pck_gpu::GpuError;
use rig::*;

#[test]
fn capture_matches_the_cpu_reference() {
    let mut rig = Rig::new(ctx());
    let prog = rig.const_program(COL_A);
    let obj = rig.object(prog, OBJ_UNLIT, [0.0; 3]);
    rig.set_scene(vec![obj], [0.0, 0.0, 1.0, 0.2], 0.0);
    rig.set_items(&full_items(&[0], M_FULL));
    let (valid, recs) = capture_run(&rig);
    let expected = 64 * M_FULL;
    assert_eq!(
        valid, expected,
        "every sample of a fully visible object is valid"
    );
    assert_eq!(recs.len(), expected as usize);
    let ro = rig.cpu_ref(0);
    let mut seen = HashSet::new();
    for r in &recs {
        assert!(
            seen.insert((r.object, r.leaf, r.j)),
            "duplicate sample {r:?}"
        );
        assert_eq!(r.object, 0);
        let p = eval_address(&ro, r.leaf, r.j, None).unwrap();
        let (fx, fy, d) = project(&rig.vp, p.pos);
        assert!(r.pix < W * H, "{r:?}");
        assert!(pixel_matches(r.pix, fx, fy), "{r:?} cpu ({fx}, {fy})");
        let gd = f32::from_bits(r.depth_bits);
        assert!(within_ulps(gd, d, 2), "{r:?} depth gpu {gd} cpu {d}");
    }
}

#[test]
fn capture_rejects_outside_viewport_and_behind_the_near_plane() {
    let mut rig = Rig::new(ctx());
    let prog = rig.const_program(COL_A);
    let half_out = rig.object(prog, OBJ_UNLIT, [0.8, 0.0, 0.0]);
    rig.set_scene(vec![half_out], [0.0, 0.0, 1.0, 0.2], 0.0);
    rig.set_items(&full_items(&[0], M_FULL));
    let in_view = cpu_in_view(&rig, M_FULL);
    let issued = (64 * M_FULL) as usize;
    assert!(
        in_view > issued / 10 && in_view < issued,
        "cpu in view {in_view}"
    );
    let (valid, recs) = capture_run(&rig);
    assert!(
        (valid as usize).abs_diff(in_view) <= 2,
        "gpu {valid} valid, cpu {in_view} in view"
    );
    assert_eq!(recs.len(), valid as usize);
    assert!(recs.iter().all(|r| r.pix < W * H));

    let behind = rig.object(prog, OBJ_UNLIT, [0.0, 0.0, 3.5]);
    rig.set_scene(vec![behind], [0.0, 0.0, 1.0, 0.2], 0.0);
    let (valid, recs) = capture_run(&rig);
    assert_eq!(valid, 0, "nothing behind the camera is valid");
    assert!(recs.is_empty());
}

#[test]
fn partial_items_stop_at_m() {
    let mut rig = Rig::new(ctx());
    let prog = rig.const_program(COL_A);
    let obj = rig.object(prog, OBJ_UNLIT, [0.0; 3]);
    rig.set_scene(vec![obj], [0.0, 0.0, 1.0, 0.2], 0.0);
    let item = |node, tile, m| GpuWorkItem {
        object: 0,
        node,
        tile,
        m,
    };
    rig.set_items(&[item(0, 0, 100)]);
    let (valid, recs) = capture_run(&rig);
    assert_eq!((valid, recs.len()), (100, 100));
    rig.set_items(&[item(0, 0, 100), item(1, 0, 50)]);
    let (valid, recs) = capture_run(&rig);
    assert_eq!(
        (valid, recs.len()),
        (150, 150),
        "100 ordinals of node 0 and 50 of node 1"
    );
    let unique: HashSet<_> = recs.iter().map(|r| (r.leaf, r.j)).collect();
    assert_eq!(unique.len(), 150);
}

#[test]
fn fast_single_surface_has_depth_and_colour() {
    let mut rig = Rig::new(ctx());
    let prog = rig.const_program(COL_A);
    let obj = rig.object(prog, OBJ_UNLIT, [0.0; 3]);
    rig.set_scene(vec![obj], [0.0, 0.0, 1.0, 0.2], 0.0);
    rig.set_items(&full_items(&[0], M_DENSE));
    let layers = vec![(rig.rect([0.0; 3]), 3.0, [COL_A[0], COL_A[1], COL_A[2]])];
    for seq in rig.fast_sequences() {
        rig.run(&seq);
        let checked = rig.check_fast(&layers, &format!("{seq:?}"));
        assert!(checked > 55_000, "only {checked} pixels were checked");
    }
}

#[test]
fn fast_nearer_surface_wins_everywhere_it_overlaps() {
    let mut rig = Rig::new(ctx());
    let layers = rig.two_layers([0.0, 0.0, 1.0, 0.2]);
    for seq in rig.fast_sequences() {
        rig.run(&seq);
        let checked = rig.check_fast(&layers, &format!("{seq:?}"));
        assert!(checked > 40_000, "only {checked} pixels were checked");
    }
}

#[test]
fn portable_fast_equals_fast_u64() {
    assert!(
        ctx().caps.int64_atomics,
        "this test needs 64-bit atomics on the default context"
    );
    let mut wide = Rig::new(ctx());
    let mut portable = Rig::new(ctx_no64());
    assert!(!portable.raster.variants().contains(&RasterVariant::FastU64));
    let layers = wide.two_layers([0.0, 0.0, 1.0, 0.2]);
    let layers_p = portable.two_layers([0.0, 0.0, 1.0, 0.2]);
    assert_eq!(layers.len(), layers_p.len());
    wide.run(&[(RasterVariant::FastU64, Program::Vm)]);
    portable.run(&[
        (RasterVariant::FastDepth, Program::Vm),
        (RasterVariant::FastColor, Program::Vm),
    ]);
    let (inv_a, inv_b) = (
        wide.targets.read_inv(wide.ctx).unwrap(),
        portable.targets.read_inv(portable.ctx).unwrap(),
    );
    assert_eq!(inv_a, inv_b, "depth keys");
    assert!(inv_a.iter().filter(|&&v| v != 0).count() > 20_000);
    let (pay_a, pay_b) = (
        wide.targets.read_payload(wide.ctx).unwrap(),
        portable.targets.read_payload(portable.ctx).unwrap(),
    );
    for (i, (a, b)) in pay_a.iter().zip(&pay_b).enumerate() {
        let (ca, cb) = (unpack(*a), unpack(*b));
        let close = ca.iter().zip(&cb).all(|(p, q)| p.abs_diff(*q) <= 1);
        assert!(
            close && (a >> 24) == (b >> 24),
            "pixel {i}: {ca:?} vs {cb:?}"
        );
    }
    let err = portable
        .raster
        .encode(
            &mut portable
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default()),
            RasterVariant::FastU64,
            Program::Vm,
            0,
            &portable.scene,
            &portable.work,
            &portable.targets,
        )
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidInput(_)), "{err}");
}

/// Reads the HQ accumulators and checks them against `layers`; returns decided pixel count.
fn check_hq(rig: &Rig, layers: &[Layer], tol: f32, what: &str) -> usize {
    let inv = rig.targets.read_inv(rig.ctx).unwrap();
    let acc = rig.acc();
    let mut checked = 0;
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize;
            let (r, g, b, n, ds) = (
                acc[5 * i],
                acc[5 * i + 1],
                acc[5 * i + 2],
                acc[5 * i + 3],
                acc[5 * i + 4],
            );
            match expectation(layers, x, y) {
                Expect::Skip => {}
                Expect::Empty => {
                    assert_eq!((inv[i], n), (0, 0), "{what}: pixel ({x},{y})");
                    checked += 1;
                }
                Expect::Layer(d, c) => {
                    let got = depth_of(inv[i]);
                    assert!(
                        (got - d).abs() <= 1e-4,
                        "{what}: depth at ({x},{y}) is {got} (inv {:#010x}), expected {d}",
                        inv[i]
                    );
                    assert!(n > 0, "{what}: no samples at ({x},{y})");
                    for (sum, want) in [r, g, b].into_iter().zip(c) {
                        let mean = sum as f32 / n as f32 / 65535.0;
                        assert!(
                            (mean - want).abs() <= 2.0 / 65535.0,
                            "{what}: mean {mean} want {want} at ({x},{y})"
                        );
                    }
                    let mean_depth = ds as f32 / n as f32 / 65_535.0 * tol;
                    assert!(
                        mean_depth <= tol,
                        "{what}: depth spread {mean_depth} at ({x},{y})"
                    );
                    checked += 1;
                }
            }
        }
    }
    checked
}

const HQ: [(RasterVariant, Program); 2] = [
    (RasterVariant::HqDepth, Program::Vm),
    (RasterVariant::HqColor, Program::Vm),
];

#[test]
fn hq_accumulates_the_front_surface_only() {
    let mut rig = Rig::new(ctx());
    let layers = rig.two_layers([0.0, 0.0, 1.0, 0.2]);
    rig.run(&HQ);
    let checked = check_hq(&rig, &layers, 0.01, "hq two layers");
    assert!(checked > 40_000, "only {checked} pixels were checked");
}

#[test]
fn hq_tolerance_gates_surfaces_behind_the_front() {
    let mut rig = Rig::new(ctx());
    let (pf, pb) = (rig.const_program(COL_A), rig.const_program(COL_B));
    let front = [0.0, 0.0, 1.0]; // view depth 2.0
    let back = [0.0, 0.0, 0.9]; // view depth 2.1, 5% behind
    let objs = vec![
        rig.object(pf, OBJ_UNLIT, front),
        rig.object(pb, OBJ_UNLIT, back),
    ];
    rig.set_items(&full_items(&[0, 1], M_DENSE));
    // The back square projects inside the front square, sharing the origin corner.
    let inner = rig.rect(back);
    let mut covered_counts = Vec::new();
    for tol in [0.01f32, 0.1] {
        rig.set_scene(objs.clone(), [0.0, 0.0, 1.0, 0.2], tol);
        rig.run(&HQ);
        let acc = rig.acc();
        let mut total = 0u64;
        let mut cells = 0;
        for y in 0..H {
            for x in 0..W {
                if !inner.covers(x, y, 2.0) {
                    continue;
                }
                let i = (y * W + x) as usize;
                let (n, mean) = (
                    acc[5 * i + 3],
                    acc[5 * i] as f32 / acc[5 * i + 3].max(1) as f32 / 65535.0,
                );
                assert!(n > 0, "front samples at ({x},{y}) for tol {tol}");
                total += u64::from(n);
                cells += 1;
                if tol == 0.01 {
                    assert!(
                        (mean - COL_A[0]).abs() <= 2.0 / 65535.0,
                        "a surface 5% behind leaked into ({x},{y}): mean red {mean}"
                    );
                }
            }
        }
        assert!(cells > 5_000);
        covered_counts.push(total);
    }
    assert!(
        covered_counts[1] > covered_counts[0],
        "tolerance 0.1 must admit the back surface: {covered_counts:?}"
    );
}

#[test]
fn lighting_follows_normal_light_and_two_sided_flag() {
    let mut rig = Rig::new(ctx());
    let prog = rig.const_program(COL_A);
    let amb = 0.3;
    let cases: [(u32, [f32; 3], f32); 5] = [
        (0, [0.0, 0.0, 1.0], 1.0),
        (0, [1.0, 0.0, 0.0], amb),
        (0, [0.6, 0.0, 0.8], amb + (1.0 - amb) * 0.8),
        (0, [0.0, 0.0, -1.0], amb),
        (OBJ_TWO_SIDED, [0.0, 0.0, -1.0], 1.0),
    ];
    for (flags, l, factor) in cases {
        let obj = rig.object(prog, flags, [0.0; 3]);
        rig.set_scene(vec![obj], [l[0], l[1], l[2], amb], 0.0);
        rig.set_items(&full_items(&[0], M_DENSE));
        let lit = [COL_A[0] * factor, COL_A[1] * factor, COL_A[2] * factor];
        let layers = vec![(rig.rect([0.0; 3]), 3.0, lit)];
        for seq in rig.fast_sequences() {
            rig.run(&seq);
            let checked = rig.check_fast(&layers, &format!("flags {flags} light {l:?} {seq:?}"));
            assert!(checked > 55_000);
        }
    }
}

#[test]
fn jit_pipeline_is_bitwise_equal_to_the_vm() {
    let mut rig = Rig::new(ctx());
    let mut prog = Vec::new();
    isa::encode(op("const4"), 16, &[], &COL_A.map(f32::to_bits), &mut prog);
    isa::encode(op("const4"), 17, &[], &COL_B.map(f32::to_bits), &mut prog);
    isa::encode(op("const1"), 18, &[], &[0.25f32.to_bits()], &mut prog);
    isa::encode(op("mix"), 2, &[16, 17, 18], &[], &mut prog);
    let mut regs = [[0.0f32; 4]; 32];
    isa::exec(&prog, &mut regs, &[]).unwrap();
    let mixed = regs[2];
    let (shape, pool) = isa::split_constants(&prog).unwrap();
    let hash = isa::shape_hash(&prog);
    let words: Vec<u32> = shape.iter().chain(&pool).copied().collect();
    let base = rig.add_words(&words);
    let prog_ref = (base, shape.len() as u32, base + shape.len() as u32);
    let obj = rig.object(prog_ref, OBJ_UNLIT, [0.0; 3]);
    rig.set_scene(vec![obj], [0.0, 0.0, 1.0, 0.2], 0.0);
    rig.set_items(&full_items(&[0], M_DENSE));
    let layers = vec![(rig.rect([0.0; 3]), 3.0, [mixed[0], mixed[1], mixed[2]])];

    assert!(!rig.raster.has_program(hash));
    let mut vm_runs = Vec::new();
    for seq in rig.fast_sequences() {
        rig.run(&seq);
        assert!(rig.check_fast(&layers, "vm mix") > 55_000);
        vm_runs.push((rig.vis_bytes(), rig.acc()));
    }
    rig.raster
        .add_program(hash, &isa::wgsl_jit(&shape).unwrap())
        .unwrap();
    assert!(rig.raster.has_program(hash));
    for (seq, vm) in rig.fast_sequences().into_iter().zip(&vm_runs) {
        let jit_seq: Vec<_> = seq.iter().map(|&(v, _)| (v, Program::Jit(hash))).collect();
        rig.run(&jit_seq);
        assert!(rig.check_fast(&layers, "jit mix") > 55_000);
        assert!(
            rig.vis_bytes() == vm.0,
            "vis differs from the VM for {seq:?}"
        );
        assert!(rig.acc() == vm.1, "acc differs from the VM for {seq:?}");
    }

    let mut enc = rig
        .ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let err = rig
        .raster
        .encode(
            &mut enc,
            RasterVariant::FastDepth,
            Program::Jit(hash ^ 1),
            0,
            &rig.scene,
            &rig.work,
            &rig.targets,
        )
        .unwrap_err();
    assert!(matches!(err, GpuError::InvalidInput(_)), "{err}");
}

#[test]
fn projection_puts_positive_y_in_the_upper_half() {
    let rig = Rig::new(ctx());
    let (_, proj) = camera();
    assert!(proj.y_axis.y > 0.0, "focal length must be positive");
    let (_, up_y, _) = project(&rig.vp, [0.0, 0.5, 0.0]);
    let (_, down_y, _) = project(&rig.vp, [0.0, -0.5, 0.0]);
    assert!(
        up_y < H as f32 / 2.0 && down_y > H as f32 / 2.0,
        "+Y at {up_y}, -Y at {down_y}"
    );
}

#[test]
fn far_plane_discards_samples_beyond_far() {
    let mut rig = Rig::new(ctx());
    let prog = rig.const_program(COL_A);
    let beyond_far = rig.object(prog, OBJ_UNLIT, [0.0, 0.0, -150.0]);
    rig.set_scene(vec![beyond_far], [0.0, 0.0, 1.0, 0.2], 0.0);
    rig.set_items(&full_items(&[0], M_FULL));
    let (valid, recs) = capture_run(&rig);
    assert_eq!(valid, 0, "samples beyond far plane must be clipped");
    assert!(recs.is_empty());
    for seq in rig.fast_sequences() {
        rig.run(&seq);
        let inv = rig.targets.read_inv(rig.ctx).unwrap();
        assert!(inv.iter().all(|&v| v == 0));
    }
}

#[test]
fn orthographic_projection_resolves_distinct_view_depths() {
    use pck_core::abi::GpuGlobals;
    let mut rig = Rig::new(ctx());
    let (pa, pb) = (rig.const_program(COL_A), rig.const_program(COL_B));
    let objs = vec![
        rig.object(pa, OBJ_UNLIT, [0.0, 0.0, 0.0]),
        rig.object(pb, OBJ_UNLIT, [-0.4, -0.4, 1.0]),
    ];
    let (view, _) = camera();
    let proj = glam::camera::rh::proj::directx::orthographic(-2.0, 2.0, -2.0, 2.0, 0.1, 100.0);
    let vp = proj * view;
    let g = GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: vp.to_cols_array_2d(),
        cam_pos: [0.0, 0.0, 3.0, 0.0],
        viewport: [W as f32, H as f32, H as f32 * 0.25, 0.1],
        light: [0.0, 0.0, 1.0, 0.2],
        density: [0.0, 0.0, 0.01, 0.0],
        counts: [objs.len() as u32, 0, 0, 0],
        budget: [
            rig.work.instance_capacity(),
            rig.work.block_capacity(),
            CAPTURE_CAP,
            0,
        ],
        ..GpuGlobals::default()
    };
    rig.scene.set_objects(rig.ctx, &objs).unwrap();
    rig.scene.set_globals(rig.ctx, &g);
    rig.objs = objs;
    rig.set_items(&full_items(&[0, 1], M_DENSE));

    rig.run(&[
        (RasterVariant::FastDepth, Program::Vm),
        (RasterVariant::FastColor, Program::Vm),
    ]);
    let inv = rig.targets.read_inv(rig.ctx).unwrap();
    let pay = rig.targets.read_payload(rig.ctx).unwrap();
    // Centre of plane B ([-0.4, -0.4, 1.0] -> x in [-0.4, 0.6], y in [-0.4, 0.6]) overlaps
    // plane A ([0,0,0] -> [0..1, 0..1]) in [0..0.6, 0..0.6], where plane B at depth 2.0 wins.
    let overlap = (128 * W + 128) as usize;
    assert_ne!(inv[overlap], 0);
    assert!((depth_of(inv[overlap]) - 2.0).abs() < 1e-4);
    assert_eq!(unpack(pay[overlap]), srgb8([COL_B[0], COL_B[1], COL_B[2]]));
    // Non-overlapping corner of plane A (0.8, 0.8, 0.0) has distinct depth 3.0.
    let back_only = (102 * W + 179) as usize;
    assert!((depth_of(inv[back_only]) - 3.0).abs() < 1e-4);
    assert_eq!(
        unpack(pay[back_only]),
        srgb8([COL_A[0], COL_A[1], COL_A[2]])
    );
}

#[test]
fn fast_color_tie_breaking_is_deterministic_without_int64() {
    let mut portable = Rig::new(ctx_no64());
    let (pa, pb) = (portable.const_program(COL_A), portable.const_program(COL_B));
    let objs = vec![
        portable.object(pa, OBJ_UNLIT, [0.0, 0.0, 0.0]),
        portable.object(pb, OBJ_UNLIT, [0.0, 0.0, 0.0]),
    ];
    portable.set_scene(objs, [0.0, 0.0, 1.0, 0.2], 0.0);
    portable.set_items(&full_items(&[0, 1], M_DENSE));

    let seq = [
        (RasterVariant::FastDepth, Program::Vm),
        (RasterVariant::FastColor, Program::Vm),
    ];
    portable.run(&seq);
    let first = portable.targets.read_payload(portable.ctx).unwrap();
    for run_idx in 1..5 {
        portable.run(&seq);
        let next = portable.targets.read_payload(portable.ctx).unwrap();
        assert_eq!(
            next, first,
            "FastColor raced on depth ties at run {run_idx}"
        );
    }
    if ctx().caps.int64_atomics {
        let mut wide = Rig::new(ctx());
        let (wa, wb) = (wide.const_program(COL_A), wide.const_program(COL_B));
        let wobjs = vec![
            wide.object(wa, OBJ_UNLIT, [0.0, 0.0, 0.0]),
            wide.object(wb, OBJ_UNLIT, [0.0, 0.0, 0.0]),
        ];
        wide.set_scene(wobjs, [0.0, 0.0, 1.0, 0.2], 0.0);
        wide.set_items(&full_items(&[0, 1], M_DENSE));
        wide.run(&[(RasterVariant::FastU64, Program::Vm)]);
        let wide_pay = wide.targets.read_payload(wide.ctx).unwrap();
        assert_eq!(first, wide_pay, "FastColor must match FastU64 atomicMax");
    }
}

#[test]
fn hq_color_caps_sample_count_and_does_not_wrap() {
    use glam::{Mat4, Vec3};
    let mut rig = Rig::new(ctx());
    let white = rig.const_program([1.0, 1.0, 1.0, 1.0]);
    let mut obj = rig.object(white, OBJ_UNLIT, [0.0, 0.0, 0.0]);
    obj.model_a = (Mat4::from_translation(Vec3::new(0.001, -0.0015, 0.0))
        * Mat4::from_scale(Vec3::splat(0.0005)))
    .to_cols_array_2d();
    rig.set_scene(vec![obj], [0.0, 0.0, 1.0, 0.2], 0.05);
    // 64 nodes * 4096 samples = 262,144 samples all hitting pixel (128, 128).
    rig.set_items(&full_items(&[0], M_FULL));
    rig.run(&HQ);
    let acc = rig.acc();
    let pix = (128 * W + 128) as usize;
    let count = acc[5 * pix + 3];
    assert_eq!(count, 65_535, "sample count must cap at 65535");
    let mean_r = acc[5 * pix] as f32 / count as f32 / 65_535.0;
    let mean_g = acc[5 * pix + 1] as f32 / count as f32 / 65_535.0;
    let mean_b = acc[5 * pix + 2] as f32 / count as f32 / 65_535.0;
    assert!((mean_r - 1.0).abs() < 1e-4, "red wrapped: {mean_r}");
    assert!((mean_g - 1.0).abs() < 1e-4, "green wrapped: {mean_g}");
    assert!((mean_b - 1.0).abs() < 1e-4, "blue wrapped: {mean_b}");
}

#[test]
fn hq_color_depth_residual_does_not_wrap_at_large_overlap() {
    use glam::{Mat4, Vec3};
    let mut rig = Rig::new(ctx());
    let white = rig.const_program([1.0, 1.0, 1.0, 1.0]);
    let tiny = |z: f32| {
        (Mat4::from_translation(Vec3::new(0.001, -0.0015, z))
            * Mat4::from_scale(Vec3::splat(0.0005)))
        .to_cols_array_2d()
    };
    let mut front = rig.object(white, OBJ_UNLIT, [0.0; 3]);
    front.model_a = tiny(1.0); // dmin = 2.0
    for (tol, back_z, want_d, eps) in [
        (0.1f32, 0.85f32, 2.15f32, 1e-4f32),
        (8192.0, -95.0, 98.0, 0.25),
    ] {
        let mut back = rig.object(white, OBJ_UNLIT, [0.0; 3]);
        back.model_a = tiny(back_z);
        rig.set_scene(vec![front, back], [0.0, 0.0, 1.0, 0.2], tol);
        let mut items = vec![GpuWorkItem {
            object: 0,
            node: 0,
            tile: 0,
            m: 1,
        }];
        items.extend(full_items(&[1], M_FULL).into_iter().take(30)); // 15 nodes * 4096 = 61,440 samples
        rig.set_items(&items);
        rig.run(&HQ);
        let pix = (128 * W + 128) as usize;
        let acc = rig.acc();
        assert_eq!(
            acc[5 * pix + 3],
            61_441,
            "tol={tol}: expected 1 + 61440 samples"
        );
        let resolved = rig.resolve_hq_depth()[pix];
        let expected = (2.0 + 61_440.0 * want_d) / 61_441.0;
        assert!(
            (resolved - expected).abs() <= eps,
            "tol={tol}: resolved_depth={resolved} expected={expected} (acc4={})",
            acc[5 * pix + 4]
        );
    }
}
