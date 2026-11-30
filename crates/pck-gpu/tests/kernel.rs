//! Real-GPU frame tests of the kernel: FAST/HQ images, the sample budget, capture, N-independence,
//! determinism, the no-int64 path, JIT programs and item overflow.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "kernel/support.rs"]
mod support;

use std::collections::HashSet;
use std::sync::OnceLock;
use std::time::Duration;

use pck_core::isa;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::{ContextOptions, GpuContext, GpuError};
use support::*;

#[test]
fn fast_frame_matches_the_projection() {
    let mut r = rig_on(ctx(), W, H);
    r.flat();
    r.frame(RasterMode::Fast, &flat_globals());
    check_flat(
        &r.pixels(),
        &r.depth(),
        rect(W, H, T0, 1.0),
        COL_A,
        3.0,
        "fast",
    );
    assert!(ctx().take_device_error().is_none());
}

#[test]
fn plus_y_lands_in_the_upper_half() {
    let mut r = rig_on(ctx(), W, H);
    let p = r.const_prog(COL_A);
    let o = r.object(p, 0, [0.0, 0.0, 0.0], 1.0, 0, 12);
    r.scene.set_objects(ctx(), &[o]).unwrap();
    r.frame(RasterMode::Fast, &flat_globals());
    let depth = r.kernel.read_resolved_depth(ctx()).unwrap();
    let covered: Vec<(u32, u32)> = (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .filter(|&(x, y)| depth[(y * W + x) as usize] > 0.0)
        .collect();
    assert!(covered.len() > 8_000, "{}", covered.len());
    assert!(covered
        .iter()
        .all(|&(x, y)| y < H / 2 + 1 && x + 1 >= W / 2));
    assert!(covered.iter().any(|&(_, y)| y < H / 4));
}

#[test]
fn hq_matches_fast_inside_and_outside() {
    let mut r = rig_on(ctx(), W, H);
    r.flat();
    let g = flat_globals();
    r.frame(RasterMode::Fast, &g);
    let fast = r.pixels();
    r.frame(RasterMode::Hq, &g);
    let hq = r.pixels();
    check_flat(&hq, &r.depth(), rect(W, H, T0, 1.0), COL_A, 3.0, "hq");
    let rc = rect(W, H, T0, 1.0);
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) as usize * 4;
            if rc.covers(x, y, 1.0) {
                for c in 0..3 {
                    assert!(
                        (i32::from(fast[i + c]) - i32::from(hq[i + c])).abs() <= 1,
                        "({x},{y})"
                    );
                }
            } else if !rc.touches(x, y, 2.0) {
                assert_eq!(fast[i..i + 4], hq[i..i + 4], "({x},{y})");
            }
        }
    }
}

#[test]
fn budget_is_held_from_the_first_frame_and_unlimited_issues_the_request() {
    let mut r = rig_on(ctx(), W, H);
    r.flat();
    r.frame(RasterMode::Fast, &globals(W, H, 1, 16.0, 20_000));
    let s = r.kernel.stats(ctx()).unwrap();
    assert!(
        s.issued <= 20_000 && s.issued >= 19_900,
        "issued {}",
        s.issued
    );
    assert!(s.requested > 60_000.0, "{}", s.requested);
    assert_eq!(s.frame, 1);

    let mut r = rig_on(ctx(), W, H);
    r.flat();
    r.frame(RasterMode::Fast, &globals(W, H, 1, 16.0, 0));
    let s = r.kernel.stats(ctx()).unwrap();
    assert_eq!(s.scale, 1.0);
    assert_eq!(s.overflow, 0);
    assert!(s.issued > 100_000, "{}", s.issued);
    assert!(
        (f64::from(s.issued) - f64::from(s.requested)).abs() <= 2.0,
        "{} {}",
        s.issued,
        s.requested
    );
}

#[test]
fn capture_returns_exactly_the_issued_distinct_samples() {
    let mut r = rig_on(ctx(), W, H);
    r.flat();
    let g = globals(W, H, 1, 16.0, 20_000);
    let p = FrameParams {
        globals: g,
        mode: RasterMode::Fast,
        groups: &[OPAQUE],
        instance_count: 64,
        progressive: false,
        reset_accumulation: false,
    };
    let recs = r.kernel.capture(ctx(), &r.scene, &p).unwrap();
    let s = r.kernel.stats(ctx()).unwrap();
    assert!(s.issued >= 19_900 && s.issued <= 20_000);
    assert_eq!(recs.len(), s.issued as usize);
    assert_eq!(s.valid, s.issued);
    let keys: HashSet<(u32, u32, u32)> = recs.iter().map(|c| (c.object, c.leaf, c.j)).collect();
    assert_eq!(keys.len(), recs.len());
    let rc = rect(W, H, T0, 1.0);
    assert!(recs
        .iter()
        .all(|c| c.object == 0 && rc.touches(c.pix % W, c.pix / W, 1.0)));
}

#[test]
fn capture_in_several_chunks_returns_every_record_once_and_frees_its_buffer() {
    // A context of its own: the ledger is per context, other tests share the default one.
    static PRIVATE: OnceLock<GpuContext> = OnceLock::new();
    let private: &'static GpuContext = PRIVATE.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("kernel tests need a hardware GPU adapter: {e}"))
    });
    let mut r = rig_on(private, W, H);
    r.flat();
    let cfg = KernelConfig {
        width: W,
        height: H,
        work_item_capacity: 1 << 14,
        instance_capacity: 1 << 12,
        capture_capacity: 4096,
        ..KernelConfig::default()
    };
    r.kernel = Kernel::new(private, &r.scene, cfg).unwrap();
    let p = FrameParams {
        globals: globals(W, H, 1, 16.0, 20_000),
        mode: RasterMode::Fast,
        groups: &[OPAQUE],
        instance_count: 64,
        progressive: false,
        reset_accumulation: false,
    };
    let before = private.ledger.live_bytes();
    let recs = r.kernel.capture(private, &r.scene, &p).unwrap();
    assert_eq!(
        private.ledger.live_bytes(),
        before,
        "the capture buffer is released"
    );
    let s = r.kernel.stats(private).unwrap();
    assert!(s.issued >= 19_900 && s.issued <= 20_000);
    assert!(recs.len() > 4096, "{} records fit one chunk", recs.len());
    assert_eq!(recs.len(), s.issued as usize);
    assert_eq!(s.valid, s.issued);
    let keys: HashSet<(u32, u32, u32)> = recs.iter().map(|c| (c.object, c.leaf, c.j)).collect();
    assert_eq!(keys.len(), recs.len(), "every record exactly once");
}

fn mask(depth: &[f32], rc: Rect) -> Vec<bool> {
    (0..H)
        .flat_map(|y| (0..W).map(move |x| (x, y)))
        .filter(|&(x, y)| !(rc.touches(x, y, 1.5) && !rc.covers(x, y, 1.5)))
        .map(|(x, y)| depth[(y * W + x) as usize] > 0.0)
        .collect()
}

#[test]
fn sample_budget_and_image_are_independent_of_n() {
    let mut r = rig_on(ctx(), W, H);
    let p = r.const_prog(COL_A);
    let rc = rect(W, H, T0, 1.0);
    let mut results = Vec::new();
    for q in [10u32, 20, 31] {
        let o = r.object(p, 0, T0, 1.0, 0, q);
        r.scene.set_objects(ctx(), &[o]).unwrap();
        r.frame(RasterMode::Fast, &globals(W, H, 1, 64.0, 60_000));
        let s = r.kernel.stats(ctx()).unwrap();
        assert!(
            s.issued <= 60_000 && s.issued >= 59_000,
            "q {q}: issued {}",
            s.issued
        );
        results.push((s.issued, mask(&r.depth(), rc)));
    }
    for w in results.windows(2) {
        assert!(w[0].0.abs_diff(w[1].0) <= 1, "{} vs {}", w[0].0, w[1].0);
        assert!(w[0].1 == w[1].1, "covered masks differ");
    }
    let inside = results[0].1.iter().filter(|&&m| m).count();
    assert!(inside > 8_000, "{inside}");
}

#[test]
fn identical_state_renders_byte_identical_frames() {
    let mut r = rig_on(ctx(), W, H);
    r.flat();
    let g = flat_globals();
    for mode in [RasterMode::Fast, RasterMode::Hq] {
        r.frame(mode, &g);
        let a = r.pixels();
        r.frame(mode, &g);
        assert!(a == r.pixels(), "{mode:?} frames differ");
    }
}

#[test]
fn no_int64_path_matches_the_default_image() {
    let g = flat_globals();
    let mut a = rig_on(ctx(), W, H);
    a.flat();
    a.frame(RasterMode::Fast, &g);
    let mut b = rig_on(ctx_no64(), W, H);
    b.flat();
    b.frame(RasterMode::Fast, &g);
    check_flat(
        &b.pixels(),
        &b.depth(),
        rect(W, H, T0, 1.0),
        COL_A,
        3.0,
        "no-int64",
    );
    let (pa, pb) = (a.pixels(), b.pixels());
    for (i, (x, y)) in pa.iter().zip(&pb).enumerate() {
        assert!(
            (i32::from(*x) - i32::from(*y)).abs() <= 1,
            "byte {i}: {x} vs {y}"
        );
    }
}

/// A rig whose object runs the shape program of a constant colour; returns the hash and JIT body.
fn jit_rig(ctx: &'static GpuContext) -> (Rig, u64, String) {
    let mut r = rig_on(ctx, W, H);
    let mut prog = Vec::new();
    isa::encode(op("const4"), 2, &[], &COL_A.map(f32::to_bits), &mut prog);
    let (shape, pool) = isa::split_constants(&prog).unwrap();
    let words: Vec<u32> = shape.iter().chain(&pool).copied().collect();
    let base = r.scene.add_words(ctx, &words).unwrap();
    let p = (base, shape.len() as u32, base + shape.len() as u32);
    let o = r.object(p, 0, T0, 1.0, 0, 12);
    r.scene.set_objects(ctx, &[o]).unwrap();
    (r, isa::shape_hash(&prog), isa::wgsl_jit(&shape).unwrap())
}

#[test]
fn jit_program_is_byte_identical_to_the_vm_and_unknown_hash_is_rejected() {
    let (mut r, hash, body) = jit_rig(ctx());
    let g = flat_globals();
    r.frame(RasterMode::Fast, &g);
    let vm = r.pixels();
    check_flat(&vm, &r.depth(), rect(W, H, T0, 1.0), COL_A, 3.0, "vm");
    let jit = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Jit(hash),
    }];
    assert!(!r.kernel.has_program(hash));
    let err = r.frame_with(RasterMode::Fast, &g, &jit, 64).unwrap_err();
    assert!(matches!(err, GpuError::InvalidInput(_)), "{err:?}");
    r.kernel.add_program_blocking(hash, &body).unwrap();
    assert!(r.kernel.has_program(hash));
    for mode in [RasterMode::Fast, RasterMode::Hq] {
        r.frame(mode, &g);
        let vm = r.pixels();
        r.frame_with(mode, &g, &jit, 64).unwrap();
        assert!(vm == r.pixels(), "{mode:?}: jit differs from vm");
    }
}

#[test]
fn background_compile_installs_without_failing_frames() {
    let (mut r, hash, body) = jit_rig(ctx());
    let g = flat_globals();
    r.kernel.request_program(hash, body.clone());
    r.kernel.request_program(hash, body);
    let mut done = false;
    for _ in 0..10_000 {
        r.frame(RasterMode::Fast, &g);
        let _ = ctx().device.poll(wgpu::PollType::Poll);
        for (h, res) in r.kernel.poll_programs() {
            assert_eq!(h, hash);
            res.unwrap();
            done = true;
        }
        if done {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(done, "program never installed");
    assert!(r.kernel.has_program(hash));
    r.frame(RasterMode::Fast, &g);
    let vm = r.pixels();
    let jit = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Jit(hash),
    }];
    r.frame_with(RasterMode::Fast, &g, &jit, 64).unwrap();
    assert!(vm == r.pixels());
    assert!(r.kernel.poll_programs().is_empty());
}

#[test]
fn item_overflow_renders_a_subset_without_device_errors() {
    let mut r = rig_on(ctx(), W, H);
    r.flat();
    let mut g = globals(W, H, 1, 16.0, 0);
    r.frame(RasterMode::Fast, &g);
    let full_stats = r.kernel.stats(ctx()).unwrap();
    assert_eq!(full_stats.overflow, 0);
    let full = r.kernel.read_resolved_depth(ctx()).unwrap();

    g.caps[0] = 4;
    r.frame(RasterMode::Fast, &g);
    let s = r.kernel.stats(ctx()).unwrap();
    assert!(s.overflow > 0, "{s:?}");
    assert!(s.issued > 0 && s.items > 0 && s.items <= 4, "{s:?}");
    let part = r.kernel.read_resolved_depth(ctx()).unwrap();
    let n_part = part.iter().filter(|&&d| d > 0.0).count();
    let n_full = full.iter().filter(|&&d| d > 0.0).count();
    assert!(n_part > 0 && n_part < n_full, "{n_part} {n_full}");
    for (i, (p, f)) in part.iter().zip(&full).enumerate() {
        assert!(*p == 0.0 || *f > 0.0, "pixel {i} outside the full mask");
    }
    assert!(ctx().take_device_error().is_none());
}

#[test]
fn unscripted_pipeline_matches_vm_byte_for_byte_when_program_len_is_zero() {
    let mut r = rig_on(ctx(), W, H);
    let mut o = r.object((0, 0, pck_core::abi::NONE), 0, T0, 1.0, 0, 12);
    o.ids = [pck_core::abi::NONE, 1, 0, 0];
    r.scene.set_objects(ctx(), &[o]).unwrap();
    let g = flat_globals();
    let vm_groups = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Vm,
    }];
    let unscripted_groups = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Unscripted,
    }];
    for mode in [RasterMode::Fast, RasterMode::Hq] {
        r.frame_with(mode, &g, &vm_groups, 64).unwrap();
        let vm_px = r.pixels();
        let vm_depth = r.depth();
        r.frame_with(mode, &g, &unscripted_groups, 64).unwrap();
        assert_eq!(r.pixels(), vm_px, "{mode:?}: Unscripted pixels != Vm");
        assert_eq!(r.depth(), vm_depth, "{mode:?}: Unscripted depth != Vm");
    }
    assert!(ctx().take_device_error().is_none());
}

#[test]
fn scalar_jit_matches_vm_byte_for_byte_with_params_and_pool() {
    let mut r = rig_on(ctx(), W, H);
    let mut prog = Vec::new();
    isa::encode(op("const4"), 16, &[], &COL_A.map(f32::to_bits), &mut prog);
    isa::encode(op("add"), 2, &[16, 8], &[], &mut prog);
    isa::encode(op("const1"), 17, &[], &[0.5f32.to_bits()], &mut prog);
    isa::encode(op("mul"), 2, &[2, 17], &[], &mut prog);
    let (shape, pool) = isa::split_constants(&prog).unwrap();
    let hash = isa::shape_hash(&prog);
    let words: Vec<u32> = shape.iter().chain(&pool).copied().collect();
    let base = r.scene.add_words(ctx(), &words).unwrap();
    let p = (base, shape.len() as u32, base + shape.len() as u32);
    let mut o = r.object(p, 0, T0, 1.0, 0, 12);
    o.params[0] = [0.2, 0.1, 0.05, 0.0];
    r.scene.set_objects(ctx(), &[o]).unwrap();

    let scalar_body = isa::wgsl_jit_scalar(&shape).unwrap();
    r.kernel.add_program_blocking(hash, &scalar_body).unwrap();
    let g = flat_globals();
    let jit = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Jit(hash),
    }];
    for mode in [RasterMode::Fast, RasterMode::Hq] {
        r.frame(mode, &g);
        let vm = r.pixels();
        r.frame_with(mode, &g, &jit, 64).unwrap();
        assert_eq!(r.pixels(), vm, "{mode:?}: scalar jit differs from vm");
    }
    assert!(ctx().take_device_error().is_none());
}
