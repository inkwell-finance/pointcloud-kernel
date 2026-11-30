//! Real-GPU tests of the targets, the resolve passes, reconcile and the visible count.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::OnceLock;

/// The reference-depth words hold depth keys whose lowest bit is the facing bit, not depth.
const DEPTH_BITS: u32 = 0xFFFF_FFFE;

use pck_core::abi::{GpuGlobals, STAT_VISIBLE};
use pck_core::math::{pack_rgb9e5, unpack_rgb9e5};
use pck_gpu::context::{ContextOptions, GpuContext, TrackedBuffer};
use pck_gpu::passes::resolve::{ResolveMode, ResolvePass};
use pck_gpu::shader::ShaderComposer;
use pck_gpu::targets::{f16_to_f32, Targets};

const W: u32 = 64;
const H: u32 = 48;

fn ctx() -> &'static GpuContext {
    static CTX: OnceLock<GpuContext> = OnceLock::new();
    CTX.get_or_init(
        || match GpuContext::new_blocking(&ContextOptions::default()) {
            Ok(c) => c,
            Err(e) => panic!("no usable GPU adapter for the GPU tests: {e}"),
        },
    )
}

fn ctx_no_int64() -> &'static GpuContext {
    static CTX: OnceLock<GpuContext> = OnceLock::new();
    CTX.get_or_init(|| {
        let opts = ContextOptions {
            force_no_int64: true,
            ..ContextOptions::default()
        };
        match GpuContext::new_blocking(&opts) {
            Ok(c) => {
                assert!(!c.caps.int64_atomics, "force_no_int64 must disable int64");
                c
            }
            Err(e) => panic!("no usable GPU adapter for the GPU tests: {e}"),
        }
    })
}

fn globals_buffer(ctx: &GpuContext, tolerance: f32) -> TrackedBuffer {
    let buf = ctx
        .create_buffer(
            "test globals",
            std::mem::size_of::<GpuGlobals>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )
        .unwrap();
    let mut g = GpuGlobals::default();
    g.density[2] = tolerance;
    ctx.queue.write_buffer(&buf, 0, bytemuck::bytes_of(&g));
    buf
}

fn setup(ctx: &GpuContext) -> (Targets, ResolvePass, TrackedBuffer) {
    let mut targets = Targets::new(ctx, W, H).unwrap();
    targets.ensure_all(ctx).unwrap();
    let globals = globals_buffer(ctx, 0.01);
    let pass = ResolvePass::new(ctx, &ShaderComposer::new(), &targets, &globals).unwrap();
    (targets, pass, globals)
}

fn inv_of(depth: f32) -> u32 {
    !depth.to_bits()
}

fn set_inv(ctx: &GpuContext, t: &Targets, pix: usize, inv: u32) {
    let off = if t.int64() { pix * 8 + 4 } else { pix * 4 };
    ctx.queue
        .write_buffer(t.vis_buffer(), off as u64, &inv.to_le_bytes());
}

fn set_payload(ctx: &GpuContext, t: &Targets, pix: usize, payload: u32) {
    let off = if t.int64() { pix * 8 } else { pix * 20 };
    let buf = if t.int64() {
        t.vis_buffer()
    } else {
        t.acc_buffer()
    };
    ctx.queue
        .write_buffer(buf, off as u64, &payload.to_le_bytes());
}

fn set_acc(ctx: &GpuContext, t: &Targets, pix: usize, words: [u32; 5]) {
    ctx.queue.write_buffer(
        t.acc_buffer(),
        (pix * 20) as u64,
        bytemuck::bytes_of(&words),
    );
}

fn run(ctx: &GpuContext, f: impl FnOnce(&mut wgpu::CommandEncoder)) {
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    f(&mut enc);
    ctx.queue.submit(Some(enc.finish()));
}

fn words(ctx: &GpuContext, buf: &wgpu::Buffer, count: usize) -> Vec<u32> {
    ctx.read_buffer(buf, 0, (count * 4) as u64)
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn half_float_decode_matches_bit_patterns() {
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0xC000), -2.0);
    assert_eq!(f16_to_f32(0x3555), f32::from_bits(0x3EAA_A000));
    assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
    assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
    assert_eq!(f16_to_f32(0x0001), f32::from_bits(0x3380_0000));
    assert_eq!(f16_to_f32(0x03FF), f32::from_bits(0x387F_C000));
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert!(f16_to_f32(0x7E00).is_nan());
}

fn fast_case(ctx: &GpuContext) {
    let (targets, pass, _g) = setup(ctx);
    let a = 5 * W as usize + 7;
    let payload = pack_rgb9e5([0.5, 0.25, 2.5]);
    let expected = unpack_rgb9e5(payload, 255);
    set_inv(ctx, &targets, a, inv_of(2.5));
    set_payload(ctx, &targets, a, payload);
    run(ctx, |e| pass.encode(e, &targets, ResolveMode::Fast));
    let color = targets.read_color(ctx).unwrap();
    let depth = targets.read_depth(ctx).unwrap();
    assert_eq!(depth.len(), (W * H) as usize);
    assert_eq!(depth[a], 2.5);
    for (got, want) in color[a].iter().take(3).zip(&expected[..3]) {
        // The GPU may truncate to half precision: allow one half-float ulp.
        assert!(
            (got - want).abs() <= f16_ulp(*want) + 1e-6,
            "{got} vs {want}"
        );
    }
    assert!(
        color[a][2] > 2.4,
        "HDR radiance > 1.0 must survive fast resolve"
    );
    assert_eq!(color[a][3], 1.0);
    for (i, (c, d)) in color.iter().zip(&depth).enumerate() {
        if i != a {
            assert_eq!(*c, [0.0; 4], "pixel {i}");
            assert_eq!(*d, 0.0, "pixel {i}");
        }
    }
}

#[test]
fn fast_resolve_default_context() {
    fast_case(ctx());
}

#[test]
fn fast_resolve_without_int64() {
    fast_case(ctx_no_int64());
}

#[test]
fn hq_resolve_averages_and_offsets_depth() {
    for c in [ctx(), ctx_no_int64()] {
        let (targets, pass, _g) = setup(c);
        let p = 10 * W as usize + 20;
        let e = 11 * W as usize + 20;
        let dmin = 3.0f32;
        let sums = [0.25f32, 0.5, 0.75].map(|v| (v * 3.0 * 65535.0).round() as u32);
        let tol = 0.01f32;
        let dsum = (3.0f32 * (0.005 / tol) * 65_535.0).round() as u32;
        set_inv(c, &targets, p, inv_of(dmin));
        set_acc(c, &targets, p, [sums[0], sums[1], sums[2], 3, dsum]);
        // Empty: count 0 even though a depth key exists.
        set_inv(c, &targets, e, inv_of(1.0));
        set_acc(c, &targets, e, [9, 9, 9, 0, 9]);
        run(c, |enc| pass.encode(enc, &targets, ResolveMode::Hq));
        let color = targets.read_color(c).unwrap();
        let depth = targets.read_depth(c).unwrap();
        for (got, want) in color[p].iter().zip([0.25f32, 0.5, 0.75, 1.0]) {
            assert!(
                (got - want).abs() <= f16_ulp(want) + 1e-6,
                "{got} vs {want}"
            );
        }
        let want = dmin * 1.005;
        assert!(
            (depth[p] - want).abs() / want < 1e-5,
            "{} vs {want}",
            depth[p]
        );
        assert_eq!(color[e], [0.0; 4]);
        assert_eq!(depth[e], 0.0);
    }
}

#[test]
fn reconcile_resets_only_stale_pixels() {
    for c in [ctx(), ctx_no_int64()] {
        let (targets, pass, _g) = setup(c);
        let sums = [11u32, 22, 33, 4, 55];
        let (a, b, cc, d, f) = (100usize, 101, 102, 103, 104);
        let ref_words = vec![0u32; (W * H) as usize];
        c.queue.write_buffer(
            targets.ref_depth_buffer(),
            0,
            bytemuck::cast_slice(&ref_words),
        );
        let set_ref = |pix: usize, depth: f32| {
            c.queue.write_buffer(
                targets.ref_depth_buffer(),
                (pix * 4) as u64,
                &inv_of(depth).to_le_bytes(),
            );
        };
        // A: ref 0. B: 5% nearer. C: 0.5% nearer. D: empty now. F: farther than ref.
        set_inv(c, &targets, a, inv_of(2.0));
        set_inv(c, &targets, b, inv_of(1.9));
        set_ref(b, 2.0);
        set_inv(c, &targets, cc, inv_of(1.99));
        set_ref(cc, 2.0);
        set_ref(d, 2.0);
        set_inv(c, &targets, f, inv_of(2.5));
        set_ref(f, 2.0);
        for pix in [a, b, cc, d, f] {
            set_acc(c, &targets, pix, sums);
        }
        run(c, |enc| pass.encode_reconcile(enc, &targets));
        let acc = words(c, targets.acc_buffer(), 5 * (W * H) as usize);
        let rf = words(c, targets.ref_depth_buffer(), (W * H) as usize);
        let acc_of = |pix: usize| acc[5 * pix..5 * pix + 5].to_vec();
        assert_eq!(acc_of(a), vec![0; 5]);
        assert_eq!(rf[a] & DEPTH_BITS, inv_of(2.0) & DEPTH_BITS);
        assert_eq!(acc_of(b), vec![0; 5]);
        assert_eq!(rf[b] & DEPTH_BITS, inv_of(1.9) & DEPTH_BITS);
        assert_eq!(acc_of(cc), sums.to_vec());
        assert_eq!(rf[cc] & DEPTH_BITS, inv_of(2.0) & DEPTH_BITS);
        assert_eq!(acc_of(d), sums.to_vec());
        assert_eq!(rf[d] & DEPTH_BITS, inv_of(2.0) & DEPTH_BITS);
        assert_eq!(acc_of(f), sums.to_vec());
        assert_eq!(rf[f] & DEPTH_BITS, inv_of(2.0) & DEPTH_BITS);
    }
}

#[test]
fn visible_count_adds_per_encode() {
    for c in [ctx(), ctx_no_int64()] {
        let (targets, pass, _g) = setup(c);
        let counters = c
            .create_buffer(
                "test counters",
                200 * 4,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            )
            .unwrap();
        c.queue.write_buffer(&counters, 0, &[0u8; 800]);
        for i in 0..137usize {
            let pix = i * 21;
            set_inv(c, &targets, pix, inv_of(1.0 + i as f32));
            set_payload(c, &targets, pix, pack_rgb9e5([1.0, 0.0, 0.0]));
        }
        run(c, |e| pass.encode(e, &targets, ResolveMode::Fast));
        run(c, |e| pass.encode_visible_count(e, &targets, &counters));
        assert_eq!(words(c, &counters, 200)[STAT_VISIBLE as usize], 137);
        run(c, |e| pass.encode_visible_count(e, &targets, &counters));
        assert_eq!(words(c, &counters, 200)[STAT_VISIBLE as usize], 274);
    }
}

#[test]
fn clear_zeroes_the_right_buffers() {
    for c in [ctx(), ctx_no_int64()] {
        let mut targets = Targets::new(c, W, H).unwrap();
        targets.ensure_all(c).unwrap();
        let bufs = [
            targets.vis_buffer(),
            targets.acc_buffer(),
            targets.energy_buffer(),
            targets.ref_depth_buffer(),
        ];
        let fill = |bufs: &[&wgpu::Buffer]| {
            for b in bufs {
                c.queue.write_buffer(b, 0, &vec![0xA5u8; b.size() as usize]);
            }
        };
        let all_eq =
            |b: &wgpu::Buffer, v: u32| words(c, b, (b.size() / 4) as usize).iter().all(|w| *w == v);
        fill(&bufs);
        run(c, |e| targets.clear(e, false));
        for b in bufs {
            assert!(all_eq(b, 0));
        }
        fill(&bufs);
        run(c, |e| targets.clear(e, true));
        assert!(all_eq(bufs[2], 0));
        for b in [bufs[0], bufs[1], bufs[3]] {
            assert!(all_eq(b, 0xA5A5_A5A5));
        }
    }
}

#[test]
fn resize_follows_ledger_and_rebinds() {
    let c = GpuContext::new_blocking(&ContextOptions::default()).unwrap_or_else(|e| {
        panic!("no usable GPU adapter for the GPU tests: {e}");
    });
    let globals = globals_buffer(&c, 0.01);
    let before = c.ledger.live_bytes();
    let mut targets = Targets::new(&c, W, H).unwrap();
    let vis_bytes: u64 = if targets.int64() { 8 } else { 4 };
    let eager_per_pixel: u64 = vis_bytes + 8 + 4;
    let full_per_pixel: u64 = vis_bytes + 20 + 16 + 4 + 8 + 4;
    assert_eq!(
        c.ledger.live_bytes() - before,
        u64::from(W * H) * eager_per_pixel + 20
    );
    targets.ensure_all(&c).unwrap();
    assert_eq!(
        c.ledger.live_bytes() - before,
        u64::from(W * H) * full_per_pixel + 20
    );
    let mut pass = ResolvePass::new(&c, &ShaderComposer::new(), &targets, &globals).unwrap();
    targets.resize(&c, 32, 16).unwrap();
    assert_eq!((targets.width(), targets.height()), (32, 16));
    assert_eq!(
        c.ledger.live_bytes() - before,
        32 * 16 * eager_per_pixel + 20
    );
    assert_eq!(targets.read_inv(&c).unwrap().len(), 32 * 16);
    assert_eq!(targets.read_color(&c).unwrap().len(), 32 * 16);
    assert_eq!(targets.read_depth(&c).unwrap().len(), 32 * 16);
    if !targets.int64() {
        targets.ensure_acc(&c).unwrap();
    }
    pass.rebind(&c, &targets, &globals).unwrap();
    let pix = 3 * 32 + 9;
    let white = pack_rgb9e5([1.0, 1.0, 1.0]);
    set_inv(&c, &targets, pix, inv_of(4.0));
    set_payload(&c, &targets, pix, white);
    run(&c, |e| pass.encode(e, &targets, ResolveMode::Fast));
    let depth = targets.read_depth(&c).unwrap();
    let color = targets.read_color(&c).unwrap();
    assert_eq!(depth[pix], 4.0);
    assert_eq!(color[pix], [1.0, 1.0, 1.0, 1.0]);
    assert_eq!(depth.iter().filter(|d| **d > 0.0).count(), 1);
    assert_eq!(targets.read_payload(&c).unwrap()[pix], white);
}

#[test]
fn raster_module_compiles_and_depth_max_keeps_larger() {
    const SRC: &str = "//#include \"abi\"
//#include \"targets\"
@group(1) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(1)
fn main() {
    vis_depth_max(3u, 77u);
    vis_depth_max(3u, 50u);
    out[0] = vis_load_inv(3u);
}
";
    for c in [ctx(), ctx_no_int64()] {
        let targets = Targets::new(c, W, H).unwrap();
        let mut composer = ShaderComposer::new();
        targets.register_modules(&mut composer);
        composer.add_module("raster_test", SRC);
        let module = composer
            .create_module(c, "raster_test", "raster_test")
            .unwrap();
        let out = c
            .create_buffer(
                "test out",
                16,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
            .unwrap();
        let out_layout = c
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("test out layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let out_group = c.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("test out"),
            layout: &out_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: out.as_entire_binding(),
            }],
        });
        let layout = c
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("test pipeline layout"),
                bind_group_layouts: &[None, Some(&out_layout), Some(targets.raster_layout())],
                immediate_size: 0,
            });
        let pipeline = c
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("raster test"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        run(c, |e| {
            targets.clear(e, false);
            let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(1, &out_group, &[]);
            pass.set_bind_group(2, targets.raster_bind_group(), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        });
        assert_eq!(words(c, &out, 1)[0], 77);
        assert_eq!(targets.read_inv(c).unwrap()[3], 77);
    }
}

/// One half-float step at the magnitude of `x` (normal range; 2^-24 below it).
fn f16_ulp(x: f32) -> f32 {
    let x = x.abs();
    if x < 6.103_515_6e-5 {
        return f32::from_bits(0x3380_0000);
    }
    2.0f32.powi(x.log2().floor() as i32 - 10)
}
