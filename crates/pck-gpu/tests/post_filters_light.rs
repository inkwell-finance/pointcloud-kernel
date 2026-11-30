//! Light post passes on a real GPU: EDL, bloom, accumulate and the pass toggles.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::GpuGlobals;
use pck_gpu::post::accumulate::AccumulatePass;
use pck_gpu::post::bloom::BloomPass;
use pck_gpu::post::edl::EdlPass;
use pck_gpu::post::hole_fill::HoleFillPass;
use pck_gpu::post::{PostFrame, PostIo, PostPass, PostTargets};
use pck_gpu::{ContextOptions, GpuContext, ShaderComposer};

const N: u32 = 32;
const NU: usize = N as usize;
const PLANE: [f32; 4] = [0.25, 0.5, 0.75, 1.0];

fn ctx() -> &'static GpuContext {
    static CTX: std::sync::OnceLock<GpuContext> = std::sync::OnceLock::new();
    CTX.get_or_init(
        || match GpuContext::new_blocking(&ContextOptions::default()) {
            Ok(c) => c,
            Err(e) => panic!("no usable GPU adapter for the GPU tests: {e}"),
        },
    )
}

fn composer() -> ShaderComposer {
    let mut c = ShaderComposer::new();
    PostIo::register_modules(&mut c);
    c
}

fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0 {
        return sign;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut h = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        if rem > mid || (rem == mid && h & 1 == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

fn f16_value(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

#[derive(Clone, PartialEq, Debug)]
struct Img {
    color: Vec<[f32; 4]>,
    depth: Vec<f32>,
}

impl Img {
    fn empty() -> Self {
        Self {
            color: vec![[0.0; 4]; NU * NU],
            depth: vec![0.0; NU * NU],
        }
    }

    fn set(&mut self, x: usize, y: usize, color: [f32; 4], depth: f32) {
        self.color[y * NU + x] = color;
        self.depth[y * NU + x] = depth;
    }

    fn fill_rect(
        &mut self,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        color: [f32; 4],
        depth: f32,
    ) {
        for y in y0..y1 {
            for x in x0..x1 {
                self.set(x, y, color, depth);
            }
        }
    }

    fn at(&self, x: usize, y: usize) -> ([f32; 4], f32) {
        (self.color[y * NU + x], self.depth[y * NU + x])
    }
}

fn texture(
    ctx: &GpuContext,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("post test"),
        size: wgpu::Extent3d {
            width: N,
            height: N,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn copy_info(tex: &wgpu::Texture) -> wgpu::TexelCopyTextureInfo<'_> {
    wgpu::TexelCopyTextureInfo {
        texture: tex,
        mip_level: 0,
        origin: wgpu::Origin3d::ZERO,
        aspect: wgpu::TextureAspect::All,
    }
}

fn extent() -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: N,
        height: N,
        depth_or_array_layers: 1,
    }
}

fn upload(ctx: &GpuContext, color: &wgpu::Texture, depth: &wgpu::Texture, img: &Img) {
    let color_bytes: Vec<u8> = img
        .color
        .iter()
        .flatten()
        .flat_map(|&v| f16_bits(v).to_le_bytes())
        .collect();
    let depth_bytes: Vec<u8> = img.depth.iter().flat_map(|v| v.to_le_bytes()).collect();
    let layout = |bytes: u32| wgpu::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(bytes),
        rows_per_image: Some(N),
    };
    ctx.queue
        .write_texture(copy_info(color), &color_bytes, layout(N * 8), extent());
    ctx.queue
        .write_texture(copy_info(depth), &depth_bytes, layout(N * 4), extent());
}

fn readback_buffer(ctx: &GpuContext) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("post test readback"),
        size: u64::from(N) * 256,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn copy_out(encoder: &mut wgpu::CommandEncoder, tex: &wgpu::Texture, buf: &wgpu::Buffer) {
    encoder.copy_texture_to_buffer(
        copy_info(tex),
        wgpu::TexelCopyBufferInfo {
            buffer: buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(N),
            },
        },
        extent(),
    );
}

/// Runs `pass.encode` on `src` with the given EDL strength and returns the destination images.
fn run(pass: &mut dyn PostPass, strength: f32, src: &Img) -> Img {
    let ctx = ctx();
    let sampled = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    let target = wgpu::TextureUsages::STORAGE_BINDING
        | wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_SRC;
    let src_color = texture(ctx, wgpu::TextureFormat::Rgba16Float, sampled);
    let src_depth = texture(ctx, wgpu::TextureFormat::R32Float, sampled);
    let dst_color = texture(ctx, wgpu::TextureFormat::Rgba16Float, target);
    let dst_depth = texture(ctx, wgpu::TextureFormat::R32Float, target);
    upload(ctx, &src_color, &src_depth, src);

    let mut globals = GpuGlobals::default();
    globals.density[3] = strength;
    let globals_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("post test globals"),
        size: std::mem::size_of::<GpuGlobals>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    ctx.queue
        .write_buffer(&globals_buf, 0, bytemuck::bytes_of(&globals));
    let energy = ctx
        .create_buffer(
            "post test energy",
            u64::from(N) * u64::from(N) * 16,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )
        .unwrap();

    let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
    let (vsc, vsd, vdc, vdd) = (
        view(&src_color),
        view(&src_depth),
        view(&dst_color),
        view(&dst_depth),
    );
    let frame = PostFrame {
        ctx,
        globals: &globals_buf,
        energy: &energy,
        width: N,
        height: N,
        frame: 0,
    };
    let targets = PostTargets {
        src_color: &vsc,
        src_depth: &vsd,
        dst_color: &vdc,
        dst_depth: &vdd,
    };
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    pass.encode(&frame, &targets, &mut encoder).unwrap();
    let (color_buf, depth_buf) = (readback_buffer(ctx), readback_buffer(ctx));
    copy_out(&mut encoder, &dst_color, &color_buf);
    copy_out(&mut encoder, &dst_depth, &depth_buf);
    ctx.queue.submit(Some(encoder.finish()));

    let color_raw = ctx.read_buffer(&color_buf, 0, u64::from(N) * 256).unwrap();
    let depth_raw = ctx.read_buffer(&depth_buf, 0, u64::from(N) * 256).unwrap();
    let mut out = Img::empty();
    for (i, px) in out.color.iter_mut().enumerate() {
        let base = (i / NU) * 256 + (i % NU) * 8;
        for (k, ch) in px.iter_mut().enumerate() {
            let h = u16::from_le_bytes([color_raw[base + 2 * k], color_raw[base + 2 * k + 1]]);
            *ch = f16_value(h);
        }
    }
    for (i, d) in out.depth.iter_mut().enumerate() {
        let base = (i / NU) * 256 + (i % NU) * 4;
        *d = f32::from_le_bytes([
            depth_raw[base],
            depth_raw[base + 1],
            depth_raw[base + 2],
            depth_raw[base + 3],
        ]);
    }
    out
}

fn luminance(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn edl() -> EdlPass {
    EdlPass::new(ctx(), &composer(), N, N).unwrap()
}

#[test]
fn edl_leaves_a_flat_plane_unchanged() {
    let mut img = Img::empty();
    img.fill_rect(0, 0, NU, NU, [0.5, 0.5, 0.5, 1.0], 2.0);
    let out = run(&mut edl(), 1.0, &img);
    assert_eq!(out.color, img.color);
}

#[test]
fn edl_darkens_behind_a_depth_step_only() {
    let mut img = Img::empty();
    img.fill_rect(0, 0, 16, NU, [0.5, 0.5, 0.5, 1.0], 2.0);
    img.fill_rect(16, 0, NU, NU, [0.5, 0.5, 0.5, 1.0], 3.0);
    let out = run(&mut edl(), 1.0, &img);
    for y in 1..NU - 1 {
        let before = luminance(img.at(16, y).0);
        assert!(
            before - luminance(out.at(16, y).0) >= 1.0 / 255.0,
            "column behind the step must darken"
        );
        assert_eq!(
            out.at(15, y).0,
            img.at(15, y).0,
            "column in front is unchanged"
        );
        assert_eq!(out.at(10, y).0, img.at(10, y).0);
    }
    let zero = run(&mut edl(), 0.0, &img);
    assert_eq!(zero.color, img.color, "strength 0 is an exact copy");
}

#[test]
fn edl_keeps_empty_pixels_empty() {
    let mut img = Img::empty();
    img.fill_rect(8, 8, 24, 24, [0.5, 0.5, 0.5, 1.0], 2.0);
    let out = run(&mut edl(), 1.0, &img);
    for y in 0..NU {
        for x in 0..NU {
            if !in_plane_small(x, y) {
                assert_eq!(out.at(x, y).0, [0.0; 4], "({x},{y}) must stay empty");
            } else {
                assert_eq!(out.at(x, y).0, img.at(x, y).0, "flat interior ({x},{y})");
            }
        }
    }
}

fn in_plane_small(x: usize, y: usize) -> bool {
    (8..24).contains(&x) && (8..24).contains(&y)
}

fn bloom() -> BloomPass {
    BloomPass::new(ctx(), &composer(), N, N).unwrap()
}

#[test]
fn bloom_adds_a_halo_outside_a_bright_block() {
    let mut img = Img::empty();
    img.fill_rect(2, 14, 6, 18, [4.0, 4.0, 4.0, 1.0], 2.0);
    let mut pass = bloom();
    pass.set_strength(1.0);
    assert_eq!(pass.threshold(), 1.0);
    assert_eq!(pass.radius(), 6);
    let out = run(&mut pass, 1.0, &img);
    for x in 7..=10 {
        let gain = luminance(out.at(x, 15).0) - luminance(img.at(x, 15).0);
        assert!(gain >= 1.0 / 255.0, "x={x} gain {gain}");
        assert!(out.at(x, 15).0[3] > 0.0, "halo covers alpha");
    }
    assert_eq!(out.at(25, 15).0, [0.0; 4], "20 px away stays black");
    assert_eq!(out.at(25, 2).0, [0.0; 4]);
}

#[test]
fn bloom_below_threshold_is_an_exact_copy() {
    let mut img = Img::empty();
    for y in 0..NU {
        for x in 0..NU {
            let v = ((x + y) % 8) as f32 * 0.125;
            img.set(
                x,
                y,
                [v, 0.5, 0.75, if x % 3 == 0 { 0.0 } else { 1.0 }],
                2.0,
            );
        }
    }
    let out = run(&mut bloom(), 1.0, &img);
    assert_eq!(out.color, img.color);
}

fn flat(value: f32, alpha: f32) -> Img {
    let mut img = Img::empty();
    img.fill_rect(0, 0, NU, NU, [value, value, value, alpha], 2.0);
    img
}

#[test]
fn accumulate_is_a_running_mean_over_covered_frames() {
    let mut pass = AccumulatePass::new(ctx(), &composer(), N, N).unwrap();
    assert_eq!(pass.frames(), 0);
    let frames = [
        (0.2, 1.0, 0.2, 1.0),
        (0.4, 1.0, 0.7, 0.0),
        (0.9, 1.0, 0.9, 1.0),
    ];
    // Pixel (0, 0) is covered every frame; pixel (1, 0) is uncovered in the middle frame;
    // pixel (2, 0) is never covered.
    let mut last = Img::empty();
    for (n, &(a, alpha_a, b, alpha_b)) in frames.iter().enumerate() {
        let mut img = Img::empty();
        img.set(0, 0, [a, a, a, alpha_a], 2.0);
        img.set(1, 0, [b, b, b, alpha_b], 2.0);
        last = run(&mut pass, 1.0, &img);
        assert_eq!(pass.frames(), n as u32 + 1);
    }
    let (c, _) = last.at(0, 0);
    for ch in &c[..3] {
        assert!((ch - 0.5).abs() <= 2.0 * ulp(0.5), "mean {c:?}");
    }
    assert_eq!(c[3], 1.0);
    let (c, _) = last.at(1, 0);
    // Frames 1 and 3 cover this pixel: (0.2 + 0.9) / 2.
    assert!((c[0] - 0.55).abs() < 1e-3, "two-frame mean {c:?}");
    assert_eq!(c[3], 1.0);
    assert_eq!(last.at(2, 0).0, [0.0; 4], "holes stay empty");

    pass.reset();
    assert_eq!(pass.frames(), 0);
    let out = run(&mut pass, 1.0, &flat(0.9, 1.0));
    assert_eq!(pass.frames(), 1);
    assert!(
        (out.at(5, 5).0[0] - 0.9).abs() < 1e-3,
        "reset restarts the mean"
    );
}

/// One half-float ulp at `v`.
fn ulp(v: f32) -> f32 {
    2f32.powi(v.abs().log2().floor() as i32 - 10)
}

#[test]
fn accumulate_five_frame_running_mean() {
    let mut pass = AccumulatePass::new(ctx(), &composer(), N, N).unwrap();
    let values = [0.1_f32, 0.2, 0.3, 0.4, 0.5];
    let means = [0.1_f32, 0.15, 0.2, 0.25, 0.3];
    for (n, (v, want)) in values.iter().zip(means).enumerate() {
        let out = run(&mut pass, 1.0, &flat(*v, 1.0));
        let got = out.at(7, 9).0[0];
        assert!(
            (got - want).abs() <= 2.0 * ulp(want),
            "frame {n}: {got} vs {want}"
        );
        assert_eq!(out.at(7, 9).0[3], 1.0);
    }
    assert_eq!(pass.frames(), 5);
}

#[test]
fn accumulate_blends_partial_coverage_into_alpha() {
    let mut pass = AccumulatePass::new(ctx(), &composer(), N, N).unwrap();
    let out = run(&mut pass, 1.0, &flat(0.5, 0.5));
    let c = out.at(3, 3).0;
    assert!(
        (c[0] - 0.25).abs() < 1e-3 && (c[3] - 0.5).abs() < 1e-3,
        "{c:?}"
    );
}

#[test]
fn passes_report_name_default_state_and_toggle() {
    let c = composer();
    let mut passes: Vec<(Box<dyn PostPass>, &str, bool, bool)> = vec![
        (
            Box::new(HoleFillPass::new(ctx(), &c, N, N).unwrap()),
            "hole_fill",
            true,
            true,
        ),
        (
            Box::new(EdlPass::new(ctx(), &c, N, N).unwrap()),
            "edl",
            true,
            false,
        ),
        (
            Box::new(BloomPass::new(ctx(), &c, N, N).unwrap()),
            "bloom",
            false,
            false,
        ),
        (
            Box::new(AccumulatePass::new(ctx(), &c, N, N).unwrap()),
            "accumulate",
            false,
            false,
        ),
    ];
    for (pass, name, enabled, writes_depth) in &mut passes {
        assert_eq!(pass.name(), *name);
        assert_eq!(pass.enabled(), *enabled, "{name} default");
        assert_eq!(pass.writes_depth(), *writes_depth, "{name} writes_depth");
        pass.set_enabled(!*enabled);
        assert_eq!(pass.enabled(), !*enabled);
        pass.set_enabled(*enabled);
        assert_eq!(pass.enabled(), *enabled);
    }
}

#[test]
fn toggling_a_pass_is_reversible_byte_for_byte() {
    let mut img = Img::empty();
    img.fill_rect(0, 0, 16, NU, PLANE, 2.0);
    img.fill_rect(16, 0, NU, NU, PLANE, 3.0);
    let mut pass = edl();
    let first = run(&mut pass, 1.0, &img);
    pass.set_enabled(false);
    pass.set_enabled(true);
    assert_eq!(run(&mut pass, 1.0, &img), first);
}
