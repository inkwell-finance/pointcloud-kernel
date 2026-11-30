//! Worked example for docs/EXTENDING.md section 4: an RGB-inverting `WgslPostPass` inserted after
//! `tonemap` in a `PostChain`, checked on a 16x16 target against `rgb' = 1 - rgb` in linear
//! space. Needs a GPU adapter.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::GpuGlobals;
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::post::wgsl_pass::WgslPostPass;
use pck_gpu::post::{PostChain, PostFrame, PostIo};
use pck_gpu::{ContextOptions, GpuContext, ShaderComposer};

const W: u32 = 16;
const H: u32 = 16;
const N: usize = (W * H) as usize;

/// The whole extension: one WGSL function, no kernel shader is touched.
const INVERT: &str = "fn post_pixel(color: vec4<f32>, depth: f32, coord: vec2<i32>) -> vec4<f32> {
    return vec4<f32>(vec3<f32>(1.0) - color.rgb, 1.0);
}";

fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (m | 0x80_0000) >> (1 - e);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if e >= 31 {
        return sign | 0x7c00;
    }
    let r = m + 0x1000;
    if r & 0x80_0000 != 0 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (r >> 13) as u16
}

fn texture(
    ctx: &GpuContext,
    format: wgpu::TextureFormat,
    bytes: &[u8],
    texel: u32,
) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("example source"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(W * texel),
            rows_per_image: Some(H),
        },
        size,
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn buffer(ctx: &GpuContext, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("example buffer"),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Encodes and submits the chain once over `colors` (one linear RGBA entry per pixel).
fn run(ctx: &GpuContext, chain: &mut PostChain, colors: &[[f32; 4]]) {
    let color_bytes: Vec<u8> = colors
        .iter()
        .flatten()
        .flat_map(|v| f32_to_f16(*v).to_le_bytes())
        .collect();
    let depth_bytes: Vec<u8> = (0..N).flat_map(|_| 0.0f32.to_le_bytes()).collect();
    let color = texture(ctx, wgpu::TextureFormat::Rgba16Float, &color_bytes, 8);
    let depth = texture(ctx, wgpu::TextureFormat::R32Float, &depth_bytes, 4);
    let globals = buffer(
        ctx,
        std::mem::size_of::<GpuGlobals>() as u64,
        wgpu::BufferUsages::UNIFORM,
    );
    let energy = buffer(ctx, (N * 16) as u64, wgpu::BufferUsages::STORAGE);
    let frame = PostFrame {
        ctx,
        globals: &globals,
        energy: &energy,
        width: W,
        height: H,
        frame: 0,
    };
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    chain.encode(&frame, &color, &depth, &mut encoder).unwrap();
    ctx.queue.submit(Some(encoder.finish()));
}

fn main() {
    let ctx = GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("this example needs a GPU adapter: {e}"));
    let mut composer = ShaderComposer::new();
    PostIo::register_modules(&mut composer);

    // Chain: tonemap (identity), then the user pass inserted right after it.
    let mut chain = PostChain::new(&ctx, &composer, W, H).unwrap();
    let mut tonemap = TonemapPass::new(&ctx, &composer, W, H).unwrap();
    tonemap.set_mode(TonemapMode::Identity);
    chain.push(Box::new(tonemap));
    let invert = WgslPostPass::new(&ctx, &composer, "invert", INVERT).unwrap();
    chain.insert_after("tonemap", Box::new(invert)).unwrap();
    assert_eq!(chain.names(), ["tonemap", "invert"]);

    // k/16 values are exact in f16, so the only error left is the GPU's own arithmetic.
    let input: Vec<[f32; 4]> = (0..N)
        .map(|i| {
            [
                (i % 16) as f32 / 16.0,
                (i / 16) as f32 / 16.0,
                ((i * 7) % 16) as f32 / 16.0,
                1.0,
            ]
        })
        .collect();

    assert!(chain.set_enabled("invert", false));
    run(&ctx, &mut chain, &input);
    let plain = chain.read_linear(&ctx).unwrap();
    assert!(chain.set_enabled("invert", true));
    run(&ctx, &mut chain, &input);
    let inverted = chain.read_linear(&ctx).unwrap();

    let (mut worst_plain, mut worst_inverted) = (0.0f32, 0.0f32);
    for ((src, before), after) in input.iter().zip(&plain).zip(&inverted) {
        for ((s, b), a) in src.iter().zip(before).zip(after).take(3) {
            worst_plain = worst_plain.max((b - s).abs());
            worst_inverted = worst_inverted.max((a - (1.0 - b)).abs());
        }
    }
    assert!(
        worst_plain <= 2e-3,
        "identity chain drifted by {worst_plain}"
    );
    assert!(
        worst_inverted <= 2e-3,
        "rgb' != 1 - rgb, worst error {worst_inverted}"
    );
    println!(
        "invert after tonemap: {N} pixels, worst error without pass {worst_plain:.6}, with pass {worst_inverted:.6}"
    );
}
