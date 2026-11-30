//! Hole-fill post pass on a real GPU: holes, silhouette, back-layer leaks and depth-only decisions.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::GpuGlobals;
use pck_gpu::post::hole_fill::HoleFillPass;
use pck_gpu::post::{PostFrame, PostIo, PostPass, PostTargets};
use pck_gpu::{ContextOptions, GpuContext, ShaderComposer};

const N: u32 = 32;
const NU: usize = N as usize;
const PLANE: [f32; 4] = [0.25, 0.5, 0.75, 1.0];
const BACK: [f32; 4] = [0.875, 0.125, 0.125, 1.0];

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

    fn covered(&self) -> Vec<bool> {
        self.depth.iter().map(|&d| d > 0.0).collect()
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

fn hole_fill() -> HoleFillPass {
    HoleFillPass::new(ctx(), &composer(), N, N).unwrap()
}

/// A plane rectangle `[6, 26)^2` at depth 2 with a few holes cut in.
fn plane_with_holes() -> (Img, Vec<(usize, usize)>) {
    let mut img = Img::empty();
    img.fill_rect(6, 6, 26, 26, PLANE, 2.0);
    let holes = vec![(10, 10), (15, 20), (20, 8), (17, 14), (18, 14)];
    for &(x, y) in &holes {
        img.set(x, y, [0.0; 4], 0.0);
    }
    (img, holes)
}

fn in_plane(x: usize, y: usize) -> bool {
    (6..26).contains(&x) && (6..26).contains(&y)
}

#[test]
fn hole_fill_fills_holes_without_growing_the_edge() {
    let (img, holes) = plane_with_holes();
    let out = run(&mut hole_fill(), 1.0, &img);
    for &(x, y) in &holes {
        let (c, d) = out.at(x, y);
        assert_eq!(d, 2.0, "hole ({x},{y}) depth");
        for (got, want) in c.iter().zip(PLANE) {
            assert!((got - want).abs() < 1e-3, "hole ({x},{y}) colour {c:?}");
        }
    }
    for y in 0..NU {
        for x in 0..NU {
            if in_plane(x, y) {
                assert_eq!(out.at(x, y).1, 2.0, "plane ({x},{y})");
            } else {
                assert_eq!(out.at(x, y).1, 0.0, "grew at ({x},{y})");
            }
        }
    }
}

#[test]
fn hole_fill_single_iteration_fills_isolated_holes() {
    let (img, _) = plane_with_holes();
    let mut pass = hole_fill();
    pass.set_iterations(1);
    let out = run(&mut pass, 1.0, &img);
    for &(x, y) in &[(10, 10), (15, 20), (20, 8)] {
        assert_eq!(out.at(x, y).1, 2.0, "isolated hole ({x},{y})");
    }
    for y in 0..NU {
        for x in 0..NU {
            assert!(in_plane(x, y) || out.at(x, y).1 == 0.0);
        }
    }
}

#[test]
fn hole_fill_iteration_count_controls_how_deep_holes_close() {
    let mut img = Img::empty();
    img.fill_rect(6, 6, 26, 26, PLANE, 2.0);
    img.fill_rect(14, 14, 17, 17, [0.0; 4], 0.0);
    let mut pass = hole_fill();
    pass.set_iterations(1);
    let one = run(&mut pass, 1.0, &img);
    assert_eq!(
        one.at(15, 15).1,
        0.0,
        "centre of a 3x3 hole needs 3 iterations"
    );
    assert_eq!(one.at(14, 14).1, 2.0, "hole corner has 5 plane neighbours");
    assert_eq!(
        one.at(15, 14).1,
        0.0,
        "hole edge has only 3 plane neighbours"
    );
    pass.set_iterations(3);
    assert_eq!(pass.iterations(), 3);
    let three = run(&mut pass, 1.0, &img);
    for y in 14..17 {
        for x in 14..17 {
            assert_eq!(three.at(x, y).1, 2.0, "({x},{y})");
        }
    }
}

#[test]
fn hole_fill_keeps_the_silhouette_of_a_disc() {
    let mut img = Img::empty();
    for y in 0..NU {
        for x in 0..NU {
            let (dx, dy) = (x as i32 - 16, y as i32 - 16);
            if dx * dx + dy * dy <= 100 {
                img.set(x, y, PLANE, 2.0);
            }
        }
    }
    let out = run(&mut hole_fill(), 1.0, &img);
    let (before, after) = (img.covered(), out.covered());
    assert_eq!(before, after, "silhouette changed");
    assert!(before.iter().filter(|&&b| b).count() > 300);
}

#[test]
fn hole_fill_replaces_back_layer_leaks_and_keeps_real_steps() {
    let mut img = Img::empty();
    img.fill_rect(6, 6, 26, 26, PLANE, 2.0);
    let leaks = [(10, 10), (15, 20), (20, 8)];
    for &(x, y) in &leaks {
        img.set(x, y, BACK, 5.0);
    }
    let out = run(&mut hole_fill(), 1.0, &img);
    for &(x, y) in &leaks {
        let (c, d) = out.at(x, y);
        assert_eq!(d, 2.0, "leak ({x},{y}) depth");
        assert!(
            (c[0] - PLANE[0]).abs() < 1e-3 && (c[1] - PLANE[1]).abs() < 1e-3,
            "{c:?}"
        );
    }

    let mut step = Img::empty();
    step.fill_rect(0, 0, 16, NU, PLANE, 2.0);
    step.fill_rect(16, 0, NU, NU, BACK, 5.0);
    let out = run(&mut hole_fill(), 1.0, &step);
    assert_eq!(out, step, "a genuine depth step must survive exactly");
}

#[test]
fn hole_fill_decision_ignores_colour() {
    let (a, _) = plane_with_holes();
    let mut b = a.clone();
    for (i, c) in b.color.iter_mut().enumerate() {
        if c[3] > 0.0 {
            *c = [(i % 7) as f32 / 8.0, (i % 5) as f32 / 4.0, 0.5, 1.0];
        }
    }
    let da = run(&mut hole_fill(), 1.0, &a).depth;
    let db = run(&mut hole_fill(), 1.0, &b).depth;
    assert_eq!(da, db);
}
