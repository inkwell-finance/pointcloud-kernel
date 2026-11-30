//! Coverage resolve on a real GPU: count-based blending of silhouette and depth-edge pixels.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_core::abi::GpuGlobals;
use pck_gpu::post::coverage::CoveragePass;
use pck_gpu::post::{PostChain, PostFrame};
use pck_gpu::{ContextOptions, GpuContext, ShaderComposer};

const N: u32 = 32;
const NU: usize = N as usize;
const TOL: f32 = 0.01;
const SURFACE: [f32; 4] = [0.5, 0.25, 0.75, 1.0];
const NEAR: [f32; 4] = [0.5, 0.25, 0.75, 1.0];
const FAR: [f32; 4] = [0.125, 0.875, 0.375, 1.0];

fn ctx() -> &'static GpuContext {
    static CTX: std::sync::OnceLock<GpuContext> = std::sync::OnceLock::new();
    CTX.get_or_init(
        || match GpuContext::new_blocking(&ContextOptions::default()) {
            Ok(c) => c,
            Err(e) => panic!("no usable GPU adapter for the GPU tests: {e}"),
        },
    )
}

/// Round-to-nearest f32 to half-float bits (values here are normal and in range).
fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    if exp == 0 {
        return sign;
    }
    let e = (exp - 127 + 15) as u32;
    let mut h = (e << 10) | ((b & 0x7f_ffff) >> 13);
    let rem = b & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

/// Synthetic resolved image: linear colour, view depth and raw sample count per pixel.
#[derive(Clone)]
struct Scene {
    color: Vec<[f32; 4]>,
    depth: Vec<f32>,
    counts: Vec<u32>,
}

impl Scene {
    fn empty() -> Self {
        Self {
            color: vec![[0.0; 4]; NU * NU],
            depth: vec![0.0; NU * NU],
            counts: vec![0; NU * NU],
        }
    }

    fn set(&mut self, x: usize, y: usize, color: [f32; 4], depth: f32, count: u32) {
        let i = y * NU + x;
        self.color[i] = color;
        self.depth[i] = depth;
        self.counts[i] = count;
    }

    fn rect(
        &mut self,
        xs: std::ops::Range<usize>,
        ys: std::ops::Range<usize>,
        c: [f32; 4],
        d: f32,
    ) {
        for y in ys {
            for x in xs.clone() {
                self.set(x, y, c, d, 8);
            }
        }
    }

    fn count(&mut self, x: usize, y: usize, n: u32) {
        self.counts[y * NU + x] = n;
    }

    fn color_at(&self, x: usize, y: usize) -> [f32; 4] {
        self.color[y * NU + x]
    }
}

struct Options {
    enabled: bool,
    with_counts: bool,
    background: [f32; 3],
}

const ON: Options = Options {
    enabled: true,
    with_counts: true,
    background: [0.0; 3],
};

fn upload(
    ctx: &GpuContext,
    format: wgpu::TextureFormat,
    bytes: &[u8],
    texel: u32,
) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: N,
        height: N,
        depth_or_array_layers: 1,
    };
    let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("coverage test source"),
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
            bytes_per_row: Some(N * texel),
            rows_per_image: Some(N),
        },
        size,
    );
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn buffer(ctx: &GpuContext, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("coverage test buffer"),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Runs a chain holding only the coverage pass; returns the linear colour and the depth that
/// reached the output encode.
fn render(scene: &Scene, opts: &Options) -> (Vec<[f32; 4]>, Vec<f32>) {
    let ctx = ctx();
    let composer = ShaderComposer::new();
    let mut chain = PostChain::new(ctx, &composer, N, N).unwrap();
    chain.push(Box::new(CoveragePass::new(ctx, &composer, N, N).unwrap()));
    chain.set_enabled("coverage", opts.enabled);
    chain.set_background(opts.background);
    if opts.with_counts {
        let acc = buffer(
            ctx,
            u64::from(N) * u64::from(N) * 20,
            wgpu::BufferUsages::STORAGE,
        );
        let mut words = vec![0u32; NU * NU * 5];
        for (pix, n) in scene.counts.iter().enumerate() {
            words[5 * pix + 3] = *n;
        }
        ctx.queue
            .write_buffer(&acc, 0, bytemuck::cast_slice(&words));
        chain
            .typed_mut::<CoveragePass>("coverage")
            .unwrap()
            .set_counts(Some(acc));
    }
    let color_bytes: Vec<u8> = scene
        .color
        .iter()
        .flatten()
        .flat_map(|&v| f16_bits(v).to_le_bytes())
        .collect();
    let depth_bytes: Vec<u8> = scene.depth.iter().flat_map(|d| d.to_le_bytes()).collect();
    let color = upload(ctx, wgpu::TextureFormat::Rgba16Float, &color_bytes, 8);
    let depth = upload(ctx, wgpu::TextureFormat::R32Float, &depth_bytes, 4);
    let mut globals = GpuGlobals::default();
    globals.density[2] = TOL;
    let globals_buf = buffer(
        ctx,
        std::mem::size_of::<GpuGlobals>() as u64,
        wgpu::BufferUsages::UNIFORM,
    );
    ctx.queue
        .write_buffer(&globals_buf, 0, bytemuck::bytes_of(&globals));
    let energy = buffer(
        ctx,
        u64::from(N) * u64::from(N) * 16,
        wgpu::BufferUsages::STORAGE,
    );
    let frame = PostFrame {
        ctx,
        globals: &globals_buf,
        energy: &energy,
        width: N,
        height: N,
        frame: 0,
    };
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    chain.encode(&frame, &color, &depth, &mut encoder).unwrap();
    ctx.queue.submit(Some(encoder.finish()));
    (
        chain.read_linear(ctx).unwrap(),
        chain.read_depth(ctx).unwrap(),
    )
}

fn close(got: [f32; 4], want: [f32; 3], what: &str) {
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-3, "{what}: got {got:?}, want {want:?}");
    }
}

fn scaled(c: [f32; 4], k: f32) -> [f32; 3] {
    [c[0] * k, c[1] * k, c[2] * k]
}

/// A rectangle with counts 8 inside and 4 / 2 along two stretches of its left edge column.
fn edge_column() -> Scene {
    let mut s = Scene::empty();
    s.rect(8..24, 8..24, SURFACE, 2.0);
    for y in 12..16 {
        s.count(8, y, 4);
    }
    for y in 16..20 {
        s.count(8, y, 2);
    }
    s
}

/// Near surface on the left, far surface on the right; the near edge column has count 4.
fn step() -> Scene {
    let mut s = Scene::empty();
    s.rect(0..16, 0..NU, NEAR, 2.0);
    s.rect(16..NU, 0..NU, FAR, 5.0);
    for y in 10..20 {
        s.count(15, y, 4);
    }
    s
}

fn line() -> Scene {
    let mut s = Scene::empty();
    for y in 4..28 {
        for x in 15..17 {
            s.set(x, y, SURFACE, 2.0, 4);
        }
    }
    s
}

#[test]
fn uniform_counts_leave_the_image_bit_identical() {
    let mut s = Scene::empty();
    s.rect(8..24, 8..24, SURFACE, 2.0);
    let (on, _) = render(&s, &ON);
    assert_eq!(
        on, s.color,
        "full-count edges keep alpha 1: nothing changes"
    );
}

#[test]
fn interior_pixels_are_bit_identical_with_the_pass_on_and_off() {
    let s = edge_column();
    let (on, _) = render(&s, &ON);
    let (off, _) = render(
        &s,
        &Options {
            enabled: false,
            ..ON
        },
    );
    for y in 0..NU {
        for x in 0..NU {
            if (8..24).contains(&x) && (8..24).contains(&y) && x != 8 {
                assert_eq!(on[y * NU + x], off[y * NU + x], "({x},{y})");
            }
        }
    }
}

#[test]
fn edge_column_blends_by_count_over_black() {
    let s = edge_column();
    let (on, _) = render(&s, &ON);
    for y in 12..16 {
        close(on[y * NU + 8], scaled(SURFACE, 0.5), "count 4 of 8");
    }
    for y in 16..20 {
        close(on[y * NU + 8], scaled(SURFACE, 0.25), "count 2 of 8");
    }
    for y in 0..NU {
        for x in 0..NU {
            let changed = x == 8 && (12..20).contains(&y);
            if !changed {
                assert_eq!(
                    on[y * NU + x],
                    s.color_at(x, y),
                    "({x},{y}) must be untouched"
                );
            }
        }
    }
}

#[test]
fn edge_column_blends_towards_the_background_colour() {
    let s = edge_column();
    let background = [0.0, 0.0, 1.0];
    let (on, _) = render(&s, &Options { background, ..ON });
    let want = [SURFACE[0] * 0.5, SURFACE[1] * 0.5, SURFACE[2] * 0.5 + 0.5];
    close(on[13 * NU + 8], want, "half coverage over blue");
}

#[test]
fn near_far_edge_blends_towards_the_far_surface() {
    let s = step();
    let (on, _) = render(&s, &ON);
    let want = [
        0.5 * NEAR[0] + 0.5 * FAR[0],
        0.5 * NEAR[1] + 0.5 * FAR[1],
        0.5 * NEAR[2] + 0.5 * FAR[2],
    ];
    for y in 10..20 {
        close(on[y * NU + 15], want, "near edge pixel");
    }
    for y in 0..NU {
        for x in 16..NU {
            assert_eq!(on[y * NU + x], FAR, "far pixel ({x},{y}) must not change");
        }
        for x in 0..15 {
            assert_eq!(on[y * NU + x], NEAR, "near interior ({x},{y})");
        }
    }
}

#[test]
fn depth_is_bit_identical_with_the_pass_on_and_off() {
    for s in [edge_column(), step(), line()] {
        let (_, on) = render(&s, &ON);
        let (_, off) = render(
            &s,
            &Options {
                enabled: false,
                ..ON
            },
        );
        assert_eq!(on, off);
        assert_eq!(on, s.depth);
    }
}

#[test]
fn thin_lines_without_interior_references_are_unchanged() {
    let s = line();
    let (on, _) = render(&s, &ON);
    assert_eq!(on, s.color);
}

#[test]
fn disabling_the_pass_reproduces_the_input_byte_for_byte() {
    for s in [edge_column(), step(), line()] {
        let (off, _) = render(
            &s,
            &Options {
                enabled: false,
                ..ON
            },
        );
        assert_eq!(off, s.color);
    }
}

#[test]
fn fast_mode_has_no_counts_and_changes_nothing() {
    for s in [edge_column(), step(), line()] {
        let (out, _) = render(
            &s,
            &Options {
                with_counts: false,
                ..ON
            },
        );
        assert_eq!(out, s.color);
    }
}

#[test]
fn pass_reports_name_and_toggles() {
    use pck_gpu::post::PostPass;
    let mut pass = CoveragePass::new(ctx(), &ShaderComposer::new(), N, N).unwrap();
    assert_eq!(pass.name(), "coverage");
    assert!(pass.enabled());
    assert!(!pass.writes_depth());
    pass.set_enabled(false);
    assert!(!pass.enabled());
}
