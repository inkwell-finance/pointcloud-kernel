//! Post chain core on a real GPU: output encode, chain mechanics, ordering, extension passes,
//! tonemap curves, energy compositing and depth forwarding.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::needless_range_loop, clippy::cast_possible_truncation)]

use pck_core::abi::GpuGlobals;
use pck_gpu::post::energy::{AdditiveMode, EnergyPass};
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::post::wgsl_pass::WgslPostPass;
use pck_gpu::post::{PostChain, PostFrame};
use pck_gpu::{ContextOptions, GpuContext, GpuError, ShaderComposer};

const W: u32 = 32;
const H: u32 = 16;
const N: usize = (W * H) as usize;

static CTX: std::sync::OnceLock<GpuContext> = std::sync::OnceLock::new();

fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("post tests need a hardware GPU adapter: {e}"))
    })
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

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

fn texture(format: wgpu::TextureFormat, bytes: &[u8], texel: u32) -> wgpu::TextureView {
    let c = ctx();
    let size = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let tex = c.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test source"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    c.queue.write_texture(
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

/// Source colour and depth views for `colors` / `depth` (one entry per pixel).
fn source(colors: &[[f32; 4]], depth: &[f32]) -> (wgpu::TextureView, wgpu::TextureView) {
    let mut cb = Vec::new();
    for px in colors {
        for v in px {
            cb.extend_from_slice(&f32_to_f16(*v).to_le_bytes());
        }
    }
    let db: Vec<u8> = depth.iter().flat_map(|d| d.to_le_bytes()).collect();
    (
        texture(wgpu::TextureFormat::Rgba16Float, &cb, 8),
        texture(wgpu::TextureFormat::R32Float, &db, 4),
    )
}

fn buffer(size: u64, usage: wgpu::BufferUsages, data: &[u8]) -> wgpu::Buffer {
    let c = ctx();
    let b = c.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test buffer"),
        size,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !data.is_empty() {
        c.queue.write_buffer(&b, 0, data);
    }
    b
}

/// Encodes and submits the chain once.
fn run(chain: &mut PostChain, colors: &[[f32; 4]], depth: &[f32], energy_words: &[[u32; 4]]) {
    let c = ctx();
    let (cv, dv) = source(colors, depth);
    let globals = buffer(
        std::mem::size_of::<GpuGlobals>() as u64,
        wgpu::BufferUsages::UNIFORM,
        &[],
    );
    let words: Vec<u8> = energy_words
        .iter()
        .flat_map(|w| w.iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    let energy = buffer((N * 16) as u64, wgpu::BufferUsages::STORAGE, &words);
    let frame = PostFrame {
        ctx: c,
        globals: &globals,
        energy: &energy,
        width: W,
        height: H,
        frame: 0,
    };
    let mut encoder = c
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    chain.encode(&frame, &cv, &dv, &mut encoder).unwrap();
    c.queue.submit(Some(encoder.finish()));
}

fn new_chain() -> PostChain {
    PostChain::new(ctx(), &ShaderComposer::new(), W, H).unwrap()
}

fn wgsl(name: &str, expr: &str) -> Box<WgslPostPass> {
    let body = format!(
        "fn post_pixel(color: vec4<f32>, depth: f32, coord: vec2<i32>) -> vec4<f32> {{ {expr} }}"
    );
    Box::new(WgslPostPass::new(ctx(), &ShaderComposer::new(), name, &body).unwrap())
}

const INVERT: &str = "return vec4<f32>(vec3<f32>(1.0) - color.rgb, 1.0);";

fn solid(c: [f32; 4]) -> Vec<[f32; 4]> {
    vec![c; N]
}

fn depth_zero() -> Vec<f32> {
    vec![0.0; N]
}

fn patterned() -> Vec<[f32; 4]> {
    (0..N)
        .map(|i| {
            [
                (i % 32) as f32 / 32.0,
                (i / 32) as f32 / 16.0,
                ((i * 7) % 16) as f32 / 16.0,
                1.0,
            ]
        })
        .collect()
}

#[test]
fn output_encode_patches() {
    let codes = [0u32, 10, 11, 32, 64, 128, 200, 255];
    let colors: Vec<[f32; 4]> = (0..N)
        .map(|i| {
            let l = srgb_to_linear(codes[i % 8] as f32 / 255.0);
            [l, l, l, 1.0]
        })
        .collect();
    let mut chain = new_chain();
    run(&mut chain, &colors, &depth_zero(), &vec![[0; 4]; N]);
    let out = chain.read_output(ctx()).unwrap();
    assert_eq!(out.len(), N * 4);
    for (i, px) in out.chunks_exact(4).enumerate() {
        for ch in &px[..3] {
            assert!(
                (i32::from(*ch) - codes[i % 8] as i32).abs() <= 1,
                "pixel {i}: got {ch} want {}",
                codes[i % 8]
            );
        }
        assert_eq!(px[3], 255);
    }
    run(
        &mut chain,
        &solid([0.5, 0.5, 0.5, 1.0]),
        &depth_zero(),
        &vec![[0; 4]; N],
    );
    let out = chain.read_output(ctx()).unwrap();
    assert!(out
        .chunks_exact(4)
        .all(|p| (i32::from(p[0]) - 188).abs() <= 1));
    chain.set_background([0.2, 0.0, 0.0]);
    run(
        &mut chain,
        &solid([0.0; 4]),
        &depth_zero(),
        &vec![[0; 4]; N],
    );
    let out = chain.read_output(ctx()).unwrap();
    for p in out.chunks_exact(4) {
        assert!((i32::from(p[0]) - 124).abs() <= 1, "red {}", p[0]);
        assert_eq!((p[1], p[2], p[3]), (0, 0, 255));
    }
}

#[test]
fn standard_chain_names() {
    let chain = PostChain::standard(ctx(), &ShaderComposer::new(), W, H).unwrap();
    assert_eq!(
        chain.names(),
        [
            "hole_fill",
            "coverage",
            "edl",
            "accumulate",
            "energy",
            "bloom",
            "tonemap"
        ]
    );
}

#[test]
fn chain_mechanics() {
    let mut chain = new_chain();
    assert!(chain.names().is_empty());
    chain.push(wgsl("a", "return color;"));
    chain.push(wgsl("c", "return color;"));
    chain
        .insert_before("c", wgsl("b", "return color;"))
        .unwrap();
    chain.insert_after("c", wgsl("d", "return color;")).unwrap();
    chain
        .insert_before("a", wgsl("z", "return color;"))
        .unwrap();
    assert_eq!(chain.names(), ["z", "a", "b", "c", "d"]);
    assert!(matches!(
        chain.insert_before("missing", wgsl("e", "return color;")),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        chain.insert_after("missing", wgsl("e", "return color;")),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        chain.insert_after("a", wgsl("d", "return color;")),
        Err(GpuError::InvalidInput(_))
    ));
    assert_eq!(chain.names().len(), 5);
    assert_eq!(chain.remove("b").unwrap().name(), "b");
    assert!(chain.remove("b").is_none());
    assert_eq!(chain.names(), ["z", "a", "c", "d"]);
    assert_eq!(chain.pass_mut("a").unwrap().name(), "a");
    assert!(chain.pass_mut("b").is_none());
    assert!(chain.typed_mut::<WgslPostPass>("c").is_some());
    assert!(chain.typed_mut::<TonemapPass>("c").is_none());
    assert!(chain.set_enabled("c", false));
    assert!(!chain.pass_mut("c").unwrap().enabled());
    assert!(!chain.set_enabled("nope", true));
}

#[test]
fn disabled_pass_is_skipped_and_toggle_restores() {
    let colors = patterned();
    let mut chain = new_chain();
    chain.push(wgsl("invert", INVERT));
    chain.set_enabled("invert", false);
    run(&mut chain, &colors, &depth_zero(), &vec![[0; 4]; N]);
    let baseline = chain.read_output(ctx()).unwrap();
    let mut plain = new_chain();
    run(&mut plain, &colors, &depth_zero(), &vec![[0; 4]; N]);
    assert_eq!(plain.read_output(ctx()).unwrap(), baseline);
    chain.set_enabled("invert", true);
    run(&mut chain, &colors, &depth_zero(), &vec![[0; 4]; N]);
    let inverted = chain.read_output(ctx()).unwrap();
    assert_ne!(inverted, baseline);
    chain.set_enabled("invert", false);
    run(&mut chain, &colors, &depth_zero(), &vec![[0; 4]; N]);
    assert_eq!(chain.read_output(ctx()).unwrap(), baseline);
}

#[test]
fn pass_order_matters() {
    let colors: Vec<[f32; 4]> = (0..N)
        .map(|i| {
            let v = (i % 16) as f32 / 32.0;
            [v, v * 0.5, 0.25, 1.0]
        })
        .collect();
    let add = "return vec4<f32>(color.rgb + vec3<f32>(0.25), color.a);";
    let mul = "return vec4<f32>(color.rgb * 2.0, color.a);";
    let mut chain = new_chain();
    chain.push(wgsl("add", add));
    chain.push(wgsl("mul", mul));
    run(&mut chain, &colors, &depth_zero(), &vec![[0; 4]; N]);
    let ab = chain.read_linear(ctx()).unwrap();
    let mut chain = new_chain();
    chain.push(wgsl("mul", mul));
    chain.push(wgsl("add", add));
    run(&mut chain, &colors, &depth_zero(), &vec![[0; 4]; N]);
    let ba = chain.read_linear(ctx()).unwrap();
    for ((c, x), y) in colors.iter().zip(&ab).zip(&ba) {
        for k in 0..3 {
            assert!((x[k] - (c[k] + 0.25) * 2.0).abs() < 2e-3);
            assert!((y[k] - (c[k] * 2.0 + 0.25)).abs() < 2e-3);
        }
    }
}

#[test]
fn third_party_inverter() {
    let colors = patterned();
    let mut chain = new_chain();
    chain.push(Box::new(
        TonemapPass::new(ctx(), &ShaderComposer::new(), W, H).unwrap(),
    ));
    chain
        .typed_mut::<TonemapPass>("tonemap")
        .unwrap()
        .set_mode(TonemapMode::Identity);
    run(&mut chain, &colors, &depth_zero(), &vec![[0; 4]; N]);
    let before = chain.read_linear(ctx()).unwrap();
    chain.push(wgsl("invert", INVERT));
    run(&mut chain, &colors, &depth_zero(), &vec![[0; 4]; N]);
    let after = chain.read_linear(ctx()).unwrap();
    let out = chain.read_output(ctx()).unwrap();
    for (i, (b, a)) in before.iter().zip(&after).enumerate() {
        for k in 0..3 {
            assert!((a[k] - (1.0 - b[k])).abs() < 2e-3, "pixel {i} ch {k}");
            let want = (linear_to_srgb(1.0 - colors[i][k]) * 255.0).round() as i32;
            assert!(
                (i32::from(out[i * 4 + k]) - want).abs() <= 1,
                "code {i} {k}"
            );
        }
    }
}

fn tone(mode: TonemapMode, exposure: f32, input: &[f32]) -> Vec<f32> {
    let colors: Vec<[f32; 4]> = (0..N)
        .map(|i| {
            let v = input.get(i).copied().unwrap_or(0.0);
            [v, v, v, 1.0]
        })
        .collect();
    let mut chain = new_chain();
    chain.push(Box::new(
        TonemapPass::new(ctx(), &ShaderComposer::new(), W, H).unwrap(),
    ));
    let t = chain.typed_mut::<TonemapPass>("tonemap").unwrap();
    t.set_mode(mode);
    t.set_exposure(exposure);
    assert_eq!(t.mode(), mode);
    run(&mut chain, &colors, &depth_zero(), &vec![[0; 4]; N]);
    chain
        .read_linear(ctx())
        .unwrap()
        .iter()
        .take(input.len())
        .map(|p| p[0])
        .collect()
}

#[test]
fn tonemap_curves() {
    let input: Vec<f32> = (1..=16).map(|k| k as f32 * 0.125).collect();
    let id = tone(TonemapMode::Identity, 1.0, &input);
    assert_eq!(id, input);
    let aces = |x: f32| ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
    for (mode, f) in [
        (TonemapMode::Filmic, aces as fn(f32) -> f32),
        (
            TonemapMode::Exposure,
            (|x: f32| 1.0 - (-x).exp()) as fn(f32) -> f32,
        ),
    ] {
        let out = tone(mode, 1.0, &input);
        for (x, y) in input.iter().zip(&out) {
            assert!((y - f(*x)).abs() < 2e-3, "{mode:?} at {x}: {y}");
        }
        assert!(out.windows(2).all(|w| w[1] > w[0]), "{mode:?} monotonic");
        let (t1, t2) = (out[7], out[15]);
        assert!(t2 / t1 < 2.0, "{mode:?} ratio");
        assert!(2.0 - t2 > 1.0 - t1, "{mode:?} compresses the peak more");
    }
}

fn run_energy(mode: AdditiveMode, base: [f32; 4], words: [u32; 4]) -> Vec<[f32; 4]> {
    let mut chain = new_chain();
    chain.push(Box::new(
        EnergyPass::new(ctx(), &ShaderComposer::new(), W, H).unwrap(),
    ));
    chain
        .typed_mut::<EnergyPass>("energy")
        .unwrap()
        .set_mode(mode);
    run(&mut chain, &solid(base), &depth_zero(), &vec![words; N]);
    chain.read_linear(ctx()).unwrap()
}

#[test]
fn energy_linear() {
    let words = [1024, 2048, 4096, 4096];
    let out = run_energy(AdditiveMode::Linear, [0.0; 4], words);
    for p in &out {
        assert!(
            (p[0] - 0.25).abs() < 1e-3 && (p[1] - 0.5).abs() < 1e-3 && (p[2] - 1.0).abs() < 1e-3
        );
        assert!((p[3] - 1.0).abs() < 1e-3);
    }
    let out = run_energy(AdditiveMode::Linear, [0.125, 0.25, 0.5, 1.0], words);
    for p in &out {
        assert!(
            (p[0] - 0.375).abs() < 1e-3 && (p[1] - 0.75).abs() < 1e-3 && (p[2] - 1.5).abs() < 2e-3
        );
    }
}

#[test]
fn energy_canvas() {
    let out = run_energy(AdditiveMode::Canvas, [0.0; 4], [2048, 2048, 2048, 1024]);
    let want = srgb_to_linear(0.125);
    for p in &out {
        assert!((p[0] - want).abs() < 1e-3, "got {} want {want}", p[0]);
        assert!((p[3] - 0.25).abs() < 1e-3);
    }
    let out = run_energy(AdditiveMode::Canvas, [0.0; 4], [12288, 12288, 12288, 8192]);
    for p in &out {
        assert!((p[0] - 1.0).abs() < 1e-3 && (p[3] - 1.0).abs() < 1e-3);
    }
    for mode in [AdditiveMode::Linear, AdditiveMode::Canvas] {
        let base = [0.125, 0.25, 0.5, 1.0];
        for p in run_energy(mode, base, [0; 4]) {
            assert_eq!(p, base, "{mode:?}");
        }
    }
}

#[test]
fn shader_error_names_the_pass() {
    let r = WgslPostPass::new(ctx(), &ShaderComposer::new(), "broken", "this is not wgsl");
    match r {
        Err(GpuError::Shader { name, .. }) => assert_eq!(name, "broken"),
        Err(e) => panic!("wrong error {e}"),
        Ok(_) => panic!("broken shader compiled"),
    }
}

#[test]
fn depth_is_forwarded() {
    let depth: Vec<f32> = (0..N).map(|i| 0.5 + i as f32 * 0.25).collect();
    let mut chain = new_chain();
    chain.push(wgsl("invert", INVERT));
    chain.push(wgsl("again", INVERT));
    run(&mut chain, &patterned(), &depth, &vec![[0; 4]; N]);
    assert_eq!(chain.read_depth(ctx()).unwrap(), depth);
}

/// Checks one struct of `src` against its Rust size and `(field, offset, size)` layout.
fn reflect(src: &str, name: &str, size: usize, layout: &[(&str, usize, usize)]) {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {e}"));
    let ty = module
        .types
        .iter()
        .find(|(_, t)| t.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("type {name} missing"))
        .1;
    let naga::TypeInner::Struct { members, span } = &ty.inner else {
        panic!("{name} is not a struct");
    };
    assert_eq!(*span as usize, size, "{name} span");
    assert_eq!(members.len(), layout.len(), "{name} member count");
    for (m, (fname, offset, fsize)) in members.iter().zip(layout) {
        assert_eq!(m.name.as_deref(), Some(*fname), "{name} member name");
        assert_eq!(m.offset as usize, *offset, "{name}.{fname} offset");
        let msize = module.types[m.ty].inner.size(module.to_ctx());
        assert_eq!(msize as usize, *fsize, "{name}.{fname} size");
    }
}

#[test]
fn every_shared_layout_matches_its_wgsl_reflection() {
    use pck_gpu::post::energy::EnergyParams;
    use pck_gpu::post::hole_fill::HoleFillParams;
    use pck_gpu::post::tonemap::TonemapParams;
    use std::mem::size_of;
    let prelude = pck_core::abi::wgsl_prelude();
    let abi = pck_core::abi::abi_structs();
    assert_eq!(abi.len(), 7);
    for (name, size, layout) in &abi {
        reflect(&prelude, name, *size, layout);
    }
    let records = pck_gpu::records::record_structs();
    assert_eq!(records.len(), 3);
    for (name, size, layout) in &records {
        let src = match *name {
            "PointEval" => pck_gpu::records::GpuPointEval::wgsl(),
            "ProbeQuery" => pck_gpu::records::GpuProbeQuery::wgsl(),
            "CaptureRecord" => pck_gpu::records::GpuCaptureRecord::wgsl(),
            other => panic!("record {other} has no reflection source"),
        };
        reflect(&src, name, *size, layout);
    }
    type Own<'a> = (&'a str, usize, Vec<(&'a str, usize, usize)>, String);
    let own: [Own<'_>; 3] = [
        (
            TonemapParams::WGSL_NAME,
            size_of::<TonemapParams>(),
            TonemapParams::layout(),
            TonemapParams::wgsl(),
        ),
        (
            EnergyParams::WGSL_NAME,
            size_of::<EnergyParams>(),
            EnergyParams::layout(),
            EnergyParams::wgsl(),
        ),
        (
            HoleFillParams::WGSL_NAME,
            size_of::<HoleFillParams>(),
            HoleFillParams::layout(),
            HoleFillParams::wgsl(),
        ),
    ];
    for (name, size, layout, src) in &own {
        reflect(src, name, *size, layout);
    }
    assert_eq!(size_of::<TonemapParams>(), 16);
    assert_eq!(size_of::<EnergyParams>(), 16);
}
