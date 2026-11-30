//! Diagnostic: which floating-point building blocks does this GPU's shader compiler preserve?
//! Runs one compute shader over inputs read from a storage buffer (nothing is a compile-time
//! constant) and prints a table of experiments with the exact CPU value next to the GPU value.
//! It asserts nothing except that the shader ran; read the printed table.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout
)]

use pck_gpu::{ContextOptions, GpuContext};

/// Result slots per case.
const SLOTS: usize = 32;

const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> inp: array<u32>;
@group(0) @binding(1) var<storage, read_write> outb: array<f32>;

fn bx(x: f32, z: u32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ z); }
fn ba(x: f32, z: u32) -> f32 { return bitcast<f32>(bitcast<u32>(x) + z); }

fn two_sum_plain(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let bb = s - a;
    let t1 = s - bb;
    let t2 = a - t1;
    let t3 = b - bb;
    return vec2<f32>(s, t2 + t3);
}

fn two_sum_bx(a: f32, b: f32, z: u32) -> vec2<f32> {
    let s = bx(a + b, z);
    let bb = bx(s - a, z);
    let t1 = bx(s - bb, z);
    let t2 = bx(a - t1, z);
    let t3 = bx(b - bb, z);
    return vec2<f32>(s, bx(t2 + t3, z));
}

fn two_sum_ba(a: f32, b: f32, z: u32) -> vec2<f32> {
    let s = ba(a + b, z);
    let bb = ba(s - a, z);
    let t1 = ba(s - bb, z);
    let t2 = ba(a - t1, z);
    let t3 = ba(b - bb, z);
    return vec2<f32>(s, ba(t2 + t3, z));
}

fn fast_plain(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let t = s - a;
    return vec2<f32>(s, b - t);
}

fn fast_bx(a: f32, b: f32, z: u32) -> vec2<f32> {
    let s = bx(a + b, z);
    let t = bx(s - a, z);
    return vec2<f32>(s, bx(b - t, z));
}

fn split_plain(a: f32) -> vec2<f32> {
    let c = 4097.0 * a;
    let t = c - a;
    let hi = c - t;
    return vec2<f32>(hi, a - hi);
}

fn split_bx(a: f32, z: u32) -> vec2<f32> {
    let c = bx(4097.0 * a, z);
    let t = bx(c - a, z);
    let hi = bx(c - t, z);
    return vec2<f32>(hi, bx(a - hi, z));
}

fn mul_hi_lo(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(hi, lo);
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let a = bitcast<f32>(inp[4u * i]);
    let b = bitcast<f32>(inp[4u * i + 1u]);
    let z = inp[4u * i + 2u];
    let o = i * 32u;
    let sa = two_sum_plain(a, b);
    outb[o] = sa.x; outb[o + 1u] = sa.y;
    let sb = two_sum_bx(a, b, z);
    outb[o + 2u] = sb.x; outb[o + 3u] = sb.y;
    let sc = two_sum_ba(a, b, z);
    outb[o + 4u] = sc.x; outb[o + 5u] = sc.y;
    let fa = fast_plain(a, b);
    outb[o + 6u] = fa.x; outb[o + 7u] = fa.y;
    let fb = fast_bx(a, b, z);
    outb[o + 8u] = fb.x; outb[o + 9u] = fb.y;
    outb[o + 10u] = fma(a, b, -(a * b));
    outb[o + 11u] = fma(a, b, -bx(a * b, z));
    let pa = split_plain(a);
    outb[o + 12u] = pa.x; outb[o + 13u] = pa.y;
    let pb = split_bx(a, z);
    outb[o + 14u] = pb.x; outb[o + 15u] = pb.y;
    // Dekker two_prod from barrier splits.
    let sa2 = split_bx(a, z);
    let sb2 = split_bx(b, z);
    let p = bx(a * b, z);
    let e1 = bx(sa2.x * sb2.x, z);
    let e2 = bx(e1 - p, z);
    let e3 = bx(sa2.x * sb2.y, z);
    let e4 = bx(e2 + e3, z);
    let e5 = bx(sa2.y * sb2.x, z);
    let e6 = bx(e4 + e5, z);
    let e7 = bx(sa2.y * sb2.y, z);
    outb[o + 16u] = p;
    outb[o + 17u] = bx(e6 + e7, z);
    // Exact 24x24-bit mantissa product by integer limbs, as (hi, lo) with hi + lo == a * b.
    let ba_ = bitcast<u32>(a);
    let bb_ = bitcast<u32>(b);
    let ma = (ba_ & 0x7fffffu) | 0x800000u;
    let mb = (bb_ & 0x7fffffu) | 0x800000u;
    let k = i32((ba_ >> 23u) & 255u) - 150 + i32((bb_ >> 23u) & 255u) - 150;
    let pr = mul_hi_lo(ma, mb);
    let t = (pr.x << 8u) | (pr.y >> 24u);
    let r = pr.y & 0xffffffu;
    outb[o + 18u] = f32(t) * bitcast<f32>(u32(k + 24 + 127) << 23u);
    outb[o + 19u] = f32(r) * bitcast<f32>(u32(k + 127) << 23u);
}
"#;

static CTX: std::sync::LazyLock<GpuContext> = std::sync::LazyLock::new(|| {
    GpuContext::new_blocking(&ContextOptions::default())
        .unwrap_or_else(|e| panic!("fp_semantics needs a hardware GPU adapter: {e}"))
});

fn ctx() -> &'static GpuContext {
    &CTX
}

fn run(cases: &[(f32, f32)]) -> Vec<f32> {
    let ctx = ctx();
    let mut words = Vec::new();
    for (a, b) in cases {
        words.extend_from_slice(&[a.to_bits(), b.to_bits(), 0, 0]);
    }
    let in_bytes = (words.len() * 4) as u64;
    let out_bytes = (cases.len() * SLOTS * 4) as u64;
    let inp = ctx
        .create_buffer(
            "fp in",
            in_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )
        .unwrap();
    let out = ctx
        .create_buffer(
            "fp out",
            out_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .unwrap();
    ctx.queue
        .write_buffer(&inp, 0, bytemuck::cast_slice(&words));
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fp semantics"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("fp semantics"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fp semantics"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: inp.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out.as_entire_binding(),
            },
        ],
    });
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(cases.len() as u32, 1, 1);
    }
    ctx.queue.submit(Some(encoder.finish()));
    let bytes = ctx.read_buffer(&out, 0, out_bytes).unwrap();
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Required rows that came back LOST (the plain A, D and F rows are information only).
static LOST_REQUIRED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn row(exp: &str, pair: &str, expected: String, got: String, ok: bool) {
    let informational =
        exp.starts_with("A ") || exp == "D fast_two_sum plain" || exp == "F veltkamp split plain";
    if !ok && !informational {
        LOST_REQUIRED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
    println!(
        "{exp:<34} {pair:<26} expected {expected:<44} gpu {got:<44} {}",
        if ok { "OK" } else { "LOST" }
    );
}

fn pair_name(a: f32, b: f32) -> String {
    format!("({a:e}, {b:e})")
}

fn exact_sum(a: f32, b: f32) -> (f32, f32) {
    let s = a + b;
    let e = f64::from(a) + f64::from(b) - f64::from(s);
    (s, e as f32)
}

fn sig_bits(x: f32) -> u32 {
    if x == 0.0 {
        return 0;
    }
    let m = (x.to_bits() & 0x7f_ffff) | 0x80_0000;
    24 - m.trailing_zeros()
}

#[test]
fn print_fp_semantics_table() {
    let cases: [(f32, f32); 9] = [
        (16_777_216.0, 1.0),
        (1.0e6, 1.0e-3),
        (1.0e12, 1.0),
        (3.0, 1.0e-8),
        (16_777_215.0, 16_777_215.0),
        (4097.0, 4097.5),
        (1_000_001.0, 999_999.0),
        (16_777_215.0, 0.0),
        (123_456.79, 0.0),
    ];
    let r = run(&cases);
    assert_eq!(r.len(), cases.len() * SLOTS, "the shader did not run");
    let g = |i: usize, k: usize| r[i * SLOTS + k];
    println!();
    for (i, &(a, b)) in cases.iter().enumerate().take(4) {
        let (s, e) = exact_sum(a, b);
        let pn = pair_name(a, b);
        let exp = format!("s={s:e} e={e:e}");
        for (name, k) in [
            ("A two_sum plain", 0),
            ("B two_sum xor-barrier", 2),
            ("C two_sum add-barrier", 4),
        ] {
            let (gs, ge) = (g(i, k), g(i, k + 1));
            row(
                name,
                &pn,
                exp.clone(),
                format!("s={gs:e} e={ge:e}"),
                gs == s && ge == e,
            );
        }
        for (name, k) in [("D fast_two_sum plain", 6), ("D fast_two_sum barrier", 8)] {
            let (gs, ge) = (g(i, k), g(i, k + 1));
            row(
                name,
                &pn,
                exp.clone(),
                format!("s={gs:e} e={ge:e}"),
                gs == s && ge == e,
            );
        }
    }
    println!();
    for (i, &(a, b)) in cases.iter().enumerate().take(7).skip(4) {
        let pn = pair_name(a, b);
        let exact = f64::from(a) * f64::from(b);
        let resid = (exact - f64::from(a * b)) as f32;
        let exp = format!("resid={resid:e}");
        for (name, k) in [
            ("E fma(a,b,-(a*b)) plain", 10),
            ("E fma(a,b,-barrier(a*b))", 11),
        ] {
            let got = g(i, k);
            row(
                name,
                &pn,
                exp.clone(),
                format!("resid={got:e}"),
                got == resid,
            );
        }
        let (p, e) = (g(i, 16), g(i, 17));
        row(
            "G dekker two_prod (barrier splits)",
            &pn,
            format!("p={:e} e={resid:e}", a * b),
            format!("p={p:e} e={e:e}"),
            p == a * b && e == resid,
        );
        let (hi, lo) = (g(i, 18), g(i, 19));
        row(
            "H integer-limb product (hi, lo)",
            &pn,
            format!("hi+lo={exact:e}"),
            format!("hi={hi:e} lo={lo:e}"),
            f64::from(hi) + f64::from(lo) == exact,
        );
    }
    println!();
    for (i, &(a, _)) in cases.iter().enumerate().skip(7) {
        let pn = format!("({a:e})");
        for (name, k) in [
            ("F veltkamp split plain", 12),
            ("F veltkamp split barrier", 14),
        ] {
            let (hi, lo) = (g(i, k), g(i, k + 1));
            let ok = sig_bits(hi) <= 12 && f64::from(hi) + f64::from(lo) == f64::from(a);
            row(
                name,
                &pn,
                "hi<=12 bits, hi+lo==a".to_string(),
                format!("hi={hi:e} ({} bits) lo={lo:e}", sig_bits(hi)),
                ok,
            );
        }
    }
    println!();
    let lost = LOST_REQUIRED.load(std::sync::atomic::Ordering::SeqCst);
    assert_eq!(
        lost, 0,
        "{lost} required building blocks (barrier rows, fma, two_prod, integer product) were lost"
    );
}
