//! Readback staging is accounted in the memory ledger and bounded by the budget.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use pck_gpu::context::STAGING_CHUNK_BYTES;
use pck_gpu::post::PostChain;
use pck_gpu::targets::Targets;
use pck_gpu::{ContextOptions, GpuContext, GpuError, ShaderComposer};

const MIB: u64 = 1 << 20;

fn ctx(budget: Option<u64>) -> GpuContext {
    GpuContext::new_blocking(&ContextOptions {
        memory_budget_bytes: budget,
        ..ContextOptions::default()
    })
    .unwrap_or_else(|e| panic!("staging tests need a hardware GPU adapter: {e}"))
}

fn src(c: &GpuContext, bytes: u64) -> pck_gpu::context::TrackedBuffer {
    let b = c
        .create_buffer(
            "src",
            bytes,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        )
        .unwrap();
    let data: Vec<u8> = (0..bytes).map(|i| (i % 251) as u8).collect();
    c.queue.write_buffer(&b, 0, &data);
    b
}

#[test]
fn readback_is_refused_when_the_budget_is_exactly_live() {
    let probe = ctx(None);
    let _s = src(&probe, MIB);
    let live = probe.ledger.live_bytes();

    let c = ctx(Some(live));
    let s = src(&c, MIB);
    assert_eq!(c.ledger.live_bytes(), live);
    match c.read_buffer(&s, 0, 4096).unwrap_err() {
        GpuError::Budget {
            requested,
            live: l,
            budget,
        } => {
            assert_eq!((requested, l, budget), (4096, live, live));
        }
        other => panic!("expected Budget, got {other}"),
    }
    assert_eq!(c.ledger.live_bytes(), live);
    assert_eq!(c.ledger.peak_bytes(), live);
}

#[test]
fn one_staging_chunk_of_headroom_suffices_and_is_released() {
    let size = 3 * STAGING_CHUNK_BYTES;
    let base = {
        let p = ctx(None);
        let _s = src(&p, size);
        p.ledger.live_bytes()
    };
    let c = ctx(Some(base + STAGING_CHUNK_BYTES));
    let s = src(&c, size);
    assert_eq!(c.ledger.live_bytes(), base);
    // A read three chunks long streams through one chunk of staging.
    let got = c.read_buffer(&s, 0, size).unwrap();
    assert_eq!(got.len() as u64, size);
    assert!(got.iter().enumerate().all(|(i, b)| *b == (i % 251) as u8));
    assert_eq!(c.ledger.live_bytes(), base, "staging must be released");
    assert_eq!(
        c.ledger.peak_bytes(),
        base + STAGING_CHUNK_BYTES,
        "peak includes staging"
    );
    // Staging appears under its own category while alive.
    assert!(c
        .ledger
        .report()
        .iter()
        .all(|(l, _)| !l.starts_with("staging")));
}

#[test]
fn texture_readbacks_refuse_when_budget_is_full_and_stream_in_chunks() {
    let w = 1024u32;
    let h = 1024u32;
    let base = {
        let p = ctx(None);
        let _t = Targets::new(&p, w, h).unwrap();
        let _post = PostChain::new(&p, &ShaderComposer::new(), w, h).unwrap();
        p.ledger.live_bytes()
    };

    // Exact live budget: read_color, read_depth, and read_output must all return Budget error.
    let full = ctx(Some(base));
    let targets = Targets::new(&full, w, h).unwrap();
    let post = PostChain::new(&full, &ShaderComposer::new(), w, h).unwrap();
    assert_eq!(full.ledger.live_bytes(), base);
    assert!(matches!(
        targets.read_color(&full),
        Err(GpuError::Budget { .. })
    ));
    assert!(matches!(
        targets.read_depth(&full),
        Err(GpuError::Budget { .. })
    ));
    assert!(matches!(
        post.read_output(&full),
        Err(GpuError::Budget { .. })
    ));
    assert_eq!(full.ledger.live_bytes(), base);
    assert_eq!(full.ledger.peak_bytes(), base);

    // One chunk of headroom suffices to read back an 8 MiB Rgba16Float texture (1024x1024x8).
    let chunked = ctx(Some(base + STAGING_CHUNK_BYTES));
    let c_targets = Targets::new(&chunked, w, h).unwrap();
    let _c_post = PostChain::new(&chunked, &ShaderComposer::new(), w, h).unwrap();
    let mut enc = chunked
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    c_targets.clear(&mut enc, false);
    chunked.queue.submit(Some(enc.finish()));
    let colors = c_targets.read_color(&chunked).unwrap();
    assert_eq!(colors.len(), (w * h) as usize);
    let depths = c_targets.read_depth(&chunked).unwrap();
    assert_eq!(depths.len(), (w * h) as usize);
    assert_eq!(chunked.ledger.live_bytes(), base);
    assert!(chunked.ledger.peak_bytes() <= base + STAGING_CHUNK_BYTES);
}
