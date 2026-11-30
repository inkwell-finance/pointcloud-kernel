//! Real-GPU tests of the context, memory ledger and scene buffers.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use bytemuck::Zeroable;
use pck_core::abi::{GpuGlobals, GpuObject};
use pck_core::atlas::Atlas;
use pck_core::testing::{grid_atlas, square_atlas, triangle_atlas};
use pck_gpu::context::{ContextOptions, GpuContext};
use pck_gpu::scene::{AtlasHandle, SceneBuffers, SceneCapacity};
use pck_gpu::GpuError;

const MIB: u64 = 1 << 20;

fn ctx_with(opts: &ContextOptions) -> GpuContext {
    match GpuContext::new_blocking(opts) {
        Ok(c) => c,
        Err(e) => panic!("no usable GPU adapter for the GPU tests: {e}"),
    }
}

fn ctx() -> GpuContext {
    ctx_with(&ContextOptions::default())
}

fn read(ctx: &GpuContext, buf: &wgpu::Buffer, elem: usize, base: u32, count: u32) -> Vec<u8> {
    let off = u64::from(base) * elem as u64;
    let len = u64::from(count) * elem as u64;
    ctx.read_buffer(buf, off, len).unwrap()
}

fn assert_atlas_at(ctx: &GpuContext, scene: &SceneBuffers, atlas: &Atlas, h: AtlasHandle) {
    let b = scene.buffers();
    assert_eq!(
        scene.read_prims(ctx, h.prim_base, h.prim_count).unwrap(),
        bytemuck::cast_slice::<_, u8>(&atlas.prims)
    );
    assert_eq!(
        read(ctx, b.fragments, 16, h.frag_base, h.frag_count),
        bytemuck::cast_slice::<_, u8>(&atlas.fragments)
    );
    assert_eq!(
        read(ctx, b.atoms, 32, h.atom_base, h.atom_count),
        bytemuck::cast_slice::<_, u8>(&atlas.atoms)
    );
}

#[test]
fn context_reports_real_hardware() {
    let c = ctx();
    assert!(!c.caps.adapter_name.is_empty());
    assert_ne!(c.caps.device_type, "Cpu");
    assert!(c.caps.max_buffer_size >= 128 * MIB);
    let c2 = ctx_with(&ContextOptions {
        force_no_int64: true,
        ..ContextOptions::default()
    });
    assert!(!c2.caps.int64_atomics);
}

#[test]
fn ledger_tracks_exact_bytes() {
    let c = ctx();
    let before = c.ledger.live_bytes();
    let buf = c
        .create_buffer("ledger-test", MIB, wgpu::BufferUsages::COPY_DST)
        .unwrap();
    assert_eq!(buf.size(), MIB);
    assert_eq!(c.ledger.live_bytes(), before + 1_048_576);
    assert!(c.ledger.peak_bytes() >= c.ledger.live_bytes());
    assert!(c
        .ledger
        .report()
        .contains(&("ledger-test".to_owned(), 1_048_576)));
    drop(buf);
    assert_eq!(c.ledger.live_bytes(), before);
    assert!(c.ledger.peak_bytes() >= before + MIB);
    c.ledger.reset_peak();
    assert_eq!(c.ledger.peak_bytes(), before);
}

#[test]
fn buffer_sizes_round_up_to_multiple_of_four() {
    let c = ctx();
    let a = c
        .create_buffer("tiny", 1, wgpu::BufferUsages::COPY_DST)
        .unwrap();
    let b = c
        .create_buffer("odd", 10, wgpu::BufferUsages::COPY_DST)
        .unwrap();
    assert_eq!(a.size(), 4);
    assert_eq!(b.size(), 12);
}

#[test]
fn budget_refuses_oversized_buffer() {
    let c = ctx_with(&ContextOptions {
        memory_budget_bytes: Some(8 * MIB),
        ..ContextOptions::default()
    });
    assert_eq!(c.ledger.budget(), Some(8 * MIB));
    let live = c.ledger.live_bytes();
    let err = c
        .create_buffer("too-big", 16 * MIB, wgpu::BufferUsages::COPY_DST)
        .err()
        .unwrap();
    match err {
        GpuError::Budget {
            requested, budget, ..
        } => {
            assert_eq!(requested, 16 * MIB);
            assert_eq!(budget, 8 * MIB);
        }
        other => panic!("expected Budget, got {other}"),
    }
    assert_eq!(c.ledger.live_bytes(), live);
}

#[test]
fn textures_are_tracked_over_the_mip_chain() {
    let c = ctx();
    let before = c.ledger.live_bytes();
    let tex = c
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("mips"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 3,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .unwrap();
    // 4x4 + 2x2 + 1x1 texels at 4 bytes each.
    assert_eq!(tex.size(), (16 + 4 + 1) * 4);
    assert_eq!(c.ledger.live_bytes(), before + 84);
    drop(tex);
    assert_eq!(c.ledger.live_bytes(), before);
}

#[test]
fn atlases_get_cumulative_bases_and_exact_bytes() {
    let c = ctx();
    let mut scene = SceneBuffers::new(&c).unwrap();
    let a = triangle_atlas();
    let b = square_atlas();
    let ha = scene.add_atlas(&c, &a).unwrap();
    let hb = scene.add_atlas(&c, &b).unwrap();
    assert_eq!((ha.prim_base, ha.frag_base, ha.atom_base), (0, 0, 0));
    assert_eq!(hb.prim_base, ha.prim_count);
    assert_eq!(hb.frag_base, ha.frag_count);
    assert_eq!(hb.atom_base, ha.atom_count);
    assert_eq!(ha.atoms_log2, a.atoms_log2);
    assert_eq!(ha.as_abi(), [0, 0, 0, a.atoms_log2]);
    assert_eq!(usize::try_from(hb.prim_count).unwrap(), b.prims.len());
    assert_atlas_at(&c, &scene, &a, ha);
    assert_atlas_at(&c, &scene, &b, hb);
    assert_eq!(u64::from(ha.prim_count + hb.prim_count), scene.used().prims);
    assert!(c.take_device_error().is_none());
}

#[test]
fn growth_preserves_data_and_bumps_generation() {
    let c = ctx();
    let cap = SceneCapacity {
        prims: 4,
        fragments: 4,
        atoms: 4,
        ..SceneCapacity::default()
    };
    let mut scene = SceneBuffers::with_capacity(&c, cap).unwrap();
    let sq = square_atlas();
    let hs = scene.add_atlas(&c, &sq).unwrap();
    let gen_before = scene.generation();
    let grid = grid_atlas(6, 1);
    let hg = scene.add_atlas(&c, &grid).unwrap();
    assert!(scene.generation() > gen_before);
    assert!(scene.capacity().prims >= scene.used().prims);
    assert!(scene.capacity().atoms >= scene.used().atoms);
    assert_atlas_at(&c, &scene, &sq, hs);
    assert_atlas_at(&c, &scene, &grid, hg);
    assert!(c.take_device_error().is_none());
}

#[test]
fn incremental_upload_respects_byte_budget() {
    let c = ctx();
    let mut scene = SceneBuffers::new(&c).unwrap();
    let atlas = grid_atlas(8, 2);
    let total =
        (atlas.prims.len() * 64 + atlas.fragments.len() * 16 + atlas.atoms.len() * 32) as u64;
    assert!(
        total > 3 * 4096,
        "fixture too small to test pumping: {total}"
    );
    let up = scene.begin_atlas(&c, Arc::new(atlas.clone())).unwrap();
    assert_eq!(up.remaining_bytes(), total);
    assert!(!up.is_complete());
    let mut sum = 0;
    let mut calls = 0;
    while !up.is_complete() {
        let before = up.remaining_bytes();
        let n = scene.pump_uploads(&c, 4096);
        assert!(n > 0 && n <= 4096 + 64, "wrote {n}");
        assert_eq!(up.remaining_bytes(), before - n);
        assert_eq!(scene.upload_complete(&up), up.remaining_bytes() == 0);
        sum += n;
        calls += 1;
        assert!(calls < 100_000);
    }
    assert_eq!(sum, total);
    assert!(calls > 2);
    assert_eq!(scene.pump_uploads(&c, 4096), 0);
    assert_atlas_at(&c, &scene, &atlas, up.handle());
}

#[test]
fn words_append_and_update_within_range() {
    let c = ctx();
    let mut scene = SceneBuffers::new(&c).unwrap();
    let w0 = scene.add_words(&c, &[1, 2, 3, 4]).unwrap();
    let w1 = scene.add_words(&c, &[10, 20]).unwrap();
    assert_eq!((w0, w1), (0, 4));
    let rd = |scene: &SceneBuffers| -> Vec<u32> {
        let bytes = c.read_buffer(scene.buffers().words, 0, 24).unwrap();
        bytemuck::cast_slice::<u8, u32>(&bytes).to_vec()
    };
    assert_eq!(rd(&scene), vec![1, 2, 3, 4, 10, 20]);
    scene.update_words(&c, 1, &[7, 8]).unwrap();
    assert_eq!(rd(&scene), vec![1, 7, 8, 4, 10, 20]);
    let err = scene.update_words(&c, 5, &[1, 2]).unwrap_err();
    assert!(matches!(err, GpuError::InvalidInput(_)), "{err}");
    assert_eq!(rd(&scene), vec![1, 7, 8, 4, 10, 20]);
}

#[test]
fn objects_and_globals_round_trip() {
    let c = ctx();
    let mut scene = SceneBuffers::new(&c).unwrap();
    let objs: Vec<GpuObject> = (0..3u32)
        .map(|i| {
            let mut o = GpuObject::zeroed();
            o.atlas_a = [i, i + 1, i + 2, i + 3];
            o.params[7] = [f32::from(u8::try_from(i).unwrap()), 0.5, -1.0, 2.0];
            o.bound = [1.0, 2.0, 3.0, 4.0 + f32::from(u8::try_from(i).unwrap())];
            o
        })
        .collect();
    scene.set_objects(&c, &objs).unwrap();
    assert_eq!(scene.object_count(), 3);
    let obj_bytes = std::mem::size_of::<GpuObject>() as u64;
    let bytes = c
        .read_buffer(scene.buffers().objects, 0, 3 * obj_bytes)
        .unwrap();
    assert_eq!(bytes, bytemuck::cast_slice::<_, u8>(&objs));
    scene.set_objects(&c, &[]).unwrap();
    assert_eq!(scene.object_count(), 0);

    let mut g = GpuGlobals::zeroed();
    g.cam_pos = [1.0, 2.0, 3.0, 4.0];
    g.counts = [3, 5, 7, 9];
    scene.set_globals(&c, &g);
    let bytes = c
        .read_buffer(
            scene.buffers().globals,
            0,
            std::mem::size_of::<GpuGlobals>() as u64,
        )
        .unwrap();
    assert_eq!(bytes, bytemuck::bytes_of(&g));
}

#[test]
fn objects_grow_past_initial_capacity() {
    let c = ctx();
    let cap = SceneCapacity {
        objects: 2,
        ..SceneCapacity::default()
    };
    let mut scene = SceneBuffers::with_capacity(&c, cap).unwrap();
    let gen_before = scene.generation();
    let objs: Vec<GpuObject> = (0..5u32)
        .map(|i| {
            let mut o = GpuObject::zeroed();
            o.ids = [i, 0, 0, 0];
            o
        })
        .collect();
    scene.set_objects(&c, &objs).unwrap();
    assert!(scene.generation() > gen_before);
    assert_eq!(scene.object_count(), 5);
    let obj_bytes = std::mem::size_of::<GpuObject>() as u64;
    let bytes = c
        .read_buffer(scene.buffers().objects, 0, 5 * obj_bytes)
        .unwrap();
    assert_eq!(bytes, bytemuck::cast_slice::<_, u8>(&objs));
}

#[test]
fn reserve_over_budget_fails_and_scene_stays_usable() {
    let c = ctx_with(&ContextOptions {
        memory_budget_bytes: Some(32 * MIB),
        ..ContextOptions::default()
    });
    let mut scene = SceneBuffers::new(&c).unwrap();
    let live = c.ledger.live_bytes();
    let gen_before = scene.generation();
    // 1 Mi prims at 64 bytes is 64 MiB.
    let err = scene
        .reserve(
            &c,
            SceneCapacity {
                prims: 1 << 20,
                ..SceneCapacity::default()
            },
        )
        .unwrap_err();
    assert!(matches!(err, GpuError::Budget { .. }), "{err}");
    assert_eq!(c.ledger.live_bytes(), live);
    assert_eq!(scene.generation(), gen_before);
    let a = triangle_atlas();
    let h = scene.add_atlas(&c, &a).unwrap();
    assert_atlas_at(&c, &scene, &a, h);
}
