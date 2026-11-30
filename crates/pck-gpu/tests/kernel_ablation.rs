//! Real-GPU test of the enumeration ablation: the same frame with the tile enumeration and with
//! `GLOBAL_ORDINAL_ITEMS` resolves to identical bytes and counters; only the item counts differ,
//! as the two formulas predict.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "tiles/model.rs"]
mod model;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use glam::{Mat4, Vec3};
use pck_core::abi::{GpuGlobals, GpuObject, GpuWorkItem, GLOBAL_ORDINAL_ITEMS, NONE, OBJ_UNLIT};
use pck_core::testing::grid_atlas;
use pck_gpu::kernel::{Blend, FrameParams, GroupDesc, Kernel, KernelConfig, RasterMode};
use pck_gpu::passes::raster::Program;
use pck_gpu::{ContextOptions, GpuContext, SceneBuffers};

const W: u32 = 256;
const H: u32 = 256;

static CTX: OnceLock<GpuContext> = OnceLock::new();

fn ctx() -> &'static GpuContext {
    CTX.get_or_init(|| {
        GpuContext::new_blocking(&ContextOptions::default())
            .unwrap_or_else(|e| panic!("kernel tests need a hardware GPU adapter: {e}"))
    })
}

/// Everything one frame produces that the two enumerations must agree on.
struct Run {
    depth: Vec<f32>,
    color: Vec<[f32; 4]>,
    issued: u32,
    items: u32,
    addresses: BTreeSet<(u32, u32, u32)>,
    records: usize,
    /// Samples `m` of every `(object, node)`, read from the work items.
    m: BTreeMap<(u32, u32), u32>,
}

fn run(flags: u32) -> Run {
    let ctx = ctx();
    let mut scene = SceneBuffers::new(ctx).unwrap();
    let handle = scene.add_atlas(ctx, &grid_atlas(6, 2)).unwrap();
    let cfg = KernelConfig {
        width: W,
        height: H,
        work_item_capacity: 1 << 14,
        instance_capacity: 1 << 12,
        capture_capacity: 1 << 18,
        ..KernelConfig::default()
    };
    let mut kernel = Kernel::new(ctx, &scene, cfg).unwrap();
    let model = Mat4::from_translation(Vec3::new(-0.5, -0.5, 0.0));
    let object = GpuObject {
        model_a: model.to_cols_array_2d(),
        atlas_a: handle.as_abi(),
        atlas_b: handle.as_abi(),
        lod: [0, 0, 64, 12],
        ids: [NONE, 1, 0, 0],
        mode: [0, 0, OBJ_UNLIT, NONE],
        shade: [1.0 / 64.0, 1.0 / 64.0, 1.0, 1.0],
        bound: [0.0, 0.0, 0.0, 0.8],
        ..GpuObject::default()
    };
    scene.set_objects(ctx, &[object]).unwrap();
    let view = glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
    let proj = glam::camera::rh::proj::directx::perspective(45f32.to_radians(), 1.0, 0.1, 100.0);
    let globals = GpuGlobals {
        view: view.to_cols_array_2d(),
        proj: proj.to_cols_array_2d(),
        view_proj: (proj * view).to_cols_array_2d(),
        cam_pos: [0.0, 0.0, 3.0, 0.0],
        viewport: [W as f32, H as f32, proj.y_axis.y * H as f32 * 0.5, 0.1],
        light: [0.0, 0.0, 1.0, 0.2],
        density: [16.0, 0.0, 0.01, 0.0],
        counts: [1, 0, 0, flags],
        caps: [0, 100_000, 0, 0],
        ..GpuGlobals::default()
    };
    let groups = [GroupDesc {
        blend: Blend::Opaque,
        program: Program::Vm,
    }];
    let params = FrameParams {
        globals,
        mode: RasterMode::Fast,
        groups: &groups,
        instance_count: 64,
        progressive: false,
        reset_accumulation: false,
    };
    kernel.render(ctx, &scene, &params).unwrap();
    let depth = kernel.read_resolved_depth(ctx).unwrap();
    let color = kernel.read_resolved_color(ctx).unwrap();
    let s = kernel.stats(ctx).unwrap();
    let w = kernel.work().read_stats(ctx).unwrap();
    let raw = ctx
        .read_buffer(
            kernel.work().items_buffer(),
            u64::from(w.group_bases[0]) * 16,
            u64::from(w.group_counts[0]) * 16,
        )
        .unwrap();
    let m = raw
        .chunks_exact(16)
        .map(bytemuck::pod_read_unaligned::<GpuWorkItem>)
        .map(|it| ((it.object, it.node), it.m))
        .collect();
    let records = kernel.capture(ctx, &scene, &params).unwrap();
    Run {
        depth,
        color,
        issued: s.issued,
        items: s.items,
        addresses: records.iter().map(|r| (r.object, r.leaf, r.j)).collect(),
        records: records.len(),
        m,
    }
}

#[test]
fn ordinal_items_resolve_identically_with_different_item_counts() {
    let tiles = run(0);
    let ordinal = run(GLOBAL_ORDINAL_ITEMS);
    assert!(tiles.issued > 90_000);
    assert_eq!(tiles.issued, ordinal.issued, "issued samples");
    assert_eq!(tiles.m, ordinal.m, "samples per node");
    assert_eq!(tiles.records, ordinal.records, "valid samples");
    assert_eq!(tiles.addresses.len(), tiles.records, "distinct addresses");
    assert_eq!(tiles.addresses, ordinal.addresses, "the same address set");
    let bits = |v: &[f32]| v.iter().map(|d| d.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&tiles.depth), bits(&ordinal.depth), "resolved depth");
    let cbits = |v: &[[f32; 4]]| v.iter().flatten().map(|d| d.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        cbits(&tiles.color),
        cbits(&ordinal.color),
        "resolved colour"
    );
    assert!(tiles.depth.iter().filter(|&&d| d > 0.0).count() > 10_000);

    let want_tiles: u32 = tiles.m.values().map(|&m| model::item_count(m, 0)).sum();
    let want_ordinal: u32 = tiles
        .m
        .values()
        .map(|&m| model::ordinal_item_count(m))
        .sum();
    assert_eq!(tiles.items, want_tiles, "tile item count");
    assert_eq!(ordinal.items, want_ordinal, "ordinal item count");
    assert_ne!(
        want_tiles, want_ordinal,
        "the formulas must differ for this frame"
    );
}
