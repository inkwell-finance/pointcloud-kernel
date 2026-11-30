//! The product's frame as the ceilings consume it: work items, destination target, valid samples.

use std::collections::HashSet;

use pck_core::abi::{GpuWorkItem, OBJ_MORPHING};

use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::scene::{ModeDesc, SamplerDesc};

/// Everything read back once from a rendered product frame.
pub(super) struct FrameInputs {
    /// Work items of every group, in buffer order.
    pub items: Vec<GpuWorkItem>,
    /// The product's depth/colour target: `(depth key << 32) | packed colour` per pixel.
    pub vis: Vec<u64>,
    /// Target width in pixels.
    pub width: u32,
    /// Target height in pixels.
    pub height: u32,
    /// Distinct in-bounds `(object, leaf, j)` of the capture stream.
    pub distinct: u32,
    /// Capture records (equals `distinct` unless a sample repeats).
    pub records: u32,
    /// The capture stream itself, for the per-sample join.
    pub capture: Vec<pck_gpu::passes::raster::CaptureRecord>,
    /// Samples issued by the budget pass.
    pub issued: u32,
}

fn config(message: &str) -> EngineError {
    EngineError::Config(message.to_owned())
}

/// Checks that the frame is one the direct kernel reproduces: a single opaque FAST group of one
/// morphing object, no proxies, no progressive scramble, the Owen sampler, 64-bit atomics.
fn check_supported(engine: &Engine) -> Result<(), EngineError> {
    let render = &engine.scene().render;
    if render.mode != ModeDesc::Fast {
        return Err(config("the ceilings reproduce the FAST raster mode only"));
    }
    if render.progressive || render.sampler == SamplerDesc::Hashed {
        return Err(config(
            "the ceilings need the stable Owen sampler (no progressive scramble, not hashed)",
        ));
    }
    if !engine.kernel().targets().int64() {
        return Err(config(
            "the ceilings need 64-bit shader atomics (the destination is one u64 per pixel); \
             the portable two-dispatch path has no direct-kernel counterpart",
        ));
    }
    let ctx = engine.ctx();
    let flags_at = (std::mem::offset_of!(pck_core::abi::GpuGlobals, counts) + 12) as u64;
    let raw = ctx.read_buffer(engine.scene_buffers().buffers().globals, flags_at, 4)?;
    let flags = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if flags & pck_core::abi::GLOBAL_ORDINAL_ITEMS != 0 {
        return Err(config(
            "the ceilings model the tile enumeration; GLOBAL_ORDINAL_ITEMS is an ablation baseline",
        ));
    }
    let objects = engine.gpu_objects();
    if objects.is_empty() || objects.iter().any(|o| o.mode[2] & OBJ_MORPHING == 0) {
        return Err(config(
            "every object of the frame must be morphing (the direct kernel is the R morph)",
        ));
    }
    if objects.iter().any(|o| o.lod[1] >= 32) {
        return Err(config("the direct kernel needs hierarchy levels below 32"));
    }
    Ok(())
}

/// Reads the last rendered frame: the work items, the destination target and (through a
/// capture frame of the same state) the valid distinct samples.
///
/// # Errors
/// [`EngineError::Config`] for an unsupported frame; any device error.
pub(super) fn read_frame(engine: &mut Engine) -> Result<FrameInputs, EngineError> {
    check_supported(engine)?;
    let stats = engine.stats()?;
    if stats.groups != 1 {
        return Err(config("the ceilings support one raster group (workload R)"));
    }
    if stats.frame.proxy != 0 {
        return Err(config("the frame draws proxy samples; the ceilings do not"));
    }
    if stats.frame.overflow != 0 {
        return Err(config(
            "the frame dropped work items; the ceilings need the full work",
        ));
    }
    let (width, height, items, vis) = {
        let ctx = engine.ctx();
        let kernel = engine.kernel();
        let work = kernel.work();
        let wstats = work.read_stats(ctx)?;
        let count = wstats.group_counts.first().copied().unwrap_or(0);
        let base = wstats.group_bases.first().copied().unwrap_or(0);
        if count == 0 {
            return Err(config("the frame has no work items"));
        }
        let item_bytes = std::mem::size_of::<GpuWorkItem>() as u64;
        let raw = ctx.read_buffer(
            work.items_buffer(),
            u64::from(base) * item_bytes,
            u64::from(count) * item_bytes,
        )?;
        let items: Vec<GpuWorkItem> = raw
            .chunks_exact(std::mem::size_of::<GpuWorkItem>())
            .map(bytemuck::pod_read_unaligned::<GpuWorkItem>)
            .collect();
        let targets = kernel.targets();
        let (w, h) = (targets.width(), targets.height());
        let vis_raw = ctx.read_buffer(targets.vis_buffer(), 0, u64::from(w) * u64::from(h) * 8)?;
        let vis: Vec<u64> = vis_raw
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
            .collect();
        (w, h, items, vis)
    };
    let records = engine.capture()?;
    let distinct: HashSet<(u32, u32, u32)> =
        records.iter().map(|r| (r.object, r.leaf, r.j)).collect();
    Ok(FrameInputs {
        items,
        vis,
        width,
        height,
        distinct: u32::try_from(distinct.len()).unwrap_or(u32::MAX),
        records: u32::try_from(records.len()).unwrap_or(u32::MAX),
        capture: records,
        issued: stats.frame.issued,
    })
}
