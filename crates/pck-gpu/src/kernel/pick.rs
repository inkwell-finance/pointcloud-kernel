//! Zero-idle-VRAM O(1) visibility-ID picking for [`Kernel::pick_at`].
//!
//! - `Hq` + `int64`: reads finalized `(obj_key, hq_key)` directly from the `<= 7x7` tile of `vis`.
//! - `Fast` + `!int64`: reads `vis` depths and `acc[5*pix + 1]` object keys directly from the tile.
//! - `Fast` + `int64` and `Hq` + `!int64`: runs a lazy `PickFast`/`PickHq` pass that early-outs
//!   99.99%+ of samples outside the `<= 7x7` window and writes `0xFFFF_FFFF - object` into a
//!   196-byte tile buffer. No capture buffer and no idle VRAM are allocated.

use pck_core::abi::MAX_GROUPS;

use super::{Blend, GroupDesc, Kernel, RasterMode};
use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;
use crate::passes::raster::{Program, RasterVariant};
use crate::scene::SceneBuffers;

const MAX_PICK_RADIUS: u32 = 3;
const TILE_EDGE: u32 = 2 * MAX_PICK_RADIUS + 1;
const TILE_WORDS: u64 = (TILE_EDGE * TILE_EDGE) as u64;
const PICK_TILE_BYTES: u64 = TILE_WORDS * 4;
const PICK_RECT_BYTES: u64 = 16;
const PICK_VIS_MAX_BYTES: u64 = TILE_WORDS * 8;
const PICK_STAGING_BYTES: u64 = PICK_TILE_BYTES + PICK_VIS_MAX_BYTES;

struct PickDispatchState {
    tile: TrackedBuffer,
    rect: TrackedBuffer,
    bind_group: wgpu::BindGroup,
    vis_gen: u64,
}

/// Lazily allocated tiny (`< 1 KiB`) resources reused across [`Kernel::pick_at`] calls.
pub(super) struct PickState {
    staging: TrackedBuffer,
    dispatch: Option<PickDispatchState>,
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn make_pick_bind_group(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    vis: &wgpu::Buffer,
    tile: &TrackedBuffer,
    rect: &TrackedBuffer,
) -> wgpu::BindGroup {
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raster pick"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: vis.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: tile.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: rect.as_entire_binding(),
            },
        ],
    })
}

fn map_and_read(ctx: &GpuContext, staging: &TrackedBuffer, len: u64) -> Result<Vec<u8>, GpuError> {
    let (tx, rx) = std::sync::mpsc::channel();
    staging
        .slice(..len)
        .map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| GpuError::Readback(e.to_string()))?;
    rx.recv()
        .map_err(|e| GpuError::Readback(e.to_string()))?
        .map_err(|e| GpuError::Readback(e.to_string()))?;
    let view = staging
        .slice(..len)
        .get_mapped_range()
        .map_err(|e| GpuError::Readback(e.to_string()))?;
    let out = view.to_vec();
    drop(view);
    staging.unmap();
    Ok(out)
}

#[derive(Clone, Copy)]
struct PickWindow {
    px: u32,
    py: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    tw: u32,
    th: u32,
    limit: i64,
}

impl PickWindow {
    fn new(px: u32, py: u32, radius: u32, width: u32, height: u32) -> Self {
        let r = radius.min(MAX_PICK_RADIUS);
        let x0 = px.saturating_sub(r);
        let y0 = py.saturating_sub(r);
        let x1 = px.saturating_add(r).min(width - 1);
        let y1 = py.saturating_add(r).min(height - 1);
        Self {
            px,
            py,
            x0,
            y0,
            x1,
            y1,
            tw: x1 - x0 + 1,
            th: y1 - y0 + 1,
            limit: i64::from(r) * i64::from(r),
        }
    }

    fn select_winner(self, mut sample: impl FnMut(u32, u32) -> (u32, u32)) -> Option<u32> {
        let mut best: Option<(i64, u32, u32)> = None;
        for dy in 0..self.th {
            for dx in 0..self.tw {
                let ddx = i64::from(self.x0 + dx) - i64::from(self.px);
                let ddy = i64::from(self.y0 + dy) - i64::from(self.py);
                let d2 = ddx * ddx + ddy * ddy;
                if d2 > self.limit {
                    continue;
                }
                let (inv, obj_key) = sample(dx, dy);
                if inv == 0 || obj_key == 0 {
                    continue;
                }
                let cand = (d2, (!inv) & 0xFFFF_FFFE, 0xFFFF_FFFFu32 - obj_key);
                if best.is_none_or(|b| cand < b) {
                    best = Some(cand);
                }
            }
        }
        best.map(|(_, _, obj)| obj)
    }
}

fn ensure_pick_state<'a>(
    slot: &'a mut Option<PickState>,
    ctx: &GpuContext,
) -> Result<&'a mut PickState, GpuError> {
    if slot.is_none() {
        let staging = ctx.create_buffer(
            "pick staging",
            PICK_STAGING_BYTES,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )?;
        *slot = Some(PickState {
            staging,
            dispatch: None,
        });
    }
    slot.as_mut()
        .ok_or_else(|| GpuError::InvalidInput("pick state missing".to_owned()))
}

impl Kernel {
    /// O(1) visibility-ID pick at pixel `(px, py)` (searching a disc of clamped radius `<= 3` px)
    /// against the last rendered frame's finalized visibility buffer.
    ///
    /// Allocates zero idle VRAM at rest and `< 1 KiB` lazily on first call. Returns `Ok(None)`
    /// for out-of-bounds coordinates, background pixels, or frames with no opaque groups.
    #[allow(clippy::too_many_arguments)]
    pub fn pick_at(
        &mut self,
        ctx: &GpuContext,
        scene: &SceneBuffers,
        groups: &[GroupDesc],
        mode: RasterMode,
        px: u32,
        py: u32,
        radius: u32,
    ) -> Result<Option<u32>, GpuError> {
        let (width, height) = (self.targets.width(), self.targets.height());
        if px >= width || py >= height {
            return Ok(None);
        }
        if groups.len() > MAX_GROUPS as usize {
            return Err(GpuError::InvalidInput(format!(
                "{} groups exceed MAX_GROUPS ({MAX_GROUPS})",
                groups.len()
            )));
        }
        let opaque: Vec<(u32, Program)> = groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.blend == Blend::Opaque)
            .map(|(i, g)| (u32::try_from(i).unwrap_or(u32::MAX), g.program))
            .collect();
        if opaque.is_empty() {
            return Ok(None);
        }
        let win = PickWindow::new(px, py, radius, width, height);
        let int64 = self.targets.int64();
        match (mode, int64) {
            (RasterMode::Hq, true) => self.pick_from_vis_u64(ctx, win, width),
            (RasterMode::Fast, false) => self.pick_from_fast_acc(ctx, win, width),
            (RasterMode::Fast, true) => {
                self.pick_with_tile_pass(ctx, scene, &opaque, RasterVariant::PickFast, win, width)
            }
            (RasterMode::Hq, false) => {
                self.pick_with_tile_pass(ctx, scene, &opaque, RasterVariant::PickHq, win, width)
            }
        }
    }

    fn pick_from_vis_u64(
        &mut self,
        ctx: &GpuContext,
        win: PickWindow,
        width: u32,
    ) -> Result<Option<u32>, GpuError> {
        let row_bytes = u64::from(win.tw) * 8;
        let total = row_bytes * u64::from(win.th);
        let vis = self.targets.vis_buffer();
        let state = ensure_pick_state(&mut self.pick, ctx)?;
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pck pick hq64"),
            });
        for dy in 0..win.th {
            let src_off = (u64::from(win.y0 + dy) * u64::from(width) + u64::from(win.x0)) * 8;
            enc.copy_buffer_to_buffer(
                vis,
                src_off,
                &state.staging,
                u64::from(dy) * row_bytes,
                row_bytes,
            );
        }
        ctx.queue.submit(Some(enc.finish()));
        let bytes = map_and_read(ctx, &state.staging, total)?;
        Ok(win.select_winner(|dx, dy| {
            let off = ((dy * win.tw + dx) as usize) * 8;
            (read_u32(&bytes, off + 4), read_u32(&bytes, off))
        }))
    }

    fn pick_from_fast_acc(
        &mut self,
        ctx: &GpuContext,
        win: PickWindow,
        width: u32,
    ) -> Result<Option<u32>, GpuError> {
        if !self.targets.has_acc() {
            return Ok(None);
        }
        let vis_row_bytes = u64::from(win.tw) * 4;
        let vis_bytes = vis_row_bytes * u64::from(win.th);
        let total = vis_bytes + u64::from(win.tw * win.th) * 4;
        let vis = self.targets.vis_buffer();
        let acc = self.targets.acc_buffer();
        let state = ensure_pick_state(&mut self.pick, ctx)?;
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pck pick fast32"),
            });
        for dy in 0..win.th {
            let src_off = (u64::from(win.y0 + dy) * u64::from(width) + u64::from(win.x0)) * 4;
            enc.copy_buffer_to_buffer(
                vis,
                src_off,
                &state.staging,
                u64::from(dy) * vis_row_bytes,
                vis_row_bytes,
            );
            for dx in 0..win.tw {
                let pix = u64::from(win.y0 + dy) * u64::from(width) + u64::from(win.x0 + dx);
                let acc_off = (pix * 5 + 1) * 4;
                let dst_off = vis_bytes + u64::from(dy * win.tw + dx) * 4;
                enc.copy_buffer_to_buffer(acc, acc_off, &state.staging, dst_off, 4);
            }
        }
        ctx.queue.submit(Some(enc.finish()));
        let bytes = map_and_read(ctx, &state.staging, total)?;
        let acc_base = vis_bytes as usize;
        Ok(win.select_winner(|dx, dy| {
            let idx = (dy * win.tw + dx) as usize;
            (
                read_u32(&bytes, idx * 4),
                read_u32(&bytes, acc_base + idx * 4),
            )
        }))
    }

    fn pick_with_tile_pass(
        &mut self,
        ctx: &GpuContext,
        scene: &SceneBuffers,
        opaque: &[(u32, Program)],
        variant: RasterVariant,
        win: PickWindow,
        width: u32,
    ) -> Result<Option<u32>, GpuError> {
        for &(_, program) in opaque {
            if let Program::Jit(hash) = program {
                self.ensure_program_variants(hash, &[variant])?;
            }
        }
        let int64 = self.targets.int64();
        let vis_gen = self.targets.generation();
        let vis = self.targets.vis_buffer();
        let pick_layout = self.raster.pick_layout();
        let state = ensure_pick_state(&mut self.pick, ctx)?;
        if state.dispatch.is_none() {
            let tile = ctx.create_buffer(
                "pick tile",
                PICK_TILE_BYTES,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            )?;
            let rect = ctx.create_buffer(
                "pick rect",
                PICK_RECT_BYTES,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )?;
            let bind_group = make_pick_bind_group(ctx, pick_layout, vis, &tile, &rect);
            state.dispatch = Some(PickDispatchState {
                tile,
                rect,
                bind_group,
                vis_gen,
            });
        }
        let dispatch = state
            .dispatch
            .as_mut()
            .ok_or_else(|| GpuError::InvalidInput("pick dispatch state missing".to_owned()))?;
        if dispatch.vis_gen != vis_gen {
            dispatch.bind_group =
                make_pick_bind_group(ctx, pick_layout, vis, &dispatch.tile, &dispatch.rect);
            dispatch.vis_gen = vis_gen;
        }
        let rect_words = [win.x0, win.y0, win.x1, win.y1];
        ctx.queue
            .write_buffer(&dispatch.rect, 0, bytemuck::cast_slice(&rect_words));
        let vis_stride: u64 = if int64 { 8 } else { 4 };
        let vis_row_bytes = u64::from(win.tw) * vis_stride;
        let vis_bytes = vis_row_bytes * u64::from(win.th);
        let total = PICK_TILE_BYTES + vis_bytes;
        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pck pick tile"),
            });
        enc.clear_buffer(&dispatch.tile, 0, None);
        self.raster.encode_pick(
            &mut enc,
            variant,
            opaque,
            scene,
            &self.work,
            &dispatch.bind_group,
        )?;
        enc.copy_buffer_to_buffer(&dispatch.tile, 0, &state.staging, 0, PICK_TILE_BYTES);
        for dy in 0..win.th {
            let src_off =
                (u64::from(win.y0 + dy) * u64::from(width) + u64::from(win.x0)) * vis_stride;
            let dst_off = PICK_TILE_BYTES + u64::from(dy) * vis_row_bytes;
            enc.copy_buffer_to_buffer(vis, src_off, &state.staging, dst_off, vis_row_bytes);
        }
        ctx.queue.submit(Some(enc.finish()));
        let bytes = map_and_read(ctx, &state.staging, total)?;
        let vis_base = PICK_TILE_BYTES as usize;
        let stride = vis_stride as usize;
        let inv_off = if int64 { 4 } else { 0 };
        Ok(win.select_winner(|dx, dy| {
            let tile_idx = (dy * TILE_EDGE + dx) as usize;
            let obj_key = read_u32(&bytes, tile_idx * 4);
            let vis_idx = (dy * win.tw + dx) as usize;
            let inv = read_u32(&bytes, vis_base + vis_idx * stride + inv_off);
            (inv, obj_key)
        }))
    }
}
