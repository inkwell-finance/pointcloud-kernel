//! Frame encoding: globals preparation, the render submission and the diagnostic capture.

use pck_core::abi::{
    GpuGlobals, COUNTER_GROUP_BASE, COUNTER_GROUP_COUNT, GLOBAL_PROGRESSIVE, GROUP_ROW,
    ITEM_SAMPLES, MAX_GROUPS, STAT_VALID,
};

use super::cost::Cost;
use super::{Blend, FrameParams, GroupDesc, Kernel, RasterMode};
use crate::context::GpuContext;
use crate::error::GpuError;
use crate::passes::raster::{CaptureRecord, Program, RasterVariant};
use crate::passes::resolve::ResolveMode;
use crate::post::accumulate::AccumulatePass;
use crate::post::coverage::CoveragePass;
use crate::post::PostFrame;
use crate::scene::SceneBuffers;
use crate::work::{WorkBuffers, WorkStats};

/// `(group index, program)` of the groups with `blend`, in group order.
fn select(groups: &[GroupDesc], blend: Blend) -> impl Iterator<Item = (u32, Program)> + Clone + '_ {
    groups
        .iter()
        .enumerate()
        .filter(move |(_, g)| g.blend == blend)
        .map(|(i, g)| (u32::try_from(i).unwrap_or(u32::MAX), g.program))
}

impl Kernel {
    /// Validates the frame, ensures any needed variants of registered JIT programs are compiled,
    /// grows the budget scratch and uploads the globals.
    fn prepare(
        &mut self,
        ctx: &GpuContext,
        scene: &SceneBuffers,
        frame: &FrameParams<'_>,
        for_capture: bool,
    ) -> Result<(), GpuError> {
        if frame.groups.len() > MAX_GROUPS as usize {
            return Err(GpuError::InvalidInput(format!(
                "{} groups exceed MAX_GROUPS ({MAX_GROUPS})",
                frame.groups.len()
            )));
        }
        for g in frame.groups {
            if let Program::Jit(h) = g.program {
                let needed = if for_capture {
                    vec![RasterVariant::Capture]
                } else {
                    self.needed_variants_for(
                        frame.mode,
                        g.blend == Blend::Opaque,
                        g.blend == Blend::Additive,
                    )
                };
                self.ensure_program_variants(h, &needed)?;
            }
        }
        let vp = frame.globals.viewport;
        if vp[0] != self.targets.width() as f32 || vp[1] != self.targets.height() as f32 {
            return Err(GpuError::InvalidInput(format!(
                "globals viewport {}x{} does not match the target {}x{}",
                vp[0],
                vp[1],
                self.targets.width(),
                self.targets.height()
            )));
        }
        self.work.ensure_instances(ctx, frame.instance_count)?;
        let mut g: GpuGlobals = frame.globals;
        g.budget = [
            self.work.instance_capacity(),
            self.work.block_capacity(),
            self.raster.capture_capacity(),
            0,
        ];
        g.caps[0] = if g.caps[0] == 0 {
            self.work.item_capacity()
        } else {
            g.caps[0].min(self.work.item_capacity())
        };
        g.caps[2] = u32::try_from(frame.groups.len()).unwrap_or(MAX_GROUPS);
        g.counts[1] = frame.instance_count;
        if frame.progressive {
            g.counts[3] |= GLOBAL_PROGRESSIVE;
        }
        scene.set_globals(ctx, &g);
        Ok(())
    }

    /// Records every `variants` dispatch of every selected group into `pass`, variant by
    /// variant (a later variant reads what the earlier one wrote; wgpu separates the
    /// dispatches of a pass into their own usage scopes).
    fn record(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        variants: &[RasterVariant],
        groups: impl Iterator<Item = (u32, Program)> + Clone,
        cost: &Cost,
    ) -> Result<(), GpuError> {
        for &variant in variants {
            for (group, program) in groups.clone() {
                self.raster
                    .record(pass, variant, program, group, &self.work, cost)?;
            }
        }
        Ok(())
    }

    /// One raster compute pass: the opaque `variants`, then (after all opaque depth is final)
    /// the additive groups when `additive` is set.
    fn raster_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneBuffers,
        groups: &[GroupDesc],
        variants: &[RasterVariant],
        additive: bool,
        cost: &Cost,
    ) -> Result<(), GpuError> {
        let opaque = select(groups, Blend::Opaque);
        let additive_groups = select(groups, Blend::Additive);
        if groups.is_empty() || (variants.is_empty() && !additive) {
            return Ok(());
        }
        let mut pass = cost.begin_pass(encoder, "raster");
        self.raster
            .bind_shared(&mut pass, scene, &self.work, &self.targets, cost);
        self.record(&mut pass, variants, opaque, cost)?;
        if additive {
            self.record(&mut pass, &[RasterVariant::Additive], additive_groups, cost)?;
        }
        Ok(())
    }

    fn encode_raster(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneBuffers,
        frame: &FrameParams<'_>,
        cost: &Cost,
    ) -> Result<(), GpuError> {
        match frame.mode {
            RasterMode::Fast => {
                let variants: &[RasterVariant] = if self.targets.int64() {
                    &[RasterVariant::FastU64]
                } else {
                    &[RasterVariant::FastDepth, RasterVariant::FastColor]
                };
                self.raster_pass(encoder, scene, frame.groups, variants, true, cost)?;
                self.profiler.mark(encoder, "raster");
            }
            RasterMode::Hq if !frame.progressive => {
                let variants = [RasterVariant::HqDepth, RasterVariant::HqColor];
                self.raster_pass(encoder, scene, frame.groups, &variants, true, cost)?;
                self.profiler.mark(encoder, "raster");
            }
            RasterMode::Hq => {
                self.raster_pass(
                    encoder,
                    scene,
                    frame.groups,
                    &[RasterVariant::HqDepth],
                    false,
                    cost,
                )?;
                self.profiler.mark(encoder, "raster");
                self.resolve
                    .encode_reconcile_counted(encoder, &self.targets, cost);
                self.profiler.mark(encoder, "resolve");
                self.raster_pass(
                    encoder,
                    scene,
                    frame.groups,
                    &[RasterVariant::HqColor],
                    true,
                    cost,
                )?;
                self.profiler.mark(encoder, "raster");
            }
        }
        Ok(())
    }

    /// Encodes and submits one frame; never blocks and never reads back.
    pub fn render(
        &mut self,
        ctx: &GpuContext,
        scene: &SceneBuffers,
        frame: &FrameParams<'_>,
    ) -> Result<wgpu::SubmissionIndex, GpuError> {
        let cost = Cost::new();
        self.prepare(ctx, scene, frame, false)?;
        let has_additive = frame.groups.iter().any(|g| g.blend == Blend::Additive);
        let hq = frame.mode == RasterMode::Hq;
        let need_acc = hq || !self.targets.int64();
        let need_ref_depth = frame.progressive && hq;
        let keep = frame.progressive && !frame.reset_accumulation && hq && self.was_progressive_hq;
        self.targets
            .ensure_for(ctx, need_acc, has_additive, need_ref_depth)?;
        self.resolve
            .rebind_if_stale(ctx, &self.targets, scene.buffers().globals)?;
        cost.note_write();
        self.frame += 1;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pck frame"),
            });
        self.profiler.begin_frame(self.frame);
        self.profiler.mark(&mut encoder, "begin");
        self.work.clear_counted(&mut encoder, &cost);
        self.targets.clear_active_counted(
            &mut encoder,
            keep,
            need_acc,
            has_additive,
            need_ref_depth,
            &cost,
        );
        self.was_progressive_hq = need_ref_depth;
        self.profiler.mark(&mut encoder, "clear");
        self.budget
            .encode_counted(&mut encoder, scene, &self.work, frame.instance_count, &cost);
        self.profiler.mark(&mut encoder, "budget");
        self.encode_raster(&mut encoder, scene, frame, &cost)?;
        let mode = match frame.mode {
            RasterMode::Fast => ResolveMode::Fast,
            RasterMode::Hq => ResolveMode::Hq,
        };
        self.resolve.encode_resolved(
            &mut encoder,
            &self.targets,
            mode,
            self.work.counters_buffer(),
            &cost,
        );
        self.profiler.mark(&mut encoder, "resolve");
        if frame.reset_accumulation {
            if let Some(acc) = self.post.typed_mut::<AccumulatePass>("accumulate") {
                acc.reset();
            }
        }
        // High-quality frames feed the per-pixel sample counts to the coverage resolve; the
        // fast path has none and the pass is skipped.
        if self.coverage_hq != Some(hq) {
            let counts = hq.then(|| self.targets.acc_buffer().clone());
            if let Some(coverage) = self.post.typed_mut::<CoveragePass>("coverage") {
                coverage.set_counts(counts);
            }
            self.coverage_hq = Some(hq);
        }
        let post_frame = PostFrame {
            ctx,
            globals: scene.buffers().globals,
            energy: if has_additive {
                self.targets.energy_buffer()
            } else {
                self.targets.dummy_buffer()
            },
            width: self.targets.width(),
            height: self.targets.height(),
            frame: self.frame as u32,
        };
        self.post.encode_kernel_counted(
            &post_frame,
            self.targets.color_view(),
            self.targets.depth_view(),
            &mut encoder,
            &cost,
            !hq,
            !has_additive,
            false,
        )?;
        self.profiler.mark(&mut encoder, "post");
        self.profiler.end_frame(&mut encoder, &cost);
        let index = ctx.queue.submit(Some(encoder.finish()));
        self.profiler.after_submit();
        self.last_counts = cost.snapshot();
        Ok(index)
    }

    /// Diagnostic frame: every valid in-bounds sample of every group, blocking. The image
    /// targets are not touched.
    ///
    /// The capture buffer exists only for the call: the budget passes run first, the buffer is
    /// sized to the issued sample count (at most `KernelConfig::capture_capacity` records, and
    /// at most one storage binding), and a larger frame is captured in several passes over
    /// disjoint ranges of work items whose records are concatenated. The buffer is released
    /// (the ledger shows it freed) before the call returns, also on error.
    ///
    /// # Errors
    /// [`GpuError::Budget`] / [`GpuError::TooLarge`] when the chunk buffer cannot be allocated;
    /// any device error.
    pub fn capture(
        &mut self,
        ctx: &GpuContext,
        scene: &SceneBuffers,
        frame: &FrameParams<'_>,
    ) -> Result<Vec<CaptureRecord>, GpuError> {
        self.prepare(ctx, scene, frame, true)?;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pck capture budget"),
            });
        self.work.clear(&mut encoder);
        self.budget
            .encode(&mut encoder, scene, &self.work, frame.instance_count);
        ctx.queue.submit(Some(encoder.finish()));
        let stats = self.work.read_stats(ctx)?;
        let record_bytes = std::mem::size_of::<CaptureRecord>() as u64;
        let limit = ctx.caps.max_storage_binding.min(ctx.caps.max_buffer_size) / record_bytes;
        let chunk = u32::try_from(limit)
            .unwrap_or(u32::MAX)
            .min(self.cfg.capture_capacity)
            .max(ITEM_SAMPLES);
        let records = stats.issued.min(chunk);
        self.raster.set_capture_capacity(ctx, records)?;
        let result = self.capture_chunks(ctx, scene, frame, &stats, records);
        let released = self.raster.set_capture_capacity(ctx, 0);
        let out = result?;
        released?;
        Ok(out)
    }

    /// Runs the capture raster over disjoint item ranges of every group, `records` records at
    /// most per pass, and restores the counters of the budget passes afterwards.
    fn capture_chunks(
        &self,
        ctx: &GpuContext,
        scene: &SceneBuffers,
        frame: &FrameParams<'_>,
        stats: &WorkStats,
        records: u32,
    ) -> Result<Vec<CaptureRecord>, GpuError> {
        let put = |buffer: &wgpu::Buffer, word: u32, value: u32| {
            ctx.queue
                .write_buffer(buffer, u64::from(word) * 4, &value.to_le_bytes());
        };
        let indirect = |g: u32, items: u32| {
            let args = if items == 0 {
                [0, 0, 0]
            } else {
                [items.min(GROUP_ROW), items.div_ceil(GROUP_ROW), 1]
            };
            ctx.queue.write_buffer(
                self.work.indirect_buffer(),
                WorkBuffers::indirect_offset(g),
                bytemuck::cast_slice(&args),
            );
        };
        let counters = self.work.counters_buffer();
        let budget_word = std::mem::offset_of!(GpuGlobals, budget) as u64 + 8;
        ctx.queue
            .write_buffer(scene.buffers().globals, budget_word, &records.to_le_bytes());
        let per_chunk = (records / ITEM_SAMPLES).max(1);
        let (mut out, mut total) = (Vec::new(), 0u32);
        for (g, desc) in frame.groups.iter().enumerate() {
            let g32 = u32::try_from(g).unwrap_or(u32::MAX);
            let count = stats.group_counts.get(g).copied().unwrap_or(0);
            let base = stats.group_bases.get(g).copied().unwrap_or(0);
            let mut start = 0;
            while start < count {
                let n = per_chunk.min(count - start);
                put(counters, STAT_VALID, 0);
                put(counters, COUNTER_GROUP_COUNT + g32, n);
                put(counters, COUNTER_GROUP_BASE + g32, base + start);
                indirect(g32, n);
                let mut encoder =
                    ctx.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("pck capture"),
                        });
                self.raster.clear_capture(&mut encoder);
                self.raster.encode(
                    &mut encoder,
                    RasterVariant::Capture,
                    desc.program,
                    g32,
                    scene,
                    &self.work,
                    &self.targets,
                )?;
                ctx.queue.submit(Some(encoder.finish()));
                let raw = ctx.read_buffer(counters, u64::from(STAT_VALID) * 4, 4)?;
                let valid = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                if valid > records {
                    return Err(GpuError::InvalidInput(format!(
                        "capture chunk produced {valid} records but the buffer holds {records}"
                    )));
                }
                out.extend(self.raster.read_capture(ctx, valid)?);
                total += valid;
                start += n;
            }
        }
        for (g, count) in stats.group_counts.iter().enumerate() {
            let g32 = u32::try_from(g).unwrap_or(u32::MAX);
            put(counters, COUNTER_GROUP_COUNT + g32, *count);
            put(
                counters,
                COUNTER_GROUP_BASE + g32,
                stats.group_bases.get(g).copied().unwrap_or(0),
            );
            indirect(g32, *count);
        }
        put(counters, STAT_VALID, total);
        Ok(out)
    }
}
