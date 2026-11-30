//! `coverage`: silhouette and depth-edge anti-aliasing from the per-pixel sample count
//! (ARCHITECTURE section 7.7). High-quality mode only; without counts the pass copies.

use std::any::Any;

use super::{
    build_pipeline, storage_entry, uniform_entry, PostFrame, PostIo, PostPass, PostTargets,
};
use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

/// Blends edge pixels by estimated coverage `alpha = clamp(n / n_ref, 0, 1)`.
///
/// An edge pixel has a neighbour that is empty or farther than `d * (1 + 2 tol)` (`tol` is
/// `globals.density.z`). `n_ref` is the mean raw count of the interior pixels of the same
/// surface in the 5x5 window; with fewer than 3 of them the pixel is unchanged. The new colour is
/// `alpha * C + (1 - alpha) * C_behind`, `C_behind` being the mean of the farther neighbours (the
/// background colour for empty ones). Depth is never written.
pub struct CoveragePass {
    io: PostIo,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    background_buf: TrackedBuffer,
    dummy: TrackedBuffer,
    counts: Option<wgpu::Buffer>,
    state: Option<(Option<wgpu::Buffer>, wgpu::BindGroup)>,
    background: [f32; 3],
    written_background: Option<[f32; 3]>,
    enabled: bool,
}

impl CoveragePass {
    /// An enabled pass with a black background and no count source.
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        _width: u32,
        _height: u32,
    ) -> Result<Self, GpuError> {
        let io = PostIo::new(ctx);
        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("coverage"),
                entries: &[uniform_entry(0), storage_entry(1, true)],
            });
        let pipeline = build_pipeline(
            ctx,
            composer,
            "coverage",
            "coverage",
            include_str!("../shaders/post_coverage.wgsl"),
            &[io.layout(), &layout],
        )?;
        let background_buf = ctx.create_buffer(
            "coverage background",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let dummy = ctx.create_buffer("coverage no counts", 16, wgpu::BufferUsages::STORAGE)?;
        Ok(Self {
            io,
            pipeline,
            layout,
            background_buf,
            dummy,
            counts: None,
            state: None,
            background: [0.0; 3],
            written_background: None,
            enabled: true,
        })
    }

    /// Sets the accumulation buffer (5 `u32` per pixel, sample count at word 3), or `None` in
    /// fast mode where there is no count and the pass copies.
    pub fn set_counts(&mut self, counts: Option<wgpu::Buffer>) {
        self.counts = counts;
    }

    /// Linear colour shown behind silhouettes where a neighbour is empty.
    pub fn set_background(&mut self, linear_rgb: [f32; 3]) {
        self.background = linear_rgb;
    }
}

impl PostPass for CoveragePass {
    fn name(&self) -> &str {
        "coverage"
    }

    fn enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    fn encode(
        &mut self,
        frame: &PostFrame<'_>,
        io: &PostTargets<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        let cost = Cost::new();
        let mut pass = cost.begin_pass(encoder, "coverage");
        self.encode_in_pass(frame, io, &mut pass, &cost)
    }

    fn supports_in_pass(&self) -> bool {
        true
    }

    fn encode_in_pass(
        &mut self,
        frame: &PostFrame<'_>,
        io: &PostTargets<'_>,
        pass: &mut wgpu::ComputePass<'_>,
        cost: &Cost,
    ) -> Result<(), GpuError> {
        if self.written_background != Some(self.background) {
            let [r, g, b] = self.background;
            cost.write_buffer(
                &frame.ctx.queue,
                &self.background_buf,
                0,
                bytemuck::cast_slice(&[r, g, b, 0.0f32]),
            );
            self.written_background = Some(self.background);
        }
        let stale = self
            .state
            .as_ref()
            .is_none_or(|(counts, _)| *counts != self.counts);
        if stale {
            let counts = match &self.counts {
                Some(buffer) => buffer.as_entire_binding(),
                None => self.dummy.as_entire_binding(),
            };
            cost.note_bind_group();
            let group = frame
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("coverage"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.background_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: counts,
                        },
                    ],
                });
            self.state = Some((self.counts.clone(), group));
        }
        let bind = self.io.bind_counted(frame, io, cost);
        cost.set_pipeline(pass, &self.pipeline);
        cost.set_bind_group(pass, 0, &bind, &[]);
        if let Some((_, state)) = &self.state {
            cost.set_bind_group(pass, 1, state, &[]);
        }
        cost.dispatch_pixels(pass, frame.width, frame.height);
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
