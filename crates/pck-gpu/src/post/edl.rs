//! `edl`: eye-dome lighting, darkening pixels that sit behind a depth step.

use std::any::Any;

use super::hole_fill::{make_pipeline, uniform_layout, HoleFillParams};
use super::{PostFrame, PostIo, PostPass, PostTargets};
use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

/// Eye-dome lighting; strength comes from `globals.density.w`.
pub struct EdlPass {
    io: PostIo,
    pipeline: wgpu::ComputePipeline,
    params_buf: TrackedBuffer,
    params_bind: wgpu::BindGroup,
    enabled: bool,
    radius: u32,
    written_radius: Option<u32>,
}

impl EdlPass {
    /// A pass with neighbour distance 1 px.
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        _width: u32,
        _height: u32,
    ) -> Result<Self, GpuError> {
        let mut composer = composer.clone();
        composer.add_module(
            "edl_params",
            &HoleFillParams::wgsl().replace("HoleFillParams", "EdlParams"),
        );
        composer.add_module("edl", include_str!("../shaders/post_edl.wgsl"));
        let module = composer.create_module(ctx, "edl", "edl")?;
        let io = PostIo::new(ctx);
        let layout = uniform_layout(ctx, "edl params layout");
        let pipeline = make_pipeline(ctx, "edl", &module, &[io.layout(), &layout], "main")?;
        let params_buf = ctx.create_buffer(
            "edl params",
            std::mem::size_of::<HoleFillParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let params_bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("edl params"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            }],
        });
        Ok(Self {
            io,
            pipeline,
            params_buf,
            params_bind,
            enabled: true,
            radius: 1,
            written_radius: None,
        })
    }

    /// Neighbour distance in pixels.
    pub fn radius(&self) -> u32 {
        self.radius
    }

    /// Sets the neighbour distance in pixels (at least 1).
    pub fn set_radius(&mut self, radius: u32) {
        self.radius = radius.max(1);
    }
}

impl PostPass for EdlPass {
    fn name(&self) -> &str {
        "edl"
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
        let mut pass = cost.begin_pass(encoder, "edl");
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
        if self.written_radius != Some(self.radius) {
            let params = HoleFillParams {
                counts: [self.radius, 0, 0, 0],
                values: [0.0; 4],
            };
            cost.write_buffer(
                &frame.ctx.queue,
                &self.params_buf,
                0,
                bytemuck::bytes_of(&params),
            );
            self.written_radius = Some(self.radius);
        }
        let bind = self.io.bind_counted(frame, io, cost);
        cost.set_pipeline(pass, &self.pipeline);
        cost.set_bind_group(pass, 0, &bind, &[]);
        cost.set_bind_group(pass, 1, &self.params_bind, &[]);
        cost.dispatch_pixels(pass, frame.width, frame.height);
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
