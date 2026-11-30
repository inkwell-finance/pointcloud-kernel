//! Energy pass: composites the additive-splat energy accumulation onto the colour.

use super::{
    build_pipeline, storage_entry, uniform_entry, PostFrame, PostIo, PostPass, PostTargets,
};
use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

pck_core::gpu_struct! {
    /// Uniform of the energy pass (16 bytes).
    pub struct EnergyParams as "EnergyParams" {
        /// 0 linear, 1 canvas.
        pub mode: u32 => "u32",
        /// Padding.
        pub pad0: u32 => "u32",
        /// Padding.
        pub pad1: u32 => "u32",
        /// Padding.
        pub pad2: u32 => "u32",
    }
}

/// How energy is added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdditiveMode {
    /// Linear-light sum.
    Linear,
    /// WebGL canvas look: display-space sum, then alpha composite.
    Canvas,
}

/// The `energy` pass.
pub struct EnergyPass {
    enabled: bool,
    mode: AdditiveMode,
    io: PostIo,
    layout: wgpu::BindGroupLayout,
    params: TrackedBuffer,
    last_params: Option<EnergyParams>,
    inputs: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    pipeline: wgpu::ComputePipeline,
}

impl EnergyPass {
    /// Creates the pass (mode `Linear`).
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
                label: Some("energy inputs"),
                entries: &[storage_entry(0, true), uniform_entry(1)],
            });
        let mut composer = composer.clone();
        composer.add_module("energy_params", &EnergyParams::wgsl());
        let pipeline = build_pipeline(
            ctx,
            &composer,
            "energy",
            "post_energy",
            include_str!("../shaders/post_energy.wgsl"),
            &[io.layout(), &layout],
        )?;
        let params = ctx.create_buffer(
            "energy params",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        Ok(Self {
            enabled: true,
            mode: AdditiveMode::Linear,
            io,
            layout,
            params,
            last_params: None,
            inputs: None,
            pipeline,
        })
    }

    /// Selects the additive mode.
    pub fn set_mode(&mut self, mode: AdditiveMode) {
        self.mode = mode;
    }
}

impl PostPass for EnergyPass {
    fn name(&self) -> &str {
        "energy"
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
        let mut pass = cost.begin_pass(encoder, "energy");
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
        let mode = match self.mode {
            AdditiveMode::Linear => 0u32,
            AdditiveMode::Canvas => 1,
        };
        let words = EnergyParams {
            mode,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        if self.last_params != Some(words) {
            cost.write_buffer(
                &frame.ctx.queue,
                &self.params,
                0,
                bytemuck::bytes_of(&words),
            );
            self.last_params = Some(words);
        }
        let stale = self
            .inputs
            .as_ref()
            .is_none_or(|(buffer, _)| buffer != frame.energy);
        if stale {
            cost.note_bind_group();
            let group = frame
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("energy inputs"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: frame.energy.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.params.as_entire_binding(),
                        },
                    ],
                });
            self.inputs = Some((frame.energy.clone(), group));
        }
        let group = self.io.bind_counted(frame, io, cost);
        cost.set_pipeline(pass, &self.pipeline);
        cost.set_bind_group(pass, 0, &group, &[]);
        if let Some((_, inputs)) = &self.inputs {
            cost.set_bind_group(pass, 1, inputs, &[]);
        }
        cost.dispatch_pixels(pass, frame.width, frame.height);
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}
