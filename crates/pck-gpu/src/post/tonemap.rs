//! Tonemap pass: identity, ACES filmic fit, or exponential exposure.

use super::{build_pipeline, uniform_entry, PostFrame, PostIo, PostPass, PostTargets};
use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

pck_core::gpu_struct! {
    /// Uniform of the tonemap pass (16 bytes).
    pub struct TonemapParams as "TonemapParams" {
        /// 0 identity, 1 filmic, 2 exposure.
        pub mode: u32 => "u32",
        /// Exposure multiplier.
        pub exposure: f32 => "f32",
        /// Padding.
        pub pad0: u32 => "u32",
        /// Padding.
        pub pad1: u32 => "u32",
    }
}

/// Tone curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TonemapMode {
    /// Bit-exact pass-through.
    Identity,
    /// ACES fit of `rgb * exposure`.
    Filmic,
    /// `1 - exp(-exposure * rgb)`.
    Exposure,
}

/// The `tonemap` pass.
pub struct TonemapPass {
    enabled: bool,
    mode: TonemapMode,
    exposure: f32,
    io: PostIo,
    params_bind: wgpu::BindGroup,
    last_params: Option<TonemapParams>,
    params: TrackedBuffer,
    pipeline: wgpu::ComputePipeline,
}

impl TonemapPass {
    /// Creates the pass (mode `Filmic`, exposure 1).
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        _width: u32,
        _height: u32,
    ) -> Result<Self, GpuError> {
        let io = PostIo::new(ctx);
        let params_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("tonemap params"),
                entries: &[uniform_entry(0)],
            });
        let mut composer = composer.clone();
        composer.add_module("tonemap_params", &TonemapParams::wgsl());
        let pipeline = build_pipeline(
            ctx,
            &composer,
            "tonemap",
            "post_tonemap",
            include_str!("../shaders/post_tonemap.wgsl"),
            &[io.layout(), &params_layout],
        )?;
        let params = ctx.create_buffer(
            "tonemap params",
            16,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let params_bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap params"),
            layout: &params_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            }],
        });
        Ok(Self {
            enabled: true,
            mode: TonemapMode::Filmic,
            exposure: 1.0,
            io,
            params_bind,
            last_params: None,
            params,
            pipeline,
        })
    }

    /// Selects the curve.
    pub fn set_mode(&mut self, mode: TonemapMode) {
        self.mode = mode;
    }

    /// The current curve.
    pub fn mode(&self) -> TonemapMode {
        self.mode
    }

    /// Sets the exposure multiplier.
    pub fn set_exposure(&mut self, exposure: f32) {
        self.exposure = exposure;
    }
}

impl PostPass for TonemapPass {
    fn name(&self) -> &str {
        "tonemap"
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
        let mut pass = cost.begin_pass(encoder, "tonemap");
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
            TonemapMode::Identity => 0u32,
            TonemapMode::Filmic => 1,
            TonemapMode::Exposure => 2,
        };
        let words = TonemapParams {
            mode,
            exposure: self.exposure,
            pad0: 0,
            pad1: 0,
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
        let group = self.io.bind_counted(frame, io, cost);
        cost.set_pipeline(pass, &self.pipeline);
        cost.set_bind_group(pass, 0, &group, &[]);
        cost.set_bind_group(pass, 1, &self.params_bind, &[]);
        cost.dispatch_pixels(pass, frame.width, frame.height);
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}
