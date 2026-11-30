//! `WgslPostPass`: the documented extension interface for third-party post passes.
//!
//! The body defines `fn post_pixel(color: vec4<f32>, depth: f32, coord: vec2<i32>) -> vec4<f32>`
//! and may read `globals`; for example an RGB inverter is
//! `fn post_pixel(color: vec4<f32>, depth: f32, coord: vec2<i32>) -> vec4<f32> { return vec4<f32>(vec3<f32>(1.0) - color.rgb, 1.0); }`.

use super::{build_pipeline, PostFrame, PostIo, PostPass, PostTargets};
use crate::context::GpuContext;
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

/// A post pass compiled from user WGSL.
pub struct WgslPostPass {
    name: String,
    enabled: bool,
    io: PostIo,
    pipeline: wgpu::ComputePipeline,
}

impl WgslPostPass {
    /// Compiles `body` (which defines `post_pixel`) into a pass called `name`.
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        name: &str,
        body: &str,
    ) -> Result<Self, GpuError> {
        let mut composer = composer.clone();
        composer.set_slot("POST_BODY", body);
        let io = PostIo::new(ctx);
        let pipeline = build_pipeline(
            ctx,
            &composer,
            name,
            "post_user",
            include_str!("../shaders/post_user.wgsl"),
            &[io.layout()],
        )?;
        Ok(Self {
            name: name.to_string(),
            enabled: true,
            io,
            pipeline,
        })
    }
}

impl PostPass for WgslPostPass {
    fn name(&self) -> &str {
        &self.name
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
        let mut pass = cost.begin_pass(encoder, &self.name);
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
        let group = self.io.bind_counted(frame, io, cost);
        cost.set_pipeline(pass, &self.pipeline);
        cost.set_bind_group(pass, 0, &group, &[]);
        cost.dispatch_pixels(pass, frame.width, frame.height);
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}
