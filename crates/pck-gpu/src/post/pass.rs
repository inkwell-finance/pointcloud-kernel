//! Trait and per-frame I/O descriptors for stages of [`super::PostChain`].

use crate::context::GpuContext;
use crate::error::GpuError;
use crate::kernel::cost::Cost;

/// Per-frame inputs shared by every pass.
pub struct PostFrame<'a> {
    /// The device context.
    pub ctx: &'a GpuContext,
    /// The `Globals` uniform buffer.
    pub globals: &'a wgpu::Buffer,
    /// Energy accumulation words (4 `u32` per pixel).
    pub energy: &'a wgpu::Buffer,
    /// Target width in pixels.
    pub width: u32,
    /// Target height in pixels.
    pub height: u32,
    /// Frame index.
    pub frame: u32,
}

/// Source and destination textures of one pass invocation.
pub struct PostTargets<'a> {
    /// Colour read by the pass.
    pub src_color: &'a wgpu::TextureView,
    /// Depth read by the pass.
    pub src_depth: &'a wgpu::TextureView,
    /// Colour written by the pass.
    pub dst_color: &'a wgpu::TextureView,
    /// Depth written by passes whose `writes_depth` is true.
    pub dst_depth: &'a wgpu::TextureView,
}

/// One stage of the post chain. Implement this (or use `wgsl_pass::WgslPostPass`) to extend it.
pub trait PostPass: Send {
    /// Unique name inside a chain.
    fn name(&self) -> &str;
    /// Whether the pass runs.
    fn enabled(&self) -> bool;
    /// Turns the pass on or off.
    fn set_enabled(&mut self, on: bool);
    /// True when the pass writes `dst_depth`; otherwise the chain forwards the previous depth.
    fn writes_depth(&self) -> bool {
        false
    }
    /// Target size changed.
    fn resize(&mut self, _ctx: &GpuContext, _width: u32, _height: u32) -> Result<(), GpuError> {
        Ok(())
    }
    /// Records the pass into `encoder`.
    fn encode(
        &mut self,
        frame: &PostFrame<'_>,
        io: &PostTargets<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError>;
    /// True when [`PostPass::encode_in_pass`] is implemented; the chain then records
    /// consecutive such passes into one compute pass instead of one pass each.
    fn supports_in_pass(&self) -> bool {
        false
    }
    /// Records the pass into a compute pass the chain has already begun (only called when
    /// [`PostPass::supports_in_pass`] is true).
    fn encode_in_pass(
        &mut self,
        _frame: &PostFrame<'_>,
        _io: &PostTargets<'_>,
        _pass: &mut wgpu::ComputePass<'_>,
        _cost: &Cost,
    ) -> Result<(), GpuError> {
        Err(GpuError::Unsupported(
            "this post pass cannot record into a shared compute pass".to_string(),
        ))
    }
    /// Downcast hook for `PostChain::typed_mut`.
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::super::{PostChain, PostIo};
    use super::*;
    use crate::context::ContextOptions;
    use crate::shader::ShaderComposer;
    use crate::targets::Targets;
    use pck_core::abi::GpuGlobals;

    #[test]
    fn has_last_surface_clears_when_passthrough_store_is_disabled() {
        let ctx = GpuContext::new_blocking(&ContextOptions::default()).unwrap();
        let mut composer = ShaderComposer::new();
        PostIo::register_modules(&mut composer);
        let mut chain = PostChain::new(&ctx, &composer, 8, 8).unwrap();
        let targets = Targets::new(&ctx, 8, 8).unwrap();
        let globals = ctx
            .create_buffer(
                "post test globals",
                std::mem::size_of::<GpuGlobals>() as u64,
                wgpu::BufferUsages::UNIFORM,
            )
            .unwrap();
        let frame = PostFrame {
            ctx: &ctx,
            globals: &globals,
            energy: targets.dummy_buffer(),
            width: 8,
            height: 8,
            frame: 0,
        };
        assert!(!chain.has_last_color() && !chain.has_last_depth());

        let enc_desc = wgpu::CommandEncoderDescriptor::default();
        let mut enc = ctx.device.create_command_encoder(&enc_desc);
        chain
            .encode(&frame, targets.color_view(), targets.depth_view(), &mut enc)
            .unwrap();
        ctx.queue.submit(Some(enc.finish()));
        assert!(chain.has_last_color() && chain.has_last_depth());

        let mut enc2 = ctx.device.create_command_encoder(&enc_desc);
        chain
            .encode_kernel_counted(
                &frame,
                targets.color_view(),
                targets.depth_view(),
                &mut enc2,
                &Cost::new(),
                true,
                true,
                false,
            )
            .unwrap();
        ctx.queue.submit(Some(enc2.finish()));
        assert!(!chain.has_last_color() && !chain.has_last_depth());
        assert!(chain.read_linear(&ctx).is_err() && chain.read_depth(&ctx).is_err());
        assert!(ctx.take_device_error().is_none());
    }
}
