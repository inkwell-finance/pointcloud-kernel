//! `bloom`: bright pass, separable Gaussian blur and additive composite.

use std::any::Any;

use super::hole_fill::{dispatch, make_pipeline, scratch_texture, uniform_layout, HoleFillParams};
use super::{PostFrame, PostIo, PostPass, PostTargets};
use crate::context::{GpuContext, TrackedBuffer, TrackedTexture};
use crate::error::GpuError;
use crate::shader::ShaderComposer;

/// Largest blur radius in pixels.
const MAX_RADIUS: u32 = 64;

/// One internal `rgba16float` image.
struct Image {
    _tex: TrackedTexture,
    view: wgpu::TextureView,
}

impl Image {
    fn new(ctx: &GpuContext, width: u32, height: u32) -> Result<Self, GpuError> {
        let (_tex, view) = scratch_texture(
            ctx,
            "bloom scratch",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        )?;
        Ok(Self { _tex, view })
    }
}

/// Bloom with luminance `threshold`, `strength` and blur `radius`.
pub struct BloomPass {
    io: PostIo,
    bright: wgpu::ComputePipeline,
    blur_h: wgpu::ComputePipeline,
    blur_v: wgpu::ComputePipeline,
    composite: wgpu::ComputePipeline,
    params_buf: TrackedBuffer,
    params_bind: wgpu::BindGroup,
    blurred_layout: wgpu::BindGroupLayout,
    images: Option<[Image; 2]>,
    blurred_bind: Option<wgpu::BindGroup>,
    enabled: bool,
    threshold: f32,
    strength: f32,
    radius: u32,
}

impl BloomPass {
    /// A disabled pass with threshold 1.0, strength 0.2 and radius 6 px.
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        _width: u32,
        _height: u32,
    ) -> Result<Self, GpuError> {
        let mut composer = composer.clone();
        composer.add_module(
            "bloom_params",
            &HoleFillParams::wgsl().replace("HoleFillParams", "BloomParams"),
        );
        composer.add_module("bloom", include_str!("../shaders/post_bloom.wgsl"));
        let module = composer.create_module(ctx, "bloom", "bloom")?;
        let io = PostIo::new(ctx);
        let layout = uniform_layout(ctx, "bloom params layout");
        let blurred_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("bloom blurred layout"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    }],
                });
        let two = [io.layout(), &layout];
        let three = [io.layout(), &layout, &blurred_layout];
        let bright = make_pipeline(ctx, "bloom bright", &module, &two, "bright")?;
        let blur_h = make_pipeline(ctx, "bloom blur_h", &module, &two, "blur_h")?;
        let blur_v = make_pipeline(ctx, "bloom blur_v", &module, &two, "blur_v")?;
        let composite = make_pipeline(ctx, "bloom composite", &module, &three, "composite")?;
        let params_buf = ctx.create_buffer(
            "bloom params",
            std::mem::size_of::<HoleFillParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let params_bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom params"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: params_buf.as_entire_binding(),
            }],
        });
        Ok(Self {
            io,
            bright,
            blur_h,
            blur_v,
            composite,
            params_buf,
            params_bind,
            blurred_layout,
            images: None,
            blurred_bind: None,
            enabled: false,
            threshold: 1.0,
            strength: 0.2,
            radius: 6,
        })
    }

    /// Bright-pass threshold in linear luminance units.
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Sets the bright-pass threshold.
    pub fn set_threshold(&mut self, threshold: f32) {
        self.threshold = threshold;
    }

    /// Strength of the added blurred light.
    pub fn strength(&self) -> f32 {
        self.strength
    }

    /// Sets the strength.
    pub fn set_strength(&mut self, strength: f32) {
        self.strength = strength;
    }

    /// Blur radius in pixels.
    pub fn radius(&self) -> u32 {
        self.radius
    }

    /// Sets the blur radius, clamped to 64 px.
    pub fn set_radius(&mut self, radius: u32) {
        self.radius = radius.min(MAX_RADIUS);
    }
}

impl PostPass for BloomPass {
    fn name(&self) -> &str {
        "bloom"
    }

    fn enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        if !on {
            self.images = None;
            self.blurred_bind = None;
        }
    }

    fn resize(&mut self, _ctx: &GpuContext, _width: u32, _height: u32) -> Result<(), GpuError> {
        self.images = None;
        self.blurred_bind = None;
        Ok(())
    }

    fn encode(
        &mut self,
        frame: &PostFrame<'_>,
        io: &PostTargets<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        if self.images.is_none() {
            self.images = Some([
                Image::new(frame.ctx, frame.width, frame.height)?,
                Image::new(frame.ctx, frame.width, frame.height)?,
            ]);
            self.blurred_bind = None;
        }
        let Some([a, b]) = &self.images else {
            return Ok(());
        };
        if self.blurred_bind.is_none() {
            self.blurred_bind = Some(frame.ctx.device.create_bind_group(
                &wgpu::BindGroupDescriptor {
                    label: Some("bloom blurred"),
                    layout: &self.blurred_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&a.view),
                    }],
                },
            ));
        }
        let Some(blurred) = &self.blurred_bind else {
            return Ok(());
        };
        let params = HoleFillParams {
            counts: [self.radius.min(MAX_RADIUS), 0, 0, 0],
            values: [self.threshold, self.strength, 0.0, 0.0],
        };
        frame
            .ctx
            .queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        // The depth destination is bound but never written by the intermediate stages.
        fn stage<'a>(
            io: &PostTargets<'a>,
            src: &'a wgpu::TextureView,
            dst: &'a wgpu::TextureView,
        ) -> PostTargets<'a> {
            PostTargets {
                src_color: src,
                src_depth: io.src_depth,
                dst_color: dst,
                dst_depth: io.dst_depth,
            }
        }
        let stages = [
            (
                "bloom bright",
                &self.bright,
                stage(io, io.src_color, &a.view),
            ),
            ("bloom blur_h", &self.blur_h, stage(io, &a.view, &b.view)),
            ("bloom blur_v", &self.blur_v, stage(io, &b.view, &a.view)),
        ];
        for (label, pipeline, targets) in &stages {
            let bind = self.io.bind(frame, targets);
            dispatch(
                encoder,
                label,
                pipeline,
                &[&bind, &self.params_bind],
                frame.width,
                frame.height,
            );
        }
        let bind = self.io.bind(frame, io);
        dispatch(
            encoder,
            "bloom composite",
            &self.composite,
            &[&bind, &self.params_bind, blurred],
            frame.width,
            frame.height,
        );
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
