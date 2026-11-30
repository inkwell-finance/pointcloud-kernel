//! `accumulate`: progressive running mean over frames (FAST path).

use std::any::Any;

use super::hole_fill::{make_pipeline, scratch_texture, HoleFillParams};
use super::{PostFrame, PostIo, PostPass, PostTargets};
use crate::context::{GpuContext, TrackedBuffer, TrackedTexture};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

/// One `rgba32float` history image.
struct History {
    _tex: TrackedTexture,
    view: wgpu::TextureView,
}

impl History {
    fn new(ctx: &GpuContext, width: u32, height: u32) -> Result<Self, GpuError> {
        let (_tex, view) = scratch_texture(
            ctx,
            "accumulate history",
            wgpu::TextureFormat::Rgba32Float,
            width,
            height,
        )?;
        Ok(Self { _tex, view })
    }
}

/// Running mean of `color.rgb * alpha` weighted by `alpha`.
pub struct AccumulatePass {
    io: PostIo,
    pipeline: wgpu::ComputePipeline,
    params_layout: wgpu::BindGroupLayout,
    params_buf: TrackedBuffer,
    history: Option<[History; 2]>,
    /// Index of the history holding the sums so far.
    current: usize,
    frames: u32,
    reset: bool,
    enabled: bool,
    /// Bind groups of the parameters and the two histories, per current history index.
    states: [Option<wgpu::BindGroup>; 2],
    written_reset: Option<u32>,
}

impl AccumulatePass {
    /// A disabled pass with an empty history.
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        _width: u32,
        _height: u32,
    ) -> Result<Self, GpuError> {
        let mut composer = composer.clone();
        composer.add_module(
            "accumulate_params",
            &HoleFillParams::wgsl().replace("HoleFillParams", "AccumulateParams"),
        );
        composer.add_module(
            "accumulate",
            include_str!("../shaders/post_accumulate.wgsl"),
        );
        let module = composer.create_module(ctx, "accumulate", "accumulate")?;
        let io = PostIo::new(ctx);
        let params_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("accumulate layout"),
                entries: &[
                    uniform_entry(),
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba32Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });
        let pipeline = make_pipeline(
            ctx,
            "accumulate",
            &module,
            &[io.layout(), &params_layout],
            "main",
        )?;
        let params_buf = ctx.create_buffer(
            "accumulate params",
            std::mem::size_of::<HoleFillParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        Ok(Self {
            io,
            pipeline,
            params_layout,
            params_buf,
            history: None,
            current: 0,
            frames: 0,
            reset: true,
            enabled: false,
            states: [None, None],
            written_reset: None,
        })
    }

    /// Clears the history on the next encode.
    pub fn reset(&mut self) {
        self.reset = true;
        self.frames = 0;
    }

    /// Frames accumulated since the last reset.
    pub fn frames(&self) -> u32 {
        self.frames
    }
}

fn uniform_entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl PostPass for AccumulatePass {
    fn name(&self) -> &str {
        "accumulate"
    }

    fn enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        if !on {
            self.history = None;
            self.states = [None, None];
            self.reset();
        }
    }

    fn resize(&mut self, _ctx: &GpuContext, _width: u32, _height: u32) -> Result<(), GpuError> {
        self.history = None;
        self.states = [None, None];
        self.reset();
        Ok(())
    }

    fn encode(
        &mut self,
        frame: &PostFrame<'_>,
        io: &PostTargets<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        let cost = Cost::new();
        let mut pass = cost.begin_pass(encoder, "accumulate");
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
        if self.history.is_none() {
            self.history = Some([
                History::new(frame.ctx, frame.width, frame.height)?,
                History::new(frame.ctx, frame.width, frame.height)?,
            ]);
            self.states = [None, None];
        }
        let Some(history) = &self.history else {
            return Ok(());
        };
        let flag = u32::from(self.reset);
        if self.written_reset != Some(flag) {
            let params = HoleFillParams {
                counts: [flag, 0, 0, 0],
                values: [0.0; 4],
            };
            cost.write_buffer(
                &frame.ctx.queue,
                &self.params_buf,
                0,
                bytemuck::bytes_of(&params),
            );
            self.written_reset = Some(flag);
        }
        let next = 1 - self.current;
        if self.states[self.current].is_none() {
            cost.note_bind_group();
            let state = frame
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("accumulate state"),
                    layout: &self.params_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.params_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &history[self.current].view,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&history[next].view),
                        },
                    ],
                });
            self.states[self.current] = Some(state);
        }
        let bind = self.io.bind_counted(frame, io, cost);
        cost.set_pipeline(pass, &self.pipeline);
        cost.set_bind_group(pass, 0, &bind, &[]);
        if let Some(state) = &self.states[self.current] {
            cost.set_bind_group(pass, 1, state, &[]);
        }
        cost.dispatch_pixels(pass, frame.width, frame.height);
        self.current = next;
        self.reset = false;
        self.frames = self.frames.saturating_add(1);
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
