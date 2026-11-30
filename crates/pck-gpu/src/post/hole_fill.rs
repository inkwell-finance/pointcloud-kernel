//! `hole_fill`: depth-aware hole and back-layer-leak filling (ARCHITECTURE section 7.7).
//!
//! Every decision uses geometry depth only; colour is only averaged, never consulted.

use std::any::Any;

use super::{PostFrame, PostIo, PostPass, PostTargets};
use crate::context::{GpuContext, TrackedTexture};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;

pck_core::gpu_struct! {
    /// Parameters shared by the small post passes (32 bytes): integer then float vector.
    pub struct HoleFillParams as "HoleFillParams" {
        /// `x` = minimum front neighbours.
        pub counts: [u32; 4] => "vec4<u32>",
        /// `x` = leak ratio.
        pub values: [f32; 4] => "vec4<f32>",
    }
}

/// Workgroup edge of every post shader.
const TILE: u32 = 8;

/// An internal colour + depth texture pair.
pub(crate) struct Scratch {
    _color_tex: TrackedTexture,
    /// `rgba16float` view (sampled and storage).
    pub color: wgpu::TextureView,
    _depth_tex: TrackedTexture,
    /// `r32float` view (sampled and storage).
    pub depth: wgpu::TextureView,
}

pub(crate) fn scratch_texture(
    ctx: &GpuContext,
    label: &str,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> Result<(TrackedTexture, wgpu::TextureView), GpuError> {
    let tex = ctx.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })?;
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    Ok((tex, view))
}

impl Scratch {
    /// A colour (`rgba16float`) and depth (`r32float`) pair.
    pub(crate) fn new(ctx: &GpuContext, width: u32, height: u32) -> Result<Self, GpuError> {
        let (_color_tex, color) = scratch_texture(
            ctx,
            "post scratch color",
            wgpu::TextureFormat::Rgba16Float,
            width,
            height,
        )?;
        let (_depth_tex, depth) = scratch_texture(
            ctx,
            "post scratch depth",
            wgpu::TextureFormat::R32Float,
            width,
            height,
        )?;
        Ok(Self {
            _color_tex,
            color,
            _depth_tex,
            depth,
        })
    }
}

/// A layout with one compute-visible uniform at binding 0.
pub(crate) fn uniform_layout(ctx: &GpuContext, label: &str) -> wgpu::BindGroupLayout {
    ctx.device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        })
}

/// Compiles `entry` of `module` against `layouts`, reporting validation errors.
pub(crate) fn make_pipeline(
    ctx: &GpuContext,
    label: &str,
    module: &wgpu::ShaderModule,
    layouts: &[&wgpu::BindGroupLayout],
    entry: &str,
) -> Result<wgpu::ComputePipeline, GpuError> {
    let entries: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().map(|l| Some(*l)).collect();
    let layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &entries,
            immediate_size: 0,
        });
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: ctx.pipeline_cache(),
        });
    match pollster::block_on(scope.pop()) {
        Some(error) => Err(GpuError::Shader {
            name: label.to_string(),
            message: error.to_string(),
        }),
        None => Ok(pipeline),
    }
}

/// Records one compute pass dispatching `pipeline` over a `width x height` image.
pub(crate) fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    groups: &[&wgpu::BindGroup],
    width: u32,
    height: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    for (index, group) in (0u32..).zip(groups) {
        pass.set_bind_group(index, *group, &[]);
    }
    pass.dispatch_workgroups(width.div_ceil(TILE), height.div_ceil(TILE), 1);
}

/// Depth-aware fill of empty pixels and back-layer leaks.
pub struct HoleFillPass {
    io: PostIo,
    pipeline: wgpu::ComputePipeline,
    params_buf: crate::context::TrackedBuffer,
    params_bind: wgpu::BindGroup,
    scratch: [Option<Scratch>; 2],
    enabled: bool,
    iterations: u32,
    min_neighbours: u32,
    leak_ratio: f32,
    written: Option<[u32; 2]>,
}

impl HoleFillPass {
    /// A pass with 2 iterations, 5 minimum neighbours and leak ratio 1.05.
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        _width: u32,
        _height: u32,
    ) -> Result<Self, GpuError> {
        let mut composer = composer.clone();
        composer.add_module("hole_fill_params", &HoleFillParams::wgsl());
        composer.add_module("hole_fill", include_str!("../shaders/post_hole_fill.wgsl"));
        let module = composer.create_module(ctx, "hole_fill", "hole_fill")?;
        let io = PostIo::new(ctx);
        let layout = uniform_layout(ctx, "hole_fill params layout");
        let pipeline = make_pipeline(ctx, "hole_fill", &module, &[io.layout(), &layout], "main")?;
        let params_buf = ctx.create_buffer(
            "hole_fill params",
            std::mem::size_of::<HoleFillParams>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        let params_bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hole_fill params"),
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
            scratch: [None, None],
            enabled: true,
            iterations: 2,
            min_neighbours: 5,
            leak_ratio: 1.05,
            written: None,
        })
    }

    /// Number of fill iterations (at least 1).
    pub fn iterations(&self) -> u32 {
        self.iterations
    }

    /// Sets the iteration count; 0 is raised to 1.
    pub fn set_iterations(&mut self, iterations: u32) {
        self.iterations = iterations.max(1);
        if self.iterations < 3 {
            self.scratch[1] = None;
        }
        if self.iterations < 2 {
            self.scratch[0] = None;
        }
    }

    fn ensure_scratch(
        &mut self,
        ctx: &GpuContext,
        slot: usize,
        width: u32,
        height: u32,
    ) -> Result<(), GpuError> {
        if self.scratch.get(slot).is_some_and(Option::is_none) {
            self.scratch[slot] = Some(Scratch::new(ctx, width, height)?);
        }
        Ok(())
    }

    /// Minimum agreeing neighbours (of 8) needed to fill.
    pub fn min_neighbours(&self) -> u32 {
        self.min_neighbours
    }

    /// Sets the minimum agreeing neighbours.
    pub fn set_min_neighbours(&mut self, count: u32) {
        self.min_neighbours = count;
    }

    /// Depth ratio under which neighbours count as the same surface.
    pub fn leak_ratio(&self) -> f32 {
        self.leak_ratio
    }

    /// Sets the leak ratio.
    pub fn set_leak_ratio(&mut self, ratio: f32) {
        self.leak_ratio = ratio;
    }
}

impl PostPass for HoleFillPass {
    fn name(&self) -> &str {
        "hole_fill"
    }

    fn enabled(&self) -> bool {
        self.enabled
    }

    fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        if !on {
            self.scratch = [None, None];
        }
    }

    fn writes_depth(&self) -> bool {
        true
    }

    fn resize(&mut self, _ctx: &GpuContext, _width: u32, _height: u32) -> Result<(), GpuError> {
        self.scratch = [None, None];
        Ok(())
    }

    fn encode(
        &mut self,
        frame: &PostFrame<'_>,
        io: &PostTargets<'_>,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), GpuError> {
        let cost = Cost::new();
        let mut pass = cost.begin_pass(encoder, "hole_fill");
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
        let key = [self.min_neighbours, self.leak_ratio.to_bits()];
        if self.written != Some(key) {
            let params = HoleFillParams {
                counts: [self.min_neighbours, 0, 0, 0],
                values: [self.leak_ratio, 0.0, 0.0, 0.0],
            };
            cost.write_buffer(
                &frame.ctx.queue,
                &self.params_buf,
                0,
                bytemuck::bytes_of(&params),
            );
            self.written = Some(key);
        }
        let iterations = self.iterations.max(1);
        if iterations >= 2 {
            self.ensure_scratch(frame.ctx, 0, frame.width, frame.height)?;
        }
        if iterations >= 3 {
            self.ensure_scratch(frame.ctx, 1, frame.width, frame.height)?;
        }
        let mut src_color = io.src_color;
        let mut src_depth = io.src_depth;
        cost.set_pipeline(pass, &self.pipeline);
        cost.set_bind_group(pass, 1, &self.params_bind, &[]);
        for k in 0..iterations {
            let (dst_color, dst_depth) = if k + 1 == iterations {
                (io.dst_color, io.dst_depth)
            } else {
                let s = self.scratch[(k % 2) as usize].as_ref().ok_or_else(|| {
                    GpuError::InvalidInput("missing hole_fill scratch surface".to_string())
                })?;
                (&s.color, &s.depth)
            };
            let targets = PostTargets {
                src_color,
                src_depth,
                dst_color,
                dst_depth,
            };
            let bind = self.io.bind_counted(frame, &targets, cost);
            cost.set_bind_group(pass, 0, &bind, &[]);
            cost.dispatch_pixels(pass, frame.width, frame.height);
            src_color = dst_color;
            src_depth = dst_depth;
        }
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
