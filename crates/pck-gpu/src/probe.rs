//! `Probe`: batched random access to logical points (ARCHITECTURE section 7.8).
//!
//! Queries `(object, leaf, j)` or `(object, node, k)` in any order are evaluated by the same
//! `eval_address` / `eval_ordinal` the frame passes use and returned as [`GpuPointEval`].

use crate::context::GpuContext;
use crate::error::GpuError;
use crate::records::{GpuPointEval, GpuProbeQuery};
use crate::scene::SceneBuffers;
use crate::shader::ShaderComposer;

/// Queries per dispatch; larger batches are split so no binding or dispatch limit is reached.
const CHUNK: usize = 1 << 20;
/// Workgroup size of `probe.wgsl`.
const GROUP: usize = 64;

/// A compute pipeline that evaluates batches of point queries.
pub struct Probe {
    pipeline: wgpu::ComputePipeline,
    work_layout: wgpu::BindGroupLayout,
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Probe {
    /// A probe running the generic interpreter.
    pub fn new(
        ctx: &GpuContext,
        scene: &SceneBuffers,
        composer: &ShaderComposer,
    ) -> Result<Self, GpuError> {
        Self::build(ctx, scene, composer)
    }

    /// A probe whose `POINT_PROGRAM` slot is replaced by `wgsl_body` (the specialized path;
    /// the body is `pck_core::isa::wgsl_jit(shape_code)` or `wgsl_jit_scalar(shape_code)`).
    pub fn with_program(
        ctx: &GpuContext,
        scene: &SceneBuffers,
        composer: &ShaderComposer,
        wgsl_body: &str,
    ) -> Result<Self, GpuError> {
        let mut specialized = composer.clone();
        specialized.define("NO_VM");
        if wgsl_body.starts_with(pck_core::isa::WGSL_JIT_SCALAR_MARKER) {
            specialized.define("JIT_SCALAR");
        }
        specialized.set_slot("POINT_PROGRAM", wgsl_body);
        Self::build(ctx, scene, &specialized)
    }

    fn build(
        ctx: &GpuContext,
        scene: &SceneBuffers,
        composer: &ShaderComposer,
    ) -> Result<Self, GpuError> {
        let mut composer = composer.clone();
        composer.add_module("probe", include_str!("shaders/probe.wgsl"));
        let module = composer.create_module(ctx, "probe", "probe")?;
        let work_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("probe work layout"),
                entries: &[storage_entry(0, true), storage_entry(1, false)],
            });
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("probe pipeline layout"),
                bind_group_layouts: &[Some(scene.layout()), Some(&work_layout)],
                immediate_size: 0,
            });
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("probe pipeline"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(GpuError::Shader {
                name: "probe".to_string(),
                message: error.to_string(),
            });
        }
        Ok(Self {
            pipeline,
            work_layout,
        })
    }

    /// Evaluates every query, in the given order; empty input returns empty output.
    pub fn run(
        &self,
        ctx: &GpuContext,
        scene: &SceneBuffers,
        queries: &[GpuProbeQuery],
    ) -> Result<Vec<GpuPointEval>, GpuError> {
        let mut out = Vec::with_capacity(queries.len());
        for chunk in queries.chunks(CHUNK) {
            out.extend(self.run_chunk(ctx, scene, chunk)?);
        }
        Ok(out)
    }

    fn run_chunk(
        &self,
        ctx: &GpuContext,
        scene: &SceneBuffers,
        queries: &[GpuProbeQuery],
    ) -> Result<Vec<GpuPointEval>, GpuError> {
        let query_bytes = std::mem::size_of_val(queries) as u64;
        let result_bytes = (queries.len() * std::mem::size_of::<GpuPointEval>()) as u64;
        let query_buf = ctx.create_buffer(
            "probe queries",
            query_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        let result_buf = ctx.create_buffer(
            "probe results",
            result_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )?;
        ctx.queue
            .write_buffer(&query_buf, 0, bytemuck::cast_slice(queries));
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe work"),
            layout: &self.work_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: query_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: result_buf.as_entire_binding(),
                },
            ],
        });
        let groups = u32::try_from(queries.len().div_ceil(GROUP))
            .map_err(|_| GpuError::InvalidInput("probe batch too large".to_string()))?;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, scene.bind_group(), &[]);
            pass.set_bind_group(1, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        ctx.queue.submit(Some(encoder.finish()));
        let bytes = ctx.read_buffer(&result_buf, 0, result_bytes)?;
        Ok(bytes
            .chunks_exact(std::mem::size_of::<GpuPointEval>())
            .map(bytemuck::pod_read_unaligned::<GpuPointEval>)
            .collect())
    }
}
