//! The budget passes: measure, blocksum, scan, count, layout and emit (ARCHITECTURE 7.5).
//!
//! They turn the per-instance sample requests into an exact, error-diffused sample budget and
//! write the work items and indirect dispatch arguments the raster passes consume. The shader
//! reads `globals.counts.y` (instances), `globals.budget.x/.y` (capacities), `globals.caps`
//! (item capacity, sample budget, group count) and `globals.density`; the caller keeps the
//! globals uniform in sync with the [`WorkBuffers`].

use pck_core::abi::BUDGET_BLOCK;

use crate::context::GpuContext;
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::scene::SceneBuffers;
use crate::shader::ShaderComposer;
use crate::work::WorkBuffers;

/// Threads per workgroup of the per-instance and per-block passes.
const GROUP: u32 = 64;
/// Maximum workgroups along one dispatch dimension.
const MAX_DIM: u32 = 65_535;

/// The six budget pipelines.
pub struct BudgetPass {
    measure: wgpu::ComputePipeline,
    blocksum: wgpu::ComputePipeline,
    scan: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    layout: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
}

fn pipeline(
    ctx: &GpuContext,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> Result<wgpu::ComputePipeline, GpuError> {
    let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(layout),
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: ctx.pipeline_cache(),
        });
    match pollster::block_on(scope.pop()) {
        Some(error) => Err(GpuError::Shader {
            name: format!("budget::{entry}"),
            message: error.to_string(),
        }),
        None => Ok(pipeline),
    }
}

/// Dispatch dimensions covering `threads` threads of `GROUP` per workgroup; the shader
/// linearizes `gid.y * (num_workgroups.x * 64) + gid.x`.
fn dims(threads: u32) -> (u32, u32) {
    let groups = threads.div_ceil(GROUP);
    (groups.min(MAX_DIM), groups.div_ceil(MAX_DIM).max(1))
}

impl BudgetPass {
    /// Builds the pipelines. `composer` must already have the work modules registered
    /// (`WorkBuffers::register_modules`).
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        scene: &SceneBuffers,
        work: &WorkBuffers,
    ) -> Result<Self, GpuError> {
        let mut composer = composer.clone();
        composer.add_module("budget", include_str!("../shaders/budget.wgsl"));
        let module = composer.create_module(ctx, "budget", "budget")?;
        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("budget pipeline layout"),
                bind_group_layouts: &[Some(scene.layout()), Some(work.budget_layout())],
                immediate_size: 0,
            });
        Ok(Self {
            measure: pipeline(ctx, &layout, &module, "measure")?,
            blocksum: pipeline(ctx, &layout, &module, "blocksum")?,
            scan: pipeline(ctx, &layout, &module, "scan")?,
            count: pipeline(ctx, &layout, &module, "count")?,
            layout: pipeline(ctx, &layout, &module, "layout_groups")?,
            emit: pipeline(ctx, &layout, &module, "emit")?,
        })
    }

    /// Encodes measure, blocksum, scan, count, layout and emit for `instance_count` node
    /// instances (equal to `globals.counts.y`). With zero instances only `layout` runs, which
    /// zeroes the indirect arguments. Counters must have been cleared this frame.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneBuffers,
        work: &WorkBuffers,
        instance_count: u32,
    ) {
        self.encode_counted(encoder, scene, work, instance_count, &Cost::new());
    }

    /// Like [`BudgetPass::encode`], tallying the recorded commands in `cost`.
    pub fn encode_counted(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneBuffers,
        work: &WorkBuffers,
        instance_count: u32,
        cost: &Cost,
    ) {
        let mut pass = cost.begin_pass(encoder, "budget");
        cost.set_bind_group(&mut pass, 0, scene.bind_group(), &[]);
        cost.set_bind_group(&mut pass, 1, work.budget_bind_group(), &[]);
        let instances = instance_count.min(work.instance_capacity());
        let blocks = instances.div_ceil(BUDGET_BLOCK);
        if instances > 0 {
            let (x, y) = dims(instances);
            cost.set_pipeline(&mut pass, &self.measure);
            cost.dispatch(&mut pass, x, y, 1);
            let bx = blocks.min(MAX_DIM);
            let by = blocks.div_ceil(MAX_DIM).max(1);
            cost.set_pipeline(&mut pass, &self.blocksum);
            cost.dispatch(&mut pass, bx, by, 1);
            cost.set_pipeline(&mut pass, &self.scan);
            cost.dispatch(&mut pass, 1, 1, 1);
            cost.set_pipeline(&mut pass, &self.count);
            cost.dispatch(&mut pass, x, y, 1);
        }
        cost.set_pipeline(&mut pass, &self.layout);
        cost.dispatch(&mut pass, 1, 1, 1);
        if instances > 0 {
            let (x, y) = dims(instances);
            cost.set_pipeline(&mut pass, &self.emit);
            cost.dispatch(&mut pass, x, y, 1);
        }
    }
}
