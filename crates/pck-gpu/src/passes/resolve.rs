//! Resolve passes: raw targets to linear colour and view depth, progressive reconcile and the
//! visible-pixel count (ARCHITECTURE section 7.7).

use std::sync::Mutex;

use crate::context::GpuContext;
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::shader::ShaderComposer;
use crate::targets::Targets;

const RESOLVE_WGSL: &str = include_str!("../shaders/resolve.wgsl");

/// Which raw representation is resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolveMode {
    /// One depth-tested sample per pixel (packed linear RGB9E5 payload).
    Fast,
    /// Averaged accumulation over the depth tolerance.
    Hq,
}

/// Compute pipelines that resolve the raster targets.
pub struct ResolvePass {
    device: wgpu::Device,
    layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    targets_generation: u64,
    fast: wgpu::ComputePipeline,
    hq: wgpu::ComputePipeline,
    fast_counted: wgpu::ComputePipeline,
    hq_counted: wgpu::ComputePipeline,
    reconcile: wgpu::ComputePipeline,
    visible: wgpu::ComputePipeline,
    counters_layout: wgpu::BindGroupLayout,
    visible_layout: wgpu::BindGroupLayout,
    empty_group: wgpu::BindGroup,
    counters_cache: Mutex<Option<(wgpu::Buffer, wgpu::BindGroup)>>,
    visible_cache: Mutex<Option<(wgpu::TextureView, wgpu::Buffer, wgpu::BindGroup)>>,
}

fn buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn storage_texture_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn pipeline(
    ctx: &GpuContext,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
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
            name: entry.to_string(),
            message: error.to_string(),
        }),
        None => Ok(pipeline),
    }
}

fn make_bind_group(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    targets: &Targets,
    globals: &wgpu::Buffer,
) -> wgpu::BindGroup {
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("resolve"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: targets.vis_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: targets.acc_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: targets.ref_depth_buffer().as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: globals.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(targets.color_view()),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(targets.depth_view()),
            },
        ],
    })
}

impl ResolvePass {
    /// Builds the pipelines; `globals` is the scene's uniform `Globals` buffer.
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        targets: &Targets,
        globals: &wgpu::Buffer,
    ) -> Result<Self, GpuError> {
        let mut composer = composer.clone();
        composer.add_module("resolve", RESOLVE_WGSL);
        if targets.int64() {
            composer.define("INT64");
        } else {
            composer.undefine("INT64");
        }
        let module = composer.create_module(ctx, "resolve", "resolve")?;
        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("resolve layout"),
                entries: &[
                    buffer_entry(0, true),
                    buffer_entry(1, false),
                    buffer_entry(2, false),
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    storage_texture_entry(4, wgpu::TextureFormat::Rgba16Float),
                    storage_texture_entry(5, wgpu::TextureFormat::R32Float),
                ],
            });
        let counters_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("resolve counters layout"),
                    entries: &[buffer_entry(0, false)],
                });
        let visible_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("visible layout"),
                    entries: &[
                        buffer_entry(0, false),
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
                    ],
                });
        let empty_layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("resolve empty layout"),
                entries: &[],
            });
        let empty_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resolve empty"),
            layout: &empty_layout,
            entries: &[],
        });
        let main_pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("resolve pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let counted_pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("resolve counted pipeline layout"),
                bind_group_layouts: &[Some(&layout), Some(&counters_layout)],
                immediate_size: 0,
            });
        let visible_pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("visible pipeline layout"),
                bind_group_layouts: &[Some(&empty_layout), Some(&visible_layout)],
                immediate_size: 0,
            });
        Ok(Self {
            device: ctx.device.clone(),
            bind_group: make_bind_group(ctx, &layout, targets, globals),
            targets_generation: targets.generation(),
            fast: pipeline(ctx, &module, &main_pl, "resolve_fast")?,
            hq: pipeline(ctx, &module, &main_pl, "resolve_hq")?,
            fast_counted: pipeline(ctx, &module, &counted_pl, "resolve_fast_counted")?,
            hq_counted: pipeline(ctx, &module, &counted_pl, "resolve_hq_counted")?,
            reconcile: pipeline(ctx, &module, &main_pl, "reconcile")?,
            visible: pipeline(ctx, &module, &visible_pl, "visible_count")?,
            layout,
            counters_layout,
            visible_layout,
            empty_group,
            counters_cache: Mutex::new(None),
            visible_cache: Mutex::new(None),
        })
    }

    /// Rebuilds the bind group after [`Targets::resize`] or a new globals buffer.
    pub fn rebind(
        &mut self,
        ctx: &GpuContext,
        targets: &Targets,
        globals: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        self.bind_group = make_bind_group(ctx, &self.layout, targets, globals);
        self.targets_generation = targets.generation();
        Ok(())
    }

    /// Rebuilds the bind group only if `targets` allocated or resized buffers since the last bind.
    pub fn rebind_if_stale(
        &mut self,
        ctx: &GpuContext,
        targets: &Targets,
        globals: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        if self.targets_generation != targets.generation() {
            self.rebind(ctx, targets, globals)?;
        }
        Ok(())
    }

    fn dispatch_pixels(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &Targets,
        pipeline: &wgpu::ComputePipeline,
        label: &str,
        cost: &Cost,
    ) {
        let mut pass = cost.begin_pass(encoder, label);
        cost.set_pipeline(&mut pass, pipeline);
        cost.set_bind_group(&mut pass, 0, &self.bind_group, &[]);
        cost.dispatch_pixels(&mut pass, targets.width(), targets.height());
    }

    /// Resolves the raw targets into the colour and depth textures.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, targets: &Targets, mode: ResolveMode) {
        let cost = Cost::new();
        match mode {
            ResolveMode::Fast => {
                self.dispatch_pixels(encoder, targets, &self.fast, "resolve fast", &cost);
            }
            ResolveMode::Hq => {
                self.dispatch_pixels(encoder, targets, &self.hq, "resolve hq", &cost);
            }
        }
    }

    /// Discards accumulated sums that belong to a surface found to be occluded.
    pub fn encode_reconcile(&self, encoder: &mut wgpu::CommandEncoder, targets: &Targets) {
        self.encode_reconcile_counted(encoder, targets, &Cost::new());
    }

    /// Like [`ResolvePass::encode_reconcile`], tallying the recorded commands in `cost`.
    pub fn encode_reconcile_counted(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &Targets,
        cost: &Cost,
    ) {
        self.dispatch_pixels(encoder, targets, &self.reconcile, "reconcile", cost);
    }

    /// The bind group of the visible-count pass, rebuilt only when the depth view or the
    /// counters buffer is a different resource than last time.
    fn visible_group(
        &self,
        targets: &Targets,
        counters: &wgpu::Buffer,
        cost: &Cost,
    ) -> wgpu::BindGroup {
        let mut cache = self
            .visible_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((view, buffer, group)) = cache.as_ref() {
            if view == targets.depth_view() && buffer == counters {
                return group.clone();
            }
        }
        cost.note_bind_group();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("visible count"),
            layout: &self.visible_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: counters.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(targets.depth_view()),
                },
            ],
        });
        *cache = Some((
            targets.depth_view().clone(),
            counters.clone(),
            group.clone(),
        ));
        group
    }

    fn counters_group(&self, counters: &wgpu::Buffer, cost: &Cost) -> wgpu::BindGroup {
        let mut cache = self
            .counters_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((buffer, group)) = cache.as_ref() {
            if buffer == counters {
                return group.clone();
            }
        }
        cost.note_bind_group();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resolve counters"),
            layout: &self.counters_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: counters.as_entire_binding(),
            }],
        });
        *cache = Some((counters.clone(), group.clone()));
        group
    }

    fn record_visible(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        targets: &Targets,
        group: &wgpu::BindGroup,
        cost: &Cost,
    ) {
        cost.set_pipeline(pass, &self.visible);
        cost.set_bind_group(pass, 0, &self.empty_group, &[]);
        cost.set_bind_group(pass, 1, group, &[]);
        cost.dispatch_pixels(pass, targets.width(), targets.height());
    }

    /// Adds the number of pixels with resolved depth > 0 to `counters[STAT_VISIBLE]`.
    pub fn encode_visible_count(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &Targets,
        counters: &wgpu::Buffer,
    ) {
        let cost = Cost::new();
        let group = self.visible_group(targets, counters, &cost);
        let mut pass = cost.begin_pass(encoder, "visible count");
        self.record_visible(&mut pass, targets, &group, &cost);
    }

    /// Resolve plus the visible-pixel count fused in one dispatch, tallied in `cost`.
    pub fn encode_resolved(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        targets: &Targets,
        mode: ResolveMode,
        counters: &wgpu::Buffer,
        cost: &Cost,
    ) {
        let group = self.counters_group(counters, cost);
        let mut pass = cost.begin_pass(encoder, "resolve");
        let pipeline = match mode {
            ResolveMode::Fast => &self.fast_counted,
            ResolveMode::Hq => &self.hq_counted,
        };
        cost.set_pipeline(&mut pass, pipeline);
        cost.set_bind_group(&mut pass, 0, &self.bind_group, &[]);
        cost.set_bind_group(&mut pass, 1, &group, &[]);
        cost.dispatch_pixels(&mut pass, targets.width(), targets.height());
    }
}
