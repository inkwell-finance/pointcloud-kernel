//! Pipelines, bind groups and the descriptor prepass of the ceiling kernels.
//!
//! The shaders are plain hand-written WGSL files of this directory. They are assembled by text
//! concatenation with the ABI declarations, the sampling library and the hash library only:
//! no `ShaderComposer`, no interpreter, no generated program text.

use pck_core::abi::{self, ITEM_SAMPLES};
use pck_core::{hash, sample};
use pck_gpu::context::{GpuContext, TrackedBuffer};
use pck_gpu::{GpuError, SceneBuffers};

use pck_engine::error::EngineError;

/// Workgroup sizes of the sweep.
pub(super) const WORKGROUP_SIZES: [u32; 3] = [64, 128, 256];
/// Steps per invocation of the atomic kernel's sweep (the direct kernel keeps the product's
/// 16 steps per lane).
pub(super) const LANE_COUNTS: [u32; 3] = [1, 4, 8];
/// Workgroup size of the untimed descriptor prepass (one product work item per workgroup).
const PREPASS_WG: u32 = 128;
/// Largest workgroup count along x of one dispatch (the rest goes to y).
const ROW: u32 = 32768;

const COMMON: &str = include_str!("common.wgsl");
const DIRECT: &str = include_str!("direct.wgsl");
const DESC: &str = include_str!("desc.wgsl");
const ATOMIC: &str = include_str!("atomic.wgsl");

/// Workgroup counts `(x, y)` covering `groups` workgroups.
pub(super) fn dims(groups: u32) -> (u32, u32) {
    let x = groups.clamp(1, ROW);
    (x, groups.div_ceil(x).max(1))
}

fn entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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

fn bind(
    ctx: &GpuContext,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: u32::try_from(i).unwrap_or(u32::MAX),
            resource: b.as_entire_binding(),
        })
        .collect();
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

fn consts(wg: u32, lanes: u32) -> String {
    format!("const CEIL_WG: u32 = {wg}u;\nconst CEIL_LANES: u32 = {lanes}u;\n")
}

/// The ABI declarations, scene bindings, hash and sampling libraries (nothing else).
fn libraries() -> String {
    format!(
        "{}\n{}\n{}\n{}\n",
        abi::wgsl_prelude(),
        abi::WGSL_SCENE_BINDINGS,
        hash::WGSL,
        sample::WGSL
    )
}

/// Compiles `source` into a compute pipeline; a validation error becomes a typed error.
fn pipeline(
    ctx: &GpuContext,
    label: &str,
    source: String,
    layout: &wgpu::PipelineLayout,
) -> Result<wgpu::ComputePipeline, EngineError> {
    let _ = ctx.take_device_error();
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
    match ctx.take_device_error() {
        Some(message) => Err(EngineError::Gpu(GpuError::Shader {
            name: label.to_owned(),
            message,
        })),
        None => Ok(pipeline),
    }
}

/// Bind group layouts and pipeline layouts of the three kernels.
pub(super) struct Kernels {
    direct_layout: wgpu::BindGroupLayout,
    direct_pl: wgpu::PipelineLayout,
    desc_layout: wgpu::BindGroupLayout,
    desc_pl: wgpu::PipelineLayout,
    atomic_layout: wgpu::BindGroupLayout,
    atomic_pl: wgpu::PipelineLayout,
}

impl Kernels {
    /// Layouts for kernels that read the scene bind group `scene`.
    pub(super) fn new(ctx: &GpuContext, scene: &SceneBuffers) -> Self {
        let layout = |label: &str, entries: &[wgpu::BindGroupLayoutEntry]| {
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some(label),
                    entries,
                })
        };
        let direct_layout = layout("ceiling direct", &[entry(0, true), entry(1, false)]);
        let desc_layout = layout(
            "ceiling desc",
            &[
                entry(0, true),
                entry(1, false),
                entry(2, false),
                entry(3, false),
            ],
        );
        let atomic_layout = layout(
            "ceiling atomic",
            &[
                entry(0, false),
                entry(1, true),
                entry(2, true),
                entry(3, true),
            ],
        );
        let plain = |label: &str, groups: &[Option<&wgpu::BindGroupLayout>]| {
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: groups,
                    immediate_size: 0,
                })
        };
        let direct_pl = plain(
            "ceiling direct",
            &[Some(scene.layout()), Some(&direct_layout)],
        );
        let desc_pl = plain("ceiling desc", &[Some(scene.layout()), Some(&desc_layout)]);
        let atomic_pl = plain("ceiling atomic", &[Some(&atomic_layout)]);
        Self {
            direct_layout,
            direct_pl,
            desc_layout,
            desc_pl,
            atomic_layout,
            atomic_pl,
        }
    }

    /// The direct kernel `C` at workgroup size `wg`: one invocation per `lanes` consecutive
    /// steps of a product lane (`lanes` divides `SAMPLES_PER_THREAD`).
    pub(super) fn direct(
        &self,
        ctx: &GpuContext,
        wg: u32,
        lanes: u32,
    ) -> Result<wgpu::ComputePipeline, EngineError> {
        let source = format!("{}{}\n{COMMON}\n{DIRECT}", libraries(), consts(wg, lanes));
        pipeline(
            ctx,
            &format!("ceiling direct {wg}x{lanes}"),
            source,
            &self.direct_pl,
        )
    }

    /// The raw `atomicMax` kernel at workgroup size `wg` and `lanes` samples per invocation.
    pub(super) fn atomic(
        &self,
        ctx: &GpuContext,
        wg: u32,
        lanes: u32,
    ) -> Result<wgpu::ComputePipeline, EngineError> {
        let source = format!("{}\n{ATOMIC}", consts(wg, lanes));
        pipeline(
            ctx,
            &format!("ceiling atomic {wg}x{lanes}"),
            source,
            &self.atomic_pl,
        )
    }

    fn prepass(&self, ctx: &GpuContext) -> Result<wgpu::ComputePipeline, EngineError> {
        let source = format!(
            "{}{}\n{COMMON}\n{DESC}",
            libraries(),
            consts(PREPASS_WG, abi::SAMPLES_PER_THREAD)
        );
        pipeline(ctx, "ceiling descriptors", source, &self.desc_pl)
    }

    /// Group 1 of the direct kernel: work items and the destination.
    pub(super) fn direct_bind(
        &self,
        ctx: &GpuContext,
        items: &wgpu::Buffer,
        dest: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        bind(ctx, "ceiling direct", &self.direct_layout, &[items, dest])
    }

    /// Group 0 of the atomic kernel: destination and the three descriptor arrays.
    pub(super) fn atomic_bind(
        &self,
        ctx: &GpuContext,
        dest: &wgpu::Buffer,
        desc: &Descriptors,
    ) -> wgpu::BindGroup {
        bind(
            ctx,
            "ceiling atomic",
            &self.atomic_layout,
            &[dest, &*desc.pix, &*desc.inv, &*desc.col],
        )
    }
}

/// The destination distribution of a frame: one `(pixel, depth key, packed colour)` per valid
/// in-bounds sample, in work-item order.
pub(super) struct Descriptors {
    /// Pixel index of every sample.
    pub pix: TrackedBuffer,
    /// Depth key `~bits(depth)` of every sample.
    pub inv: TrackedBuffer,
    /// Packed sRGB8 colour (alpha 255) of every sample.
    pub col: TrackedBuffer,
    /// Number of descriptors.
    pub count: u32,
    /// Prepass slot `(item * WORKGROUP_SIZE + lane) * SAMPLES_PER_THREAD + step` of every
    /// descriptor, from which the sample address follows by integer arithmetic.
    pub slots: Vec<u32>,
    /// Host copies of the three descriptor arrays (pixel, depth key, colour).
    pub host: (Vec<u32>, Vec<u32>, Vec<u32>),
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn too_large(ctx: &GpuContext, what: &'static str, bytes: u64) -> Result<(), EngineError> {
    let limit = ctx.caps.max_storage_binding.min(ctx.caps.max_buffer_size);
    if bytes > limit {
        return Err(EngineError::Gpu(GpuError::TooLarge { what, bytes, limit }));
    }
    Ok(())
}

/// Untimed prepass: evaluates every sample of `items` once (the same `ceil_sample` the direct
/// kernel runs), reads the per-sample destination back and keeps the valid ones.
pub(super) fn build_descriptors(
    ctx: &GpuContext,
    kernels: &Kernels,
    scene: &SceneBuffers,
    items: &wgpu::Buffer,
    item_count: u32,
) -> Result<Descriptors, EngineError> {
    let slots = u64::from(item_count) * u64::from(ITEM_SAMPLES);
    let bytes = slots * 4;
    too_large(ctx, "descriptor prepass array", bytes)?;
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let raw: Vec<TrackedBuffer> = ["pix", "inv", "col"]
        .iter()
        .map(|n| ctx.create_buffer(&format!("ceiling raw {n}"), bytes, usage))
        .collect::<Result<_, GpuError>>()?;
    let pass = kernels.prepass(ctx)?;
    let group = bind(
        ctx,
        "ceiling desc",
        &kernels.desc_layout,
        &[items, &*raw[0], &*raw[1], &*raw[2]],
    );
    let (x, y) = dims(item_count);
    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ceiling prepass"),
        });
    {
        let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("ceiling prepass"),
            timestamp_writes: None,
        });
        cp.set_pipeline(&pass);
        cp.set_bind_group(0, scene.bind_group(), &[]);
        cp.set_bind_group(1, &group, &[]);
        cp.dispatch_workgroups(x, y, 1);
    }
    ctx.queue.submit(Some(encoder.finish()));
    let pix = words(&ctx.read_buffer(&raw[0], 0, bytes)?);
    let inv = words(&ctx.read_buffer(&raw[1], 0, bytes)?);
    let col = words(&ctx.read_buffer(&raw[2], 0, bytes)?);
    let (mut p, mut i, mut c, mut slots) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (slot, ((&a, &b), &d)) in pix.iter().zip(&inv).zip(&col).enumerate() {
        if a != u32::MAX {
            p.push(a);
            i.push(b);
            c.push(d);
            slots.push(u32::try_from(slot).unwrap_or(u32::MAX));
        }
    }
    drop(raw);
    let count = u32::try_from(p.len())
        .map_err(|_| EngineError::Config("more than 2^32 valid samples".into()))?;
    if count == 0 {
        return Err(EngineError::Config(
            "the frame has no valid in-bounds samples".into(),
        ));
    }
    let upload = |name: &str, data: &[u32]| -> Result<TrackedBuffer, EngineError> {
        let buf = ctx.create_buffer(
            name,
            std::mem::size_of_val(data) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        )?;
        ctx.queue.write_buffer(&buf, 0, bytemuck::cast_slice(data));
        Ok(buf)
    };
    Ok(Descriptors {
        pix: upload("ceiling descriptor pix", &p)?,
        inv: upload("ceiling descriptor inv", &i)?,
        col: upload("ceiling descriptor col", &c)?,
        count,
        slots,
        host: (p, i, c),
    })
}
