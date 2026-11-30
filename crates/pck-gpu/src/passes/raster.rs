//! Compute rasterizer: one pipeline per variant and program (ARCHITECTURE sections 7.5 and 7.6).
//!
//! One shader template (`shaders/raster.wgsl`) is compiled once per [`RasterVariant`] with the
//! generic interpreter in the `POINT_PROGRAM` slot, and once more per variant for every script
//! shape that is specialized ([`ProgramCompiler`], which may run on a worker thread). Each
//! dispatch draws the work items of one group with `dispatch_workgroups_indirect`.

use std::collections::HashMap;

use pck_core::abi::MAX_GROUPS;

use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::scene::SceneBuffers;
use crate::shader::ShaderComposer;
use crate::targets::Targets;
use crate::work::WorkBuffers;

/// Name of the root shader module registered on the composer.
const ROOT: &str = "raster";
/// Size of one capture record in bytes.
const CAPTURE_RECORD_BYTES: u64 = std::mem::size_of::<CaptureRecord>() as u64;

/// A rasterization variant; each is one pipeline of the shader template.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RasterVariant {
    /// One dispatch: `atomicMax` of `(depth key << 32) | srgb8` (needs 64-bit atomics).
    FastU64,
    /// First half of portable FAST: depth key only.
    FastDepth,
    /// Second half of portable FAST: stores the colour where the depth key matches.
    FastColor,
    /// First half of HQ: depth key only.
    HqDepth,
    /// Second half of HQ: accumulates linear colour, count and depth offsets near the front.
    HqColor,
    /// Additive soft sprites into the energy buffer.
    Additive,
    /// Diagnostic: appends every valid in-bounds sample to the capture buffer.
    Capture,
}

impl RasterVariant {
    /// Every variant, in the order [`RasterPass::variants`] reports them.
    const ALL: [Self; 7] = [
        Self::FastU64,
        Self::FastDepth,
        Self::FastColor,
        Self::HqDepth,
        Self::HqColor,
        Self::Additive,
        Self::Capture,
    ];

    /// The `//#if` flag that selects this variant in the shader.
    fn define(self, int64: bool) -> &'static str {
        match self {
            Self::FastU64 => "FAST_U64",
            Self::FastDepth => "FAST_DEPTH",
            Self::FastColor if int64 => "FAST_COLOR_64",
            Self::FastColor => "FAST_COLOR",
            Self::HqDepth => "HQ_DEPTH",
            Self::HqColor => "HQ_COLOR",
            Self::Additive => "ADDITIVE",
            Self::Capture => "CAPTURE",
        }
    }
}

/// Which point program a pipeline runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Program {
    /// Unscripted objects (`program_len == 0`): no interpreter, register file, or param loads.
    Unscripted,
    /// The generic interpreter (reads the script from the word heap).
    Vm,
    /// A pipeline specialized to the script shape with this hash (`isa::shape_hash`).
    Jit(u64),
}

/// One captured sample, as written by the `Capture` variant: the shared ABI record
/// (`crate::records::GpuCaptureRecord`, WGSL `CaptureRecord`, stride 20).
pub use crate::records::GpuCaptureRecord as CaptureRecord;

/// Builds specialized pipelines; owns everything it needs so it can run on a worker thread.
#[derive(Clone)]
pub struct ProgramCompiler {
    device: wgpu::Device,
    composer: ShaderComposer,
    layout: wgpu::PipelineLayout,
    capture_layout: wgpu::PipelineLayout,
    variants: Vec<RasterVariant>,
    int64: bool,
    subgroups: bool,
}

/// Pipelines of one script shape for every variant, ready for [`RasterPass::install`].
pub struct PreparedProgram {
    shape_hash: u64,
    pipelines: Vec<(RasterVariant, wgpu::ComputePipeline)>,
}

impl PreparedProgram {
    /// The shape hash this program was compiled for.
    pub fn shape_hash(&self) -> u64 {
        self.shape_hash
    }
}

const UNSCRIPTED_BODY: &str =
    "return JitOut(vec4<f32>(a.pos, point_size), vec4<f32>(a.normal, 0.0), a.color);";

#[derive(Clone, Copy)]
enum BuildMode<'a> {
    Unscripted,
    Vm,
    Jit(&'a str),
}

impl ProgramCompiler {
    fn build(
        &self,
        variant: RasterVariant,
        mode: BuildMode<'_>,
    ) -> Result<wgpu::ComputePipeline, GpuError> {
        let mut composer = self.composer.clone();
        let kind = match mode {
            BuildMode::Unscripted => {
                composer.define("NO_VM");
                composer.define("UNSCRIPTED");
                composer.define("JIT_SCALAR");
                composer.set_slot("POINT_PROGRAM", UNSCRIPTED_BODY);
                "unscripted"
            }
            BuildMode::Vm => "vm",
            BuildMode::Jit(body) => {
                composer.define("NO_VM");
                if body.starts_with(pck_core::isa::WGSL_JIT_SCALAR_MARKER) {
                    composer.define("JIT_SCALAR");
                }
                composer.set_slot("POINT_PROGRAM", body);
                "jit"
            }
        };
        if self.subgroups {
            composer.define("SUBGROUPS");
        }
        if variant == RasterVariant::FastU64 && self.subgroups {
            composer.define("FAST_U64_SG");
        } else if variant == RasterVariant::FastColor && self.int64 && self.subgroups {
            composer.define("FAST_COLOR_64_SG");
        } else {
            composer.define(variant.define(self.int64));
        }
        let label = format!("raster {kind} {variant:?}");
        let source = composer.compose(ROOT)?;
        let layout = if variant == RasterVariant::Capture {
            &self.capture_layout
        } else {
            &self.layout
        };
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&label),
                layout: Some(layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        match pollster::block_on(scope.pop()) {
            Some(error) => Err(GpuError::Shader {
                name: label,
                message: error.to_string(),
            }),
            None => Ok(pipeline),
        }
    }

    /// Builds the specialized pipeline of every variant valid on the device;
    /// `wgsl_body` is `pck_core::isa::wgsl_jit(shape code)` or `wgsl_jit_scalar(shape code)`.
    pub fn compile(&self, shape_hash: u64, wgsl_body: &str) -> Result<PreparedProgram, GpuError> {
        let pipelines = self
            .variants
            .iter()
            .map(|&v| -> Result<_, GpuError> { Ok((v, self.build(v, BuildMode::Jit(wgsl_body))?)) })
            .collect::<Result<Vec<_>, GpuError>>()?;
        Ok(PreparedProgram {
            shape_hash,
            pipelines,
        })
    }
}

/// The raster pipelines and the capture buffer.
///
/// The pass uses the invariant Group 2 layout from [`Targets::raster_layout`] and binds
/// [`Targets::raster_bind_group`] dynamically per frame, so it can be reused across target resizes.
pub struct RasterPass {
    compiler: ProgramCompiler,
    unscripted: HashMap<RasterVariant, wgpu::ComputePipeline>,
    vm: HashMap<RasterVariant, wgpu::ComputePipeline>,
    jit: HashMap<u64, HashMap<RasterVariant, wgpu::ComputePipeline>>,
    capture: TrackedBuffer,
    capture_group: wgpu::BindGroup,
    capture_capacity: u32,
    capture_bgl: wgpu::BindGroupLayout,
}

impl RasterPass {
    /// Builds the generic-interpreter pipeline of every variant valid on the device (`FastU64`
    /// only when the targets use 64-bit atomics). `composer` must have the work and targets
    /// modules registered. `capture_capacity` is the number of records the capture buffer holds.
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        scene: &SceneBuffers,
        work: &WorkBuffers,
        targets: &Targets,
        capture_capacity: u32,
    ) -> Result<Self, GpuError> {
        let capture_layout_bg =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raster capture layout"),
                    entries: &[wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    }],
                });
        let layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("raster pipeline layout"),
                bind_group_layouts: &[
                    Some(scene.layout()),
                    Some(work.raster_layout()),
                    Some(targets.raster_layout()),
                    Some(work.group_layout()),
                ],
                immediate_size: 0,
            });
        let capture_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("raster capture pipeline layout"),
                bind_group_layouts: &[
                    Some(scene.layout()),
                    Some(work.raster_layout()),
                    Some(&capture_layout_bg),
                    Some(work.group_layout()),
                ],
                immediate_size: 0,
            });
        let capture = ctx.create_buffer(
            "raster capture",
            u64::from(capture_capacity.max(1)) * CAPTURE_RECORD_BYTES,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )?;
        let capture_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raster capture"),
            layout: &capture_layout_bg,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: capture.as_entire_binding(),
            }],
        });
        let mut composer = composer.clone();
        composer.add_module(ROOT, include_str!("../shaders/raster.wgsl"));
        let variants: Vec<RasterVariant> = RasterVariant::ALL
            .into_iter()
            .filter(|v| *v != RasterVariant::FastU64 || targets.int64())
            .collect();
        let compiler = ProgramCompiler {
            device: ctx.device.clone(),
            composer,
            layout,
            capture_layout,
            variants,
            int64: targets.int64(),
            subgroups: ctx.caps.subgroups,
        };
        let unscripted = compiler
            .variants
            .iter()
            .map(|&v| -> Result<_, GpuError> { Ok((v, compiler.build(v, BuildMode::Unscripted)?)) })
            .collect::<Result<HashMap<_, _>, GpuError>>()?;
        let vm = compiler
            .variants
            .iter()
            .map(|&v| -> Result<_, GpuError> { Ok((v, compiler.build(v, BuildMode::Vm)?)) })
            .collect::<Result<HashMap<_, _>, GpuError>>()?;
        Ok(Self {
            compiler,
            unscripted,
            vm,
            jit: HashMap::new(),
            capture,
            capture_group,
            capture_capacity,
            capture_bgl: capture_layout_bg,
        })
    }

    /// A compiler for specialized programs that can be moved to a worker thread.
    pub fn compiler(&self) -> ProgramCompiler {
        self.compiler.clone()
    }

    /// Makes a prepared program available to [`RasterPass::encode`] (replaces the same shape).
    pub fn install(&mut self, program: PreparedProgram) {
        self.jit
            .insert(program.shape_hash, program.pipelines.into_iter().collect());
    }

    /// Compiles and installs a program, blocking until the pipelines exist.
    pub fn add_program(&mut self, shape_hash: u64, wgsl_body: &str) -> Result<(), GpuError> {
        let prepared = self.compiler.compile(shape_hash, wgsl_body)?;
        self.install(prepared);
        Ok(())
    }

    /// True when a program of this shape is installed.
    pub fn has_program(&self, shape_hash: u64) -> bool {
        self.jit.contains_key(&shape_hash)
    }

    /// The variants valid on this device.
    pub fn variants(&self) -> Vec<RasterVariant> {
        self.compiler.variants.clone()
    }

    /// Records one compute pass that draws every work item of `group`.
    ///
    /// `InvalidInput` for a group at or past `MAX_GROUPS`, an unavailable variant or a program
    /// that is not installed.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        variant: RasterVariant,
        program: Program,
        group: u32,
        scene: &SceneBuffers,
        work: &WorkBuffers,
        targets: &Targets,
    ) -> Result<(), GpuError> {
        if group >= MAX_GROUPS {
            return Err(GpuError::InvalidInput(format!(
                "group {group} is at or past MAX_GROUPS ({MAX_GROUPS})"
            )));
        }
        let pipeline = match program {
            Program::Unscripted => self.unscripted.get(&variant),
            Program::Vm => self.vm.get(&variant),
            Program::Jit(hash) => self.jit.get(&hash).and_then(|m| m.get(&variant)),
        }
        .ok_or_else(|| {
            GpuError::InvalidInput(format!(
                "raster variant {variant:?} with program {program:?} is not available"
            ))
        })?;
        let targets_group = if variant == RasterVariant::Capture {
            &self.capture_group
        } else {
            targets.raster_bind_group()
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("raster"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, scene.bind_group(), &[]);
        pass.set_bind_group(1, work.raster_bind_group(), &[]);
        pass.set_bind_group(2, targets_group, &[]);
        pass.set_bind_group(
            3,
            work.group_bind_group(),
            &[WorkBuffers::group_offset(group)],
        );
        pass.dispatch_workgroups_indirect(
            work.indirect_buffer(),
            WorkBuffers::indirect_offset(group),
        );
        Ok(())
    }

    /// Binds the groups every non-capture dispatch of a frame shares (scene, work items,
    /// targets) once on a compute pass begun by the caller; follow with
    /// [`RasterPass::record`] calls for each group and variant.
    pub fn bind_shared(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        scene: &SceneBuffers,
        work: &WorkBuffers,
        targets: &Targets,
        cost: &Cost,
    ) {
        cost.set_bind_group(pass, 0, scene.bind_group(), &[]);
        cost.set_bind_group(pass, 1, work.raster_bind_group(), &[]);
        cost.set_bind_group(pass, 2, targets.raster_bind_group(), &[]);
    }

    /// Records the dispatch of `group` for a non-capture `variant` into `pass`, after
    /// [`RasterPass::bind_shared`].
    ///
    /// `InvalidInput` for a group at or past `MAX_GROUPS`, the capture variant, an unavailable
    /// variant or a program that is not installed.
    pub fn record(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        variant: RasterVariant,
        program: Program,
        group: u32,
        work: &WorkBuffers,
        cost: &Cost,
    ) -> Result<(), GpuError> {
        if group >= MAX_GROUPS || variant == RasterVariant::Capture {
            return Err(GpuError::InvalidInput(format!(
                "group {group} or variant {variant:?} cannot be recorded into a shared pass"
            )));
        }
        let pipeline = match program {
            Program::Unscripted => self.unscripted.get(&variant),
            Program::Vm => self.vm.get(&variant),
            Program::Jit(hash) => self.jit.get(&hash).and_then(|m| m.get(&variant)),
        }
        .ok_or_else(|| {
            GpuError::InvalidInput(format!(
                "raster variant {variant:?} with program {program:?} is not available"
            ))
        })?;
        cost.set_pipeline(pass, pipeline);
        cost.set_bind_group(
            pass,
            3,
            work.group_bind_group(),
            &[WorkBuffers::group_offset(group)],
        );
        cost.dispatch_indirect(
            pass,
            work.indirect_buffer(),
            WorkBuffers::indirect_offset(group),
        );
        Ok(())
    }

    /// Number of records the capture buffer holds.
    pub fn capture_capacity(&self) -> u32 {
        self.capture_capacity
    }

    /// Replaces the capture buffer by one that holds `records` records (a 20-byte placeholder
    /// for 0), allocated through the ledger before the old one is released. Records already in
    /// the old buffer are lost.
    ///
    /// # Errors
    /// [`GpuError::Budget`] or [`GpuError::TooLarge`] when the buffer cannot be allocated; the
    /// pass keeps its previous buffer then.
    pub fn set_capture_capacity(&mut self, ctx: &GpuContext, records: u32) -> Result<(), GpuError> {
        let capture = ctx.create_buffer(
            "raster capture",
            u64::from(records.max(1)) * CAPTURE_RECORD_BYTES,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )?;
        self.capture_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raster capture"),
            layout: &self.capture_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: capture.as_entire_binding(),
            }],
        });
        self.capture = capture;
        self.capture_capacity = records;
        Ok(())
    }

    /// Zeroes the capture buffer.
    pub fn clear_capture(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.clear_buffer(&self.capture, 0, None);
    }

    /// Reads the first `min(count, capacity)` capture records.
    pub fn read_capture(
        &self,
        ctx: &GpuContext,
        count: u32,
    ) -> Result<Vec<CaptureRecord>, GpuError> {
        let n = count.min(self.capture_capacity);
        if n == 0 {
            return Ok(Vec::new());
        }
        let bytes = ctx.read_buffer(&self.capture, 0, u64::from(n) * CAPTURE_RECORD_BYTES)?;
        Ok(bytes
            .chunks_exact(CAPTURE_RECORD_BYTES as usize)
            .map(bytemuck::pod_read_unaligned::<CaptureRecord>)
            .collect())
    }
}
