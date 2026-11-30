//! Compute rasterizer: lazy built-in and bounded LRU specialized pipelines (ARCHITECTURE 7.5/7.6).
//!
//! One shader template (`shaders/raster.wgsl`) compiles on demand per [`RasterVariant`] and
//! [`Program`]. Built-in pipelines (`Unscripted`, `Vm`) compile lazily on first use, while
//! specialized script-shape pipelines (`Program::Jit`) are managed in a bounded LRU [`JitCache`].

mod cache;
mod compiler;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use pck_core::abi::MAX_GROUPS;

pub use crate::records::GpuCaptureRecord as CaptureRecord;
pub use cache::{JitCache, DEFAULT_MAX_JIT_PIPELINES};
pub(crate) use compiler::configure_jit_composer;
pub use compiler::{PreparedProgram, ProgramCompiler};

use crate::context::{GpuContext, TrackedBuffer};
use crate::error::GpuError;
use crate::kernel::cost::Cost;
use crate::scene::SceneBuffers;
use crate::shader::ShaderComposer;
use crate::targets::Targets;
use crate::work::WorkBuffers;

/// Size of one capture record in bytes.
const CAPTURE_RECORD_BYTES: u64 = std::mem::size_of::<CaptureRecord>() as u64;

/// A rasterization variant; each is one pipeline of the shader template.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RasterVariant {
    /// One dispatch: `atomicMax` of `(depth key << 32) | rgb9e5` (needs 64-bit atomics).
    FastU64,
    /// First half of portable FAST: depth key only.
    FastDepth,
    /// Second half of portable FAST: stores the colour (and object ID) where depth matches.
    FastColor,
    /// First half of HQ: depth key (and object ID under `int64`).
    HqDepth,
    /// Second half of HQ: accumulates linear colour, count and depth offsets near the front.
    HqColor,
    /// Additive soft sprites into the energy buffer.
    Additive,
    /// Diagnostic: appends every valid in-bounds sample to the capture buffer.
    Capture,
    /// Lazy O(1) tile pick matching finalized FAST `vis` depths (`<= 7x7` pixel window).
    PickFast,
    /// Lazy O(1) tile pick matching finalized HQ `vis` depths (`<= 7x7` pixel window).
    PickHq,
}

impl RasterVariant {
    /// Standard rendering/diagnostic variants, in the order [`RasterPass::variants`] reports them.
    const ALL: [Self; 7] = [
        Self::FastU64,
        Self::FastDepth,
        Self::FastColor,
        Self::HqDepth,
        Self::HqColor,
        Self::Additive,
        Self::Capture,
    ];

    /// True when this variant is valid on a device with the given 64-bit atomic capability.
    pub fn valid_for(self, int64: bool) -> bool {
        self != Self::FastU64 || int64
    }

    /// True for the lazy picking variants (`PickFast`, `PickHq`).
    pub fn is_pick(self) -> bool {
        matches!(self, Self::PickFast | Self::PickHq)
    }

    /// The `//#if` flag that selects this variant in the shader.
    pub(super) fn define(self, int64: bool) -> &'static str {
        match self {
            Self::FastU64 => "FAST_U64",
            Self::FastDepth => "FAST_DEPTH",
            Self::FastColor if int64 => "FAST_COLOR_64",
            Self::FastColor => "FAST_COLOR",
            Self::HqDepth => "HQ_DEPTH",
            Self::HqColor => "HQ_COLOR",
            Self::Additive => "ADDITIVE",
            Self::Capture => "CAPTURE",
            Self::PickFast => "PICK_FAST",
            Self::PickHq => "PICK_HQ",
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

/// The raster pipelines (lazy built-ins, bounded LRU JIT cache) and the capture buffer.
///
/// Uses the invariant Group 2 layout from [`Targets::raster_layout`] and binds
/// [`Targets::raster_bind_group`] dynamically per frame, so it can be reused across target resizes.
pub struct RasterPass {
    compiler: ProgramCompiler,
    unscripted: Mutex<HashMap<RasterVariant, Arc<wgpu::ComputePipeline>>>,
    vm: Mutex<HashMap<RasterVariant, Arc<wgpu::ComputePipeline>>>,
    jit: JitCache,
    capture: TrackedBuffer,
    capture_group: wgpu::BindGroup,
    capture_capacity: u32,
    capture_bgl: wgpu::BindGroupLayout,
    pick_bgl: wgpu::BindGroupLayout,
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

impl RasterPass {
    /// Creates the raster pass with zero eagerly compiled pipelines (`Unscripted` and `Vm`
    /// variants compile lazily on first use). `composer` must have the work and targets modules
    /// registered. `capture_capacity` is the number of records the capture buffer holds.
    pub fn new(
        ctx: &GpuContext,
        composer: &ShaderComposer,
        scene: &SceneBuffers,
        work: &WorkBuffers,
        targets: &Targets,
        capture_capacity: u32,
    ) -> Result<Self, GpuError> {
        let capture_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raster capture layout"),
                entries: &[storage_entry(0, false)],
            });
        let pick_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("raster pick layout"),
                entries: &[
                    storage_entry(0, true),
                    storage_entry(1, false),
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(16),
                        },
                        count: None,
                    },
                ],
            });
        let make_pl = |label, g2: &wgpu::BindGroupLayout| {
            ctx.device
                .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some(label),
                    bind_group_layouts: &[
                        Some(scene.layout()),
                        Some(work.raster_layout()),
                        Some(g2),
                        Some(work.group_layout()),
                    ],
                    immediate_size: 0,
                })
        };
        let layout = make_pl("raster pipeline layout", targets.raster_layout());
        let capture_layout = make_pl("raster capture pipeline layout", &capture_bgl);
        let pick_layout = make_pl("raster pick pipeline layout", &pick_bgl);
        let capture = ctx.create_buffer(
            "raster capture",
            u64::from(capture_capacity.max(1)) * CAPTURE_RECORD_BYTES,
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )?;
        let capture_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raster capture"),
            layout: &capture_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: capture.as_entire_binding(),
            }],
        });
        let mut composer = composer.clone();
        composer.add_module(compiler::ROOT, include_str!("../shaders/raster.wgsl"));
        let variants: Vec<RasterVariant> = RasterVariant::ALL
            .into_iter()
            .filter(|v| v.valid_for(targets.int64()))
            .collect();
        let compiler = ProgramCompiler::new(
            ctx.device.clone(),
            composer,
            layout,
            capture_layout,
            pick_layout,
            ctx.pipeline_cache_arc(),
            variants,
            targets.int64(),
            ctx.caps.subgroups,
        );
        Ok(Self {
            compiler,
            unscripted: Mutex::new(HashMap::new()),
            vm: Mutex::new(HashMap::new()),
            jit: JitCache::default(),
            capture,
            capture_group,
            capture_capacity,
            capture_bgl,
            pick_bgl,
        })
    }

    /// Group 2 bind-group layout used by `PickFast` and `PickHq`.
    pub(crate) fn pick_layout(&self) -> &wgpu::BindGroupLayout {
        &self.pick_bgl
    }

    /// A compiler for specialized programs that can be moved to a worker thread.
    pub fn compiler(&self) -> ProgramCompiler {
        self.compiler.clone()
    }

    /// Installs a prepared program into the bounded LRU cache, returning shape hashes evicted
    /// (if any).
    pub fn install(&mut self, program: PreparedProgram) -> Vec<u64> {
        let mut evicted = Vec::new();
        for (variant, pipeline) in program.pipelines {
            evicted.extend(self.jit.insert(program.shape_hash, variant, pipeline));
        }
        evicted
    }

    /// Compiles and installs every standard variant of a program, blocking until ready.
    pub fn add_program(&mut self, shape_hash: u64, wgsl_body: &str) -> Result<(), GpuError> {
        let prepared = self.compiler.compile(shape_hash, wgsl_body)?;
        self.install(prepared);
        Ok(())
    }

    /// Compiles and installs only `variants` of a program, returning any evicted shape hashes.
    pub fn add_program_variants(
        &mut self,
        shape_hash: u64,
        wgsl_body: &str,
        variants: &[RasterVariant],
    ) -> Result<Vec<u64>, GpuError> {
        let prepared = self
            .compiler
            .compile_variants(shape_hash, wgsl_body, variants)?;
        Ok(self.install(prepared))
    }

    /// True when at least one variant of `shape_hash` is installed.
    pub fn has_program(&self, shape_hash: u64) -> bool {
        self.jit.has_any(shape_hash)
    }

    /// True when `shape_hash` has every variant in `variants` installed.
    pub fn has_program_for(&self, shape_hash: u64, variants: &[RasterVariant]) -> bool {
        self.jit.has_all(shape_hash, variants)
    }

    /// True when `(shape_hash, variant)` is installed.
    pub(crate) fn has_program_variant(&self, shape_hash: u64, variant: RasterVariant) -> bool {
        self.jit.contains(shape_hash, variant)
    }

    /// Every `(shape_hash, cached variants)` currently resident in the JIT cache.
    pub(crate) fn installed_jit_variants(&self) -> Vec<(u64, Vec<RasterVariant>)> {
        self.jit.installed_variants()
    }

    /// Updates the LRU JIT pipeline capacity (at least 1), returning evicted shape hashes.
    pub fn set_max_jit_pipelines(&mut self, cap: usize) -> Vec<u64> {
        self.jit.set_capacity(cap)
    }

    /// Configured LRU JIT pipeline capacity.
    pub fn max_jit_pipelines(&self) -> usize {
        self.jit.capacity()
    }

    /// Total LRU evictions from the JIT cache.
    pub fn jit_evictions(&self) -> u64 {
        self.jit.eviction_count()
    }

    /// Number of JIT pipelines currently resident in the LRU cache.
    pub fn jit_pipeline_count(&self) -> usize {
        self.jit.len()
    }

    /// Total number of JIT pipelines compiled and installed into this pass.
    pub fn jit_compiled_count(&self) -> u64 {
        self.jit.total_compiled_count()
    }

    /// Number of built-in (`Unscripted` + `Vm`) pipelines lazily compiled so far.
    pub fn builtin_pipeline_count(&self) -> usize {
        let u = self
            .unscripted
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        let v = self.vm.lock().unwrap_or_else(PoisonError::into_inner).len();
        u + v
    }

    /// The standard variants valid on this device.
    pub fn variants(&self) -> Vec<RasterVariant> {
        self.compiler.variants().to_vec()
    }

    fn resolve_pipeline(
        &self,
        variant: RasterVariant,
        program: Program,
    ) -> Result<Arc<wgpu::ComputePipeline>, GpuError> {
        if !variant.valid_for(self.compiler.int64()) {
            return Err(GpuError::InvalidInput(format!(
                "raster variant {variant:?} with program {program:?} is not available"
            )));
        }
        match program {
            Program::Unscripted => self.ensure_builtin(&self.unscripted, variant, false),
            Program::Vm => self.ensure_builtin(&self.vm, variant, true),
            Program::Jit(hash) => self.jit.get(hash, variant).ok_or_else(|| {
                GpuError::InvalidInput(format!(
                    "raster variant {variant:?} with program {program:?} is not available"
                ))
            }),
        }
    }

    fn ensure_builtin(
        &self,
        map: &Mutex<HashMap<RasterVariant, Arc<wgpu::ComputePipeline>>>,
        variant: RasterVariant,
        vm: bool,
    ) -> Result<Arc<wgpu::ComputePipeline>, GpuError> {
        if let Some(p) = map
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&variant)
        {
            return Ok(Arc::clone(p));
        }
        let built = Arc::new(self.compiler.build_builtin(variant, vm)?);
        let mut guard = map.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Arc::clone(guard.entry(variant).or_insert(built)))
    }

    /// Records one compute pass that draws every work item of `group`.
    ///
    /// `InvalidInput` for a group at or past `MAX_GROUPS`, a pick variant, an unavailable variant,
    /// or a JIT program that is not installed.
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
        if group >= MAX_GROUPS || variant.is_pick() {
            return Err(GpuError::InvalidInput(format!(
                "group {group} or variant {variant:?} is not valid for RasterPass::encode"
            )));
        }
        let pipeline = self.resolve_pipeline(variant, program)?;
        let targets_group = if variant == RasterVariant::Capture {
            &self.capture_group
        } else {
            targets.raster_bind_group()
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("raster"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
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

    /// Records one pick compute pass for `(group_index, program)` opaque groups into `pick_group`.
    pub(crate) fn encode_pick(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        variant: RasterVariant,
        opaque_groups: &[(u32, Program)],
        scene: &SceneBuffers,
        work: &WorkBuffers,
        pick_group: &wgpu::BindGroup,
    ) -> Result<(), GpuError> {
        if !variant.is_pick() {
            return Err(GpuError::InvalidInput(format!(
                "variant {variant:?} is not a pick variant"
            )));
        }
        let mut pipelines = Vec::with_capacity(opaque_groups.len());
        for &(group, program) in opaque_groups {
            if group >= MAX_GROUPS {
                return Err(GpuError::InvalidInput(format!(
                    "group {group} is at or past MAX_GROUPS ({MAX_GROUPS})"
                )));
            }
            pipelines.push((group, self.resolve_pipeline(variant, program)?));
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("raster pick"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, scene.bind_group(), &[]);
        pass.set_bind_group(1, work.raster_bind_group(), &[]);
        pass.set_bind_group(2, pick_group, &[]);
        for (group, pipeline) in &pipelines {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(
                3,
                work.group_bind_group(),
                &[WorkBuffers::group_offset(*group)],
            );
            pass.dispatch_workgroups_indirect(
                work.indirect_buffer(),
                WorkBuffers::indirect_offset(*group),
            );
        }
        Ok(())
    }

    /// Binds the groups every non-capture dispatch of a frame shares (scene, work items,
    /// targets) once on a compute pass begun by the caller; follow with [`RasterPass::record`].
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

    /// Records the dispatch of `group` for a non-capture, non-pick `variant` into `pass`, after
    /// [`RasterPass::bind_shared`].
    pub fn record(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        variant: RasterVariant,
        program: Program,
        group: u32,
        work: &WorkBuffers,
        cost: &Cost,
    ) -> Result<(), GpuError> {
        if group >= MAX_GROUPS || variant == RasterVariant::Capture || variant.is_pick() {
            return Err(GpuError::InvalidInput(format!(
                "group {group} or variant {variant:?} cannot be recorded into a shared pass"
            )));
        }
        let pipeline = self.resolve_pipeline(variant, program)?;
        cost.set_pipeline(pass, &pipeline);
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
    /// for 0), allocated through the ledger before the old one is released.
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
