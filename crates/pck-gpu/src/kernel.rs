//! The frame kernel: owns the work buffers, targets and passes, and encodes one frame
//! (budget, raster, resolve, post) per [`Kernel::render`] (ARCHITECTURE section 7.5).

pub mod cost;
mod frame;
mod pick;
mod programs;

use pck_core::abi::GpuGlobals;
use pck_core::MathProfile;

use crate::context::GpuContext;
use crate::error::GpuError;
use crate::passes::budget::BudgetPass;
use crate::passes::raster::{Program, RasterPass};
use crate::passes::resolve::ResolvePass;
use crate::post::PostChain;
use crate::profiler::Profiler;
use crate::scene::SceneBuffers;
use crate::shader::ShaderComposer;
use crate::targets::Targets;
use crate::work::WorkBuffers;

/// Quality of the opaque raster path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterMode {
    /// Nearest sample per pixel (one `atomicMax`).
    Fast,
    /// Depth-tolerant linear colour accumulation.
    Hq,
}

/// How a group composites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    /// Depth tested, replaces.
    Opaque,
    /// Soft sprites summed into the energy buffer.
    Additive,
}

/// One group of the frame: its blend and the point program its pipelines run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupDesc {
    /// Blend of the group.
    pub blend: Blend,
    /// Program of the group.
    pub program: Program,
}

/// Sizes of the kernel's buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelConfig {
    /// Target width in pixels.
    pub width: u32,
    /// Target height in pixels.
    pub height: u32,
    /// Work items the items buffer holds.
    pub work_item_capacity: u32,
    /// Node instances the budget scratch holds initially.
    pub instance_capacity: u32,
    /// Most capture records one capture chunk holds (and so the largest transient capture
    /// buffer, 20 bytes per record). `Kernel::capture` allocates its buffer only for the call,
    /// sized to the frame's issued samples up to this limit, and splits larger frames into
    /// several chunks; no capture memory exists between calls.
    pub capture_capacity: u32,
    /// Shader ISA math profile (`FastGpu` default vs `StrictDeterministic`).
    pub math_profile: MathProfile,
}

impl Default for KernelConfig {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            work_item_capacity: 1 << 18,
            instance_capacity: 1 << 16,
            capture_capacity: 1 << 22,
            math_profile: MathProfile::FastGpu,
        }
    }
}

/// Per-frame inputs.
#[derive(Clone, Debug)]
pub struct FrameParams<'a> {
    /// Globals; the kernel overwrites the capacity fields it owns.
    pub globals: GpuGlobals,
    /// Raster mode of the opaque groups.
    pub mode: RasterMode,
    /// Groups of the frame, indexed by the objects' `mode.x`.
    pub groups: &'a [GroupDesc],
    /// Total node instances of all objects.
    pub instance_count: u32,
    /// Progressive HQ accumulation across frames.
    pub progressive: bool,
    /// Discard accumulated history before this frame.
    pub reset_accumulation: bool,
}

/// Counters of the last rendered frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameStats {
    /// Number of `render` calls so far.
    pub frame: u64,
    /// Samples requested before scaling.
    pub requested: f32,
    /// Samples issued.
    pub issued: u32,
    /// Work items written.
    pub items: u32,
    /// Work items dropped for lack of capacity.
    pub overflow: u32,
    /// Valid samples (capture frames only).
    pub valid: u32,
    /// Issued samples that sample the node proxy.
    pub proxy: u32,
    /// Scale applied to every request.
    pub scale: f32,
    /// Pixels with resolved depth above zero.
    pub visible: u32,
    /// Live bytes in the memory ledger.
    pub ledger_live: u64,
    /// Peak bytes in the memory ledger.
    pub ledger_peak: u64,
}

/// Commands one `render` recorded: compute passes, dispatches, `set_bind_group` and
/// `set_pipeline` calls, `queue.write_buffer` calls and encoder clears/copies/query resolves.
/// Commands of post passes that do not share the chain's compute pass (for example bloom) are
/// not tallied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameCommandCounts {
    /// Compute passes begun.
    pub passes: u32,
    /// Dispatches recorded.
    pub dispatches: u32,
    /// `set_bind_group` calls.
    pub bind_group_sets: u32,
    /// `set_pipeline` calls.
    pub pipeline_sets: u32,
    /// `queue.write_buffer` calls.
    pub buffer_writes: u32,
    /// `clear_buffer`, copy and `resolve_query_set` commands.
    pub clears_and_copies: u32,
    /// Bind groups created (cache misses); zero in the steady state.
    pub bind_groups_created: u32,
}

impl FrameCommandCounts {
    /// All zero.
    pub const ZERO: Self = Self {
        passes: 0,
        dispatches: 0,
        bind_group_sets: 0,
        pipeline_sets: 0,
        buffer_writes: 0,
        clears_and_copies: 0,
        bind_groups_created: 0,
    };
}

/// The GPU kernel: budget, raster, resolve and post passes over shared buffers.
pub struct Kernel {
    cfg: KernelConfig,
    composer: ShaderComposer,
    work: WorkBuffers,
    targets: Targets,
    budget: BudgetPass,
    raster: RasterPass,
    resolve: ResolvePass,
    post: PostChain,
    profiler: Profiler,
    programs: programs::Programs,
    pick: Option<pick::PickState>,
    frame: u64,
    last_counts: FrameCommandCounts,
    /// Whether the coverage pass was last given the HQ sample counts (`None`: unknown).
    coverage_hq: Option<bool>,
    /// Whether the previous frame was progressive HQ (controls `keep_accumulation`).
    was_progressive_hq: bool,
}

fn check_size(width: u32, height: u32) -> Result<(), GpuError> {
    if width == 0 || height == 0 {
        return Err(GpuError::InvalidInput(format!(
            "target size {width}x{height} must be non-zero"
        )));
    }
    Ok(())
}

impl Kernel {
    /// Builds every pass for `scene` with the sizes of `cfg`.
    pub fn new(
        ctx: &GpuContext,
        scene: &SceneBuffers,
        cfg: KernelConfig,
    ) -> Result<Self, GpuError> {
        check_size(cfg.width, cfg.height)?;
        let work = WorkBuffers::new(ctx, cfg.work_item_capacity, cfg.instance_capacity)?;
        let targets = Targets::new(ctx, cfg.width, cfg.height)?;
        let mut composer = ShaderComposer::with_profile(cfg.math_profile);
        WorkBuffers::register_modules(&mut composer);
        targets.register_modules(&mut composer);
        let budget = BudgetPass::new(ctx, &composer, scene, &work)?;
        let raster = RasterPass::new(ctx, &composer, scene, &work, &targets, 0)?;
        let resolve = ResolvePass::new(ctx, &composer, &targets, scene.buffers().globals)?;
        let post = PostChain::standard(ctx, &composer, cfg.width, cfg.height)?;
        Ok(Self {
            cfg,
            composer,
            work,
            targets,
            budget,
            raster,
            resolve,
            post,
            profiler: Profiler::new(ctx, 32, 8),
            programs: programs::Programs::default(),
            pick: None,
            frame: 0,
            last_counts: FrameCommandCounts::ZERO,
            coverage_hq: None,
            was_progressive_hq: false,
        })
    }

    /// The configuration (with the current target size).
    pub fn config(&self) -> &KernelConfig {
        &self.cfg
    }

    /// Switches the active math profile, rebuilding raster pipelines, reinstalling JIT programs
    /// and re-queuing any pending background compiles under the new profile.
    pub fn set_math_profile(
        &mut self,
        ctx: &GpuContext,
        scene: &SceneBuffers,
        profile: MathProfile,
    ) -> Result<(), GpuError> {
        if self.cfg.math_profile == profile {
            return Ok(());
        }
        let _epoch = self.programs.pool.cancel_all();
        let mut next_composer = self.composer.clone();
        next_composer.set_math_profile(profile);
        let mut next_raster =
            RasterPass::new(ctx, &next_composer, scene, &self.work, &self.targets, 0)?;
        next_raster.set_max_jit_pipelines(self.raster.max_jit_pipelines());
        for (hash, variants) in self.raster.installed_jit_variants() {
            if let Some(body) = self.programs.sources.get(&hash) {
                let prepared = next_raster
                    .compiler()
                    .compile_variants(hash, body, &variants)?;
                next_raster.install(prepared);
            }
        }
        self.composer = next_composer;
        self.raster = next_raster;
        self.pick = None;
        self.cfg.math_profile = profile;
        self.requeue_pending_programs();
        Ok(())
    }

    /// The work buffers (items, counters, budget scratch), read-only.
    pub fn work(&self) -> &WorkBuffers {
        &self.work
    }

    /// The raster targets (`vis`, `acc`, `energy`, resolved textures), read-only.
    pub fn targets(&self) -> &Targets {
        &self.targets
    }

    /// Resizes the targets, resolve bindings and the post chain while preserving the raster pass
    /// and all installed/pending JIT programs.
    pub fn resize(
        &mut self,
        ctx: &GpuContext,
        scene: &SceneBuffers,
        width: u32,
        height: u32,
    ) -> Result<(), GpuError> {
        check_size(width, height)?;
        self.targets.resize(ctx, width, height)?;
        self.resolve
            .rebind(ctx, &self.targets, scene.buffers().globals)?;
        self.post.resize(ctx, width, height)?;
        self.coverage_hq = None;
        self.was_progressive_hq = false;
        self.cfg.width = width;
        self.cfg.height = height;
        Ok(())
    }

    /// The post chain.
    pub fn post_chain(&self) -> &PostChain {
        &self.post
    }

    /// The post chain, mutable (enable passes, change parameters).
    pub fn post_chain_mut(&mut self) -> &mut PostChain {
        self.coverage_hq = None;
        &mut self.post
    }

    /// Replaces the profiler with one that has `slots` readback slots (inactive until
    /// `set_active(true)`; pending timings of the old profiler are discarded).
    pub fn set_profiler_ring(&mut self, ctx: &GpuContext, slots: usize) {
        self.profiler = Profiler::new(ctx, 32, slots);
    }

    /// Counters of the last rendered (or captured) frame; blocks on the readback.
    pub fn stats(&mut self, ctx: &GpuContext) -> Result<FrameStats, GpuError> {
        let s = self.work.read_stats(ctx)?;
        Ok(FrameStats {
            frame: self.frame,
            requested: s.requested,
            issued: s.issued,
            items: s.items,
            overflow: s.overflow,
            valid: s.valid,
            proxy: s.proxy,
            scale: s.scale,
            visible: s.visible,
            ledger_live: ctx.ledger.live_bytes(),
            ledger_peak: ctx.ledger.peak_bytes(),
        })
    }

    /// Guard words after the work-item array; all equal `GUARD_WORD` unless a shader wrote
    /// past the item capacity.
    pub fn work_guard_words(&self, ctx: &GpuContext) -> Result<Vec<u32>, GpuError> {
        self.work.read_guard(ctx)
    }

    /// Final RGBA8 pixels.
    pub fn read_pixels(&self, ctx: &GpuContext) -> Result<Vec<u8>, GpuError> {
        self.post.read_output(ctx)
    }

    /// Linear colour entering the output encode.
    pub fn read_linear(&self, ctx: &GpuContext) -> Result<Vec<[f32; 4]>, GpuError> {
        if self.post.has_last_color() {
            self.post.read_linear(ctx)
        } else {
            self.targets.read_color(ctx)
        }
    }

    /// Depth after the post chain (after hole fill).
    pub fn read_depth(&self, ctx: &GpuContext) -> Result<Vec<f32>, GpuError> {
        if self.post.has_last_depth() {
            self.post.read_depth(ctx)
        } else {
            self.targets.read_depth(ctx)
        }
    }

    /// Depth straight after resolve (before hole fill).
    pub fn read_resolved_depth(&self, ctx: &GpuContext) -> Result<Vec<f32>, GpuError> {
        self.targets.read_depth(ctx)
    }

    /// Colour straight after resolve.
    pub fn read_resolved_color(&self, ctx: &GpuContext) -> Result<Vec<[f32; 4]>, GpuError> {
        self.targets.read_color(ctx)
    }

    /// View of the `rgba8unorm` output.
    pub fn output_view(&self) -> &wgpu::TextureView {
        self.post.output_view()
    }

    /// The `rgba8unorm` output texture.
    pub fn output_texture(&self) -> &wgpu::Texture {
        self.post.output_texture()
    }

    /// The GPU timestamp profiler.
    pub fn profiler(&mut self) -> &mut Profiler {
        &mut self.profiler
    }

    /// What the last [`Kernel::render`] recorded and submitted.
    pub fn frame_command_counts(&self) -> FrameCommandCounts {
        self.last_counts
    }
}
