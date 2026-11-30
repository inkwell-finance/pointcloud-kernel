//! Specialized compute pipeline compiler for raster variants (movable to worker threads).

use std::sync::Arc;

use super::RasterVariant;
use crate::error::GpuError;
use crate::shader::ShaderComposer;

/// Name of the root raster shader module registered on the composer.
pub(super) const ROOT: &str = "raster";

const UNSCRIPTED_BODY: &str =
    "return JitOut(vec4<f32>(a.pos, point_size), vec4<f32>(a.normal, 0.0), a.color);";

/// Configures `composer` defines and slots for a JIT `wgsl_body` (`wgsl_jit_staged`,
/// `wgsl_jit_scalar`, or legacy array `wgsl_jit`).
pub(crate) fn configure_jit_composer(
    composer: &mut ShaderComposer,
    wgsl_body: &str,
    raster_wg_hoist: bool,
) {
    composer.define("NO_VM");
    if let Some(staged) = pck_core::isa::parse_wgsl_staged(wgsl_body) {
        composer.define("NO_ARRAY_PROG");
        composer.define("JIT_STAGED");
        composer.set_slot("POINT_STAGED_DECLS", &staged.decls);
        if staged.has_obj {
            if raster_wg_hoist {
                composer.define("RASTER_WG_HOIST");
            } else {
                composer.define("PROBE_OBJ_HOIST");
            }
        }
        if staged.has_leaf {
            composer.define("JIT_LEAF_HOIST");
            composer.define("JIT_STAGED_LEAF");
        } else {
            composer.define("JIT_STAGED_NOLEAF");
        }
        if staged.skip_b {
            composer.define("JIT_SKIP_B");
        }
    } else {
        if wgsl_body.starts_with(pck_core::isa::WGSL_JIT_SCALAR_MARKER) {
            composer.define("JIT_SCALAR");
            composer.define("NO_ARRAY_PROG");
        }
        composer.set_slot("POINT_PROGRAM", wgsl_body);
    }
}

/// Pipelines of one script shape compiled for a requested set of variants, ready for
/// [`super::RasterPass::install`].
pub struct PreparedProgram {
    pub(super) shape_hash: u64,
    pub(super) pipelines: Vec<(RasterVariant, wgpu::ComputePipeline)>,
}

impl PreparedProgram {
    pub(crate) fn from_parts(
        shape_hash: u64,
        pipelines: Vec<(RasterVariant, wgpu::ComputePipeline)>,
    ) -> Self {
        Self {
            shape_hash,
            pipelines,
        }
    }

    pub(crate) fn into_pipelines(self) -> Vec<(RasterVariant, wgpu::ComputePipeline)> {
        self.pipelines
    }

    /// The shape hash this program was compiled for.
    pub fn shape_hash(&self) -> u64 {
        self.shape_hash
    }

    /// Number of variant pipelines contained in this batch.
    pub fn len(&self) -> usize {
        self.pipelines.len()
    }

    /// True when no variant pipelines are contained in this batch.
    pub fn is_empty(&self) -> bool {
        self.pipelines.is_empty()
    }
}

#[derive(Clone, Copy)]
enum BuildMode<'a> {
    Unscripted,
    Vm,
    Jit(&'a str),
}

/// Builds specialized pipelines; owns everything it needs so it can run on a worker thread.
#[derive(Clone)]
pub struct ProgramCompiler {
    device: wgpu::Device,
    composer: ShaderComposer,
    layout: wgpu::PipelineLayout,
    capture_layout: wgpu::PipelineLayout,
    pick_layout: wgpu::PipelineLayout,
    pipeline_cache: Option<Arc<wgpu::PipelineCache>>,
    variants: Vec<RasterVariant>,
    int64: bool,
    subgroups: bool,
}

impl ProgramCompiler {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        device: wgpu::Device,
        composer: ShaderComposer,
        layout: wgpu::PipelineLayout,
        capture_layout: wgpu::PipelineLayout,
        pick_layout: wgpu::PipelineLayout,
        pipeline_cache: Option<Arc<wgpu::PipelineCache>>,
        variants: Vec<RasterVariant>,
        int64: bool,
        subgroups: bool,
    ) -> Self {
        Self {
            device,
            composer,
            layout,
            capture_layout,
            pick_layout,
            pipeline_cache,
            variants,
            int64,
            subgroups,
        }
    }

    pub(super) fn int64(&self) -> bool {
        self.int64
    }

    pub(super) fn variants(&self) -> &[RasterVariant] {
        &self.variants
    }

    pub(super) fn build_builtin(
        &self,
        variant: RasterVariant,
        vm: bool,
    ) -> Result<wgpu::ComputePipeline, GpuError> {
        let mode = if vm {
            BuildMode::Vm
        } else {
            BuildMode::Unscripted
        };
        self.build(variant, mode)
    }

    fn build(
        &self,
        variant: RasterVariant,
        mode: BuildMode<'_>,
    ) -> Result<wgpu::ComputePipeline, GpuError> {
        if !variant.valid_for(self.int64) {
            return Err(GpuError::InvalidInput(format!(
                "raster variant {variant:?} is not available on this device"
            )));
        }
        let mut composer = self.composer.clone();
        let kind = match mode {
            BuildMode::Unscripted => {
                composer.define("NO_VM");
                composer.define("NO_ARRAY_PROG");
                composer.define("UNSCRIPTED");
                composer.define("JIT_SCALAR");
                composer.set_slot("POINT_PROGRAM", UNSCRIPTED_BODY);
                "unscripted"
            }
            BuildMode::Vm => "vm",
            BuildMode::Jit(body) => {
                configure_jit_composer(&mut composer, body, true);
                "jit"
            }
        };
        if self.subgroups {
            composer.define("SUBGROUPS");
        }
        match variant {
            RasterVariant::FastU64 if self.subgroups => composer.define("FAST_U64_SG"),
            RasterVariant::FastColor if self.int64 && self.subgroups => {
                composer.define("FAST_COLOR_64_SG");
            }
            RasterVariant::Capture => {
                composer.define("CAPTURE");
                composer.define("NO_TARGETS");
            }
            RasterVariant::PickFast | RasterVariant::PickHq => {
                composer.define("PICK");
                composer.define("NO_TARGETS");
                composer.define(if self.int64 { "PICK_INT64" } else { "PICK_U32" });
                composer.define(variant.define(self.int64));
            }
            other => composer.define(other.define(self.int64)),
        }
        let label = format!("raster {kind} {variant:?}");
        let source = composer.compose(ROOT)?;
        let layout = match variant {
            RasterVariant::Capture => &self.capture_layout,
            RasterVariant::PickFast | RasterVariant::PickHq => &self.pick_layout,
            _ => &self.layout,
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
                cache: self.pipeline_cache.as_deref(),
            });
        match pollster::block_on(scope.pop()) {
            Some(error) => Err(GpuError::Shader {
                name: label,
                message: error.to_string(),
            }),
            None => Ok(pipeline),
        }
    }

    /// Builds the specialized pipeline of one [`RasterVariant`].
    pub fn compile_variant(
        &self,
        shape_hash: u64,
        wgsl_body: &str,
        variant: RasterVariant,
    ) -> Result<PreparedProgram, GpuError> {
        let pipeline = self.build(variant, BuildMode::Jit(wgsl_body))?;
        Ok(PreparedProgram {
            shape_hash,
            pipelines: vec![(variant, pipeline)],
        })
    }

    /// Builds specialized pipelines for each requested variant in `variants`.
    pub fn compile_variants(
        &self,
        shape_hash: u64,
        wgsl_body: &str,
        variants: &[RasterVariant],
    ) -> Result<PreparedProgram, GpuError> {
        let pipelines = variants
            .iter()
            .map(|&v| -> Result<_, GpuError> { Ok((v, self.build(v, BuildMode::Jit(wgsl_body))?)) })
            .collect::<Result<Vec<_>, GpuError>>()?;
        Ok(PreparedProgram {
            shape_hash,
            pipelines,
        })
    }

    /// Builds the specialized pipeline of every standard variant valid on the device;
    /// `wgsl_body` is `wgsl_jit`, `wgsl_jit_scalar`, or `wgsl_jit_staged`.
    pub fn compile(&self, shape_hash: u64, wgsl_body: &str) -> Result<PreparedProgram, GpuError> {
        self.compile_variants(shape_hash, wgsl_body, &self.variants)
    }
}
