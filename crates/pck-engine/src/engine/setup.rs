//! Translation of scene settings into asset specs, kernel sizes and post-chain toggles.

use pck_bake::{BakeOptions, TransportOptions};
use pck_core::traits::ImportOptions;
use pck_gpu::post::accumulate::AccumulatePass;
use pck_gpu::post::bloom::BloomPass;
use pck_gpu::post::energy::{AdditiveMode, EnergyPass};
use pck_gpu::post::tonemap::{TonemapMode, TonemapPass};
use pck_gpu::post::wgsl_pass::WgslPostPass;
use pck_gpu::post::PostPass;
use pck_gpu::{GpuContext, GpuError, Kernel, KernelConfig, ShaderComposer};

use crate::assets::{AssetSource, AssetSpec};
use crate::error::EngineError;
use crate::scene::{AdditiveDesc, AssetDesc, ModeDesc, RenderDesc, TonemapDesc};

/// Replaces the scene-file post passes in the kernel's chain: removes the ones installed before
/// (`installed` lists their names), then compiles and inserts `render.post_passes` in list
/// order, each after its `after` pass. A WGSL error names the pass (`GpuError::Shader`).
pub(super) fn sync_user_passes(
    kernel: &mut Kernel,
    ctx: &GpuContext,
    installed: &mut Vec<String>,
    render: &RenderDesc,
) -> Result<(), EngineError> {
    for name in installed.drain(..) {
        kernel.post_chain_mut().remove(&name);
    }
    for p in &render.post_passes {
        let body = p.wgsl.as_deref().ok_or_else(|| {
            EngineError::Scene(format!(
                "post pass `{}` has no WGSL (a `wgsl_file` is inlined by SceneDesc::load)",
                p.name
            ))
        })?;
        let mut pass =
            WgslPostPass::new(ctx, &ShaderComposer::new(), &p.name, body).map_err(|e| match e {
                GpuError::Shader { message, .. } => GpuError::Shader {
                    name: format!("post pass `{}`", p.name),
                    message,
                },
                other => other,
            })?;
        pass.set_enabled(p.enabled);
        kernel
            .post_chain_mut()
            .insert_after(&p.after, Box::new(pass))?;
        installed.push(p.name.clone());
    }
    Ok(())
}

/// The asset spec of a scene-file asset: `path` or `proc:<spec>` plus import and bake options.
pub(super) fn asset_spec(
    id: &str,
    desc: &AssetDesc,
    render: &RenderDesc,
) -> Result<AssetSpec, EngineError> {
    let uri = match (&desc.path, &desc.proc) {
        (Some(path), None) => path.clone(),
        (None, Some(spec)) => format!("proc:{spec}"),
        _ => {
            return Err(EngineError::Scene(format!(
                "asset `{id}` must set exactly one of `path` and `proc`"
            )))
        }
    };
    let base = BakeOptions::default();
    Ok(AssetSpec {
        source: AssetSource::Uri(uri),
        import: ImportOptions {
            max_points: desc.max_points,
            ..ImportOptions::default()
        },
        bake: BakeOptions {
            atoms_log2: render.atoms_log2,
            point_mass: desc.point_mass.into(),
            surfel_k: desc.surfel_k.unwrap_or(base.surfel_k),
            texel_subdivide: desc.texel_subdivide.unwrap_or(base.texel_subdivide),
            max_prims: desc.max_prims.unwrap_or(base.max_prims),
            // `0` would use every logical core; leave the frame thread a core like the job pool.
            threads: crate::jobs::automatic_workers(),
            ..base
        },
    })
}

/// Kernel buffer sizes and math profile for a render description.
pub(super) fn kernel_config(
    render: &RenderDesc,
    math_profile: pck_core::MathProfile,
) -> KernelConfig {
    let base = KernelConfig::default();
    KernelConfig {
        width: render.width,
        height: render.height,
        work_item_capacity: render.work_item_capacity.unwrap_or(base.work_item_capacity),
        math_profile,
        ..base
    }
}

/// Transport options for the configured transport mode.
pub(super) fn transport_options(render: &RenderDesc) -> TransportOptions {
    TransportOptions {
        mode: render.transport.into(),
        ..TransportOptions::default()
    }
}

/// Applies every post-chain toggle of the render description to the kernel.
pub(super) fn apply_post(kernel: &mut Kernel, render: &RenderDesc) {
    let post = kernel.post_chain_mut();
    post.set_enabled("hole_fill", render.hole_fill);
    post.set_enabled("edl", render.edl);
    post.set_enabled("coverage", render.coverage_aa);
    post.set_enabled("bloom", render.bloom);
    post.set_enabled(
        "accumulate",
        render.progressive && render.mode == ModeDesc::Fast,
    );
    post.set_background(render.background);
    if let Some(bloom) = post.typed_mut::<BloomPass>("bloom") {
        bloom.set_strength(render.bloom_strength);
        bloom.set_threshold(render.bloom_threshold);
    }
    if let Some(tonemap) = post.typed_mut::<TonemapPass>("tonemap") {
        tonemap.set_mode(match render.tonemap {
            TonemapDesc::Identity => TonemapMode::Identity,
            TonemapDesc::Filmic => TonemapMode::Filmic,
            TonemapDesc::Exposure => TonemapMode::Exposure,
        });
        tonemap.set_exposure(render.exposure);
    }
    if let Some(energy) = post.typed_mut::<EnergyPass>("energy") {
        energy.set_mode(match render.additive {
            AdditiveDesc::Linear => AdditiveMode::Linear,
            AdditiveDesc::Canvas => AdditiveMode::Canvas,
        });
    }
    if let Some(accumulate) = post.typed_mut::<AccumulatePass>("accumulate") {
        accumulate.reset();
    }
}
