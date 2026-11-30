//! A V fixture rendered against the CPU triangle oracle, shared by the image-quality ablations.

use glam::Mat4;
use pck_core::traits::ImportOptions;
use pck_io::Registry;

use super::common::engine_for;
use crate::suite::SuiteOptions;
use crate::verify::{metrics, rasterize, Metrics, RefCamera, RefImage, RefLight};
use crate::workloads::{workload_v, VCase};
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::scene::RenderDesc;

/// Cap on a reported PSNR so identical images stay finite.
const PSNR_CAP_DB: f64 = 200.0;

/// One rendered configuration: oracle metrics and the resolved depth.
pub(super) struct Shot {
    /// Hole fraction, silhouette IoU and shaded PSNR (capped).
    pub metrics: Metrics,
    /// Resolved (pre-fill) depth.
    pub depth: Vec<f32>,
}

/// An engine on a V case with its reference image.
pub(super) struct Vq {
    engine: Engine,
    reference: RefImage,
    base: RenderDesc,
    files: Vec<std::path::PathBuf>,
}

impl Vq {
    /// Builds the V workload `case` at `yaw` and rasterizes its reference.
    pub(super) fn open(opts: &SuiteOptions, case: VCase, yaw: f32) -> Result<Self, EngineError> {
        let dir = opts.out_dir.join("ablation_vq");
        let workload = workload_v(&dir, case, yaw, opts.width, opts.height)?;
        let file = workload
            .files
            .first()
            .ok_or_else(|| EngineError::Config("V workload wrote no file".to_owned()))?;
        let asset = Registry::with_defaults().import(file, &ImportOptions::default())?;
        let base = workload.scene.render.clone();
        let files = workload.files.clone();
        let engine = engine_for(opts, workload.scene)?;
        let cam = *engine.camera();
        let reference = rasterize(
            &asset,
            Mat4::IDENTITY,
            &RefCamera {
                view: cam.view(),
                proj: cam.proj(opts.width as f32 / opts.height as f32),
                width: opts.width,
                height: opts.height,
                near: cam.near,
            },
            &RefLight {
                dir: base.light_dir,
                ambient: base.ambient,
                unlit: false,
            },
        );
        Ok(Self {
            engine,
            reference,
            base,
            files,
        })
    }

    /// Hash of the fixture files and the scene as the engine runs it (seed included).
    pub(super) fn fingerprint(&self) -> Result<u64, EngineError> {
        super::common::input_hash(self.engine.scene(), &self.files, "")
    }

    /// Renders one frame with the workload settings, `seed` as scramble seed (progressive on)
    /// and `tweak` applied, and measures it.
    pub(super) fn shoot(
        &mut self,
        seed: u32,
        tweak: impl FnOnce(RenderDesc) -> RenderDesc,
    ) -> Result<Shot, EngineError> {
        let render = tweak(RenderDesc {
            seed,
            progressive: true,
            ..self.base.clone()
        });
        self.engine.set_render(render)?;
        self.engine.step(0.0)?;
        self.engine.render()?;
        let color = self.engine.read_linear()?;
        let filled = self.engine.read_depth()?;
        let raw = self.engine.read_resolved_depth()?;
        let mut m = metrics(&self.reference, &color, &filled, &raw);
        m.psnr_db = m.psnr_db.min(PSNR_CAP_DB);
        Ok(Shot {
            metrics: m,
            depth: raw,
        })
    }
}
