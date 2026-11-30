//! Frame assembly and submission: object records, globals, groups, readbacks and diagnostics.

use super::{Engine, EngineStats};
use crate::error::EngineError;
use crate::objects::FrameInputs;
use crate::scene::{BudgetDesc, EnumerationDesc, ModeDesc, SamplerDesc};
use glam::Vec3;
use pck_core::abi::{
    GpuGlobals, GpuObject, GLOBAL_FP_OPAQUE_ZERO, GLOBAL_HASHED_SAMPLER, GLOBAL_ORDINAL_ITEMS,
    GLOBAL_PLAIN_TOLERANCE, GLOBAL_ROUNDED_BUDGET,
};
use pck_gpu::passes::raster::{CaptureRecord, Program, RasterVariant};
use pck_gpu::probe::Probe;
use pck_gpu::records::{GpuPointEval, GpuProbeQuery};
use pck_gpu::{Blend, FrameParams, GroupDesc, RasterMode, ShaderComposer};

const FAST_U64_VARIANTS: &[RasterVariant] = &[RasterVariant::FastU64];
const FAST_U32_VARIANTS: &[RasterVariant] = &[RasterVariant::FastDepth, RasterVariant::FastColor];
const HQ_VARIANTS: &[RasterVariant] = &[RasterVariant::HqDepth, RasterVariant::HqColor];
const ADDITIVE_VARIANTS: &[RasterVariant] = &[RasterVariant::Additive];

impl Engine {
    /// Builds the object records of the current state into the table's reused buffers. A morph
    /// at `t <= 0` is the pure source field (the table strips the target without copying the
    /// state).
    fn update_records(&mut self) {
        let mode = self.raster_mode();
        let opaque_variants = match (mode, self.kernel.targets().int64()) {
            (RasterMode::Fast, true) => FAST_U64_VARIANTS,
            (RasterMode::Fast, false) => FAST_U32_VARIANTS,
            (RasterMode::Hq, _) => HQ_VARIANTS,
        };
        let kernel = &self.kernel;
        let inputs = FrameInputs {
            assets: &self.assets,
            camera: &self.camera,
            render: &self.scene.render,
            jit_ready: &|hash, additive| {
                let needed = if additive {
                    ADDITIVE_VARIANTS
                } else {
                    opaque_variants
                };
                kernel.has_program_for(hash, needed)
            },
            asset_epoch: self.asset_epoch,
            canonical: true,
        };
        // While the table entries' ids ascend (the runtime iterates in ascending id order) and
        // the counts match, the runtime's states are exactly the entries in table order. After a
        // script replacement renamed a slot out of order, states are matched by id.
        if self.runtime.object_count() == self.objects.len() && self.objects.ascending() {
            let states = self.runtime.states().map(|(_, s)| Some(s));
            self.objects.update(states, &inputs);
        } else {
            self.objects.update_by_id(self.runtime.states(), &inputs);
        }
        self.refresh_groups();
    }

    /// Diagnostic: only the CPU side of a frame (object records and group list), without the
    /// GPU upload. Lets a harness measure the allocation and time cost of the record build
    /// separately from wgpu's own staging.
    pub fn build_records_only(&mut self) {
        self.update_records();
    }

    /// Builds the object records and uploads them.
    pub(super) fn build_frame(&mut self) -> Result<(), EngineError> {
        let started = self.lap();
        self.update_records();
        Self::charge(started, &mut self.times.build);
        let started = self.lap();
        self.buffers
            .set_objects(&self.ctx, &self.objects.frame().objects)?;
        Self::charge(started, &mut self.times.upload);
        Ok(())
    }

    /// The globals of the last built frame; `frame_counter` feeds the progressive scramble.
    fn globals(&self, frame_counter: u32) -> GpuGlobals {
        let r = &self.scene.render;
        let mut g = GpuGlobals::default();
        self.camera.fill_globals(&mut g, r.width, r.height);
        g.cam_pos[3] = self.time as f32;
        let light = Vec3::from(r.light_dir).normalize_or_zero();
        g.light = [light.x, light.y, light.z, r.ambient];
        g.density = [
            r.resolved_target_spp(),
            r.proxy_px,
            r.hq_depth_tolerance,
            if r.edl { r.edl_strength } else { 0.0 },
        ];
        let mut flags = 0;
        if r.sampler == SamplerDesc::Hashed {
            flags |= GLOBAL_HASHED_SAMPLER;
        }
        if r.budget == BudgetDesc::Rounded {
            flags |= GLOBAL_ROUNDED_BUDGET;
        }
        if r.enumeration == EnumerationDesc::Ordinal {
            flags |= GLOBAL_ORDINAL_ITEMS;
        }
        if !r.facing_accumulation {
            flags |= GLOBAL_PLAIN_TOLERANCE;
        }
        g.counts = [
            u32::try_from(self.objects.frame().objects.len()).unwrap_or(u32::MAX),
            self.objects.frame().instance_count,
            frame_counter,
            sanitize_flags(flags),
        ];
        g.caps = [
            r.work_item_capacity.unwrap_or(0),
            u32::try_from(r.resolved_sample_budget()).unwrap_or(u32::MAX),
            u32::try_from(self.objects.frame().groups.len()).unwrap_or(u32::MAX),
            r.seed,
        ];
        g
    }

    /// Refreshes the kernel group list from the last built frame, reusing its storage.
    fn refresh_groups(&mut self) {
        self.group_descs.clear();
        self.group_descs
            .extend(self.objects.frame().groups.iter().map(|key| GroupDesc {
                blend: if key.additive {
                    Blend::Additive
                } else {
                    Blend::Opaque
                },
                program: key.program,
            }));
    }

    pub(super) fn raster_mode(&self) -> RasterMode {
        match self.scene.render.mode {
            ModeDesc::Fast => RasterMode::Fast,
            ModeDesc::Hq => RasterMode::Hq,
        }
    }

    /// True when accumulated history must be discarded before this frame: the camera, the render
    /// settings or the object records differ from the previous rendered frame. Only progressive
    /// accumulation needs the answer, so without it nothing is compared or copied.
    fn frame_changed(&mut self) -> bool {
        if !self.scene.render.progressive {
            self.force_reset = true;
            return false;
        }
        let objects = &self.objects.frame().objects;
        let objects_changed = self.prev.objects.len() != objects.len()
            || self
                .prev
                .objects
                .iter()
                .zip(objects.iter())
                .enumerate()
                .any(|(slot, (prev, cur))| {
                    object_changed(prev, cur, self.objects.reads_time(slot))
                });
        let changed = self.force_reset
            || self.prev.camera != Some(self.camera)
            || self.prev.render.as_ref() != Some(&self.scene.render)
            || objects_changed;
        if changed {
            self.prev.objects.clone_from(objects);
            self.prev.camera = Some(self.camera);
            self.prev.render = Some(self.scene.render.clone());
            self.force_reset = false;
            self.accum_frame = 0;
        }
        changed
    }

    /// Builds the objects, uploads them and submits one frame; never blocks on the GPU.
    pub fn render(&mut self) -> Result<(), EngineError> {
        self.build_frame()?;
        let started = self.lap();
        let reset = self.frame_changed();
        let globals = self.globals(self.accum_frame);
        let mode = self.raster_mode();
        let params = FrameParams {
            globals,
            mode,
            groups: &self.group_descs,
            instance_count: self.objects.frame().instance_count,
            progressive: self.scene.render.progressive,
            reset_accumulation: reset,
        };
        let submission = self.kernel.render(&self.ctx, &self.buffers, &params)?;
        self.last_submission = Some(submission);
        self.last_render_mode = Some(mode);
        self.last_render_has_additive = self.group_descs.iter().any(|g| g.blend == Blend::Additive);
        self.pick_dirty = false;
        self.accum_frame = self.accum_frame.wrapping_add(1);
        Self::charge(started, &mut self.times.submit);
        if self.timing {
            self.times.frames += 1;
        }
        Ok(())
    }

    /// Diagnostic frame of the current state with the frame counter the next `render` would
    /// use (the current accumulation counter; it is neither advanced nor reset): every valid
    /// sample's address and pixel.
    pub fn capture(&mut self) -> Result<Vec<CaptureRecord>, EngineError> {
        self.capture_at(self.accum_frame)
    }

    /// Like [`Engine::capture`] with an explicit frame counter, which selects the progressive
    /// scramble of the sampled addresses. Accumulation state is untouched.
    pub fn capture_at(&mut self, frame: u32) -> Result<Vec<CaptureRecord>, EngineError> {
        self.pick_dirty = true;
        self.build_frame()?;
        let globals = self.globals(frame);
        let params = FrameParams {
            globals,
            mode: self.raster_mode(),
            groups: &self.group_descs,
            instance_count: self.objects.frame().instance_count,
            progressive: self.scene.render.progressive,
            reset_accumulation: false,
        };
        Ok(self.kernel.capture(&self.ctx, &self.buffers, &params)?)
    }

    /// Random access into the current object state: uploads the current objects, then evaluates
    /// every query on the GPU in the given order.
    pub fn probe(&mut self, queries: &[GpuProbeQuery]) -> Result<Vec<GpuPointEval>, EngineError> {
        self.pick_dirty = true;
        self.build_frame()?;
        let globals = self.globals(0);
        self.buffers.set_globals(&self.ctx, &globals);
        let probe = match self.probe.take() {
            Some(p) => p,
            None => Probe::new(
                &self.ctx,
                &self.buffers,
                &ShaderComposer::with_profile(self.math_profile),
            )?,
        };
        let result = probe.run(&self.ctx, &self.buffers, queries);
        self.probe = Some(probe);
        Ok(result?)
    }

    /// Counters of the last frame: logical points, resident prims and issued samples stay
    /// three separate numbers.
    pub fn stats(&mut self) -> Result<EngineStats, EngineError> {
        let frame = self.kernel.stats(&self.ctx)?;
        let last = self.objects.frame();
        let jit = last
            .groups
            .iter()
            .filter(|k| matches!(k.program, Program::Jit(_)))
            .count();
        Ok(EngineStats {
            samples_issued: frame.issued,
            frame,
            logical_points: last.logical_points,
            resident_prims: last.resident_prims,
            objects: u32::try_from(last.objects.len()).unwrap_or(u32::MAX),
            visible_objects: last.visible_objects,
            groups: u32::try_from(last.groups.len()).unwrap_or(u32::MAX),
            jit_groups: u32::try_from(jit).unwrap_or(u32::MAX),
        })
    }

    /// Final RGBA8 pixels.
    pub fn read_pixels(&self) -> Result<Vec<u8>, EngineError> {
        Ok(self.kernel.read_pixels(&self.ctx)?)
    }

    /// Linear colour entering the output encode.
    pub fn read_linear(&self) -> Result<Vec<[f32; 4]>, EngineError> {
        Ok(self.kernel.read_linear(&self.ctx)?)
    }

    /// Raw raster depth keys per pixel (`~bitcast<u32>(view depth)`, 0 = empty) from the
    /// visibility target, before resolve and post. In high-quality mode the lowest bit of a key
    /// is the facing bit of the nearest sample (1 = front-facing), not depth.
    pub fn read_raw_depth_keys(&self) -> Result<Vec<u32>, EngineError> {
        Ok(self.kernel.targets().read_inv(&self.ctx)?)
    }

    /// Depth AFTER the post chain's hole fill (holes filled from neighbouring geometry depth).
    pub fn read_depth(&self) -> Result<Vec<f32>, EngineError> {
        Ok(self.kernel.read_depth(&self.ctx)?)
    }

    /// Depth straight after resolve, BEFORE the hole fill (0 = no sample).
    pub fn read_resolved_depth(&self) -> Result<Vec<f32>, EngineError> {
        Ok(self.kernel.read_resolved_depth(&self.ctx)?)
    }

    /// Colour straight after resolve.
    pub fn read_resolved_color(&self) -> Result<Vec<[f32; 4]>, EngineError> {
        Ok(self.kernel.read_resolved_color(&self.ctx)?)
    }
}

/// Compares two object records, masking `anim[1]` (`time`) when the object's point program
/// never reads `time`.
fn object_changed(a: &GpuObject, b: &GpuObject, reads_time: bool) -> bool {
    if reads_time {
        return a != b;
    }
    let mut a_masked = *a;
    let mut b_masked = *b;
    a_masked.anim[1] = 0.0;
    b_masked.anim[1] = 0.0;
    a_masked != b_masked
}

/// The flags word as uploaded: the reserved always-zero `GLOBAL_FP_OPAQUE_ZERO` bit is cleared so
/// shaders can use it as a value the compiler cannot prove to be zero.
fn sanitize_flags(flags: u32) -> u32 {
    flags & !GLOBAL_FP_OPAQUE_ZERO
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_flags_never_contain_the_reserved_zero_bit() {
        assert_eq!(sanitize_flags(u32::MAX) & GLOBAL_FP_OPAQUE_ZERO, 0);
        assert_eq!(sanitize_flags(u32::MAX), u32::MAX >> 1);
        assert_eq!(sanitize_flags(GLOBAL_HASHED_SAMPLER), GLOBAL_HASHED_SAMPLER);
    }
}
