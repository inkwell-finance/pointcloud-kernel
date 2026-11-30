//! CPU oracle of a morphing object: the two endpoint samples from `pck_core::reference` and the
//! interpolation algebra of the R point block written out by hand.

use std::sync::Arc;

use pck_core::abi::{GpuObject, NONE, OBJ_MORPHING};
use pck_core::atlas::Atlas;
use pck_core::reference::{eval_address, PointEval, RefObject};
use pck_gpu::records::GpuPointEval;

use super::rig::R_BLOCK;
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;

/// Copies `data` into the heap at `base`, growing it; `NONE` bases are skipped.
pub(super) fn place(words: &mut Vec<u32>, base: u32, data: &[u32]) {
    if base == NONE {
        return;
    }
    let (start, end) = (base as usize, base as usize + data.len());
    if words.len() < end {
        words.resize(end, 0);
    }
    words[start..end].copy_from_slice(data);
}

/// Endpoint evaluator of one morph in progress.
pub(super) struct Oracle {
    a: GpuObject,
    b: GpuObject,
    words_a: Vec<u32>,
    words_b: Vec<u32>,
    atlas_a: Arc<Atlas>,
    atlas_b: Arc<Atlas>,
    /// The leaf permutation the engine uploaded for the morph.
    pub perm: Vec<u32>,
}

impl Oracle {
    /// Builds the evaluator from the engine's current object record (the engine must have
    /// rendered or probed since the morph began).
    ///
    /// # Errors
    /// Unknown object or asset, or the object is not morphing.
    pub fn new(engine: &Engine, object: &str, from: &str, to: &str) -> Result<Self, EngineError> {
        let id = engine
            .object_id(object)
            .ok_or_else(|| EngineError::UnknownObject(object.to_string()))?;
        let rec = *engine
            .gpu_objects()
            .get(id.0 as usize)
            .ok_or_else(|| EngineError::UnknownObject(object.to_string()))?;
        let perm = engine
            .objects()
            .perm(id)
            .ok_or_else(|| EngineError::Config(format!("object `{object}` is not morphing")))?
            .to_vec();
        let script = pck_script::compile(R_BLOCK)?;
        let leaves = perm.len() as u32;
        let ident_a: Vec<u32> = engine
            .objects()
            .ident(id)
            .map_or_else(|| (0..leaves).collect(), <[u32]>::to_vec);
        let mut ident_b = vec![0u32; perm.len()];
        for (a, &b) in perm.iter().enumerate() {
            if let (Some(slot), Some(&v)) = (ident_b.get_mut(b as usize), ident_a.get(a)) {
                *slot = v;
            }
        }
        let atlas = |name: &str| {
            engine
                .assets()
                .atlas(name)
                .cloned()
                .ok_or_else(|| EngineError::UnknownAsset(name.to_string()))
        };
        let mut words_a = Vec::new();
        place(&mut words_a, rec.ids[2], &script.point.code);
        place(&mut words_a, rec.ext[0], &script.point.pool);
        place(&mut words_a, rec.mode[3], &ident_a);
        let mut words_b = words_a.clone();
        let base = words_a.len() as u32;
        place(&mut words_b, base, &ident_b);
        let mut a = rec;
        a.mode[2] &= !OBJ_MORPHING;
        a.ids[0] = NONE;
        a.anim[0] = 0.0;
        a.atlas_b = a.atlas_a;
        a.model_b = a.model_a;
        a.norm_b = a.norm_a;
        let mut b = rec;
        b.mode[2] &= !OBJ_MORPHING;
        b.ids[0] = NONE;
        b.anim[0] = 0.0;
        b.atlas_a = rec.atlas_b;
        b.model_a = rec.model_b;
        b.norm_a = rec.norm_b;
        b.mode[3] = base;
        Ok(Self {
            a,
            b,
            words_a,
            words_b,
            atlas_a: atlas(from)?,
            atlas_b: atlas(to)?,
            perm,
        })
    }

    /// The source sample of address `(leaf, j)` and the target sample it travels to, both with
    /// the seed of the source leaf's identity.
    ///
    /// # Errors
    /// The reference evaluator rejects the address.
    pub fn endpoints(&self, leaf: u32, j: u32) -> Result<(PointEval, PointEval), EngineError> {
        let ra = RefObject {
            object: &self.a,
            atlas_a: &self.atlas_a,
            atlas_b: &self.atlas_a,
            words: &self.words_a,
        };
        let rb = RefObject {
            object: &self.b,
            atlas_a: &self.atlas_b,
            atlas_b: &self.atlas_b,
            words: &self.words_b,
        };
        let target = self.perm.get(leaf as usize).copied().unwrap_or(leaf);
        Ok((
            eval_address(&ra, leaf, j, None)?,
            eval_address(&rb, target, j, None)?,
        ))
    }
}

/// The R block at morph parameter `t`: `l = clamp(1.55 t - .55 w, 0, 1)`, `e = l^3 (l (6 l - 15)
/// + 10)`, position `A (1 - e) + B e + .1 dir sin(pi e)`, colour `A (1 - e) + B e`, normal the
/// normalised mix. Returns `(position, normal, colour rgb)`.
pub(super) fn interpolate(t: f32, a: &PointEval, b: &PointEval) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let l = (1.55 * t - 0.55 * a.seed.w).clamp(0.0, 1.0);
    let e = l * l * l * (l * (6.0 * l - 15.0) + 10.0);
    let mix = |x: f32, y: f32| x * (1.0 - e) + y * e;
    let wave = (std::f32::consts::PI * e).sin();
    let pos = [0, 1, 2].map(|i| mix(a.pos[i], b.pos[i]) + 0.1 * a.seed.dir[i] * wave);
    let raw = [0, 1, 2].map(|i| mix(a.normal[i], b.normal[i]));
    let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
    let normal = if len > 0.0 { raw.map(|c| c / len) } else { raw };
    let color = [0, 1, 2].map(|i| mix(a.color[i], b.color[i]));
    (pos, normal, color)
}

/// Largest componentwise error of a GPU evaluation against expected position, normal and colour.
#[allow(clippy::needless_range_loop)]
pub(super) fn max_error(gpu: &GpuPointEval, want: &([f32; 3], [f32; 3], [f32; 3])) -> f32 {
    let mut worst = 0.0f32;
    for i in 0..3 {
        worst = worst
            .max((gpu.pos[i] - want.0[i]).abs())
            .max((gpu.normal[i] - want.1[i]).abs())
            .max((gpu.color[i] - want.2[i]).abs());
    }
    if gpu.valid == 1 {
        worst
    } else {
        f32::INFINITY
    }
}
