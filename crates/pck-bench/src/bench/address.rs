//! The address oracle: random access to `(object, leaf, j)` through the public probe, compared
//! with the CPU reference sampler, over the whole logical index range `[0, 2^(P+q))`.

use std::sync::Arc;

use pck_core::abi::{GpuObject, NONE};
use pck_core::atlas::Atlas;
use pck_core::reference::{eval_address, PointEval, RefObject};
use pck_gpu::records::{GpuPointEval, GpuProbeQuery};

use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_verify::suite::{Compare, Row};

/// Seed of the address stream.
const SEED: u64 = 17;
/// Seed of the shuffle.
const SHUFFLE_SEED: u64 = 29;
/// Absolute tolerance of position, normal and colour.
const TOLERANCE: f32 = 1e-5;

/// SplitMix64.
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// `count` logical indices below `2^bits`: first, last, both neighbours of every power of two,
/// pairs differing in exactly one high bit, then the SplitMix64 stream.
fn indices(bits: u32, count: usize) -> Vec<u64> {
    let total = 1u64 << bits;
    let mut rng = SplitMix(SEED);
    let mut out = vec![0, total - 1];
    for k in 0..bits {
        let p = 1u64 << k;
        out.extend([p - 1, p + 1].into_iter().filter(|v| *v < total));
    }
    for _ in 0..8 {
        let base = rng.next() & (total - 1);
        for b in bits.saturating_sub(10)..bits {
            out.push(base);
            out.push(base ^ (1u64 << b));
        }
    }
    out.truncate(count);
    while out.len() < count {
        out.push(rng.next() & (total - 1));
    }
    out
}

fn place(words: &mut Vec<u32>, base: u32, data: &[u32]) {
    if base == NONE {
        return;
    }
    let (start, end) = (base as usize, base as usize + data.len());
    if words.len() < end {
        words.resize(end, 0);
    }
    words[start..end].copy_from_slice(data);
}

fn bits(e: &GpuPointEval) -> Vec<u32> {
    let mut v: Vec<u32> = e
        .pos
        .iter()
        .chain(&e.normal)
        .chain(&e.color)
        .chain(&e.seed)
        .map(|x| x.to_bits())
        .collect();
    v.extend([
        e.size.to_bits(),
        e.valid,
        e.leaf,
        e.j,
        e.ident_leaf,
        e.leaf_b,
    ]);
    v
}

fn max_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from((x - y).abs()))
        .fold(0.0, f64::max)
}

/// The CPU side of the oracle for one object in its current state: the object record, both
/// atlases and the shared word heap.
pub struct CpuReference {
    record: GpuObject,
    atlas_a: Arc<Atlas>,
    atlas_b: Arc<Atlas>,
    words: Vec<u32>,
}

impl CpuReference {
    /// Builds the reference from the engine's last built frame (call after `render`, `probe`
    /// or `capture`, which build the object records).
    ///
    /// # Errors
    /// Unknown object or asset, or a script that does not compile.
    pub fn build(engine: &Engine, object: &str) -> Result<Self, EngineError> {
        let unknown = || EngineError::UnknownObject(object.to_owned());
        let index = engine.object_index(object).ok_or_else(unknown)?;
        let id = engine.object_id(object).ok_or_else(unknown)?;
        let record = engine
            .gpu_objects()
            .get(index as usize)
            .copied()
            .ok_or_else(unknown)?;
        let (source, target) = {
            let state = engine.runtime().state(id).ok_or_else(unknown)?;
            (state.source.clone(), state.target.clone())
        };
        let atlas_a = engine
            .assets()
            .atlas(&source)
            .cloned()
            .ok_or_else(|| EngineError::UnknownAsset(source.clone()))?;
        let atlas_b = match &target {
            Some(t) => engine
                .assets()
                .atlas(t)
                .cloned()
                .ok_or_else(|| EngineError::UnknownAsset(t.clone()))?,
            None => atlas_a.clone(),
        };
        let mut words = Vec::new();
        if let Some(src) = engine
            .scene()
            .objects
            .iter()
            .find(|o| o.name == object)
            .and_then(|o| o.script.clone())
        {
            let script = pck_script::compile(&src)?;
            place(&mut words, record.ids[2], &script.point.code);
            place(&mut words, record.ext[0], &script.point.pool);
        }
        if let Some(perm) = engine.objects().perm(id) {
            place(&mut words, record.ids[0], perm);
        }
        if let Some(ident) = engine.objects().ident(id) {
            place(&mut words, record.mode[3], ident);
        }
        Ok(Self {
            record,
            atlas_a,
            atlas_b,
            words,
        })
    }

    /// Evaluates logical point `(leaf, j)` on the CPU.
    ///
    /// # Errors
    /// The reference sampler's error for an out-of-range address.
    pub fn eval(&self, leaf: u32, j: u32) -> Result<PointEval, EngineError> {
        let reference = RefObject {
            object: &self.record,
            atlas_a: &self.atlas_a,
            atlas_b: &self.atlas_b,
            words: &self.words,
        };
        Ok(eval_address(&reference, leaf, j, None)?)
    }
}

/// Evaluates `count` addresses of `object` on the GPU (shuffled order, then reverse order) and
/// on the CPU reference, and reports mismatches, errors and order dependence as rows.
///
/// # Errors
/// Unknown object or asset, probe failures, and reference evaluation failures.
pub fn address_rows(
    engine: &mut Engine,
    object: &str,
    case: &str,
    count: usize,
) -> Result<Vec<Row>, EngineError> {
    let unknown = || EngineError::UnknownObject(object.to_owned());
    let index = engine.object_index(object).ok_or_else(unknown)?;
    engine.object_id(object).ok_or_else(unknown)?;
    let query = |(leaf, j): (u32, u32)| GpuProbeQuery {
        object: index,
        a: leaf,
        b: j,
        flags: 0,
    };
    engine.probe(&[query((0, 0))])?;
    let record = engine
        .gpu_objects()
        .get(index as usize)
        .copied()
        .ok_or_else(unknown)?;
    let (p, q) = (record.atlas_a[3], record.lod[3]);
    let bits_total = p + q;
    if bits_total >= 64 || q >= 32 {
        return Err(EngineError::Config(format!(
            "P + q = {bits_total} is out of range"
        )));
    }
    let idx = indices(bits_total, count);
    let addrs: Vec<(u32, u32)> = idx
        .iter()
        .map(|&i| ((i >> q) as u32, (i & ((1u64 << q) - 1)) as u32))
        .collect();
    let n = addrs.len();
    // Shuffled order (Fisher-Yates on a SplitMix stream).
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix(SHUFFLE_SEED);
    for i in (1..n).rev() {
        order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    let mut position = vec![0usize; n];
    for (k, &i) in order.iter().enumerate() {
        position[i] = k;
    }
    let shuffled: Vec<GpuProbeQuery> = order.iter().map(|&i| query(addrs[i])).collect();
    let reversed: Vec<GpuProbeQuery> = addrs.iter().rev().map(|&a| query(a)).collect();
    let got_shuffled = engine.probe(&shuffled)?;
    let got_reversed = engine.probe(&reversed)?;

    let reference = CpuReference::build(engine, object)?;

    let mut integer = if got_shuffled.len() == n && got_reversed.len() == n {
        0u64
    } else {
        n as u64
    };
    let (mut e_pos, mut e_nrm, mut e_col) = (0f64, 0f64, 0f64);
    let mut order_dependence = 0u64;
    for (i, &(leaf, j)) in addrs.iter().enumerate() {
        let (Some(g), Some(r)) = (got_shuffled.get(position[i]), got_reversed.get(n - 1 - i))
        else {
            continue;
        };
        if bits(g) != bits(r) {
            order_dependence += 1;
        }
        let want = reference.eval(leaf, j)?;
        if (g.valid, g.leaf, g.j, g.ident_leaf, g.leaf_b)
            != (1, leaf, j, want.ident_leaf, want.leaf_b)
            || g.seed[3].to_bits() != want.seed.w.to_bits()
        {
            integer += 1;
        }
        e_pos = e_pos.max(max_diff(&g.pos, &want.pos));
        e_nrm = e_nrm.max(max_diff(&g.normal, &want.normal));
        e_col = e_col.max(max_diff(&g.color, &want.color));
    }
    let largest = idx.iter().copied().max().unwrap_or(0);
    let tol = f64::from(TOLERANCE);
    Ok(vec![
        Row::new(
            case,
            "integer mismatches",
            integer as f64,
            0.0,
            Compare::Exactly,
        ),
        Row::new(case, "max abs error position", e_pos, tol, Compare::AtMost),
        Row::new(case, "max abs error normal", e_nrm, tol, Compare::AtMost),
        Row::new(case, "max abs error colour", e_col, tol, Compare::AtMost),
        Row::new(
            case,
            "order dependence",
            order_dependence as f64,
            0.0,
            Compare::Exactly,
        ),
        Row::info(case, "largest index probed (log2)", (largest as f64).log2()),
        Row::info(case, "addresses probed", n as f64),
    ])
}
