//! CPU mirror of the GPU point evaluation: sampling, morph, script, in one place.
//!
//! Used by conformance tests (GPU output must match) and by exporters.

use glam::{Mat4, Vec4};

use crate::abi::{GpuObject, NONE, OBJ_MORPHING};
use crate::atlas::Atlas;
use crate::error::CoreError;
use crate::hash::{point_seed, PointSeed};
use crate::isa;
use crate::sample::{
    leaf_uv, sample_leaf, sample_prim, select_hashed, select_logical, SurfacePoint,
};

/// Everything needed to evaluate points of one object on the CPU.
#[derive(Clone, Copy, Debug)]
pub struct RefObject<'a> {
    /// The object record (only `atoms_log2` of `atlas_a` is read from the atlas bases).
    pub object: &'a GpuObject,
    /// Atlas A, atlas-local.
    pub atlas_a: &'a Atlas,
    /// Atlas B (the morph target; may be the same as A).
    pub atlas_b: &'a Atlas,
    /// The shared `u32` heap: script, permutation, identity map and constant pool.
    pub words: &'a [u32],
}

/// The evaluated point plus the addressing it came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointEval {
    /// Leaf atom on A.
    pub leaf: u32,
    /// Local point index inside the leaf.
    pub j: u32,
    /// Identity leaf feeding [`point_seed`].
    pub ident_leaf: u32,
    /// Leaf atom on B (`leaf` when not morphing).
    pub leaf_b: u32,
    /// Per-point randoms.
    pub seed: PointSeed,
    /// Final world position.
    pub pos: [f32; 3],
    /// Final point size in pixels.
    pub size: f32,
    /// Final unit normal.
    pub normal: [f32; 3],
    /// Final linear rgb plus alpha/energy.
    pub color: [f32; 4],
}

fn normalize_or(n: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if l2 > 1e-12 {
        let l = l2.sqrt();
        [n[0] / l, n[1] / l, n[2] / l]
    } else {
        fallback
    }
}

fn to_world(m: &[[f32; 4]; 4], nm: &[[f32; 4]; 3], sp: &mut SurfacePoint) {
    let m = Mat4::from_cols_array_2d(m);
    let nm = glam::Mat3::from_cols(
        Vec4::from(nm[0]).truncate(),
        Vec4::from(nm[1]).truncate(),
        Vec4::from(nm[2]).truncate(),
    );
    let p = (m * Vec4::new(sp.pos[0], sp.pos[1], sp.pos[2], 1.0)).truncate();
    let n = nm * glam::Vec3::from(sp.normal);
    sp.pos = p.to_array();
    sp.normal = normalize_or(n.to_array(), sp.normal);
}

fn word(words: &[u32], index: u32, what: &str) -> Result<u32, CoreError> {
    words.get(index as usize).copied().ok_or_else(|| {
        CoreError::InvalidProgram(format!(
            "{what}: word index {index} out of range (heap has {} words)",
            words.len()
        ))
    })
}

fn proxy_sample(
    atlas: &Atlas,
    atom: Option<&crate::abi::GpuAtom>,
    what: &str,
    seed: &PointSeed,
) -> Result<SurfacePoint, CoreError> {
    let atom = atom.ok_or_else(|| CoreError::InvalidAtlas(format!("{what}: node out of range")))?;
    let prim = atlas.prims.get(atom.proxy_prim as usize).ok_or_else(|| {
        CoreError::InvalidAtlas(format!(
            "{what}: proxy_prim {} out of range (prims.len() = {})",
            atom.proxy_prim,
            atlas.prims.len()
        ))
    })?;
    Ok(sample_prim(prim, true, seed.r3, seed.r2))
}

fn leaf_sample(
    atlas: &Atlas,
    leaf: u32,
    u: f32,
    r2: f32,
    what: &str,
) -> Result<SurfacePoint, CoreError> {
    sample_leaf(atlas, leaf, u, r2).ok_or_else(|| {
        CoreError::InvalidAtlas(format!(
            "{what}: leaf {leaf} or its fragments are out of range"
        ))
    })
}

/// Evaluates logical point `(leaf, j)`; with `proxy_node = Some(g)` the node `(L, g)` proxy
/// surfel is sampled instead of the leaf surface. Out-of-range indices return an error.
pub fn eval_address(
    obj: &RefObject,
    leaf: u32,
    j: u32,
    proxy_node: Option<u32>,
) -> Result<PointEval, CoreError> {
    let o = obj.object;
    let level = o.lod[1];
    let q = o.lod[3];
    let p = o.atlas_a[3];
    if p > 31 {
        return Err(CoreError::InvalidAtlas(format!(
            "atoms_log2 {p} exceeds 31"
        )));
    }
    let m = 1u32 << p;
    if leaf >= m {
        return Err(CoreError::InvalidAtlas(format!(
            "leaf {leaf} out of range (M = {m})"
        )));
    }
    let ident = if o.mode[3] == NONE {
        leaf
    } else {
        word(obj.words, o.mode[3].wrapping_add(leaf), "identity map")?
    };
    let seed = point_seed(ident, j, o.ids[1]);
    let u = ((j as f32 + 0.5) * f32::from_bits((127 - q.min(126)) << 23)).min(0.999_999_94);
    let (lu, lv) = leaf_uv(j, q, &seed);

    let mut a = match proxy_node {
        Some(g) => proxy_sample(
            obj.atlas_a,
            obj.atlas_a.node(level, g),
            "atlas A proxy",
            &seed,
        )?,
        None => leaf_sample(obj.atlas_a, leaf, lu, lv, "atlas A")?,
    };
    to_world(&o.model_a, &o.norm_a, &mut a);

    let (leaf_b, b) = if o.mode[2] & OBJ_MORPHING != 0 {
        let leaf_b = if o.ids[0] == NONE {
            leaf
        } else {
            word(
                obj.words,
                o.ids[0].wrapping_add(leaf),
                "transport permutation",
            )?
        };
        let mut b = match proxy_node {
            Some(_) => proxy_sample(
                obj.atlas_b,
                obj.atlas_b.leaf(leaf_b),
                "atlas B proxy",
                &seed,
            )?,
            None => leaf_sample(obj.atlas_b, leaf_b, lu, lv, "atlas B")?,
        };
        to_world(&o.model_b, &o.norm_b, &mut b);
        (leaf_b, b)
    } else {
        (leaf, a)
    };

    let mut regs = [[0.0f32; 4]; 32];
    regs[0] = [a.pos[0], a.pos[1], a.pos[2], o.shade[2]];
    regs[1] = [a.normal[0], a.normal[1], a.normal[2], 0.0];
    regs[2] = a.color;
    regs[3] = [b.pos[0], b.pos[1], b.pos[2], 1.0];
    regs[4] = [b.normal[0], b.normal[1], b.normal[2], 0.0];
    regs[5] = b.color;
    regs[6] = [seed.dir[0], seed.dir[1], seed.dir[2], seed.w];
    regs[7] = [o.anim[0], o.anim[1], (ident as f32 + 0.5) / m as f32, u];
    regs[8..16].copy_from_slice(&o.params);

    let pc = o.ids[2] as usize;
    let program = pc
        .checked_add(o.ids[3] as usize)
        .and_then(|end| obj.words.get(pc..end))
        .ok_or_else(|| {
            CoreError::InvalidProgram(format!(
                "program range {pc}+{} exceeds heap of {} words",
                o.ids[3],
                obj.words.len()
            ))
        })?;
    let pool: &[u32] = if o.ext[0] == NONE {
        &[]
    } else {
        obj.words.get(o.ext[0] as usize..).ok_or_else(|| {
            CoreError::InvalidProgram(format!(
                "constant pool base {} exceeds heap of {} words",
                o.ext[0],
                obj.words.len()
            ))
        })?
    };
    isa::exec(program, &mut regs, pool)?;
    if program.is_empty() && (o.mode[2] & OBJ_MORPHING) != 0 {
        let mt = o.anim[0];
        let mix = |x: f32, y: f32| if mt == 1.0 { y } else { x + (y - x) * mt };
        regs[0] = [
            mix(a.pos[0], b.pos[0]),
            mix(a.pos[1], b.pos[1]),
            mix(a.pos[2], b.pos[2]),
            o.shade[2],
        ];
        regs[1] = [
            mix(a.normal[0], b.normal[0]),
            mix(a.normal[1], b.normal[1]),
            mix(a.normal[2], b.normal[2]),
            0.0,
        ];
        regs[2] = [
            mix(a.color[0], b.color[0]),
            mix(a.color[1], b.color[1]),
            mix(a.color[2], b.color[2]),
            mix(a.color[3], b.color[3]),
        ];
    }

    Ok(PointEval {
        leaf,
        j,
        ident_leaf: ident,
        leaf_b,
        seed,
        pos: [regs[0][0], regs[0][1], regs[0][2]],
        size: regs[0][3],
        normal: normalize_or([regs[1][0], regs[1][1], regs[1][2]], a.normal),
        color: regs[2],
    })
}

/// Evaluates sample ordinal `k` of node `(L, node)`: [`select_logical`] picks `(leaf_rel, j)`,
/// the leaf is `(node << L) + leaf_rel`, and `proxy` selects proxy-surfel sampling.
pub fn eval_ordinal(
    obj: &RefObject,
    node: u32,
    k: u32,
    scramble: u32,
    proxy: bool,
) -> Result<PointEval, CoreError> {
    eval_ordinal_with(obj, node, k, scramble, proxy, false)
}

/// [`eval_ordinal`] with a selectable sampler: `hashed` uses the independent-hash baseline
/// [`select_hashed`] instead of the Owen-scrambled [`select_logical`].
pub fn eval_ordinal_with(
    obj: &RefObject,
    node: u32,
    k: u32,
    scramble: u32,
    proxy: bool,
    hashed: bool,
) -> Result<PointEval, CoreError> {
    let o = obj.object;
    let level = o.lod[1];
    let (leaf_rel, j) = if hashed {
        select_hashed(k, level, o.lod[3], scramble)
    } else {
        select_logical(k, level, o.lod[3], scramble)
    };
    let base = (level < 32)
        .then(|| u64::from(node) << level)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| {
            CoreError::InvalidAtlas(format!(
                "node {node} at level {level} overflows the leaf index"
            ))
        })?;
    let leaf = base.checked_add(leaf_rel).ok_or_else(|| {
        CoreError::InvalidAtlas(format!("leaf index {base} + {leaf_rel} overflows"))
    })?;
    eval_address(obj, leaf, j, proxy.then_some(node))
}
