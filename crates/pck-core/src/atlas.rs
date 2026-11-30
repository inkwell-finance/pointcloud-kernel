//! The baked atlas: prims, fragments and the atom hierarchy of one shape.

use crate::abi::{GpuAtom, GpuFragment, GpuPrim};
use crate::error::CoreError;
use crate::math::Aabb;

/// Index of the first node of hierarchy `level` inside `Atlas::atoms`:
/// `2*M - ((2*M) >> level)` with `M = 1 << atoms_log2`.
pub fn level_offset(atoms_log2: u32, level: u32) -> usize {
    let two_m = 2usize << atoms_log2;
    two_m - two_m.checked_shr(level).unwrap_or(0)
}

/// A baked shape: equal-mass leaf atoms over geometry fragments, with a bounding hierarchy.
#[derive(Clone, Debug)]
pub struct Atlas {
    /// Geometry prims first, then one proxy surfel per hierarchy node.
    pub prims: Vec<GpuPrim>,
    /// Grouped by leaf atom, leaves in order.
    pub fragments: Vec<GpuFragment>,
    /// All hierarchy levels concatenated, `len = 2*M - 1`.
    pub atoms: Vec<GpuAtom>,
    /// `P`, with `M = 1 << P` leaf atoms.
    pub atoms_log2: u32,
    /// Bounds of the geometry in atlas-local space.
    pub bounds: Aabb,
    /// Total surface area of the geometry.
    pub total_area: f64,
    /// Hash of the baked content, for caching.
    pub content_hash: u64,
}

fn bad(msg: String) -> CoreError {
    CoreError::InvalidAtlas(msg)
}

impl Atlas {
    /// Number of leaf atoms `M = 2^P`.
    pub fn leaf_count(&self) -> u32 {
        1u32.checked_shl(self.atoms_log2).unwrap_or(0)
    }

    /// Node `g` of hierarchy `level` (level 0 = leaves), or `None` when out of range.
    pub fn node(&self, level: u32, g: u32) -> Option<&GpuAtom> {
        if level > self.atoms_log2 || self.atoms_log2 > 31 {
            return None;
        }
        if u64::from(g) >= (1u64 << self.atoms_log2) >> level {
            return None;
        }
        self.atoms
            .get(level_offset(self.atoms_log2, level) + g as usize)
    }

    /// Leaf atom `leaf`, or `None` when out of range.
    pub fn leaf(&self, leaf: u32) -> Option<&GpuAtom> {
        self.node(0, leaf)
    }

    /// Bounding-sphere centres of all leaves in leaf order.
    pub fn leaf_centers(&self) -> Vec<[f32; 3]> {
        self.atoms
            .iter()
            .take(self.leaf_count() as usize)
            .map(|a| a.center)
            .collect()
    }

    /// Checks every structural invariant of the atlas.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.atoms_log2 > 31 {
            return Err(bad(format!("atoms_log2 {} exceeds 31", self.atoms_log2)));
        }
        let m = 1usize << self.atoms_log2;
        if self.atoms.len() != 2 * m - 1 {
            return Err(bad(format!(
                "atoms.len() is {} but 2*M-1 = {} for M = {m}",
                self.atoms.len(),
                2 * m - 1
            )));
        }
        let prim_count = self.prims.len();
        for (i, a) in self.atoms.iter().enumerate() {
            if a.proxy_prim as usize >= prim_count {
                return Err(bad(format!(
                    "atom {i}: proxy_prim {} out of range (prims.len() = {prim_count})",
                    a.proxy_prim
                )));
            }
        }
        self.validate_leaves(m)?;
        self.validate_hierarchy()
    }

    fn validate_leaves(&self, m: usize) -> Result<(), CoreError> {
        let mut expect_start = 0usize;
        for leaf in 0..m {
            let atom = &self.atoms[leaf];
            let start = atom.frag_start as usize;
            let count = atom.frag_count as usize;
            if start != expect_start {
                return Err(bad(format!(
                    "leaf atom {leaf}: frag_start {start} is not contiguous (expected {expect_start})"
                )));
            }
            if count == 0 {
                return Err(bad(format!("leaf atom {leaf}: frag_count is 0")));
            }
            let end = start + count;
            let frags = self.fragments.get(start..end).ok_or_else(|| {
                bad(format!(
                    "leaf atom {leaf}: fragment range {start}..{end} exceeds fragments.len() = {}",
                    self.fragments.len()
                ))
            })?;
            let mut prev = 0.0f32;
            for (k, f) in frags.iter().enumerate() {
                let fi = start + k;
                let prim = (f.prim & !crate::abi::PRIM_SURFEL) as usize;
                if prim >= self.prims.len() {
                    return Err(bad(format!(
                        "fragment {fi}: prim index {prim} out of range (prims.len() = {})",
                        self.prims.len()
                    )));
                }
                if !(f.s0 >= 0.0 && f.s0 < f.s1 && f.s1 <= 1.0) {
                    return Err(bad(format!(
                        "fragment {fi}: need 0 <= s0 < s1 <= 1, got s0 = {}, s1 = {}",
                        f.s0, f.s1
                    )));
                }
                let increasing = f.cdf_end > prev;
                if !increasing {
                    return Err(bad(format!(
                        "fragment {fi}: cdf_end {} is not strictly greater than previous {prev}",
                        f.cdf_end
                    )));
                }
                prev = f.cdf_end;
            }
            if prev != 1.0 {
                return Err(bad(format!(
                    "leaf atom {leaf}: last fragment cdf_end is {prev}, expected exactly 1.0"
                )));
            }
            expect_start = end;
        }
        if expect_start != self.fragments.len() {
            return Err(bad(format!(
                "leaves cover {expect_start} fragments but fragments.len() = {}",
                self.fragments.len()
            )));
        }
        Ok(())
    }

    fn validate_hierarchy(&self) -> Result<(), CoreError> {
        for level in 1..=self.atoms_log2 {
            let count = 1u32 << (self.atoms_log2 - level);
            for g in 0..count {
                let idx = level_offset(self.atoms_log2, level) + g as usize;
                let (Some(p), Some(l), Some(r)) = (
                    self.node(level, g),
                    self.node(level - 1, 2 * g),
                    self.node(level - 1, 2 * g + 1),
                ) else {
                    return Err(bad(format!("node {idx}: children missing")));
                };
                if p.frag_start != l.frag_start || p.frag_count != l.frag_count + r.frag_count {
                    return Err(bad(format!(
                        "node {idx}: fragment range is not the union of its children"
                    )));
                }
                for (name, c) in [("left", l), ("right", r)] {
                    let d = ((p.center[0] - c.center[0]).powi(2)
                        + (p.center[1] - c.center[1]).powi(2)
                        + (p.center[2] - c.center[2]).powi(2))
                    .sqrt();
                    let slack = 1e-4 * p.radius.abs().max(1.0);
                    let contained = d + c.radius <= p.radius + slack;
                    if !contained {
                        return Err(bad(format!(
                            "node {idx}: sphere does not contain its {name} child"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::level_offset;

    #[test]
    fn level_offsets_for_m8() {
        // M = 8: levels have 8, 4, 2, 1 nodes starting at 0, 8, 12, 14.
        assert_eq!(level_offset(3, 0), 0);
        assert_eq!(level_offset(3, 1), 8);
        assert_eq!(level_offset(3, 2), 12);
        assert_eq!(level_offset(3, 3), 14);
    }
}
