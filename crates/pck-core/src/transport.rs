//! Transport: the leaf permutation that carries logical points of one atlas onto another.
//!
//! This module is data only; the algorithms that compute a good permutation live in `pck-bake`.
//! A morph maps logical point `(a, j)` on A to `(perm[a], j)` on B.

use crate::error::CoreError;

/// A bijection between the leaf atoms of two atlases, plus the cost it achieved.
#[derive(Clone, Debug)]
pub struct Transport {
    /// Leaf of A -> leaf of B; a permutation of `0..M`.
    pub perm: Vec<u32>,
    /// Mean squared leaf-centre displacement under `perm`.
    pub mean_sq_cost: f64,
    /// Mean squared leaf-centre displacement under the identity permutation.
    pub identity_mean_sq_cost: f64,
}

impl Transport {
    /// The identity transport over `m` leaves (both costs are zero).
    pub fn identity(m: u32) -> Self {
        Self {
            perm: (0..m).collect(),
            mean_sq_cost: 0.0,
            identity_mean_sq_cost: 0.0,
        }
    }

    /// Checks that `perm` has a power-of-two length and is a permutation of `0..len`.
    pub fn validate(&self) -> Result<(), CoreError> {
        let n = self.perm.len();
        if n == 0 || !n.is_power_of_two() {
            return Err(CoreError::InvalidTransport(format!(
                "permutation length {n} is not a power of two"
            )));
        }
        let mut seen = vec![false; n];
        for (a, &b) in self.perm.iter().enumerate() {
            let slot = seen.get_mut(b as usize).ok_or_else(|| {
                CoreError::InvalidTransport(format!("perm[{a}] = {b} is out of range 0..{n}"))
            })?;
            if *slot {
                return Err(CoreError::InvalidTransport(format!(
                    "perm[{a}] = {b} duplicates an earlier target leaf"
                )));
            }
            *slot = true;
        }
        Ok(())
    }

    /// Composes an identity map with a completed morph: `ident'[perm[a]] = ident[a]`.
    ///
    /// The result has the length of `ident`. Entries whose `perm` target is out of range are
    /// skipped (a validated permutation never has any); untouched entries keep their input value.
    pub fn compose_ident(ident: &[u32], perm: &[u32]) -> Vec<u32> {
        let mut out = ident.to_vec();
        for (&id, &target) in ident.iter().zip(perm.iter()) {
            if let Some(slot) = out.get_mut(target as usize) {
                *slot = id;
            }
        }
        out
    }

    /// The target leaf for source `leaf`; a leaf outside the permutation maps to itself.
    pub fn apply(&self, leaf: u32) -> u32 {
        self.perm.get(leaf as usize).copied().unwrap_or(leaf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_follows_perm() {
        let t = Transport {
            perm: vec![2, 0, 3, 1],
            mean_sq_cost: 0.0,
            identity_mean_sq_cost: 0.0,
        };
        assert_eq!(t.apply(0), 2);
        assert_eq!(t.apply(3), 1);
        assert_eq!(t.apply(9), 9);
    }
}
