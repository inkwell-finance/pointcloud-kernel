//! Persistent per-object bindings: targets and the morph parameter driven by expressions of
//! object time, re-evaluated at every step before the object's tasks run.

use crate::ir::{Expr, Target};

use super::state::ObjectState;
use super::task::write_target;

/// Largest float below one: a visible `morph_t` never reaches 1.
pub(super) const BELOW_ONE: f32 = 0.999_999_94;

/// Clamp a morph parameter into `[0, 1)`; NaN becomes 0.
pub(super) fn clamp_t(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, BELOW_ONE)
    }
}

/// The bindings of one object.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Bindings {
    /// Target bindings in installation order; at most one per target.
    pub values: Vec<(Target, Expr)>,
    /// Morph binding: target asset and the expression of the morph parameter.
    pub morph: Option<(String, Expr)>,
}

impl Bindings {
    /// Install a binding for `target`, replacing any earlier one of the same target.
    pub fn install(&mut self, target: Target, value: Expr) {
        self.remove(target);
        self.values.push((target, value));
    }

    /// Remove the binding of `target`, if any.
    pub fn remove(&mut self, target: Target) {
        self.values.retain(|(t, _)| *t != target);
    }

    /// Re-evaluate every binding against the object's current params and time.
    pub fn eval_all(&self, state: &mut ObjectState) {
        for (target, e) in &self.values {
            if let Ok(v) = e.eval(&state.params, state.time) {
                write_target(state, *target, v);
            }
        }
        if let Some((target, e)) = &self.morph {
            if let Ok(v) = e.eval(&state.params, state.time) {
                if state.target.as_deref() != Some(target.as_str()) {
                    state.target = Some(target.clone());
                }
                state.morph_t = clamp_t(v[0]);
            }
        }
    }

    /// Remove the morph binding and return the object to the not-morphing state.
    /// Returns true if a binding was removed.
    pub fn clear_morph(&mut self, state: &mut ObjectState) -> bool {
        if self.morph.take().is_some() {
            state.target = None;
            state.morph_t = 0.0;
            true
        } else {
            false
        }
    }
}
