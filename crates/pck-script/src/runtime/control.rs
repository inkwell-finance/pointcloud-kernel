//! Direct control of object state from outside the timeline: morph pinning, params, transform.

use std::sync::Arc;

use crate::ir::{CompiledScript, Expr, Target};

use super::bind::clamp_t;
use super::state::Event;
use super::task::Active;
use super::{ObjectId, Runtime};

impl Runtime {
    /// Pin or clear an object's morph. `Some(target)` with `t < 1` (or `NaN`) installs a constant
    /// morph binding (the caller guarantees readiness); with `t >= 1` the morph completes at once;
    /// `None` removes any morph binding. Any active or waiting `morph` / `bind morph` frame on the
    /// object is cancelled. False for an unknown id.
    pub fn set_morph(&mut self, id: ObjectId, target: Option<&str>, t: f32) -> bool {
        let Some(i) = self.index(id) else {
            return false;
        };
        let o = &mut self.objects[i];
        match target {
            Some(tg) if t.is_nan() || t < 1.0 => {
                let changed = o.state.target.as_deref() != Some(tg);
                let clamped = clamp_t(t);
                o.bindings.morph = Some((tg.to_string(), Expr::constant([clamped; 4])));
                o.state.target = Some(tg.to_string());
                o.state.morph_t = clamped;
                if changed {
                    self.events.push(Event::MorphStarted {
                        object: id,
                        from: Arc::clone(&o.source_name),
                        to: Arc::from(tg),
                    });
                }
            }
            Some(tg) => {
                let was = o.state.target.as_deref() == Some(tg);
                o.bindings.morph = None;
                let to: Arc<str> = Arc::from(tg);
                if !was {
                    self.events.push(Event::MorphStarted {
                        object: id,
                        from: Arc::clone(&o.source_name),
                        to: Arc::clone(&to),
                    });
                }
                let from = std::mem::replace(&mut o.source_name, Arc::clone(&to));
                o.state.source = tg.to_string();
                o.state.target = None;
                o.state.morph_t = 0.0;
                self.events.push(Event::MorphCompleted {
                    object: id,
                    from,
                    to,
                });
            }
            None => {
                o.bindings.morph = None;
                o.state.target = None;
                o.state.morph_t = 0.0;
            }
        }
        for frame in o.tasks.iter_mut().flat_map(|t| t.frames.iter_mut()) {
            if matches!(frame.active, Some(Active::Morph(_))) {
                frame.active = None;
                frame.idx += 1;
            }
        }
        true
    }

    /// Move an object by overwriting only its current position (an interactive drag).
    /// Rotation and scale, their bindings and their tweens are untouched; position bindings
    /// stay installed. A running position tween is rebased so that it continues from the new
    /// position to its original target and ends at its original time, without a jump. A later
    /// position tween starts from the new position. The call is an external input and is not
    /// recorded by the runtime: a replay must repeat it between the same two steps. False for
    /// an unknown id.
    pub fn set_position(&mut self, id: ObjectId, position: [f32; 3]) -> bool {
        let Some(i) = self.index(id) else {
            return false;
        };
        let o = &mut self.objects[i];
        o.state.position = position;
        for frame in o.tasks.iter_mut().flat_map(|t| t.frames.iter_mut()) {
            let Some(Active::Tween {
                start,
                elapsed,
                duration,
                target: Target::Position,
                ..
            }) = &mut frame.active
            else {
                continue;
            };
            // Rebase as a new segment from `position` to `to` over the remaining duration so
            // non-monotonic / zero-crossing eases (e.g. `Ease::Back` at `f == 1.0`) never divide
            // by `1 - f` or teleport.
            *start = [position[0], position[1], position[2], 0.0];
            *duration = (*duration - *elapsed).max(0.0);
            *elapsed = 0.0;
        }
        true
    }

    /// Assign script parameter `index` directly, dropping its binding and cancelling any active
    /// tween on that parameter. False for an unknown id or an index of 8 or more.
    pub fn set_param(&mut self, id: ObjectId, index: usize, value: [f32; 4]) -> bool {
        let Some(i) = self.index(id) else {
            return false;
        };
        let (Some(slot), Ok(n)) = (
            self.objects[i].state.params.get_mut(index),
            u8::try_from(index),
        ) else {
            return false;
        };
        *slot = value;
        let o = &mut self.objects[i];
        o.bindings.remove(Target::Param(n));
        for frame in o.tasks.iter_mut().flat_map(|t| t.frames.iter_mut()) {
            if matches!(frame.active, Some(Active::Tween { target, .. }) if target == Target::Param(n))
            {
                frame.active = None;
                frame.idx += 1;
            }
        }
        true
    }

    /// Assign position, rotation (Euler XYZ degrees) and scale directly, dropping their
    /// bindings and cancelling any active transform tweens. False for an unknown id.
    pub fn set_transform(
        &mut self,
        id: ObjectId,
        position: [f32; 3],
        rotation: [f32; 3],
        scale: [f32; 3],
    ) -> bool {
        let Some(i) = self.index(id) else {
            return false;
        };
        let o = &mut self.objects[i];
        o.state.position = position;
        o.state.rotation = rotation;
        o.state.scale = scale;
        for t in [Target::Position, Target::Rotation, Target::Scale] {
            o.bindings.remove(t);
        }
        for frame in o.tasks.iter_mut().flat_map(|t| t.frames.iter_mut()) {
            if matches!(
                frame.active,
                Some(Active::Tween {
                    target: Target::Position | Target::Rotation | Target::Scale,
                    ..
                })
            ) {
                frame.active = None;
                frame.idx += 1;
            }
        }
        true
    }

    /// Return one object to exactly the state `spawn` produced: same id, spawn transform,
    /// speed, params and source, local time 0, a fresh task tree, no morph in progress, no
    /// bindings, all accumulated remainders cleared. Fields that change for an observer:
    /// `source` (back to the spawn source), `target` (None), `morph_t` (0), `time`, `params`,
    /// transform, `density`, `energy`, `speed`, `paused`, `finished`. No event is emitted;
    /// the embedding engine must notice the reset itself. Other objects and the runtime's
    /// signals and step counter are untouched. False for an unknown id.
    pub fn restart(&mut self, id: ObjectId) -> bool {
        let Some(i) = self.index(id) else {
            return false;
        };
        let mut o = self.initials[i].clone();
        o.events.clear();
        o.signals_out.clear();
        self.objects[i] = o;
        true
    }

    /// Restart every object (see [`Runtime::restart`]) and reset the runtime's step counter,
    /// pending and visible signals and event queue to what a freshly built runtime with the
    /// same spawns has: the events and signals produced by spawn pre-advance are queued again.
    /// Subsequent steps are bit-identical to a fresh runtime's.
    pub fn restart_all(&mut self) {
        self.step_index = 0;
        self.events.clear();
        self.pending.clear();
        self.visible.clear();
        for (slot, init) in self.objects.iter_mut().zip(&self.initials) {
            let mut o = init.clone();
            self.events.append(&mut o.events);
            self.pending.append(&mut o.signals_out);
            *slot = o;
        }
    }

    /// True when object `id` exists and its current script has identical `params` and `timeline`
    /// to `script` (differing at most in its `point` block), enabling non-destructive hot-reload
    /// of point-only edits without resetting timeline state.
    pub fn timeline_params_eq(&self, id: ObjectId, script: &CompiledScript) -> bool {
        let Some(i) = self.index(id) else {
            return false;
        };
        let cur = &self.objects[i].program.script;
        cur.params == script.params && cur.timeline == script.timeline
    }
}
