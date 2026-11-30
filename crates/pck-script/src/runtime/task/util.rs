//! Helpers of the task state machine: host-query discovery, target access and frame bookkeeping.

use std::sync::Arc;

use crate::ir::{Expr, Stmt, Target};

use super::types::{Active, Answer, Ctx, Task};
use crate::runtime::program::Program;
use crate::runtime::state::{Host, ObjectId, ObjectState};

/// A statement of duration `d` completes when its remaining time is at most the step budget
/// plus `REL_EPS * d`. Durations and steps are `f32` values, so `0.3` and three steps of `0.1`
/// differ by about 2.5e-8 relative; the tolerance (about one `f32` epsilon) makes such exact
/// multiples complete on the expected step.
pub(super) const REL_EPS: f64 = 1e-7;

/// A script duration in seconds (negative values count as zero; non-finite values fail).
pub(super) fn secs(v: [f32; 4]) -> Option<f64> {
    v[0].is_finite().then(|| f64::from(v[0].max(0.0)))
}

/// A progress fraction, converted to `f32` only where it is written to the public state.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn frac32(x: f64) -> f32 {
    x as f32
}

pub(super) fn pos(tasks: &[Task], id: u32) -> Option<usize> {
    tasks.binary_search_by_key(&id, |t| t.id).ok()
}

/// Value of expression slot `k` of statement `idx` in `block`: the folded constant when there
/// is one, otherwise the expression evaluated against the object's params and time.
pub(super) fn value(ctx: &Ctx<'_>, block: u32, idx: usize, k: usize, e: &Expr) -> Option<[f32; 4]> {
    ctx.program
        .fold(block, idx, k)
        .or_else(|| e.eval(&ctx.state.params, ctx.state.time).ok())
}

/// The recorded answer for `asset` (from `from`), if it is valid and was obtained on this step.
pub(super) fn answer_for(t: &Task, asset: &str, from: &str, step: u64) -> Option<(bool, bool)> {
    t.answer
        .as_ref()
        .filter(|a| a.valid && a.step == step && a.asset == asset && a.from == from)
        .map(|a| (a.ready, a.transport))
}

/// Ask the host about every task that waits for an asset or transport and has no answer for
/// this step. An answer of "not ready" is reused without asking while the host's generation
/// is unchanged and tracked (`u64::MAX` means untracked).
pub(in crate::runtime) fn answer_queries(
    program: &Program,
    state: &ObjectState,
    tasks: &mut [Task],
    host: &mut dyn Host,
    object: ObjectId,
    step: u64,
) {
    let mut generation: Option<u64> = None;
    for t in tasks.iter_mut() {
        if t.done {
            continue;
        }
        let Some(f) = t.frames.last() else { continue };
        if !matches!(f.active, Some(Active::Morph(None) | Active::Load)) {
            continue;
        }
        let Some(stmt) = program.block(f.block).and_then(|b| b.get(f.idx)) else {
            continue;
        };
        let (asset, from): (&str, Option<&str>) = match (&f.active, stmt) {
            (
                Some(Active::Morph(None)),
                Stmt::Morph { target, .. } | Stmt::BindMorph { target, .. },
            ) => (target.as_str(), Some(state.source.as_str())),
            (Some(Active::Load), Stmt::Load(a)) => (a.as_str(), None),
            _ => continue,
        };
        let from_key = from.unwrap_or("");
        if let Some(a) = t.answer.as_mut() {
            if a.valid && a.asset == asset && a.from == from_key {
                if a.step == step {
                    continue;
                }
                let g = *generation.get_or_insert_with(|| host.generation());
                if g != u64::MAX && a.generation == g && !(a.ready && a.transport) {
                    a.step = step;
                    continue;
                }
            }
        }
        let g = *generation.get_or_insert_with(|| host.generation());
        let ready = host.asset_ready(object, asset);
        let transport = from.is_none_or(|fr| host.transport_ready(object, fr, asset));
        match t.answer.as_mut() {
            Some(a) => {
                if a.asset != asset {
                    a.asset.clear();
                    a.asset.push_str(asset);
                }
                if a.from != from_key {
                    a.from.clear();
                    a.from.push_str(from_key);
                }
                a.valid = true;
                a.ready = ready;
                a.transport = transport;
                a.generation = g;
                a.step = step;
            }
            None => {
                t.answer = Some(Answer {
                    valid: true,
                    asset: asset.to_string(),
                    from: from_key.to_string(),
                    ready,
                    transport,
                    generation: g,
                    step,
                });
            }
        }
    }
}

pub(super) fn read_target(s: &ObjectState, t: Target) -> [f32; 4] {
    match t {
        Target::Param(i) => s.params.get(usize::from(i)).copied().unwrap_or([0.0; 4]),
        Target::Position => [s.position[0], s.position[1], s.position[2], 0.0],
        Target::Rotation => [s.rotation[0], s.rotation[1], s.rotation[2], 0.0],
        Target::Scale => [s.scale[0], s.scale[1], s.scale[2], 0.0],
        Target::Density => [s.density, 0.0, 0.0, 0.0],
        Target::Energy => [s.energy, 0.0, 0.0, 0.0],
    }
}

pub(in crate::runtime) fn write_target(s: &mut ObjectState, t: Target, v: [f32; 4]) {
    let xyz = [v[0], v[1], v[2]];
    match t {
        Target::Param(i) => {
            if let Some(p) = s.params.get_mut(usize::from(i)) {
                *p = v;
            }
        }
        Target::Position => s.position = xyz,
        Target::Rotation => s.rotation = xyz,
        Target::Scale => s.scale = xyz,
        Target::Density => s.density = v[0],
        Target::Energy => s.energy = v[0],
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn repeat_count(x: f32) -> Option<u32> {
    x.is_finite().then(|| {
        let r = x.round();
        if r >= 1.0 {
            r.min(1.0e9) as u32
        } else {
            0
        }
    })
}

pub(super) fn pop(t: &mut Task) {
    t.frames.pop();
    if let Some(p) = t.frames.last_mut() {
        p.idx += 1;
        p.active = None;
    }
}

pub(super) fn finish(t: &mut Task, budget: f64) {
    t.done = true;
    t.leftover = budget;
}

pub(super) fn fail(t: &mut Task) {
    t.frames.clear();
    finish(t, 0.0);
}

/// Start a task running `block`, reusing a recycled task when one is available.
pub(super) fn new_child(ctx: &mut Ctx<'_>, parent: Option<u32>, block: u32) -> u32 {
    let id = *ctx.next_task;
    *ctx.next_task += 1;
    let mut t = ctx.pool.pop().unwrap_or_default();
    t.reset(id, parent, block);
    ctx.tasks.push(t);
    id
}

/// The interned name of statement `idx` in `block` (`fallback` only for hand-built programs
/// that lack one).
pub(super) fn name_of(ctx: &Ctx<'_>, block: u32, idx: usize, fallback: &str) -> Arc<str> {
    ctx.program
        .name(block, idx)
        .map_or_else(|| Arc::from(fallback), Arc::clone)
}

/// Show `name` as the morph target, reusing the object's spare string.
pub(super) fn set_target(ctx: &mut Ctx<'_>, name: &str) {
    let mut s = std::mem::take(ctx.spare);
    s.clear();
    s.push_str(name);
    ctx.state.target = Some(s);
}

/// Make `target` the source when a morph completes: the target string becomes the source and
/// the old source becomes the spare, so nothing is allocated or cloned.
pub(super) fn promote_target(ctx: &mut Ctx<'_>, target: &str) {
    match ctx.state.target.take() {
        Some(s) if s == target => {
            *ctx.spare = std::mem::replace(&mut ctx.state.source, s);
        }
        _ => {
            ctx.state.source.clear();
            ctx.state.source.push_str(target);
        }
    }
}
