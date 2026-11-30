//! Task state machines: explicit frame stacks that execute a statement list against a time budget.
//!
//! A task that is mid-`wait`, mid-`tween` or mid-`morph` is resumed by [`try_sleep`] with a few
//! arithmetic operations on its innermost frame; the statement list is only walked when a
//! statement starts or ends.
//!
//! All time accounting is `f64`: the object clock, task budgets and leftovers, the time left
//! in a `wait`, and the elapsed time of a `tween` or `morph`. Progress fractions are formed in
//! `f64` and rounded to `f32` only when written to the public state. A `wait`, `tween` or
//! `morph` of duration `d` completes on the first step whose budget reaches its remaining time
//! to within `1e-7 * d` (one `f32` epsilon), so exact multiples of the step complete on the expected step, and
//! the time beyond completion flows into the next statement.

use std::sync::Arc;

use crate::ir::Stmt;

mod types;
mod util;

pub(super) use types::{Active, Answer, Ctx, Frame, Iter, MorphRun, Task};
pub(super) use util::{answer_queries, write_target};

use super::bind::{clamp_t, Bindings, BELOW_ONE};
use super::state::{Event, ObjectState};
use util::{
    answer_for, fail, finish, frac32, name_of, new_child, pop, pos, promote_target, read_target,
    repeat_count, secs, set_target, value, REL_EPS,
};

/// Statements a task may start in one step without consuming time before it is suspended
/// (guards against `loop { }`).
const STATEMENT_GUARD: u32 = 10_000;

/// Advance a task that stays suspended through this whole step without touching its statement
/// list. Returns false when the task has to run the full interpreter. The arithmetic is exactly
/// that of the interpreter's own "still running" branches.
fn try_sleep(
    t: &mut Task,
    state: &mut ObjectState,
    bindings: &mut Bindings,
    visible: &[Arc<str>],
    budget: f64,
) -> bool {
    let Some(fr) = t.frames.last_mut() else {
        return false;
    };
    match &mut fr.active {
        Some(Active::Wait { left, tol }) if *left > budget + *tol => {
            *left -= budget;
            true
        }
        Some(Active::Tween {
            start,
            to,
            elapsed,
            duration,
            target,
            ease,
        }) if *duration - *elapsed > budget + *duration * REL_EPS => {
            if !bindings.values.is_empty() {
                bindings.remove(*target);
            }
            *elapsed += budget;
            let f = ease.apply(frac32(*elapsed / *duration));
            let mut v = [0.0; 4];
            for ((o, s), e) in v.iter_mut().zip(*start).zip(*to) {
                *o = s + (e - s) * f;
            }
            write_target(state, *target, v);
            true
        }
        Some(Active::Morph(Some(run)))
            if run.duration - run.progress > budget + run.duration * REL_EPS =>
        {
            run.progress += budget;
            state.morph_t = run
                .ease
                .apply(frac32(run.progress / run.duration))
                .clamp(0.0, BELOW_ONE);
            true
        }
        Some(Active::Await(true)) if visible.is_empty() => true,
        _ => false,
    }
}

/// Run task `id` with `budget` seconds. The task is moved out of the vector while it runs so
/// that it can create and drive other tasks.
pub(super) fn run_task(ctx: &mut Ctx<'_>, id: u32, budget: f64) {
    let Some(p) = pos(ctx.tasks, id) else { return };
    {
        let t = &mut ctx.tasks[p];
        t.ran = true;
        if try_sleep(t, ctx.state, ctx.bindings, ctx.visible, budget) {
            return;
        }
    }
    let mut t = std::mem::take(&mut ctx.tasks[p]);
    ctx.tasks[p].id = id;
    exec(ctx, &mut t, budget);
    if let Some(q) = pos(ctx.tasks, id) {
        ctx.tasks[q] = t;
    }
}

/// Run the top-level tasks: all of them on the `first` round, only the stalled ones afterwards.
pub(super) fn run_round(ctx: &mut Ctx<'_>, first: bool) {
    let mut i = 0;
    while i < ctx.tasks.len() {
        let t = &mut ctx.tasks[i];
        if t.parent.is_none() && !t.done {
            let id = t.id;
            if first {
                if !t.ran {
                    let dt = ctx.local_dt;
                    run_task(ctx, id, dt);
                }
            } else if let Some(b) = t.stall.take() {
                run_task(ctx, id, b);
            }
        }
        i += 1;
    }
}

#[allow(clippy::too_many_lines)]
fn exec(ctx: &mut Ctx<'_>, t: &mut Task, mut budget: f64) {
    let program = ctx.program;
    loop {
        let Some(fi) = t.frames.len().checked_sub(1) else {
            finish(t, budget);
            return;
        };
        let block_id = t.frames[fi].block;
        let Some(block) = program.block(block_id) else {
            fail(t);
            return;
        };
        let idx = t.frames[fi].idx;
        let Some(stmt) = block.get(idx) else {
            match t.frames[fi].iter {
                Iter::Once | Iter::Repeat(0) => pop(t),
                Iter::Loop | Iter::Repeat(_) => {
                    if t.executed >= STATEMENT_GUARD {
                        return;
                    }
                    t.executed += 1;
                    if let Iter::Repeat(n) = t.frames[fi].iter {
                        t.frames[fi].iter = Iter::Repeat(n - 1);
                    }
                    t.frames[fi].idx = 0;
                }
            }
            continue;
        };
        let active = t.frames[fi].active.take();
        if active.is_none() {
            if t.executed >= STATEMENT_GUARD {
                return;
            }
            t.executed += 1;
        }
        match stmt {
            Stmt::Wait(e) => {
                let (remaining, tol) = match active {
                    Some(Active::Wait { left, tol }) => (left, tol),
                    _ => match value(ctx, block_id, idx, 0, e).and_then(secs) {
                        Some(s) => (s, s * REL_EPS),
                        None => return fail(t),
                    },
                };
                if remaining <= budget + tol {
                    budget = (budget - remaining).max(0.0);
                    t.frames[fi].idx += 1;
                } else {
                    t.frames[fi].active = Some(Active::Wait {
                        left: remaining - budget,
                        tol,
                    });
                    return;
                }
            }
            Stmt::Set { target, value: v } => {
                let Some(v) = value(ctx, block_id, idx, 0, v) else {
                    return fail(t);
                };
                ctx.bindings.remove(*target);
                write_target(ctx.state, *target, v);
                t.frames[fi].idx += 1;
            }
            Stmt::Tween {
                target,
                to,
                duration,
                ease,
            } => {
                ctx.bindings.remove(*target);
                let (start, to, elapsed, duration) = match active {
                    Some(Active::Tween {
                        start,
                        to,
                        elapsed,
                        duration,
                        ..
                    }) => (start, to, elapsed, duration),
                    _ => {
                        let (Some(to), Some(d)) = (
                            value(ctx, block_id, idx, 0, to),
                            value(ctx, block_id, idx, 1, duration).and_then(secs),
                        ) else {
                            return fail(t);
                        };
                        (read_target(ctx.state, *target), to, 0.0, d)
                    }
                };
                let remaining = duration - elapsed;
                if remaining <= budget + duration * REL_EPS {
                    write_target(ctx.state, *target, to);
                    budget = (budget - remaining).max(0.0);
                    t.frames[fi].idx += 1;
                } else {
                    let elapsed = elapsed + budget;
                    let f = ease.apply(frac32(elapsed / duration));
                    let mut v = [0.0; 4];
                    for ((o, s), e) in v.iter_mut().zip(start).zip(to) {
                        *o = s + (e - s) * f;
                    }
                    write_target(ctx.state, *target, v);
                    t.frames[fi].active = Some(Active::Tween {
                        start,
                        to,
                        elapsed,
                        duration,
                        target: *target,
                        ease: *ease,
                    });
                    return;
                }
            }
            Stmt::Morph {
                target,
                duration,
                ease,
            } => {
                let run = match active {
                    Some(Active::Morph(run)) => run,
                    _ => {
                        let nm = name_of(ctx, block_id, idx, target);
                        ctx.events.push(Event::AssetRequested {
                            object: ctx.object,
                            asset: nm,
                        });
                        None
                    }
                };
                let mut run = if let Some(r) = run {
                    r
                } else {
                    match answer_for(t, target, &ctx.state.source, ctx.step) {
                        None => {
                            t.stall = Some(budget);
                            t.frames[fi].active = Some(Active::Morph(None));
                            return;
                        }
                        Some((ready, transport)) if !(ready && transport) => {
                            t.frames[fi].active = Some(Active::Morph(None));
                            return;
                        }
                        Some(_) => {}
                    }
                    ctx.bindings.clear_morph(ctx.state);
                    if ctx.state.target.is_some() {
                        t.frames[fi].active = Some(Active::Morph(None));
                        return;
                    }
                    let Some(dur) = value(ctx, block_id, idx, 0, duration).and_then(secs) else {
                        return fail(t);
                    };
                    let nm = name_of(ctx, block_id, idx, target);
                    ctx.events.push(Event::MorphStarted {
                        object: ctx.object,
                        from: Arc::clone(ctx.source_name),
                        to: nm,
                    });
                    set_target(ctx, target);
                    ctx.state.morph_t = 0.0;
                    MorphRun {
                        progress: 0.0,
                        duration: dur,
                        ease: *ease,
                    }
                };
                let remaining = run.duration - run.progress;
                if remaining <= budget + run.duration * REL_EPS {
                    let nm = name_of(ctx, block_id, idx, target);
                    let from = Arc::clone(ctx.source_name);
                    promote_target(ctx, target);
                    ctx.state.morph_t = 0.0;
                    *ctx.source_name = Arc::clone(&nm);
                    ctx.events.push(Event::MorphCompleted {
                        object: ctx.object,
                        from,
                        to: nm,
                    });
                    budget = (budget - remaining).max(0.0);
                    t.frames[fi].idx += 1;
                } else {
                    run.progress += budget;
                    ctx.state.morph_t = ease
                        .apply(frac32(run.progress / run.duration))
                        .clamp(0.0, BELOW_ONE);
                    t.frames[fi].active = Some(Active::Morph(Some(run)));
                    return;
                }
            }
            Stmt::Load(asset) => {
                if active.is_none() {
                    let nm = name_of(ctx, block_id, idx, asset);
                    ctx.events.push(Event::AssetRequested {
                        object: ctx.object,
                        asset: nm,
                    });
                }
                match answer_for(t, asset, "", ctx.step) {
                    None => {
                        t.stall = Some(budget);
                        t.frames[fi].active = Some(Active::Load);
                        return;
                    }
                    Some((false, _)) => {
                        t.frames[fi].active = Some(Active::Load);
                        return;
                    }
                    Some(_) => t.frames[fi].idx += 1,
                }
            }
            Stmt::Loop(_) => {
                let Some(child) = program.child(block_id, idx, 0) else {
                    return fail(t);
                };
                t.frames[fi].active = Some(Active::Block);
                t.frames.push(Frame {
                    block: child,
                    idx: 0,
                    iter: Iter::Loop,
                    active: None,
                });
            }
            Stmt::Repeat { count, .. } => {
                let Some(n) = value(ctx, block_id, idx, 0, count).and_then(|c| repeat_count(c[0]))
                else {
                    return fail(t);
                };
                if n == 0 {
                    t.frames[fi].idx += 1;
                } else {
                    let Some(child) = program.child(block_id, idx, 0) else {
                        return fail(t);
                    };
                    t.frames[fi].active = Some(Active::Block);
                    t.frames.push(Frame {
                        block: child,
                        idx: 0,
                        iter: Iter::Repeat(n - 1),
                        active: None,
                    });
                }
            }
            Stmt::Par(branches) => {
                let (first, count) = if let Some(Active::Join { first, count }) = active {
                    (first, count)
                } else {
                    let first = *ctx.next_task;
                    for b in 0..branches.len() {
                        let Some(child) = program.child(block_id, idx, b) else {
                            return fail(t);
                        };
                        new_child(ctx, Some(t.id), child);
                    }
                    let count = u32::try_from(branches.len()).unwrap_or(u32::MAX);
                    t.frames[fi].active = Some(Active::Join { first, count });
                    continue;
                };
                let mut all_done = true;
                let mut stalled = false;
                let mut min_left = budget;
                for id in first..first.saturating_add(count) {
                    let Some(p) = pos(ctx.tasks, id) else {
                        continue;
                    };
                    let c = &mut ctx.tasks[p];
                    let (done, ran, stall) = (c.done, c.ran, c.stall.take());
                    let run_budget = if done {
                        None
                    } else if stall.is_some() {
                        stall
                    } else if ran {
                        None
                    } else {
                        Some(budget)
                    };
                    if let Some(b) = run_budget {
                        run_task(ctx, id, b);
                    }
                    if let Some(q) = pos(ctx.tasks, id) {
                        let c = &ctx.tasks[q];
                        if c.done {
                            min_left = min_left.min(c.leftover);
                        } else {
                            all_done = false;
                            stalled |= c.stall.is_some();
                        }
                    }
                }
                if all_done {
                    if let Some(p0) = pos(ctx.tasks, first) {
                        let end = p0
                            .saturating_add(usize::try_from(count).unwrap_or(usize::MAX))
                            .min(ctx.tasks.len());
                        for c in ctx.tasks.drain(p0..end) {
                            ctx.pool.push(c);
                        }
                    }
                    budget = min_left;
                    t.frames[fi].idx += 1;
                } else {
                    if stalled {
                        t.stall = Some(budget);
                    }
                    t.frames[fi].active = Some(Active::Join { first, count });
                    return;
                }
            }
            Stmt::Spawn(_) => {
                let Some(child) = program.child(block_id, idx, 0) else {
                    return fail(t);
                };
                let id = new_child(ctx, None, child);
                t.frames[fi].idx += 1;
                run_task(ctx, id, budget);
            }
            Stmt::Signal(name) => {
                let nm = name_of(ctx, block_id, idx, name);
                ctx.events.push(Event::Signal {
                    object: ctx.object,
                    name: Arc::clone(&nm),
                });
                ctx.signals_out.push(nm);
                t.frames[fi].idx += 1;
            }
            Stmt::Await(name) => {
                let waited = matches!(active, Some(Active::Await(true)));
                match ctx.visible.binary_search_by(|s| (**s).cmp(name.as_str())) {
                    Ok(sig_idx) if !t.has_consumed_signal(ctx.step, sig_idx) => {
                        t.mark_consumed_signal(ctx.step, sig_idx);
                        if waited {
                            budget = ctx.local_dt;
                        }
                        t.frames[fi].idx += 1;
                    }
                    _ => {
                        t.frames[fi].active = Some(Active::Await(true));
                        return;
                    }
                }
            }
            Stmt::Speed(e) => {
                let Some(v) = value(ctx, block_id, idx, 0, e).filter(|v| v[0].is_finite()) else {
                    return fail(t);
                };
                ctx.state.speed = v[0].max(0.0);
                t.frames[fi].idx += 1;
            }
            Stmt::Bind { target, value: v } => {
                let Some(val) = value(ctx, block_id, idx, 0, v) else {
                    return fail(t);
                };
                ctx.bindings.install(*target, v.clone());
                write_target(ctx.state, *target, val);
                t.frames[fi].idx += 1;
            }
            Stmt::BindMorph { target, t: expr } => {
                if active.is_none() {
                    let nm = name_of(ctx, block_id, idx, target);
                    ctx.events.push(Event::AssetRequested {
                        object: ctx.object,
                        asset: nm,
                    });
                }
                match answer_for(t, target, &ctx.state.source, ctx.step) {
                    None => {
                        t.stall = Some(budget);
                        t.frames[fi].active = Some(Active::Morph(None));
                        return;
                    }
                    Some((ready, transport)) if !(ready && transport) => {
                        t.frames[fi].active = Some(Active::Morph(None));
                        return;
                    }
                    Some(_) => {}
                }
                if ctx.state.target.is_some() && ctx.bindings.morph.is_none() {
                    t.frames[fi].active = Some(Active::Morph(None));
                    return;
                }
                let Some(v) = value(ctx, block_id, idx, 0, expr) else {
                    return fail(t);
                };
                let nm = name_of(ctx, block_id, idx, target);
                ctx.events.push(Event::MorphStarted {
                    object: ctx.object,
                    from: Arc::clone(ctx.source_name),
                    to: nm,
                });
                ctx.bindings.morph = Some((target.clone(), expr.clone()));
                ctx.state.target = Some(target.clone());
                ctx.state.morph_t = clamp_t(v[0]);
                t.frames[fi].idx += 1;
            }
        }
    }
}
