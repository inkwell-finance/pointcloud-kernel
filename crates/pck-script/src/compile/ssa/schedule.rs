//! Scheduling, reachability, and k-foldable constant analysis for SSA register allocation.
//!
//! Computes reachability from active roots, identifies scalar constants that `isa::split_constants`
//! can fold into `mulk`/`addk`/`subk`/`rsubk`/`clampk` within the `VM_MAX_STEPS` pre-split budget,
//! and produces a frequency-ordered schedule (`ObjectFrame` -> `Leaf` -> `Sample`) that places
//! delayed constants and sample lane-splats right before their first use.

use pck_core::abi::VM_MAX_STEPS;

use super::{SsaFunc, SsaNode, SsaOp, Stage, ValueId};

/// Entry register of a direct (non-lane-packed) input, or `None`.
pub(super) fn is_direct_input(func: &SsaFunc, id: ValueId) -> Option<u8> {
    match func.node(id)?.op {
        SsaOp::Input(inp) if inp.entry_lane().is_none() => Some(inp.entry_reg()),
        _ => None,
    }
}

/// True when `id` is a splatted scalar constant (`const1`).
pub(super) fn is_scalar_const(func: &SsaFunc, id: ValueId) -> bool {
    matches!(
        func.node(id),
        Some(SsaNode {
            op: SsaOp::Const {
                is_scalar: true,
                ..
            },
            ..
        })
    )
}

/// True when `id` is any compile-time constant (`const1` or `const4`).
pub(super) fn is_any_const(func: &SsaFunc, id: ValueId) -> bool {
    matches!(
        func.node(id),
        Some(SsaNode {
            op: SsaOp::Const { .. },
            ..
        })
    )
}

/// True when `id` can be cheaply rematerialized from immutable entry registers or immediates.
pub(super) fn is_rematerializable(func: &SsaFunc, id: ValueId) -> bool {
    let Some(node) = func.node(id) else {
        return false;
    };
    match node.op {
        SsaOp::Const { .. } => true,
        SsaOp::Input(inp) => inp.entry_lane().is_some(),
        SsaOp::Isa {
            op, args, nargs: 1, ..
        } if op.name == "swizzle" => is_direct_input(func, args[0]).is_some(),
        _ => false,
    }
}

/// Iterative backward reachability from `roots`.
pub(super) fn mark_reachable(func: &SsaFunc, roots: &[ValueId]) -> Vec<bool> {
    let mut live = vec![false; func.nodes.len()];
    let mut work: Vec<ValueId> = Vec::with_capacity(roots.len());
    for &r in roots {
        if let Some(slot) = live.get_mut(r.idx()) {
            if !*slot {
                *slot = true;
                work.push(r);
            }
        }
    }
    while let Some(id) = work.pop() {
        if let Some(SsaNode {
            op: SsaOp::Isa { args, nargs, .. },
            ..
        }) = func.node(id)
        {
            for &a in args.iter().take(usize::from(*nargs)) {
                if let Some(slot) = live.get_mut(a.idx()) {
                    if !*slot {
                        *slot = true;
                        work.push(a);
                    }
                }
            }
        }
    }
    live
}

/// Identifies `(node, arg_idx)` operands to emit as inline `const1` right before their consumer
/// so `isa::split_constants` folds them into `mulk`/`addk`/`subk`/`rsubk`/`clampk`, along with
/// which constant nodes still require a scheduled definition.
pub(super) fn compute_kfold(
    func: &SsaFunc,
    live: &[bool],
    roots: &[ValueId],
    allow_kfold: bool,
) -> (Vec<[bool; 4]>, Vec<bool>) {
    let n = func.nodes.len();
    let mut inline_mask = vec![[false; 4]; n];
    if !allow_kfold {
        let needs_def = (0..n)
            .map(|i| live[i] && is_any_const(func, ValueId(i as u32)))
            .collect();
        return (inline_mask, needs_def);
    }

    let mut cand = vec![[false; 4]; n];
    let mut kfold_uses = vec![0usize; n];
    let mut other_uses = vec![0usize; n];
    for &r in roots {
        if let Some(slot) = other_uses.get_mut(r.idx()) {
            *slot += 1;
        }
    }

    let (mut non_const_ops, mut const_count) = (0usize, 0usize);
    for (i, (&is_live, node)) in live.iter().zip(&func.nodes).enumerate() {
        if !is_live {
            continue;
        }
        match node.op {
            SsaOp::Const { .. } => const_count += 1,
            SsaOp::Input(inp) if inp.entry_lane().is_none() => {}
            SsaOp::Input(_) => non_const_ops += 1,
            SsaOp::Isa {
                op, args, nargs, ..
            } => {
                non_const_ops += 1;
                let cnt = usize::from(nargs).min(4);
                match op.name {
                    "mul" | "add" | "sub" if cnt == 2 => {
                        if is_scalar_const(func, args[0]) && !is_any_const(func, args[1]) {
                            cand[i][0] = true;
                        } else if is_scalar_const(func, args[1]) && !is_any_const(func, args[0]) {
                            cand[i][1] = true;
                        }
                    }
                    "clamp"
                        if cnt == 3
                            && !is_any_const(func, args[0])
                            && is_scalar_const(func, args[1])
                            && is_scalar_const(func, args[2]) =>
                    {
                        cand[i][1] = true;
                        cand[i][2] = true;
                    }
                    _ => {}
                }
                for (k, &a) in args.iter().take(cnt).enumerate() {
                    if cand[i][k] {
                        kfold_uses[a.idx()] += 1;
                    } else {
                        other_uses[a.idx()] += 1;
                    }
                }
            }
        }
    }

    let mut est_steps = non_const_ops + const_count + 6;
    let mut allow_const = vec![false; n];
    for i in 0..n {
        if kfold_uses[i] == 0 {
            continue;
        }
        let extra = if other_uses[i] == 0 {
            kfold_uses[i].saturating_sub(1)
        } else {
            kfold_uses[i]
        };
        if est_steps + extra <= VM_MAX_STEPS as usize {
            allow_const[i] = true;
            est_steps += extra;
        }
    }

    for (i, node) in func.nodes.iter().enumerate() {
        let SsaOp::Isa {
            op, args, nargs, ..
        } = node.op
        else {
            continue;
        };
        if op.name == "clamp" && cand[i][1] && cand[i][2] {
            if allow_const[args[1].idx()] && allow_const[args[2].idx()] {
                inline_mask[i][1] = true;
                inline_mask[i][2] = true;
            }
        } else {
            for (k, &a) in args.iter().take(usize::from(nargs).min(4)).enumerate() {
                if cand[i][k] && allow_const[a.idx()] {
                    inline_mask[i][k] = true;
                }
            }
        }
    }

    let mut needs_def = vec![false; n];
    for &r in roots {
        if is_any_const(func, r) {
            needs_def[r.idx()] = true;
        }
    }
    for (i, (&is_live, node)) in live.iter().zip(&func.nodes).enumerate() {
        if !is_live {
            continue;
        }
        if let SsaOp::Isa { args, nargs, .. } = node.op {
            for (k, &a) in args.iter().take(usize::from(nargs).min(4)).enumerate() {
                if !inline_mask[i][k] && is_any_const(func, a) {
                    needs_def[a.idx()] = true;
                }
            }
        }
    }
    (inline_mask, needs_def)
}

/// Builds a frequency-ordered schedule (`ObjectFrame` -> `Leaf` -> `Sample`) inserting delayed
/// constants and sample lane-splats immediately before their first consumer.
pub(super) fn build_schedule(
    func: &SsaFunc,
    live: &[bool],
    inline_mask: &[[bool; 4]],
    needs_const_def: &[bool],
) -> Vec<ValueId> {
    let mut core = Vec::with_capacity(func.nodes.len());
    let mut delayed = Vec::new();
    for (i, (&is_live, node)) in live.iter().zip(&func.nodes).enumerate() {
        if !is_live {
            continue;
        }
        let id = ValueId(i as u32);
        if is_direct_input(func, id).is_some() {
            continue;
        }
        match node.op {
            SsaOp::Const { .. } => {
                if needs_const_def[i] {
                    delayed.push(id);
                }
            }
            SsaOp::Input(inp) if inp.entry_lane().is_some() && node.stage == Stage::Sample => {
                delayed.push(id);
            }
            SsaOp::Input(_) | SsaOp::Isa { .. } => core.push(id),
        }
    }

    let mut before: Vec<Vec<ValueId>> = vec![Vec::new(); core.len()];
    let mut tail = Vec::new();
    for d in delayed {
        let first_consumer = core.iter().position(|&u| {
            let Some(SsaNode {
                op: SsaOp::Isa { args, nargs, .. },
                ..
            }) = func.node(u)
            else {
                return false;
            };
            args.iter()
                .take(usize::from(*nargs).min(4))
                .enumerate()
                .any(|(k, &a)| a == d && !inline_mask[u.idx()][k])
        });
        match first_consumer {
            Some(pos) => before[pos].push(d),
            None => tail.push(d),
        }
    }

    let mut sched = Vec::with_capacity(core.len() + tail.len() + 8);
    for (pos, u) in core.into_iter().enumerate() {
        sched.extend_from_slice(&before[pos]);
        sched.push(u);
    }
    sched.extend_from_slice(&tail);
    sched
}

/// Position of the next non-inlined use of `target` in `sched` strictly after `cur_pos`.
pub(super) fn next_use_pos(
    func: &SsaFunc,
    sched: &[ValueId],
    inline_mask: &[[bool; 4]],
    target: ValueId,
    cur_pos: usize,
) -> usize {
    for (pos, &u) in sched.iter().enumerate().skip(cur_pos + 1) {
        if let Some(SsaNode {
            op: SsaOp::Isa { args, nargs, .. },
            ..
        }) = func.node(u)
        {
            if args
                .iter()
                .take(usize::from(*nargs).min(4))
                .enumerate()
                .any(|(k, &a)| a == target && !inline_mask[u.idx()][k])
            {
                return pos;
            }
        }
    }
    sched.len()
}
