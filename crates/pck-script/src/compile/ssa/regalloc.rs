//! Linear-scan register allocator (`r16..r31`), cheap rematerialization, and ISA emission
//! for optimized [`SsaFunc`] programs.
//!
//! Entry registers `r0..r15` are never written until the point epilogue. Scratch registers are
//! freed immediately at each value's exact `last_use`; when live pressure exceeds 16, cheap
//! constants and single-input entry swizzles are evicted and rematerialized on demand.

use pck_core::abi::VM_MAX_STEPS;
use pck_core::isa::{self, OpInfo};

use super::schedule::{
    build_schedule, compute_kfold, is_any_const, is_direct_input, is_rematerializable,
    mark_reachable, next_use_pos,
};
use super::{op_by_name, InputId, PointOutputs, SsaFunc, SsaNode, SsaOp, ValueId};
use crate::error::ScriptError;
use crate::ir::Expr;

/// First scratch register (`r16..r31`).
const FIRST_TEMP: u8 = 16;
/// Number of scratch registers.
const N_TEMPS: usize = 16;
/// Worst-case word length of a `VM_MAX_STEPS`-instruction program (6 words/op).
const MAX_CODE_WORDS: usize = VM_MAX_STEPS as usize * 6;

#[derive(Clone, Copy)]
struct RawInstr {
    op: &'static OpInfo,
    dst: u8,
    regs: [u8; 4],
    imm: [u32; 4],
}

impl RawInstr {
    fn reads(&self, reg: u8) -> bool {
        self.regs[..usize::from(self.op.operands)].contains(&reg)
    }
}

/// Allocates registers and emits a point program, splitting constants into the pool ONCE and
/// returning `(shape_code, pool, shape_hash)`.
pub(in crate::compile) fn emit_point(
    func: &SsaFunc,
    outs: &PointOutputs,
) -> Result<(Vec<u32>, Vec<u32>, u64), ScriptError> {
    let pos_id = (!is_identity_input(func, outs.pos, InputId::APos)).then_some(outs.pos);
    let size_id = (!is_identity_input(func, outs.size, InputId::Size)).then_some(outs.size);
    let norm_id = (!is_identity_input(func, outs.normal, InputId::ANormal)).then_some(outs.normal);
    let color_id = (!is_identity_input(func, outs.color, InputId::AColor)).then_some(outs.color);
    let alpha_id = (!is_identity_input(func, outs.alpha, InputId::AAlpha)).then_some(outs.alpha);

    let mut roots = Vec::with_capacity(5);
    for id in [pos_id, size_id, norm_id, color_id, alpha_id]
        .into_iter()
        .flatten()
    {
        if !roots.contains(&id) {
            roots.push(id);
        }
    }

    let mut alloc = Allocator::run(func, &roots, true)?;
    emit_point_epilogue(
        &mut alloc,
        func,
        [pos_id, size_id, norm_id, color_id, alpha_id],
        outs.normal_preserve_w,
    )?;
    coalesce_epilogue_movs(&mut alloc.steps);

    let raw = encode_steps(&alloc.steps)?;
    let (code, pool) = isa::split_constants(&raw)?;
    isa::validate_program(&code)?;
    let shape_hash = fnv1a_shape_hash(&code);
    Ok((code, pool, shape_hash))
}

/// Allocates registers and emits a host timeline/param expression with plain constants (no pool).
pub(in crate::compile) fn emit_host(func: &SsaFunc, root: ValueId) -> Result<Expr, ScriptError> {
    let mut alloc = Allocator::run(func, &[root], false)?;
    let reg = alloc.ensure_resident(func, root, &[false; N_TEMPS])?;
    let result = if reg < FIRST_TEMP {
        // Keep bare parameter/env reads visible in `code` so `is_constant` sees the reg read.
        let mov = op_by_name("mov")?;
        alloc.push_raw(mov, FIRST_TEMP, [reg, 0, 0, 0], [0; 4])?;
        FIRST_TEMP
    } else {
        reg
    };
    let code = encode_steps(&alloc.steps)?;
    isa::validate_program(&code)?;
    Ok(Expr { code, result })
}

fn is_identity_input(func: &SsaFunc, id: ValueId, expected: InputId) -> bool {
    matches!(func.node(id), Some(SsaNode { op: SsaOp::Input(inp), .. }) if *inp == expected)
}

fn slot_reg(slot: usize) -> Result<u8, ScriptError> {
    let s = u8::try_from(slot).map_err(|_| ScriptError::Limit("register index".to_string()))?;
    Ok(FIRST_TEMP + s)
}

struct Allocator {
    loc: Vec<Option<u8>>,
    owner: [Option<ValueId>; N_TEMPS],
    steps: Vec<RawInstr>,
}

impl Allocator {
    fn run(func: &SsaFunc, roots: &[ValueId], allow_kfold: bool) -> Result<Self, ScriptError> {
        let live = mark_reachable(func, roots);
        let (inline_mask, needs_const_def) = compute_kfold(func, &live, roots, allow_kfold);
        let sched = build_schedule(func, &live, &inline_mask, &needs_const_def);

        let n = func.nodes.len();
        let m = sched.len();
        let mut last_use: Vec<Option<usize>> = vec![None; n];
        for (p, &id) in sched.iter().enumerate() {
            if let Some(SsaNode {
                op: SsaOp::Isa { args, nargs, .. },
                ..
            }) = func.node(id)
            {
                for (k, &a) in args.iter().take(usize::from(*nargs).min(4)).enumerate() {
                    if !inline_mask[id.idx()][k] {
                        last_use[a.idx()] = Some(p);
                    }
                }
            }
        }
        for &r in roots {
            last_use[r.idx()] = Some(m);
        }

        let mut loc = vec![None; n];
        for (i, slot) in loc.iter_mut().enumerate() {
            if let Some(reg) = is_direct_input(func, ValueId(i as u32)) {
                *slot = Some(reg);
            }
        }

        let mut alloc = Self {
            loc,
            owner: [None; N_TEMPS],
            steps: Vec::with_capacity(m + 8),
        };
        let const1 = op_by_name("const1")?;

        for (p, &id) in sched.iter().enumerate() {
            let Some(node) = func.node(id) else {
                continue;
            };
            match node.op {
                SsaOp::Const { .. } | SsaOp::Input(_) => {
                    let dst =
                        alloc.alloc_scratch(func, &sched, &inline_mask, p, &[false; N_TEMPS])?;
                    alloc.emit_remat(func, id, dst)?;
                    alloc.assign(id, dst);
                }
                SsaOp::Isa {
                    op,
                    args,
                    nargs,
                    imm,
                } => {
                    let cnt = usize::from(nargs).min(4);
                    let mut pinned = [false; N_TEMPS];
                    for (k, &a) in args.iter().take(cnt).enumerate() {
                        if !inline_mask[id.idx()][k] {
                            if let Some(slot) =
                                alloc.loc[a.idx()].and_then(|r| r.checked_sub(FIRST_TEMP))
                            {
                                pinned[usize::from(slot)] = true;
                            }
                        }
                    }

                    let mut arg_regs = [0u8; 4];
                    let mut inline_temps: [Option<u8>; 4] = [None; 4];
                    for (k, &a) in args.iter().take(cnt).enumerate() {
                        if inline_mask[id.idx()][k] {
                            let tmp =
                                alloc.alloc_scratch(func, &sched, &inline_mask, p, &pinned)?;
                            pinned[usize::from(tmp - FIRST_TEMP)] = true;
                            let bits = match func.node(a) {
                                Some(SsaNode {
                                    op: SsaOp::Const { val, .. },
                                    ..
                                }) => val[0].to_bits(),
                                _ => 0,
                            };
                            alloc.push_raw(const1, tmp, [0; 4], [bits, 0, 0, 0])?;
                            inline_temps[k] = Some(tmp);
                            arg_regs[k] = tmp;
                        } else if let Some(r) = alloc.loc[a.idx()] {
                            arg_regs[k] = r;
                        } else {
                            let tmp =
                                alloc.alloc_scratch(func, &sched, &inline_mask, p, &pinned)?;
                            pinned[usize::from(tmp - FIRST_TEMP)] = true;
                            alloc.emit_remat(func, a, tmp)?;
                            alloc.assign(a, tmp);
                            arg_regs[k] = tmp;
                        }
                    }

                    for tmp in inline_temps.into_iter().flatten() {
                        let slot = usize::from(tmp - FIRST_TEMP);
                        alloc.owner[slot] = None;
                        pinned[slot] = false;
                    }
                    for (k, &a) in args.iter().take(cnt).enumerate() {
                        if inline_temps[k].is_none() && last_use[a.idx()] == Some(p) {
                            if let Some(slot) =
                                alloc.loc[a.idx()].and_then(|r| r.checked_sub(FIRST_TEMP))
                            {
                                alloc.loc[a.idx()] = None;
                                alloc.owner[usize::from(slot)] = None;
                                pinned[usize::from(slot)] = false;
                            }
                        }
                    }

                    let dst = alloc.alloc_scratch(func, &sched, &inline_mask, p, &pinned)?;
                    let imm_arr = if op.imm_words > 0 {
                        [imm, 0, 0, 0]
                    } else {
                        [0; 4]
                    };
                    alloc.push_raw(op, dst, arg_regs, imm_arr)?;
                    alloc.assign(id, dst);
                }
            }
        }
        Ok(alloc)
    }

    fn assign(&mut self, id: ValueId, reg: u8) {
        self.loc[id.idx()] = Some(reg);
        if let Some(slot) = reg.checked_sub(FIRST_TEMP) {
            self.owner[usize::from(slot)] = Some(id);
        }
    }

    fn push_raw(
        &mut self,
        op: &'static OpInfo,
        dst: u8,
        regs: [u8; 4],
        imm: [u32; 4],
    ) -> Result<(), ScriptError> {
        if self.steps.len() >= VM_MAX_STEPS as usize {
            return Err(ScriptError::Limit(format!(
                "program exceeds {VM_MAX_STEPS} instructions"
            )));
        }
        self.steps.push(RawInstr { op, dst, regs, imm });
        Ok(())
    }

    fn alloc_scratch(
        &mut self,
        func: &SsaFunc,
        sched: &[ValueId],
        inline_mask: &[[bool; 4]],
        cur_pos: usize,
        pinned: &[bool; N_TEMPS],
    ) -> Result<u8, ScriptError> {
        if let Some(slot) = self
            .owner
            .iter()
            .enumerate()
            .position(|(s, o)| !pinned[s] && o.is_none())
        {
            return slot_reg(slot);
        }
        let mut best: Option<(usize, usize, bool)> = None;
        for (slot, &occ) in self.owner.iter().enumerate() {
            let Some(victim) = occ.filter(|_| !pinned[slot]) else {
                continue;
            };
            if !is_rematerializable(func, victim) {
                continue;
            }
            let dist = next_use_pos(func, sched, inline_mask, victim, cur_pos);
            let pref = is_any_const(func, victim);
            if best.is_none_or(|(_, bd, bp)| (dist, pref) > (bd, bp)) {
                best = Some((slot, dist, pref));
            }
        }
        let Some((slot, _, _)) = best else {
            return Err(ScriptError::Limit(
                "out of scratch registers (r16..r31)".to_string(),
            ));
        };
        if let Some(victim) = self.owner[slot].take() {
            self.loc[victim.idx()] = None;
        }
        slot_reg(slot)
    }

    fn alloc_epilogue_scratch(&mut self, pinned: &[bool; N_TEMPS]) -> Result<u8, ScriptError> {
        let slot = self
            .owner
            .iter()
            .enumerate()
            .position(|(s, o)| !pinned[s] && o.is_none())
            .or_else(|| pinned.iter().position(|&p| !p))
            .ok_or_else(|| ScriptError::Limit("out of scratch registers (r16..r31)".to_string()))?;
        if let Some(old) = self.owner[slot].take() {
            self.loc[old.idx()] = None;
        }
        slot_reg(slot)
    }

    fn ensure_resident(
        &mut self,
        func: &SsaFunc,
        id: ValueId,
        pinned: &[bool; N_TEMPS],
    ) -> Result<u8, ScriptError> {
        if let Some(r) = self.loc[id.idx()] {
            return Ok(r);
        }
        let dst = self.alloc_epilogue_scratch(pinned)?;
        self.emit_remat(func, id, dst)?;
        self.assign(id, dst);
        Ok(dst)
    }

    fn emit_remat(&mut self, func: &SsaFunc, id: ValueId, dst: u8) -> Result<(), ScriptError> {
        let Some(node) = func.node(id) else {
            return Ok(());
        };
        match node.op {
            SsaOp::Const {
                val,
                is_scalar: true,
            } => self.push_raw(
                op_by_name("const1")?,
                dst,
                [0; 4],
                [val[0].to_bits(), 0, 0, 0],
            ),
            SsaOp::Const {
                val,
                is_scalar: false,
            } => {
                let imm = [
                    val[0].to_bits(),
                    val[1].to_bits(),
                    val[2].to_bits(),
                    val[3].to_bits(),
                ];
                self.push_raw(op_by_name("const4")?, dst, [0; 4], imm)
            }
            SsaOp::Input(inp) => {
                let lane = u32::from(inp.entry_lane().unwrap_or(0));
                self.push_raw(
                    op_by_name("swizzle")?,
                    dst,
                    [inp.entry_reg(), 0, 0, 0],
                    [lane * 0x55, 0, 0, 0],
                )
            }
            SsaOp::Isa { op, args, imm, .. } => {
                let src = is_direct_input(func, args[0]).unwrap_or(0);
                self.push_raw(op, dst, [src, 0, 0, 0], [imm, 0, 0, 0])
            }
        }
    }
}

fn emit_point_epilogue(
    alloc: &mut Allocator,
    func: &SsaFunc,
    outs: [Option<ValueId>; 5],
    normal_preserve_w: bool,
) -> Result<(), ScriptError> {
    let mut pinned = [false; N_TEMPS];
    for id in outs.into_iter().flatten() {
        if let Some(slot) = alloc.loc[id.idx()].and_then(|r| r.checked_sub(FIRST_TEMP)) {
            pinned[usize::from(slot)] = true;
        }
    }

    let mut regs: [Option<u8>; 5] = [None; 5];
    for (slot, opt_id) in regs.iter_mut().zip(outs) {
        if let Some(id) = opt_id {
            let r = alloc.ensure_resident(func, id, &pinned)?;
            if let Some(s) = r.checked_sub(FIRST_TEMP) {
                pinned[usize::from(s)] = true;
            }
            *slot = Some(r);
        }
    }

    let mov = op_by_name("mov")?;
    let xyz_w = op_by_name("xyz_w")?;
    let mut copied: [Option<u8>; 3] = [None; 3];
    for r_opt in &mut regs {
        let Some(r) = (*r_opt).filter(|&r| r <= 2) else {
            continue;
        };
        let dst = match copied[usize::from(r)] {
            Some(c) => c,
            None => {
                let s = alloc.alloc_epilogue_scratch(&pinned)?;
                pinned[usize::from(s - FIRST_TEMP)] = true;
                alloc.push_raw(mov, s, [r, 0, 0, 0], [0; 4])?;
                copied[usize::from(r)] = Some(s);
                s
            }
        };
        *r_opt = Some(dst);
    }

    let [pos_r, size_r, norm_r, color_r, alpha_r] = regs;
    if let Some(nr) = norm_r {
        if normal_preserve_w {
            alloc.push_raw(xyz_w, 1, [nr, 1, 0, 0], [0; 4])?;
        } else {
            alloc.push_raw(mov, 1, [nr, 0, 0, 0], [0; 4])?;
        }
    }
    for (home, xyz, w) in [(0u8, pos_r, size_r), (2u8, color_r, alpha_r)] {
        match (xyz, w) {
            (Some(a), Some(b)) if a == b => alloc.push_raw(mov, home, [a, 0, 0, 0], [0; 4])?,
            (None, None) => {}
            _ => alloc.push_raw(
                xyz_w,
                home,
                [xyz.unwrap_or(home), w.unwrap_or(home), 0, 0],
                [0; 4],
            )?,
        }
    }
    Ok(())
}

/// Folds `op s, ...; ...; mov r_home, s` into `op r_home, ...` when neither `s` nor `r_home`
/// is referenced between the producer and the end of the program.
fn coalesce_epilogue_movs(steps: &mut Vec<RawInstr>) {
    let mut m = steps.len();
    while m > 0 {
        m -= 1;
        let ins = steps[m];
        if ins.op.name != "mov" || ins.dst >= 3 || ins.regs[0] < FIRST_TEMP {
            continue;
        }
        let (home, src) = (ins.dst, ins.regs[0]);
        if steps[m + 1..].iter().any(|s| s.reads(src) || s.reads(home)) {
            continue;
        }
        let Some(k) = (0..m).rev().find(|&j| steps[j].dst == src) else {
            continue;
        };
        let blocked = steps[k + 1..m]
            .iter()
            .any(|s| s.reads(src) || s.dst == src || s.reads(home) || s.dst == home);
        if !blocked {
            steps[k].dst = home;
            steps.remove(m);
        }
    }
}

fn encode_steps(steps: &[RawInstr]) -> Result<Vec<u32>, ScriptError> {
    if steps.len() > VM_MAX_STEPS as usize {
        return Err(ScriptError::Limit(format!(
            "program exceeds {VM_MAX_STEPS} instructions"
        )));
    }
    let mut out = Vec::with_capacity(steps.len() * 2);
    for ins in steps {
        let words = 1 + usize::from(ins.op.operands >= 3) + usize::from(ins.op.imm_words);
        if out.len() + words > MAX_CODE_WORDS {
            return Err(ScriptError::Limit(format!(
                "program exceeds {VM_MAX_STEPS} instructions"
            )));
        }
        let nregs = usize::from(ins.op.operands);
        let nimm = usize::from(ins.op.imm_words);
        isa::encode(
            ins.op,
            ins.dst,
            &ins.regs[..nregs],
            &ins.imm[..nimm],
            &mut out,
        );
    }
    Ok(out)
}

/// FNV-1a 64 hash over the little-endian bytes of a split shape program (identical to
/// `pck_core::isa::shape_hash` without running `split_constants` a second time).
fn fnv1a_shape_hash(shape_words: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in shape_words.iter().flat_map(|w| w.to_le_bytes()) {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
