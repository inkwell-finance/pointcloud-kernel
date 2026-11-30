//! Bit-exact SSA optimization passes: constant folding, algebraic & strength reduction,
//! GVN/CSE, dead-code elimination, and frequency-ordered topological compaction.
//!
//! Every rewrite preserves IEEE-754 bit-identity against CPU `isa::exec` and `StrictDeterministic`
//! (no FP reassociation, no dropping `x + 0.0` or `x * 0.0` or `mix(a, b, 0.0)`).

use std::collections::HashMap;

use pck_core::isa::OpInfo;

use super::{op_by_name, InputId, SsaFunc, SsaNode, SsaOp, Stage, ValueId};
use crate::error::ScriptError;
use crate::ir::Ty;

/// Identity swizzle mask `[0, 1, 2, 3]` (`0b11_10_01_00`).
const IDENTITY_SWIZZLE: u32 = 0b11_10_01_00;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GvnKey {
    Const {
        bits: [u32; 4],
        is_scalar: bool,
    },
    Input(InputId),
    Isa {
        opcode: u8,
        args: [ValueId; 4],
        nargs: u8,
        imm: u32,
    },
}

/// Runs constant folding, bit-exact algebraic/strength reduction, GVN/CSE, DCE, and
/// frequency-ordered compaction on `func`, updating `roots` in place.
pub(in crate::compile) fn optimize(
    func: &mut SsaFunc,
    roots: &mut [ValueId],
) -> Result<(), ScriptError> {
    let mut folder = Folder {
        out: SsaFunc {
            nodes: Vec::with_capacity(func.nodes.len()),
            raw_ops: func.raw_ops,
        },
        gvn: HashMap::with_capacity(func.nodes.len()),
    };
    let mut remap: Vec<ValueId> = Vec::with_capacity(func.nodes.len());

    for node in &func.nodes {
        let mapped = match node.op {
            SsaOp::Const { val, is_scalar } => folder.intern_const(val, is_scalar, node.ty)?,
            SsaOp::Input(id) => folder.intern_input(id, node.ty)?,
            SsaOp::Isa {
                op,
                args,
                nargs,
                imm,
            } => {
                let mut rargs = [ValueId(0); 4];
                for k in 0..usize::from(nargs).min(4) {
                    rargs[k] = remap.get(args[k].idx()).copied().unwrap_or(args[k]);
                }
                folder.intern_isa(op, rargs, nargs, imm, node.ty)?
            }
        };
        remap.push(mapped);
    }

    for r in roots.iter_mut() {
        if let Some(&m) = remap.get(r.idx()) {
            *r = m;
        }
    }
    *func = dce_and_order(&folder.out, roots)?;
    Ok(())
}

struct Folder {
    out: SsaFunc,
    gvn: HashMap<GvnKey, ValueId>,
}

impl Folder {
    fn intern_const(
        &mut self,
        val: [f32; 4],
        is_scalar: bool,
        ty: Ty,
    ) -> Result<ValueId, ScriptError> {
        let key = GvnKey::Const {
            bits: bits_of(val),
            is_scalar,
        };
        if let Some(&id) = self.gvn.get(&key) {
            return Ok(id);
        }
        let id = self.out.push_const(val, is_scalar, ty)?;
        self.gvn.insert(key, id);
        Ok(id)
    }

    fn intern_input(&mut self, input: InputId, ty: Ty) -> Result<ValueId, ScriptError> {
        let key = GvnKey::Input(input);
        if let Some(&id) = self.gvn.get(&key) {
            return Ok(id);
        }
        let id = self.out.push_input(input, ty)?;
        self.gvn.insert(key, id);
        Ok(id)
    }

    fn unary(
        &mut self,
        op: &'static OpInfo,
        a: ValueId,
        imm: u32,
        ty: Ty,
    ) -> Result<ValueId, ScriptError> {
        self.intern_isa(op, [a, ValueId(0), ValueId(0), ValueId(0)], 1, imm, ty)
    }

    fn binary(
        &mut self,
        op: &'static OpInfo,
        a: ValueId,
        b: ValueId,
        ty: Ty,
    ) -> Result<ValueId, ScriptError> {
        self.intern_isa(op, [a, b, ValueId(0), ValueId(0)], 2, 0, ty)
    }

    fn const_val(&self, id: ValueId) -> Option<([f32; 4], bool)> {
        match self.out.node(id)?.op {
            SsaOp::Const { val, is_scalar } => Some((val, is_scalar)),
            _ => None,
        }
    }

    fn is_splatted(&self, id: ValueId) -> bool {
        let Some(node) = self.out.node(id) else {
            return false;
        };
        if node.ty == Ty::Scalar {
            return true;
        }
        match node.op {
            SsaOp::Const { is_scalar, .. } => is_scalar,
            SsaOp::Isa { op, imm, .. } if op.name == "swizzle" => {
                let l0 = imm & 3;
                ((imm >> 2) & 3) == l0 && ((imm >> 4) & 3) == l0 && ((imm >> 6) & 3) == l0
            }
            _ => false,
        }
    }

    fn lane0_source(&self, id: ValueId) -> (ValueId, u8) {
        if let Some(SsaNode {
            op:
                SsaOp::Isa {
                    op,
                    args,
                    nargs: 1,
                    imm,
                },
            ..
        }) = self.out.node(id)
        {
            if op.name == "swizzle" {
                return (args[0], (imm & 3) as u8);
            }
        }
        (id, 0)
    }

    fn match_packed_input(&self, base: ValueId, id: ValueId) -> Option<u8> {
        let SsaOp::Input(base_inp) = self.out.node(base)?.op else {
            return None;
        };
        let SsaOp::Input(id_inp) = self.out.node(id)?.op else {
            return None;
        };
        let (parent, lane) = id_inp.full_parent()?;
        (parent == base_inp).then_some(lane)
    }

    fn simplify_combine(
        &mut self,
        args: [ValueId; 4],
        ty: Ty,
    ) -> Result<Option<ValueId>, ScriptError> {
        let s0 = self.lane0_source(args[0]);
        let base = s0.0;
        let mut lanes = [s0.1, 0, 0, 0];
        let mut all_same = true;
        for k in 1..4 {
            let sk = self.lane0_source(args[k]);
            if sk.0 == base {
                lanes[k] = sk.1;
            } else if let Some(lane) = self.match_packed_input(base, args[k]) {
                lanes[k] = lane;
            } else {
                all_same = false;
                break;
            }
        }
        if all_same {
            if lanes == [0, 1, 2, 3] {
                return Ok(Some(base));
            }
            return Ok(Some(self.unary(
                op_by_name("swizzle")?,
                base,
                pack_mask(lanes),
                ty,
            )?));
        }

        // `combine(v.x, v.y, v.z, d)` -> `xyz_w(v, d_w)` when `d.x` is available in lane `w`.
        let (s1, s2) = (self.lane0_source(args[1]), self.lane0_source(args[2]));
        if s0 == (base, 0) && s1 == (base, 1) && s2 == (base, 2) {
            let d = args[3];
            let d_w = match self.out.node(d).map(|n| n.op) {
                Some(SsaOp::Isa {
                    op,
                    args: sw,
                    nargs: 1,
                    imm,
                }) if op.name == "swizzle" && (imm & 3) == 3 => Some(sw[0]),
                Some(SsaOp::Input(inp)) => match inp.full_parent() {
                    Some((parent, 3)) => Some(self.intern_input(parent, parent.default_ty())?),
                    _ => self.is_splatted(d).then_some(d),
                },
                _ => self.is_splatted(d).then_some(d),
            };
            if let Some(w_src) = d_w {
                return Ok(Some(self.binary(op_by_name("xyz_w")?, base, w_src, ty)?));
            }
        }
        Ok(None)
    }

    fn intern_isa(
        &mut self,
        op: &'static OpInfo,
        mut args: [ValueId; 4],
        nargs: u8,
        imm: u32,
        ty: Ty,
    ) -> Result<ValueId, ScriptError> {
        let n = usize::from(nargs).min(4);
        let norm_imm = if op.imm_words > 0 { imm } else { 0 };

        // 1. Constant folding via `(op.cpu)`.
        if n > 0 && args[..n].iter().all(|&a| self.const_val(a).is_some()) {
            let mut cpu_args = [[0.0f32; 4]; 4];
            for k in 0..n {
                if let Some((v, _)) = self.const_val(args[k]) {
                    cpu_args[k] = v;
                }
            }
            let imm_slice: &[u32] = if op.imm_words > 0 { &[norm_imm] } else { &[] };
            let res = (op.cpu)(&cpu_args, imm_slice);
            return self.intern_const(res, all_lanes_equal(res), ty);
        }

        // 2. Bit-exact algebraic & strength-reduction rules.
        match op.name {
            "mov" => return Ok(args[0]),
            "swizzle" => {
                if norm_imm == IDENTITY_SWIZZLE || self.is_splatted(args[0]) {
                    return Ok(args[0]);
                }
                if let Some(SsaOp::Isa {
                    op: iop,
                    args: ia,
                    nargs: 1,
                    imm: iimm,
                }) = self.out.node(args[0]).map(|nd| nd.op)
                {
                    if iop.name == "swizzle" {
                        return self.unary(op, ia[0], compose_swizzle(iimm, norm_imm), ty);
                    }
                }
            }
            "combine" if n == 4 => {
                if let Some(id) = self.simplify_combine(args, ty)? {
                    return Ok(id);
                }
            }
            "xyz_w" | "min" | "max" if args[0] == args[1] => return Ok(args[0]),
            "neg" => {
                if let Some(SsaOp::Isa {
                    op: iop, args: ia, ..
                }) = self.out.node(args[0]).map(|nd| nd.op)
                {
                    if iop.name == "neg" {
                        return Ok(ia[0]);
                    }
                }
            }
            "abs" => {
                if let Some(SsaOp::Isa {
                    op: iop, args: ia, ..
                }) = self.out.node(args[0]).map(|nd| nd.op)
                {
                    if iop.name == "abs" {
                        return Ok(args[0]);
                    }
                    if iop.name == "neg" {
                        return self.unary(op, ia[0], 0, ty);
                    }
                }
            }
            "div" => {
                if let Some((c, is_scalar)) = self.const_val(args[1]) {
                    if let (Some(r0), Some(r1), Some(r2), Some(r3)) = (
                        exact_pow2_recip(c[0]),
                        exact_pow2_recip(c[1]),
                        exact_pow2_recip(c[2]),
                        exact_pow2_recip(c[3]),
                    ) {
                        let rty = if is_scalar { Ty::Scalar } else { Ty::Vec4 };
                        let recip = self.intern_const([r0, r1, r2, r3], is_scalar, rty)?;
                        return self.binary(op_by_name("mul")?, args[0], recip, ty);
                    }
                }
            }
            "pow" => {
                if let Some((c, _)) = self.const_val(args[1]) {
                    let two = 2.0f32.to_bits();
                    if c.iter().all(|v| v.to_bits() == two) {
                        let ax = self.unary(op_by_name("abs")?, args[0], 0, ty)?;
                        let eps = self.intern_const([1e-30; 4], true, Ty::Scalar)?;
                        let y = self.binary(op_by_name("max")?, ax, eps, ty)?;
                        return self.binary(op_by_name("mul")?, y, y, ty);
                    }
                }
            }
            "mix" => {
                if let Some((c, _)) = self.const_val(args[2]) {
                    if c.iter().all(|v| v.to_bits() == 1.0f32.to_bits()) {
                        return Ok(args[1]);
                    }
                }
            }
            "select" => {
                if args[0] == args[1] {
                    return Ok(args[0]);
                }
                if let Some((c, _)) = self.const_val(args[2]) {
                    if c.iter().all(|&v| v > 0.5) {
                        return Ok(args[0]);
                    }
                    if c.iter().all(|&v| v <= 0.5 || v.is_nan()) {
                        return Ok(args[1]);
                    }
                }
            }
            _ => {}
        }

        // 3. GVN / CSE deduplication (with commutative operand canonicalization).
        for slot in args.iter_mut().skip(n) {
            *slot = ValueId(0);
        }
        if n == 2 && is_commutative(op.name) && args[0] > args[1] {
            args.swap(0, 1);
        }
        let key = GvnKey::Isa {
            opcode: op.code,
            args,
            nargs,
            imm: norm_imm,
        };
        if let Some(&existing) = self.gvn.get(&key) {
            return Ok(existing);
        }
        let id = self.out.push_isa_unchecked(op, &args[..n], norm_imm, ty)?;
        self.gvn.insert(key, id);
        Ok(id)
    }
}

fn bits_of(v: [f32; 4]) -> [u32; 4] {
    [
        v[0].to_bits(),
        v[1].to_bits(),
        v[2].to_bits(),
        v[3].to_bits(),
    ]
}

fn all_lanes_equal(v: [f32; 4]) -> bool {
    let b = bits_of(v);
    b[1] == b[0] && b[2] == b[0] && b[3] == b[0]
}

fn compose_swizzle(inner: u32, outer: u32) -> u32 {
    let mut res = 0u32;
    for k in 0..4u32 {
        let mid = (outer >> (2 * k)) & 3;
        let src = (inner >> (2 * mid)) & 3;
        res |= src << (2 * k);
    }
    res
}

fn pack_mask(lanes: [u8; 4]) -> u32 {
    u32::from(lanes[0])
        | (u32::from(lanes[1]) << 2)
        | (u32::from(lanes[2]) << 4)
        | (u32::from(lanes[3]) << 6)
}

/// Returns exact `1.0 / y` when `y = +/- 2^k` with `|k| <= 30` (IEEE-754 bit-exact, `|y| >> 1e-20`).
fn exact_pow2_recip(y: f32) -> Option<f32> {
    let bits = y.to_bits();
    if (bits & 0x007F_FFFF) != 0 {
        return None;
    }
    let biased = (bits >> 23) & 0xFF;
    if !(97..=157).contains(&biased) {
        return None;
    }
    let recip_biased = 254 - biased;
    Some(f32::from_bits((bits & 0x8000_0000) | (recip_biased << 23)))
}

fn is_commutative(name: &str) -> bool {
    matches!(name, "add" | "mul" | "min" | "max" | "dot3")
}

/// Eliminates unreachable nodes and compacts live nodes into stable stage order
/// (`Const` -> `ObjectFrame` -> `Leaf` -> `Sample`), which is strictly topological.
fn dce_and_order(src: &SsaFunc, roots: &mut [ValueId]) -> Result<SsaFunc, ScriptError> {
    let n = src.nodes.len();
    let mut live = vec![false; n];
    let mut work: Vec<ValueId> = Vec::with_capacity(roots.len());
    for &r in roots.iter() {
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
        }) = src.node(id)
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

    let mut buckets: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (idx, (&is_live, node)) in live.iter().zip(&src.nodes).enumerate() {
        if is_live {
            buckets[node.stage as usize].push(idx);
        }
    }

    let mut compacted = SsaFunc::new();
    compacted.raw_ops = src.raw_ops;
    let mut new_id = vec![ValueId(0); n];
    for stage in [Stage::Const, Stage::ObjectFrame, Stage::Leaf, Stage::Sample] {
        for &old_idx in &buckets[stage as usize] {
            let Some(node) = src.nodes.get(old_idx) else {
                continue;
            };
            let id = match node.op {
                SsaOp::Const { val, is_scalar } => compacted.push_const(val, is_scalar, node.ty)?,
                SsaOp::Input(inp) => compacted.push_input(inp, node.ty)?,
                SsaOp::Isa {
                    op,
                    args,
                    nargs,
                    imm,
                } => {
                    let mut margs = [ValueId(0); 4];
                    let cnt = usize::from(nargs).min(4);
                    for k in 0..cnt {
                        margs[k] = new_id[args[k].idx()];
                    }
                    compacted.push_isa_unchecked(op, &margs[..cnt], imm, node.ty)?
                }
            };
            new_id[old_idx] = id;
        }
    }

    for r in roots.iter_mut() {
        if let Some(&m) = new_id.get(r.idx()) {
            *r = m;
        }
    }
    Ok(compacted)
}
