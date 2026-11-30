//! Lane-narrowed straight-line SSA IR and 3-stage hoist analysis for ISA programs.

use super::{decode, is_halt, is_ldc, validate_program, OpInfo};
use crate::error::CoreError;

/// Maximum total `f32` scalar lanes hoisted across the `ObjectFrame -> Leaf/Sample` cut.
pub(super) const MAX_OBJ_EXPORT_SCALARS: usize = 256;

/// Maximum total `f32` scalar lanes hoisted across the `Leaf -> Sample` cut.
pub(super) const MAX_LEAF_EXPORT_SCALARS: usize = 64;

/// Execution frequency stage of an SSA value or individual register lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Stage {
    /// Compile-time constant literal or constant entry lane (`0.0`, `1.0`).
    Const = 0,
    /// Constant across all leaves and samples of an object in one frame.
    ObjectFrame = 1,
    /// Constant across all samples within one leaf (`ident_u`).
    Leaf = 2,
    /// Varies per point sample (`a.*`, `b.*`, `seed`, `u`).
    Sample = 3,
}

/// Reference to either an entry register (`r0..r31`) or an SSA instruction node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ValId {
    Entry(u8),
    Node(usize),
}

/// One straight-line SSA instruction with per-lane stage provenance and backward demand mask.
pub(super) struct SsaNode {
    pub op: &'static OpInfo,
    pub operands: [ValId; 4],
    pub imm: [u32; 4],
    pub lane_stages: [Stage; 4],
    pub is_splat: bool,
    pub cheap_inline: bool,
    pub mask: u8,
    pub stage: Stage,
}

impl SsaNode {
    /// Number of scalar `f32` lanes materialized in WGSL for this live node (`1..=4`).
    pub(super) fn wgsl_width(&self) -> usize {
        if self.is_splat {
            1
        } else {
            usize::try_from(self.mask.count_ones()).unwrap_or(4)
        }
    }
}

/// Exact topological node sets and hoist usage flags for the three staged WGSL functions.
pub(super) struct StagePlan {
    pub obj_nodes: Vec<usize>,
    pub leaf_nodes: Vec<usize>,
    pub sample_nodes: Vec<usize>,
    pub leaf_uses_obj: bool,
    pub sample_uses_obj: bool,
}

/// Lifted SSA representation of a validated ISA program.
pub(super) struct SsaProgram {
    pub nodes: Vec<SsaNode>,
    pub roots: [ValId; 3],
    pub reads_b: bool,
    pub obj_exports: Vec<usize>,
    pub obj_export_slot: Vec<Option<usize>>,
    pub leaf_exports: Vec<usize>,
    pub leaf_export_slot: Vec<Option<usize>>,
}

/// Per-lane execution stage of entry register `reg` (`0..=31`).
pub(super) fn entry_lane_stages(reg: u8) -> [Stage; 4] {
    match reg {
        0 => [
            Stage::Sample,
            Stage::Sample,
            Stage::Sample,
            Stage::ObjectFrame,
        ],
        1 | 3 | 4 => [Stage::Sample, Stage::Sample, Stage::Sample, Stage::Const],
        2 | 5 | 6 => [Stage::Sample; 4],
        7 => [
            Stage::ObjectFrame,
            Stage::ObjectFrame,
            Stage::Leaf,
            Stage::Sample,
        ],
        8..=15 => [Stage::ObjectFrame; 4],
        _ => [Stage::Const; 4],
    }
}

/// True when entry register `reg` holds four identical scalar lanes (`0.0`).
pub(super) fn entry_is_splat(reg: u8) -> bool {
    reg >= 16
}

fn effective_stage(lane_stages: [Stage; 4], mask: u8) -> Stage {
    let mut stage = Stage::Const;
    for (lane, &s) in lane_stages.iter().enumerate() {
        if (mask & (1u8 << lane)) != 0 {
            stage = stage.max(s);
        }
    }
    stage
}

fn xyz_stage(s: [Stage; 4]) -> Stage {
    s[0].max(s[1]).max(s[2])
}

/// Computes the 4-bit lane mask demanded from each operand (`A..D`) given `out_mask`.
/// Shared by liveness analysis, stage materialization, cut selection and WGSL emission.
pub(super) fn operand_masks(op: &OpInfo, imm: &[u32; 4], out_mask: u8) -> [u8; 4] {
    if out_mask == 0 {
        return [0; 4];
    }
    match op.name {
        "halt" | "const4" | "const1" | "ldc" => [0; 4],
        "dot3" => [0b0111, 0b0111, 0, 0],
        "cross3" => {
            if (out_mask & 0b0111) != 0 {
                [0b0111, 0b0111, 0, 0]
            } else {
                [0; 4]
            }
        }
        "length3" | "noise3" | "hash4" => [0b0111, 0, 0, 0],
        "normalize3" | "curl3" => {
            if (out_mask & 0b0111) != 0 {
                [0b0111, 0, 0, 0]
            } else {
                [0; 4]
            }
        }
        "rotate" => {
            let xyz = (out_mask & 0b0111) != 0;
            let a = (if xyz { 0b0111 } else { 0 }) | (out_mask & 0b1000);
            let b = if xyz { 0b0111 } else { 0 };
            let c = if xyz { 0b0001 } else { 0 };
            [a, b, c, 0]
        }
        "swizzle" => {
            let mut a = 0u8;
            for l in 0..4u32 {
                if (out_mask & (1u8 << l)) != 0 {
                    let pick = (imm[0] >> (2 * l)) & 3;
                    a |= 1u8 << pick;
                }
            }
            [a, 0, 0, 0]
        }
        "combine" => [0, 1, 2, 3].map(|l| {
            if (out_mask & (1u8 << l)) != 0 {
                0b0001
            } else {
                0
            }
        }),
        "xyz_w" => [out_mask & 0b0111, out_mask & 0b1000, 0, 0],
        _ => [0, 1, 2, 3].map(|k| {
            if k < usize::from(op.operands) {
                out_mask
            } else {
                0
            }
        }),
    }
}

fn val_lane_stages(nodes: &[SsaNode], id: ValId) -> [Stage; 4] {
    match id {
        ValId::Entry(r) => entry_lane_stages(r),
        ValId::Node(i) => nodes[i].lane_stages,
    }
}

fn val_is_splat(nodes: &[SsaNode], id: ValId) -> bool {
    match id {
        ValId::Entry(r) => entry_is_splat(r),
        ValId::Node(i) => nodes[i].is_splat,
    }
}

fn val_is_cheap(nodes: &[SsaNode], id: ValId) -> bool {
    match id {
        ValId::Entry(_) => true,
        ValId::Node(i) => nodes[i].cheap_inline,
    }
}

fn compute_node_props(
    nodes: &[SsaNode],
    op: &OpInfo,
    operands: &[ValId; 4],
    imm: &[u32; 4],
) -> ([Stage; 4], bool, bool) {
    let s = |k: usize| val_lane_stages(nodes, operands[k]);
    let sp = |k: usize| val_is_splat(nodes, operands[k]);
    match op.name {
        "const1" => ([Stage::Const; 4], true, true),
        "const4" => (
            [Stage::Const; 4],
            imm[0] == imm[1] && imm[1] == imm[2] && imm[2] == imm[3],
            true,
        ),
        "ldc" => ([Stage::ObjectFrame; 4], false, false),
        "dot3" => ([xyz_stage(s(0)).max(xyz_stage(s(1))); 4], true, false),
        "cross3" => {
            let st = xyz_stage(s(0)).max(xyz_stage(s(1)));
            ([st, st, st, Stage::Const], false, false)
        }
        "length3" | "noise3" => ([xyz_stage(s(0)); 4], true, false),
        "normalize3" | "curl3" => {
            let st = xyz_stage(s(0));
            ([st, st, st, Stage::Const], false, false)
        }
        "rotate" => {
            let a = s(0);
            let st = xyz_stage(a).max(xyz_stage(s(1))).max(s(2)[0]);
            ([st, st, st, a[3]], false, false)
        }
        "hash4" => ([xyz_stage(s(0)); 4], false, false),
        "swizzle" => {
            let a = s(0);
            let p = [0u32, 1, 2, 3].map(|l| ((imm[0] >> (2 * l)) & 3) as usize);
            let lanes = [a[p[0]], a[p[1]], a[p[2]], a[p[3]]];
            let splat = sp(0) || (p[0] == p[1] && p[1] == p[2] && p[2] == p[3]);
            let cheap = val_is_cheap(nodes, operands[0]);
            (lanes, splat, cheap)
        }
        "combine" => {
            let lanes = [s(0)[0], s(1)[0], s(2)[0], s(3)[0]];
            let splat = operands[0] == operands[1]
                && operands[1] == operands[2]
                && operands[2] == operands[3];
            (lanes, splat, false)
        }
        "xyz_w" => {
            let (a, b) = (s(0), s(1));
            ([a[0], a[1], a[2], b[3]], false, false)
        }
        _ => {
            let n = usize::from(op.operands);
            let base = if op.pool_imms {
                Stage::ObjectFrame
            } else {
                Stage::Const
            };
            let mut lanes = [base; 4];
            let mut splat = true;
            for k in 0..n {
                let sk = s(k);
                for l in 0..4 {
                    lanes[l] = lanes[l].max(sk[l]);
                }
                splat &= sp(k);
            }
            (lanes, splat, false)
        }
    }
}

impl SsaProgram {
    /// Validates and lifts ISA bytecode `words` into lane-narrowed SSA with 3-stage cuts.
    pub(super) fn lift(words: &[u32]) -> Result<Self, CoreError> {
        validate_program(words)?;
        let mut env: [ValId; 32] = core::array::from_fn(|r| ValId::Entry(r as u8));
        let mut nodes: Vec<SsaNode> = Vec::new();
        let mut pc = 0;
        while pc < words.len() {
            let (ins, next) = decode(words, pc)?;
            pc = next;
            if is_halt(ins.op) {
                break;
            }
            if ins.op.name == "mov" {
                env[usize::from(ins.dst)] = env[usize::from(ins.regs[0])];
                continue;
            }
            let mut operands = [ValId::Entry(0); 4];
            for (k, slot) in operands
                .iter_mut()
                .enumerate()
                .take(usize::from(ins.op.operands))
            {
                *slot = env[usize::from(ins.regs[k])];
            }
            let (lane_stages, is_splat, cheap_inline) =
                compute_node_props(&nodes, ins.op, &operands, &ins.imm);
            let id = nodes.len();
            nodes.push(SsaNode {
                op: ins.op,
                operands,
                imm: ins.imm,
                lane_stages,
                is_splat,
                cheap_inline,
                mask: 0,
                stage: Stage::Const,
            });
            env[usize::from(ins.dst)] = ValId::Node(id);
        }

        let roots = [env[0], env[1], env[2]];
        let mut entry_masks = [0u8; 32];
        let root_masks = [0b1111u8, 0b0111u8, 0b1111u8];
        for (root, rmask) in roots.into_iter().zip(root_masks) {
            mark_val(&mut nodes, &mut entry_masks, root, rmask);
        }
        for id in (0..nodes.len()).rev() {
            let m = nodes[id].mask;
            if m == 0 {
                continue;
            }
            let req = operand_masks(nodes[id].op, &nodes[id].imm, m);
            let n = usize::from(nodes[id].op.operands);
            let ops = nodes[id].operands;
            for k in 0..n {
                if req[k] != 0 {
                    mark_val(&mut nodes, &mut entry_masks, ops[k], req[k]);
                }
            }
        }

        let reads_b =
            (entry_masks[3] & 0b0111) != 0 || (entry_masks[4] & 0b0111) != 0 || entry_masks[5] != 0;

        // Forward materialized stage pass: ensures every emitted operand exists at or before
        // the consumer's materialized stage, even across mixed-stage vector lanes.
        for id in 0..nodes.len() {
            let m = nodes[id].mask;
            if m == 0 {
                continue;
            }
            if matches!(nodes[id].op.name, "cross3" | "normalize3" | "curl3") && m == 0b1000 {
                nodes[id].cheap_inline = true;
            }
            let mut stage = if is_ldc(nodes[id].op) || nodes[id].op.pool_imms {
                Stage::ObjectFrame
            } else {
                Stage::Const
            };
            let req = operand_masks(nodes[id].op, &nodes[id].imm, m);
            let n = usize::from(nodes[id].op.operands);
            let ops = nodes[id].operands;
            for k in 0..n {
                if req[k] == 0 {
                    continue;
                }
                let src_stage = match ops[k] {
                    ValId::Entry(r) => effective_stage(entry_lane_stages(r), req[k]),
                    ValId::Node(src) => nodes[src].stage,
                };
                stage = stage.max(src_stage);
            }
            nodes[id].stage = stage;
        }

        // Minimal-cut stage boundary analysis.
        let mut need_obj_export = vec![false; nodes.len()];
        let mut need_leaf_export = vec![false; nodes.len()];
        for root in roots {
            if let ValId::Node(src) = root {
                if nodes[src].stage <= Stage::ObjectFrame {
                    need_obj_export[src] = true;
                } else if nodes[src].stage == Stage::Leaf {
                    need_leaf_export[src] = true;
                }
            }
        }
        for id in 0..nodes.len() {
            let m = nodes[id].mask;
            if m == 0 {
                continue;
            }
            let consumer = nodes[id].stage;
            let req = operand_masks(nodes[id].op, &nodes[id].imm, m);
            let n = usize::from(nodes[id].op.operands);
            for (&rm, &op_val) in req.iter().zip(&nodes[id].operands).take(n) {
                if rm == 0 {
                    continue;
                }
                if let ValId::Node(src) = op_val {
                    let producer = nodes[src].stage;
                    if producer <= Stage::ObjectFrame && consumer >= Stage::Leaf {
                        need_obj_export[src] = true;
                    } else if producer == Stage::Leaf && consumer == Stage::Sample {
                        need_leaf_export[src] = true;
                    }
                }
            }
        }

        let mut obj_exports = Vec::new();
        let mut obj_export_slot = vec![None; nodes.len()];
        let mut obj_scalars = 0usize;
        let mut leaf_exports = Vec::new();
        let mut leaf_export_slot = vec![None; nodes.len()];
        let mut leaf_scalars = 0usize;
        for id in 0..nodes.len() {
            if nodes[id].mask == 0 || nodes[id].cheap_inline {
                continue;
            }
            let w = nodes[id].wgsl_width();
            if need_obj_export[id] && nodes[id].stage <= Stage::ObjectFrame {
                if obj_scalars + w <= MAX_OBJ_EXPORT_SCALARS {
                    obj_export_slot[id] = Some(obj_exports.len());
                    obj_exports.push(id);
                    obj_scalars += w;
                }
            } else if need_leaf_export[id]
                && nodes[id].stage == Stage::Leaf
                && leaf_scalars + w <= MAX_LEAF_EXPORT_SCALARS
            {
                leaf_export_slot[id] = Some(leaf_exports.len());
                leaf_exports.push(id);
                leaf_scalars += w;
            }
        }

        Ok(Self {
            nodes,
            roots,
            reads_b,
            obj_exports,
            obj_export_slot,
            leaf_exports,
            leaf_export_slot,
        })
    }

    /// Computes exact topological node lists for `obj`, `leaf` and `sample` staged functions,
    /// including transitive inline fallback for any excess nodes beyond export caps.
    pub(super) fn stage_plan(&self) -> StagePlan {
        let obj_nodes = self.collect_closure(&self.obj_exports, false, false).0;
        let (leaf_nodes, leaf_uses_obj) = self.collect_closure(&self.leaf_exports, true, false);
        let sample_roots: Vec<usize> = self
            .roots
            .into_iter()
            .filter_map(|v| match v {
                ValId::Node(i) => Some(i),
                ValId::Entry(_) => None,
            })
            .collect();
        let (sample_nodes, sample_uses_obj) = self.collect_closure(&sample_roots, true, true);
        StagePlan {
            obj_nodes,
            leaf_nodes,
            sample_nodes,
            leaf_uses_obj,
            sample_uses_obj,
        }
    }

    fn collect_closure(
        &self,
        seeds: &[usize],
        stop_at_obj: bool,
        stop_at_leaf: bool,
    ) -> (Vec<usize>, bool) {
        let mut keep = vec![false; self.nodes.len()];
        let mut stack = Vec::new();
        let mut uses_obj = false;
        for &id in seeds {
            if stop_at_leaf && self.leaf_export_slot[id].is_some() {
                continue;
            }
            if stop_at_obj && self.obj_export_slot[id].is_some() {
                uses_obj = true;
                continue;
            }
            if !keep[id] {
                keep[id] = true;
                stack.push(id);
            }
        }
        while let Some(id) = stack.pop() {
            let node = &self.nodes[id];
            let req = operand_masks(node.op, &node.imm, node.mask);
            let n = usize::from(node.op.operands);
            for (&rm, &op_val) in req.iter().zip(&node.operands).take(n) {
                if rm == 0 {
                    continue;
                }
                if let ValId::Node(src) = op_val {
                    if stop_at_leaf && self.leaf_export_slot[src].is_some() {
                        continue;
                    }
                    if stop_at_obj && self.obj_export_slot[src].is_some() {
                        uses_obj = true;
                        continue;
                    }
                    if !keep[src] {
                        keep[src] = true;
                        stack.push(src);
                    }
                }
            }
        }
        let ordered = keep
            .into_iter()
            .enumerate()
            .filter_map(|(i, k)| k.then_some(i))
            .collect();
        (ordered, uses_obj)
    }
}

fn mark_val(nodes: &mut [SsaNode], entry_masks: &mut [u8; 32], val: ValId, mask: u8) {
    match val {
        ValId::Entry(r) => entry_masks[usize::from(r)] |= mask,
        ValId::Node(i) => nodes[i].mask |= mask,
    }
}
