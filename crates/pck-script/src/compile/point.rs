//! Point-block compilation: statements to one straight-line ISA program via typed SSA.
//!
//! Statements and built-in default morphs are lowered into the same [`SsaFunc`], optimized
//! (constant folding, algebraic/strength reduction, GVN/CSE, DCE, frequency ordering), and
//! register-allocated over `r16..r31` before emitting the `r0..r2` epilogue.

use std::collections::HashMap;

use super::cg::{Cg, Mode, Val};
use super::ssa::{self, op_by_name, InputId, PointOutputs};
use super::util::type_err;
use crate::error::ScriptError;
use crate::ir::{ParamDecl, PointProgram, Ty};
use crate::parser::{AssignOp, BinOp, FnDef, OutKind, PStmt, PStmtKind, PointBlock};

/// Default `bound` of a program that writes `pos`.
const DEFAULT_POS_BOUND: f32 = 0.5;

/// Current SSA value of each output, `None` until first assigned.
#[derive(Default)]
struct Outs {
    pos: Option<Val>,
    normal: Option<Val>,
    color: Option<Val>,
    alpha: Option<Val>,
    size: Option<Val>,
}

impl Outs {
    fn slot(&mut self, out: OutKind) -> &mut Option<Val> {
        match out {
            OutKind::Pos => &mut self.pos,
            OutKind::Normal => &mut self.normal,
            OutKind::Color => &mut self.color,
            OutKind::Alpha => &mut self.alpha,
            OutKind::Size => &mut self.size,
        }
    }
}

fn out_name(out: OutKind) -> &'static str {
    match out {
        OutKind::Pos => "pos",
        OutKind::Normal => "normal",
        OutKind::Color => "color",
        OutKind::Alpha => "alpha",
        OutKind::Size => "size",
    }
}

fn out_type(out: OutKind) -> Ty {
    match out {
        OutKind::Pos | OutKind::Normal | OutKind::Color => Ty::Vec3,
        OutKind::Alpha | OutKind::Size => Ty::Scalar,
    }
}

/// The entry-register SSA input corresponding to an unassigned output.
fn entry_value(cg: &mut Cg<'_>, out: OutKind) -> Result<Val, ScriptError> {
    let inp = match out {
        OutKind::Pos => InputId::APos,
        OutKind::Normal => InputId::ANormal,
        OutKind::Color => InputId::AColor,
        OutKind::Alpha => InputId::AAlpha,
        OutKind::Size => InputId::Size,
    };
    cg.input(inp, inp.default_ty())
}

fn assign(
    cg: &mut Cg<'_>,
    outs: &mut Outs,
    stmt: &PStmt,
    out: OutKind,
    op: AssignOp,
    value: &crate::parser::Ast,
) -> Result<(), ScriptError> {
    let at = (stmt.line, stmt.col);
    let new = if op == AssignOp::Set {
        cg.gen(value)?
    } else {
        let current = match *outs.slot(out) {
            Some(v) => v,
            None => entry_value(cg, out)?,
        };
        let rhs = cg.gen(value)?;
        let bin = match op {
            AssignOp::Add => BinOp::Add,
            AssignOp::Sub => BinOp::Sub,
            AssignOp::Set | AssignOp::Mul => BinOp::Mul,
        };
        cg.binary(bin, current, rhs, at)?
    };
    let want = out_type(out);
    if new.ty != want && !(want == Ty::Vec3 && new.ty == Ty::Scalar) {
        return Err(type_err(
            at,
            format!(
                "cannot assign {:?} to `{}` (expected {want:?})",
                new.ty,
                out_name(out)
            ),
        ));
    }
    *outs.slot(out) = Some(new);
    if out == OutKind::Size {
        cg.set_current_size(new);
    }
    Ok(())
}

/// Lowers independent built-in morph defaults for every unassigned output among `pos`, `normal`,
/// `color`, `alpha` directly into `cg.func` using structural ISA ops (bypassing user function and
/// param names), so GVN shares `t` and blends across user code and defaults.
fn fill_defaults(cg: &mut Cg<'_>, outs: &Outs) -> Result<PointOutputs, ScriptError> {
    let size = match outs.size {
        Some(v) => v.id,
        None => cg.func.push_input(InputId::Size, Ty::Scalar)?,
    };
    if let (Some(p), Some(n), Some(c), Some(a)) = (outs.pos, outs.normal, outs.color, outs.alpha) {
        return Ok(PointOutputs {
            pos: p.id,
            size,
            normal: n.id,
            normal_preserve_w: false,
            color: c.id,
            alpha: a.id,
        });
    }

    cg.uses_b = true;
    let mix = op_by_name("mix")?;
    let normalize3 = op_by_name("normalize3")?;
    let t = cg.func.push_input(InputId::T, Ty::Scalar)?;

    let pos = match outs.pos {
        Some(v) => v.id,
        None => {
            let a = cg.func.push_input(InputId::APos, Ty::Vec3)?;
            let b = cg.func.push_input(InputId::BPos, Ty::Vec3)?;
            cg.func.push_isa_unchecked(mix, &[a, b, t], 0, Ty::Vec3)?
        }
    };

    let (normal, normal_preserve_w) = match outs.normal {
        Some(v) => (v.id, false),
        None => {
            let a = cg.func.push_input(InputId::ANormal, Ty::Vec3)?;
            let b = cg.func.push_input(InputId::BNormal, Ty::Vec3)?;
            let blended = cg.func.push_isa_unchecked(mix, &[a, b, t], 0, Ty::Vec3)?;
            let unit = cg
                .func
                .push_isa_unchecked(normalize3, &[blended], 0, Ty::Vec3)?;
            (unit, true)
        }
    };

    let (color, alpha) = match (outs.color, outs.alpha) {
        (Some(c), Some(a)) => (c.id, a.id),
        (opt_c, opt_a) => {
            let a = cg.func.push_input(InputId::AColor, Ty::Vec4)?;
            let b = cg.func.push_input(InputId::BColor, Ty::Vec4)?;
            let blended = cg.func.push_isa_unchecked(mix, &[a, b, t], 0, Ty::Vec4)?;
            (
                opt_c.map_or(blended, |v| v.id),
                opt_a.map_or(blended, |v| v.id),
            )
        }
    };

    Ok(PointOutputs {
        pos,
        size,
        normal,
        normal_preserve_w,
        color,
        alpha,
    })
}

/// Compiles a `point` block into a [`PointProgram`] whose literals live in the constant pool.
pub(super) fn compile_point(
    fns: &HashMap<String, FnDef>,
    params: &[ParamDecl],
    block: &PointBlock,
) -> Result<PointProgram, ScriptError> {
    let mut cg = Cg::new(fns, params, Mode::Point);
    let mut outs = Outs::default();
    let mut assigned_pos = false;
    for stmt in &block.stmts {
        match &stmt.kind {
            PStmtKind::Let { name, value } => {
                let v = cg.gen(value)?;
                cg.bind(name, v);
            }
            PStmtKind::Assign { out, op, value } => {
                assigned_pos |= *out == OutKind::Pos;
                assign(&mut cg, &mut outs, stmt, *out, *op, value)?;
            }
        }
    }

    let mut point_outs = fill_defaults(&mut cg, &outs)?;
    let mut roots = [
        point_outs.pos,
        point_outs.size,
        point_outs.normal,
        point_outs.color,
        point_outs.alpha,
    ];
    ssa::opt::optimize(&mut cg.func, &mut roots)?;
    point_outs.pos = roots[0];
    point_outs.size = roots[1];
    point_outs.normal = roots[2];
    point_outs.color = roots[3];
    point_outs.alpha = roots[4];

    let (code, pool, shape_hash) = ssa::regalloc::emit_point(&cg.func, &point_outs)?;
    let default_bound = if assigned_pos { DEFAULT_POS_BOUND } else { 0.0 };
    Ok(PointProgram {
        code,
        pool,
        shape_hash,
        uses_b: cg.uses_b,
        reads_time: cg.reads_time,
        bound: block.bound.unwrap_or(default_bound),
    })
}
