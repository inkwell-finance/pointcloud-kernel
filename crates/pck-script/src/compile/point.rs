//! Point-block compilation: statements to one straight-line ISA program.
//!
//! Statements only read `r0..r15` (the entry registers) and write scratch registers. The
//! epilogue alone writes `r0..r2`, so an output the script never assigns keeps its entry value.

use std::collections::HashMap;

use pck_core::isa;

use super::cg::{Cg, Mode, Own, Val};
use super::util::{check_len, type_err};
use crate::error::ScriptError;
use crate::ir::{ParamDecl, PointProgram, Ty};
use crate::parser::{AssignOp, BinOp, FnDef, OutKind, PStmt, PStmtKind, PointBlock};

/// Default `bound` of a program that writes `pos`.
const DEFAULT_POS_BOUND: f32 = 0.5;

/// Current value of each output, `None` until first assigned.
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

/// The value an output has on entry to the block.
fn entry_value(cg: &mut Cg, out: OutKind) -> Result<Val, ScriptError> {
    let borrowed = |reg| Val {
        reg,
        ty: Ty::Vec3,
        own: Own::Borrowed,
    };
    match out {
        OutKind::Pos => Ok(borrowed(0)),
        OutKind::Normal => Ok(borrowed(1)),
        OutKind::Color => Ok(borrowed(2)),
        OutKind::Alpha => cg.splat_lane(2, 3),
        OutKind::Size => cg.splat_lane(0, 3),
    }
}

fn assign(
    cg: &mut Cg,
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
            Some(v) => Val {
                own: Own::Borrowed,
                ..v
            },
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
    if let Some(old) = outs.slot(out).replace(new) {
        cg.release(old);
    }
    Ok(())
}

/// Writes the final values to `r0..r2`; outputs that were never assigned stay untouched.
fn epilogue(cg: &mut Cg, outs: &mut Outs) -> Result<(), ScriptError> {
    // A value that is already its destination is a no-op; any other value living in a register
    // the epilogue writes is copied first so no write can clobber a later read.
    for (slot, home) in [
        (&mut outs.pos, 0u8),
        (&mut outs.normal, 1),
        (&mut outs.color, 2),
    ] {
        if let Some(v) = *slot {
            if v.reg == home && v.ty == Ty::Vec3 {
                *slot = None;
            } else if v.reg <= 2 {
                *slot = Some(cg.copy(v)?);
            }
        }
    }
    let route = |home: u8, xyz: Option<Val>, w: Option<Val>| (home, xyz, w);
    let r0 = route(0, outs.pos, outs.size);
    let r2 = route(2, outs.color, outs.alpha);
    if let Some(n) = outs.normal {
        cg.emit("mov", 1, &[n.reg], &[])?;
    }
    // One `xyz_w(xyz source, w source)` per register whose lanes are replaced; a missing
    // source is the register itself, which keeps that part at its entry value.
    for (home, xyz, w) in [r0, r2] {
        if xyz.is_some() || w.is_some() {
            let a = xyz.map_or(home, |v| v.reg);
            let b = w.map_or(home, |v| v.reg);
            cg.emit("xyz_w", home, &[a, b], &[])?;
        }
    }
    Ok(())
}

/// How an unassigned output register takes the built-in morph.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Blend {
    /// `mix(A, B, t)` over the whole register.
    Full,
    /// `mix` over xyz, lane w left at the register's own value.
    Masked,
    /// `mix` over lane w only, xyz left at the register's own value.
    AlphaOnly,
    /// `normalize3(mix(A, B, t))` over xyz, lane w left at the register's own value.
    Normal,
}

/// Emits one default in place: register `home` (shape A's value) becomes the blend toward `other`
/// (the matching shape B register) at `t = r7.x`. Plain ISA ops with explicit registers: no name
/// resolution, so user functions and params cannot change it.
fn emit_default(cg: &mut Cg, home: u8, other: u8, kind: Blend) -> Result<(), ScriptError> {
    cg.reset_scratch();
    let ts = cg.alloc()?;
    cg.emit("swizzle", ts, &[7], &[0])?;
    let m = cg.alloc()?;
    cg.emit("mix", m, &[home, other, ts], &[])?;
    if kind == Blend::Normal {
        cg.emit("normalize3", m, &[m], &[])?;
    }
    match kind {
        Blend::Full => cg.emit("mov", home, &[m], &[]),
        Blend::Masked | Blend::Normal => cg.emit("xyz_w", home, &[m, home], &[]),
        Blend::AlphaOnly => cg.emit("xyz_w", home, &[home, m], &[]),
    }
}

/// Every output among `pos`, `normal`, `color`, `alpha` that the `point` block never assigns
/// takes the built-in morph value independently. Runs after the epilogue, when every user
/// temporary is dead and every assigned output sits in its output register; each default reads
/// only its own unassigned register, the matching `b` register `r3..r5` and `t` in `r7`, none of
/// which the epilogue writes, so it needs at most a few scratch registers out of all sixteen.
fn fill_defaults(cg: &mut Cg, block: &PointBlock) -> Result<(), ScriptError> {
    let mentioned = |o: OutKind| {
        block
            .stmts
            .iter()
            .any(|s| matches!(&s.kind, PStmtKind::Assign { out, .. } if *out == o))
    };
    let has_pos = mentioned(OutKind::Pos);
    let has_normal = mentioned(OutKind::Normal);
    let has_color = mentioned(OutKind::Color);
    let has_alpha = mentioned(OutKind::Alpha);
    if has_pos && has_normal && has_color && has_alpha {
        return Ok(());
    }
    cg.uses_b = true;
    if !has_pos {
        emit_default(cg, 0, 3, Blend::Masked)?;
    }
    if !has_normal {
        emit_default(cg, 1, 4, Blend::Normal)?;
    }
    match (has_color, has_alpha) {
        (false, false) => emit_default(cg, 2, 5, Blend::Full)?,
        (false, true) => emit_default(cg, 2, 5, Blend::Masked)?,
        (true, false) => emit_default(cg, 2, 5, Blend::AlphaOnly)?,
        (true, true) => {}
    }
    Ok(())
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
    epilogue(&mut cg, &mut outs)?;
    fill_defaults(&mut cg, block)?;
    check_len(&cg.code)?;
    let (code, pool) = isa::split_constants(&cg.code)?;
    isa::validate_program(&code)?;
    let default_bound = if assigned_pos { DEFAULT_POS_BOUND } else { 0.0 };
    Ok(PointProgram {
        shape_hash: isa::shape_hash(&cg.code),
        code,
        pool,
        uses_b: cg.uses_b,
        reads_time: cg.reads_time,
        bound: block.bound.unwrap_or(default_bound),
    })
}
