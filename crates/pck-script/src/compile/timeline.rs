//! Timeline compilation: statements to [`Stmt`] trees whose expressions run on the CPU VM.

use std::collections::HashMap;

use pck_core::isa;

use super::cg::{Cg, Mode, MAX_DEPTH};
use super::util::{check_len, type_err};
use crate::error::ScriptError;
use crate::ir::{Expr, ParamDecl, Stmt, Target, Ty};
use crate::parser::{Ast, FnDef, TStmt, TStmtKind};

/// Compiles `ast` in host mode (plain constants; params, `time`, `PI`, `TAU` only).
pub(super) fn host_expr(
    fns: &HashMap<String, FnDef>,
    params: &[ParamDecl],
    ast: &Ast,
) -> Result<(Expr, Ty), ScriptError> {
    let mut cg = Cg::new(fns, params, Mode::Host);
    let v = cg.gen(ast)?;
    check_len(&cg.code)?;
    isa::validate_program(&cg.code)?;
    Ok((
        Expr {
            code: cg.code,
            result: v.reg,
        },
        v.ty,
    ))
}

struct Ctx<'a> {
    fns: &'a HashMap<String, FnDef>,
    params: &'a [ParamDecl],
}

fn is_constant(e: &Expr) -> bool {
    let mut pc = 0;
    while pc < e.code.len() {
        let Ok((ins, next)) = isa::decode(&e.code, pc) else {
            return false;
        };
        if ins.regs.iter().any(|r| (7..=15).contains(r)) {
            return false;
        }
        pc = next;
    }
    true
}

impl Ctx<'_> {
    fn expr(&self, ast: &Ast) -> Result<(Expr, Ty), ScriptError> {
        host_expr(self.fns, self.params, ast)
    }

    fn scalar(&self, ast: &Ast, what: &str) -> Result<Expr, ScriptError> {
        let (e, ty) = self.expr(ast)?;
        if ty != Ty::Scalar {
            return Err(type_err(
                (ast.line, ast.col),
                format!("{what} must be a scalar, found {ty:?}"),
            ));
        }
        if is_constant(&e) {
            let v = e.eval(&[[0.0; 4]; 8], 0.0)?;
            if !v[0].is_finite() {
                return Err(type_err(
                    (ast.line, ast.col),
                    format!("{what} must be finite, found {}", v[0]),
                ));
            }
        }
        Ok(e)
    }

    /// Resolves the destination of a `set`/`tween` and checks the value type against it.
    fn target(&self, name: &str, ty: Ty, at: (u32, u32)) -> Result<Target, ScriptError> {
        let vec_or_scalar = |t: Target| {
            if matches!(ty, Ty::Vec3 | Ty::Scalar) {
                Ok(t)
            } else {
                Err(type_err(
                    at,
                    format!("`{name}` takes a vec3 or a scalar, found {ty:?}"),
                ))
            }
        };
        match name {
            "position" => vec_or_scalar(Target::Position),
            "rotation" => vec_or_scalar(Target::Rotation),
            "scale" => vec_or_scalar(Target::Scale),
            "density" | "energy" => {
                if ty == Ty::Scalar {
                    Ok(if name == "density" {
                        Target::Density
                    } else {
                        Target::Energy
                    })
                } else {
                    Err(type_err(
                        at,
                        format!("`{name}` takes a scalar, found {ty:?}"),
                    ))
                }
            }
            _ => {
                let (i, p) = self
                    .params
                    .iter()
                    .enumerate()
                    .find(|(_, p)| p.name == name)
                    .ok_or_else(|| type_err(at, format!("unknown set/tween target `{name}`")))?;
                if ty != p.ty && ty != Ty::Scalar {
                    return Err(type_err(
                        at,
                        format!("param `{name}` is {:?}, value is {ty:?}", p.ty),
                    ));
                }
                let index =
                    u8::try_from(i).map_err(|_| ScriptError::Limit("param index".to_string()))?;
                Ok(Target::Param(index))
            }
        }
    }

    fn leaf_stmt(&self, s: &TStmt) -> Result<Stmt, ScriptError> {
        let at = (s.line, s.col);
        Ok(match &s.kind {
            TStmtKind::Wait(e) => Stmt::Wait(self.scalar(e, "wait duration")?),
            TStmtKind::Morph {
                target,
                duration,
                ease,
            } => Stmt::Morph {
                target: target.clone(),
                duration: self.scalar(duration, "morph duration")?,
                ease: *ease,
            },
            TStmtKind::Set { target, value } => {
                let (value, ty) = self.expr(value)?;
                Stmt::Set {
                    target: self.target(target, ty, at)?,
                    value,
                }
            }
            TStmtKind::Tween {
                target,
                to,
                duration,
                ease,
            } => {
                let (to, ty) = self.expr(to)?;
                Stmt::Tween {
                    target: self.target(target, ty, at)?,
                    to,
                    duration: self.scalar(duration, "tween duration")?,
                    ease: *ease,
                }
            }
            TStmtKind::Load(id) => Stmt::Load(id.clone()),
            TStmtKind::Signal(name) => Stmt::Signal(name.clone()),
            TStmtKind::Await(name) => Stmt::Await(name.clone()),
            TStmtKind::Speed(e) => Stmt::Speed(self.scalar(e, "speed")?),
            TStmtKind::Bind { target, value } => {
                let (value, ty) = self.expr(value)?;
                Stmt::Bind {
                    target: self.target(target, ty, at)?,
                    value,
                }
            }
            TStmtKind::BindMorph { target, t } => Stmt::BindMorph {
                target: target.clone(),
                t: self.scalar(t, "morph t")?,
            },
            TStmtKind::Loop(_)
            | TStmtKind::Repeat { .. }
            | TStmtKind::Par(_)
            | TStmtKind::Spawn(_) => {
                return Err(ScriptError::Limit(
                    "unexpected nested block in leaf statement".to_string(),
                ));
            }
        })
    }
}

enum CompileFrame<'a> {
    Loop {
        outer: Vec<Stmt>,
        outer_iter: std::slice::Iter<'a, TStmt>,
    },
    Repeat {
        outer: Vec<Stmt>,
        outer_iter: std::slice::Iter<'a, TStmt>,
        count: Expr,
    },
    Spawn {
        outer: Vec<Stmt>,
        outer_iter: std::slice::Iter<'a, TStmt>,
    },
    Par {
        outer: Vec<Stmt>,
        outer_iter: std::slice::Iter<'a, TStmt>,
        done: Vec<Vec<Stmt>>,
        rest: std::slice::Iter<'a, Vec<TStmt>>,
    },
}

/// Compiles the statements of a `timeline` block iteratively.
pub(super) fn compile_block(
    fns: &HashMap<String, FnDef>,
    params: &[ParamDecl],
    stmts: &[TStmt],
) -> Result<Vec<Stmt>, ScriptError> {
    let ctx = Ctx { fns, params };
    let mut cur_in = stmts.iter();
    let mut cur_out = Vec::with_capacity(stmts.len());
    let mut stack: Vec<CompileFrame<'_>> = Vec::new();
    let check_depth = |depth: usize| {
        if depth >= MAX_DEPTH {
            Err(ScriptError::Limit(format!(
                "timeline nesting depth exceeds {MAX_DEPTH}"
            )))
        } else {
            Ok(())
        }
    };
    loop {
        if let Some(s) = cur_in.next() {
            match &s.kind {
                TStmtKind::Loop(body) => {
                    check_depth(1 + stack.len())?;
                    let outer = std::mem::replace(&mut cur_out, Vec::with_capacity(body.len()));
                    let outer_iter = std::mem::replace(&mut cur_in, body.iter());
                    stack.push(CompileFrame::Loop { outer, outer_iter });
                }
                TStmtKind::Repeat { count, body } => {
                    let count = ctx.scalar(count, "repeat count")?;
                    check_depth(1 + stack.len())?;
                    let outer = std::mem::replace(&mut cur_out, Vec::with_capacity(body.len()));
                    let outer_iter = std::mem::replace(&mut cur_in, body.iter());
                    stack.push(CompileFrame::Repeat {
                        outer,
                        outer_iter,
                        count,
                    });
                }
                TStmtKind::Spawn(body) => {
                    check_depth(1 + stack.len())?;
                    let outer = std::mem::replace(&mut cur_out, Vec::with_capacity(body.len()));
                    let outer_iter = std::mem::replace(&mut cur_in, body.iter());
                    stack.push(CompileFrame::Spawn { outer, outer_iter });
                }
                TStmtKind::Par(branches) => {
                    let mut rest = branches.iter();
                    if let Some(first) = rest.next() {
                        check_depth(1 + stack.len())?;
                        let outer =
                            std::mem::replace(&mut cur_out, Vec::with_capacity(first.len()));
                        let outer_iter = std::mem::replace(&mut cur_in, first.iter());
                        stack.push(CompileFrame::Par {
                            outer,
                            outer_iter,
                            done: Vec::with_capacity(branches.len()),
                            rest,
                        });
                    } else {
                        cur_out.push(Stmt::Par(Vec::new()));
                    }
                }
                _ => cur_out.push(ctx.leaf_stmt(s)?),
            }
        } else {
            match stack.pop() {
                None => return Ok(cur_out),
                Some(CompileFrame::Loop {
                    mut outer,
                    outer_iter,
                }) => {
                    outer.push(Stmt::Loop(cur_out));
                    cur_out = outer;
                    cur_in = outer_iter;
                }
                Some(CompileFrame::Repeat {
                    mut outer,
                    outer_iter,
                    count,
                }) => {
                    outer.push(Stmt::Repeat {
                        count,
                        body: cur_out,
                    });
                    cur_out = outer;
                    cur_in = outer_iter;
                }
                Some(CompileFrame::Spawn {
                    mut outer,
                    outer_iter,
                }) => {
                    outer.push(Stmt::Spawn(cur_out));
                    cur_out = outer;
                    cur_in = outer_iter;
                }
                Some(CompileFrame::Par {
                    mut outer,
                    outer_iter,
                    mut done,
                    mut rest,
                }) => {
                    done.push(cur_out);
                    if let Some(next) = rest.next() {
                        cur_out = Vec::with_capacity(next.len());
                        cur_in = next.iter();
                        stack.push(CompileFrame::Par {
                            outer,
                            outer_iter,
                            done,
                            rest,
                        });
                    } else {
                        outer.push(Stmt::Par(done));
                        cur_out = outer;
                        cur_in = outer_iter;
                    }
                }
            }
        }
    }
}
