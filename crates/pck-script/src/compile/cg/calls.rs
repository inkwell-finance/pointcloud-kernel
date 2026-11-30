//! Calls: user functions inlined at the AST level, vector constructors and table-driven ops.

use pck_core::isa::{self, OpInfo, ResultKind};

use super::{Cg, Own, Val};
use crate::compile::util::{broadcast_ty, ncomp, pos_of, type_err};
use crate::error::ScriptError;
use crate::ir::Ty;
use crate::parser::Ast;

pub(super) fn parse_ctor(name: &str) -> Option<Ty> {
    match name {
        "vec2" => Some(Ty::Vec2),
        "vec3" => Some(Ty::Vec3),
        "vec4" => Some(Ty::Vec4),
        _ => None,
    }
}

pub(super) fn lookup_op(
    node: &Ast,
    name: &str,
    arg_count: usize,
) -> Result<&'static OpInfo, ScriptError> {
    let at = pos_of(node);
    let op = isa::op_by_name(name)
        .filter(|o| o.result != ResultKind::None)
        .ok_or_else(|| type_err(at, format!("unknown function `{name}`")))?;
    if arg_count != usize::from(op.operands) {
        return Err(type_err(
            at,
            format!(
                "`{name}` takes {} arguments, {} given",
                op.operands, arg_count
            ),
        ));
    }
    Ok(op)
}

impl Cg<'_> {
    pub(super) fn finish_call_fn(&mut self, mut res: Val, vals: Vec<Val>) -> Val {
        // A result that merely aliases an argument register takes over that argument's ownership.
        let mut transferred = res.own != Own::Borrowed;
        for v in vals {
            if !transferred && v.own != Own::Borrowed && v.reg == res.reg {
                res.own = v.own;
                transferred = true;
            } else {
                self.release(v);
            }
        }
        res
    }

    pub(super) fn finish_construct(
        &mut self,
        node: &Ast,
        ty: Ty,
        vals: &[Val],
    ) -> Result<Val, ScriptError> {
        let want = ncomp(ty);
        let total: usize = vals.iter().map(|v| ncomp(v.ty)).sum();
        if let [only] = vals {
            if only.ty == Ty::Scalar || total == want {
                return Ok(Val { ty, ..*only });
            }
        }
        if total != want {
            return Err(type_err(
                pos_of(node),
                format!("constructor needs {want} components in total, got {total}"),
            ));
        }
        let lanes: Vec<(Val, u8)> = vals
            .iter()
            .flat_map(|v| (0..ncomp(v.ty)).map(move |k| (*v, u8::try_from(k).unwrap_or(0))))
            .collect();
        self.combine_lanes(&lanes, vals, ty)
    }

    pub(super) fn finish_call_op(
        &mut self,
        node: &Ast,
        op: &'static OpInfo,
        mut vals: Vec<Val>,
    ) -> Result<Val, ScriptError> {
        let at = pos_of(node);
        let ty = match op.result {
            ResultKind::Broadcast => {
                let types: Vec<Ty> = vals.iter().map(|v| v.ty).collect();
                broadcast_ty(&types, at)?
            }
            ResultKind::Vec3 => Ty::Vec3,
            ResultKind::Vec4 => Ty::Vec4,
            ResultKind::Scalar | ResultKind::None => Ty::Scalar,
        };
        if op.result != ResultKind::Broadcast {
            check_op_types(op.name, &vals, at)?;
            // Non-componentwise ops may read lanes a vec2 does not define: give it zeros.
            for v in &mut vals {
                if v.ty == Ty::Vec2 {
                    *v = self.pad_vec2(*v)?;
                }
            }
        }
        let regs: Vec<u8> = vals.iter().map(|v| v.reg).collect();
        for v in vals {
            self.release(v);
        }
        let dst = self.alloc()?;
        self.emit_op(op, dst, &regs, &[])?;
        Ok(Val {
            reg: dst,
            ty,
            own: Own::Temp,
        })
    }
}

fn check_op_types(name: &str, vals: &[Val], at: (u32, u32)) -> Result<(), ScriptError> {
    let require_vec = |i: usize, ty: Ty| {
        if ty == Ty::Scalar {
            Err(type_err(
                at,
                format!("`{name}` argument {} must be a vector, found {ty:?}", i + 1),
            ))
        } else {
            Ok(())
        }
    };
    match name {
        "dot3" | "cross3" => {
            require_vec(0, vals[0].ty)?;
            require_vec(1, vals[1].ty)?;
            if vals[0].ty != vals[1].ty {
                return Err(type_err(
                    at,
                    format!(
                        "`{name}` vector arguments must have the same dimension, found {:?} and {:?}",
                        vals[0].ty, vals[1].ty
                    ),
                ));
            }
        }
        "length3" | "normalize3" | "noise3" | "curl3" | "hash4" => {
            require_vec(0, vals[0].ty)?;
        }
        "rotate" => {
            require_vec(0, vals[0].ty)?;
            require_vec(1, vals[1].ty)?;
            if vals[2].ty != Ty::Scalar {
                return Err(type_err(
                    at,
                    format!("`rotate` angle must be a scalar, found {:?}", vals[2].ty),
                ));
            }
        }
        _ => {}
    }
    Ok(())
}
