//! Expression lowering from AST to typed SSA ([`SsaFunc`]), shared by point blocks (GPU)
//! and timeline expressions (host).
//!
//! `let` bindings and function parameters simply map names to SSA [`ValueId`]s in the lexical
//! scope stack, so dead or overwritten bindings consume zero registers.

mod calls;
mod gen;

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use pck_core::isa::OpInfo;

use super::ssa::{op_by_name, InputId, SsaFunc, ValueId};
use super::util::{broadcast_ty, ncomp, pos_of, ty_of, type_err};
use crate::error::ScriptError;
use crate::ir::{ParamDecl, Ty};
use crate::parser::{Ast, AstKind, BinOp, FnDef};

/// Deepest nesting of inlined function calls.
pub(super) const MAX_INLINE_DEPTH: usize = 32;
/// Maximum expression recursion depth in codegen and timeline blocks.
pub(super) const MAX_DEPTH: usize = 128;
/// Maximum AST nodes visited while generating one expression/block.
const MAX_GEN_WORK: usize = 16_384;

/// Which side the code runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// Timeline expression on the CPU: only params, `time`, `PI`, `TAU`.
    Host,
    /// Per-sample point program: every point input.
    Point,
}

/// A typed SSA value produced during AST lowering.
#[derive(Clone, Copy, Debug)]
pub(super) struct Val {
    /// SSA node id.
    pub id: ValueId,
    /// Script-level type at this expression site.
    pub ty: Ty,
}

/// AST-to-SSA lowering state for one point block or one timeline expression.
pub(super) struct Cg<'a> {
    fns: &'a HashMap<String, FnDef>,
    params: &'a [ParamDecl],
    mode: Mode,
    /// Emitted typed SSA function.
    pub func: SsaFunc,
    scopes: Vec<HashMap<String, Val>>,
    /// Updated SSA value of `size` after an explicit `size = ...;` assignment in a `point` block.
    current_size: Option<Val>,
    /// True once any `b.*` input has been read.
    pub uses_b: bool,
    /// True once the point `time` input (`r7.y`) has been read (recorded before DCE).
    pub reads_time: bool,
    gen_depth: usize,
    gen_work: usize,
}

impl<'a> Cg<'a> {
    /// A fresh generator with an empty top-level scope.
    pub(super) fn new(
        fns: &'a HashMap<String, FnDef>,
        params: &'a [ParamDecl],
        mode: Mode,
    ) -> Self {
        Self {
            fns,
            params,
            mode,
            func: SsaFunc::new(),
            scopes: vec![HashMap::new()],
            current_size: None,
            uses_b: false,
            reads_time: false,
            gen_depth: 0,
            gen_work: 0,
        }
    }

    /// Binds `name` in the innermost scope for the rest of the block.
    pub(super) fn bind(&mut self, name: &str, val: Val) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string(), val);
        }
    }

    /// Records an updated `size` output so later unshadowed reads of `size` see it.
    pub(super) fn set_current_size(&mut self, val: Val) {
        self.current_size = Some(val);
    }

    /// Emits an ISA op node into [`Self::func`] (enforcing pre-fold `VM_MAX_STEPS`).
    pub(super) fn emit_op(
        &mut self,
        op: &'static OpInfo,
        args: &[ValueId],
        imm: u32,
        ty: Ty,
    ) -> Result<Val, ScriptError> {
        let id = self.func.push_isa(op, args, imm, ty)?;
        Ok(Val { id, ty })
    }

    /// Emits the structural ISA op `name`.
    pub(super) fn emit_by_name(
        &mut self,
        name: &str,
        args: &[ValueId],
        imm: u32,
        ty: Ty,
    ) -> Result<Val, ScriptError> {
        let op = op_by_name(name)?;
        self.emit_op(op, args, imm, ty)
    }

    /// Emits a scalar constant node.
    pub(super) fn constant(&mut self, value: f32) -> Result<Val, ScriptError> {
        let id = self.func.push_const_scalar(value)?;
        Ok(Val { id, ty: Ty::Scalar })
    }

    /// Emits a built-in input node.
    pub(super) fn input(&mut self, inp: InputId, ty: Ty) -> Result<Val, ScriptError> {
        let id = self.func.push_input(inp, ty)?;
        Ok(Val { id, ty })
    }

    /// Splats lane `lane` of `v` into a scalar SSA value.
    fn splat_lane(&mut self, v: ValueId, lane: u8) -> Result<ValueId, ScriptError> {
        Ok(self
            .emit_by_name("swizzle", &[v], u32::from(lane) * 0x55, Ty::Scalar)?
            .id)
    }

    /// Assembles `lanes` `(value, component)` into one value with `combine`.
    fn combine_lanes(&mut self, lanes: &[(Val, u8)], ty: Ty) -> Result<Val, ScriptError> {
        let mut ids = Vec::with_capacity(4);
        for &(v, k) in lanes {
            if k == 0 {
                ids.push(v.id);
            } else {
                ids.push(self.splat_lane(v.id, k)?);
            }
        }
        let last = ids.last().copied().unwrap_or(ValueId(0));
        ids.resize(4, last);
        self.emit_by_name("combine", &ids, 0, ty)
    }

    /// Extends a `vec2` to four defined lanes (zeros in `.zw`) for non-componentwise ops.
    fn pad_vec2(&mut self, v: Val) -> Result<Val, ScriptError> {
        let zero = self.constant(0.0)?;
        self.combine_lanes(&[(v, 0), (v, 1), (zero, 0), (zero, 0)], Ty::Vec4)
    }

    /// Applies a binary operator to two lowered operands.
    pub(super) fn binary(
        &mut self,
        op: BinOp,
        l: Val,
        r: Val,
        at: (u32, u32),
    ) -> Result<Val, ScriptError> {
        let (name, swap) = match op {
            BinOp::Add => ("add", false),
            BinOp::Sub => ("sub", false),
            BinOp::Mul => ("mul", false),
            BinOp::Div => ("div", false),
            BinOp::Lt => ("lt", false),
            BinOp::Gt => ("lt", true),
            BinOp::Le => ("step", false),
            BinOp::Ge => ("step", true),
        };
        let ty = broadcast_ty(&[l.ty, r.ty], at)?;
        let args = if swap { [r.id, l.id] } else { [l.id, r.id] };
        self.emit_by_name(name, &args, 0, ty)
    }

    fn is_bound(&self, name: &str) -> bool {
        self.scopes.last().is_some_and(|s| s.contains_key(name))
            || self.params.iter().any(|p| p.name == name)
    }

    fn ident(&mut self, node: &Ast, name: &str) -> Result<Val, ScriptError> {
        if let Some(&v) = self.scopes.last().and_then(|s| s.get(name)) {
            return Ok(v);
        }
        if let Some(i) = self.params.iter().position(|p| p.name == name) {
            let idx = u8::try_from(i)
                .map_err(|_| ScriptError::Limit("parameter register".to_string()))?;
            return self.input(InputId::Param(idx), self.params[i].ty);
        }
        match name {
            "PI" => return self.constant(PI),
            "TAU" => return self.constant(TAU),
            _ => {}
        }
        if self.mode == Mode::Point && name == "size" {
            if let Some(v) = self.current_size {
                return Ok(v);
            }
        }
        if let Some(inp) = InputId::lookup("", name) {
            if self.mode == Mode::Host && inp != InputId::Time {
                return Err(type_err(
                    pos_of(node),
                    format!("point input `{name}` is not available in a timeline expression"),
                ));
            }
            if inp == InputId::Time {
                self.reads_time = true;
            }
            return self.input(inp, inp.default_ty());
        }
        Err(type_err(
            pos_of(node),
            format!("unknown identifier `{name}`"),
        ))
    }

    fn try_input_member(
        &mut self,
        node: &Ast,
        base: &Ast,
        name: &str,
    ) -> Result<Option<Val>, ScriptError> {
        if let AstKind::Ident(ns) = &base.kind {
            if (ns == "a" || ns == "b") && !self.is_bound(ns) {
                let at = pos_of(node);
                let inp = InputId::lookup(ns, name)
                    .ok_or_else(|| type_err(at, format!("unknown input `{ns}.{name}`")))?;
                if self.mode == Mode::Host {
                    return Err(type_err(
                        at,
                        format!(
                            "point input `{ns}.{name}` is not available in a timeline expression"
                        ),
                    ));
                }
                self.uses_b |= ns == "b";
                return self.input(inp, inp.default_ty()).map(Some);
            }
        }
        Ok(None)
    }

    /// Selects components `idx` of `v`; the result type follows the count.
    fn swizzle(&mut self, v: Val, idx: &[u8], at: (u32, u32)) -> Result<Val, ScriptError> {
        let n = ncomp(v.ty);
        if let Some(bad) = idx.iter().find(|i| usize::from(**i) >= n) {
            return Err(type_err(
                at,
                format!(
                    "component {} does not exist on a {:?}",
                    ["x", "y", "z", "w"][usize::from(*bad)],
                    v.ty
                ),
            ));
        }
        let ty = ty_of(idx.len()).unwrap_or(Ty::Vec4);
        if v.ty == Ty::Scalar {
            return Ok(Val { id: v.id, ty });
        }
        if idx.len() >= 2 && idx.iter().zip(0u8..).all(|(i, k)| *i == k) {
            return Ok(Val { id: v.id, ty });
        }
        let last = idx.last().copied().unwrap_or(0);
        let packed = idx
            .iter()
            .chain(std::iter::repeat(&last))
            .take(4)
            .fold((0u32, 0u32), |(acc, shift), i| {
                (acc | (u32::from(*i) << shift), shift + 2)
            })
            .0;
        self.emit_by_name("swizzle", &[v.id], packed, ty)
    }
}
