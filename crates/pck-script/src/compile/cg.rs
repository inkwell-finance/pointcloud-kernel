//! Expression code generator shared by point blocks (GPU) and timeline expressions (host).
//!
//! Every value lives in one vec4 register; scalars are splatted. Scratch registers are
//! `r16..r31`; a register is reused as soon as its value has no further use.

mod calls;
mod gen;

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use pck_core::abi::VM_MAX_STEPS;
use pck_core::isa::{self, OpInfo};
use pck_core::CoreError;

use super::util::{broadcast_ty, ncomp, pos_of, ty_of, type_err, InputDef, INPUTS};
use crate::error::ScriptError;
use crate::ir::{ParamDecl, Ty};
use crate::parser::{Ast, AstKind, BinOp, FnDef};

/// First scratch register.
pub(super) const FIRST_TEMP: u8 = 16;
/// First parameter register; parameter `i` is `FIRST_PARAM + i`.
pub(super) const FIRST_PARAM: u8 = 8;
const N_TEMPS: usize = 16;
/// Deepest nesting of inlined function calls.
pub(super) const MAX_INLINE_DEPTH: usize = 32;
/// Maximum expression recursion depth in codegen and timeline blocks.
pub(super) const MAX_DEPTH: usize = 128;
/// Maximum AST nodes visited while generating one expression/block.
const MAX_GEN_WORK: usize = 16_384;
/// Worst-case word length of a `VM_MAX_STEPS`-instruction program (6 words/op).
const MAX_CODE_WORDS: usize = VM_MAX_STEPS as usize * 6;

/// Which side the code runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    /// Timeline expression on the CPU: only params, `time`, `PI`, `TAU`.
    Host,
    /// Per-sample point program: every point input.
    Point,
}

/// Who frees a value's register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Own {
    /// Input register, parameter, or a name bound elsewhere: never freed here.
    Borrowed,
    /// Scratch register owned by this value.
    Temp,
    /// Pinned entry of the constant cache.
    Const,
}

/// A typed value in a register.
#[derive(Clone, Copy, Debug)]
pub(super) struct Val {
    /// Register holding the value.
    pub reg: u8,
    /// Type.
    pub ty: Ty,
    /// Ownership of the register.
    pub own: Own,
}

#[derive(Clone, Copy)]
enum Slot {
    Free,
    Temp,
    Const { bits: u32, pins: u32 },
}

/// Code generator state for one block or one timeline expression.
pub(super) struct Cg<'a> {
    fns: &'a HashMap<String, FnDef>,
    params: &'a [ParamDecl],
    mode: Mode,
    /// Emitted plain bytecode (constants still `const1`).
    pub code: Vec<u32>,
    slots: [Slot; N_TEMPS],
    scopes: Vec<HashMap<String, Val>>,
    /// True once any `b.*` input has been read.
    pub uses_b: bool,
    /// True once the point `time` input (`r7.y`) has been read.
    pub reads_time: bool,
    steps: u32,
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
            code: Vec::new(),
            slots: [Slot::Free; N_TEMPS],
            scopes: vec![HashMap::new()],
            uses_b: false,
            reads_time: false,
            steps: 0,
            gen_depth: 0,
            gen_work: 0,
        }
    }

    /// Forgets every scratch register and every binding: user code is finished.
    pub(super) fn reset_scratch(&mut self) {
        self.slots = [Slot::Free; N_TEMPS];
        self.scopes = vec![HashMap::new()];
    }

    /// Binds `name` in the innermost scope for the rest of the block.
    pub(super) fn bind(&mut self, name: &str, val: Val) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string(), val);
        }
    }

    pub(super) fn emit_op(
        &mut self,
        op: &OpInfo,
        dst: u8,
        regs: &[u8],
        imm: &[u32],
    ) -> Result<(), ScriptError> {
        let next_steps = self.steps + 1;
        let words = 1 + usize::from(op.operands >= 3) + usize::from(op.imm_words);
        if next_steps > VM_MAX_STEPS || self.code.len() + words > MAX_CODE_WORDS {
            return Err(ScriptError::Limit(format!(
                "program exceeds {VM_MAX_STEPS} instructions"
            )));
        }
        self.steps = next_steps;
        isa::encode(op, dst, regs, imm, &mut self.code);
        Ok(())
    }

    /// Emits the structural op `name` (looked up in the table).
    pub(super) fn emit(
        &mut self,
        name: &str,
        dst: u8,
        regs: &[u8],
        imm: &[u32],
    ) -> Result<(), ScriptError> {
        let op = isa::op_by_name(name).ok_or_else(|| {
            ScriptError::Core(CoreError::InvalidProgram(format!(
                "op table has no `{name}`"
            )))
        })?;
        self.emit_op(op, dst, regs, imm)
    }

    /// Allocates a scratch register, evicting an unpinned cached constant if none is free.
    pub(super) fn alloc(&mut self) -> Result<u8, ScriptError> {
        let idx = self
            .slots
            .iter()
            .position(|s| matches!(s, Slot::Free))
            .or_else(|| {
                self.slots
                    .iter()
                    .position(|s| matches!(s, Slot::Const { pins: 0, .. }))
            })
            .ok_or_else(|| ScriptError::Limit("out of scratch registers (r16..r31)".to_string()))?;
        self.slots[idx] = Slot::Temp;
        let idx =
            u8::try_from(idx).map_err(|_| ScriptError::Limit("register index".to_string()))?;
        Ok(FIRST_TEMP + idx)
    }

    /// Gives back what `v` owns.
    pub(super) fn release(&mut self, v: Val) {
        let Some(slot) = v
            .reg
            .checked_sub(FIRST_TEMP)
            .and_then(|i| self.slots.get_mut(usize::from(i)))
        else {
            return;
        };
        match v.own {
            Own::Temp => *slot = Slot::Free,
            Own::Const => {
                if let Slot::Const { pins, .. } = slot {
                    *pins = pins.saturating_sub(1);
                }
            }
            Own::Borrowed => {}
        }
    }

    /// A scalar constant, shared with earlier identical constants while one is still cached.
    pub(super) fn constant(&mut self, value: f32) -> Result<Val, ScriptError> {
        let bits = value.to_bits();
        let hit = self
            .slots
            .iter()
            .position(|s| matches!(s, Slot::Const { bits: b, .. } if *b == bits));
        if let Some(i) = hit {
            if let Slot::Const { pins, .. } = &mut self.slots[i] {
                *pins += 1;
            }
            let reg = FIRST_TEMP + u8::try_from(i).unwrap_or(0);
            return Ok(Val {
                reg,
                ty: Ty::Scalar,
                own: Own::Const,
            });
        }
        let reg = self.alloc()?;
        if let Some(slot) = self.slots.get_mut(usize::from(reg - FIRST_TEMP)) {
            *slot = Slot::Const { bits, pins: 1 };
        }
        self.emit("const1", reg, &[], &[bits])?;
        Ok(Val {
            reg,
            ty: Ty::Scalar,
            own: Own::Const,
        })
    }

    /// `reg`'s lane `lane` splatted into a fresh scalar temporary.
    pub(super) fn splat_lane(&mut self, reg: u8, lane: u8) -> Result<Val, ScriptError> {
        let dst = self.alloc()?;
        self.emit("swizzle", dst, &[reg], &[u32::from(lane) * 0x55])?;
        Ok(Val {
            reg: dst,
            ty: Ty::Scalar,
            own: Own::Temp,
        })
    }

    /// A fresh temporary holding a copy of `v`.
    pub(super) fn copy(&mut self, v: Val) -> Result<Val, ScriptError> {
        let dst = self.alloc()?;
        self.emit("mov", dst, &[v.reg], &[])?;
        Ok(Val {
            reg: dst,
            ty: v.ty,
            own: Own::Temp,
        })
    }

    /// Assembles `lanes` (value, component) into one register with `combine`; releases `srcs`.
    fn combine_lanes(
        &mut self,
        lanes: &[(Val, u8)],
        srcs: &[Val],
        ty: Ty,
    ) -> Result<Val, ScriptError> {
        let mut regs = Vec::with_capacity(4);
        let mut temps = Vec::new();
        for (v, k) in lanes {
            if *k == 0 {
                regs.push(v.reg);
            } else {
                let t = self.splat_lane(v.reg, *k)?;
                regs.push(t.reg);
                temps.push(t);
            }
        }
        let last = regs.last().copied().unwrap_or(0);
        regs.resize(4, last);
        for t in temps {
            self.release(t);
        }
        for s in srcs {
            self.release(*s);
        }
        let dst = self.alloc()?;
        self.emit("combine", dst, &regs, &[])?;
        Ok(Val {
            reg: dst,
            ty,
            own: Own::Temp,
        })
    }

    /// Extends a vec2 to four defined lanes (zeros after the second) and releases it.
    fn pad_vec2(&mut self, v: Val) -> Result<Val, ScriptError> {
        let zero = self.constant(0.0)?;
        self.combine_lanes(
            &[(v, 0), (v, 1), (zero, 0), (zero, 0)],
            &[v, zero],
            Ty::Vec4,
        )
    }

    /// Applies a binary operator to two generated operands; releases both.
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
        let regs = if swap { [r.reg, l.reg] } else { [l.reg, r.reg] };
        self.release(l);
        self.release(r);
        let dst = self.alloc()?;
        self.emit(name, dst, &regs, &[])?;
        Ok(Val {
            reg: dst,
            ty,
            own: Own::Temp,
        })
    }

    fn is_bound(&self, name: &str) -> bool {
        self.scopes.last().is_some_and(|s| s.contains_key(name))
            || self.params.iter().any(|p| p.name == name)
    }

    fn read_input(&mut self, def: &InputDef) -> Result<Val, ScriptError> {
        if def.reg == 7 && def.lane == Some(1) {
            self.reads_time = true;
        }
        match def.lane {
            None => Ok(Val {
                reg: def.reg,
                ty: def.ty,
                own: Own::Borrowed,
            }),
            Some(k) => self.splat_lane(def.reg, k),
        }
    }

    fn ident(&mut self, node: &Ast, name: &str) -> Result<Val, ScriptError> {
        if let Some(v) = self.scopes.last().and_then(|s| s.get(name)) {
            return Ok(Val {
                own: Own::Borrowed,
                ..*v
            });
        }
        let param = self.params.iter().position(|p| p.name == name);
        if let Some(i) = param {
            let reg = u8::try_from(i)
                .ok()
                .and_then(|i| FIRST_PARAM.checked_add(i))
                .ok_or_else(|| ScriptError::Limit("parameter register".to_string()))?;
            return Ok(Val {
                reg,
                ty: self.params[i].ty,
                own: Own::Borrowed,
            });
        }
        match name {
            "PI" => return self.constant(PI),
            "TAU" => return self.constant(TAU),
            _ => {}
        }
        if let Some(def) = INPUTS.iter().find(|d| d.ns.is_empty() && d.name == name) {
            if self.mode == Mode::Host && name != "time" {
                return Err(type_err(
                    pos_of(node),
                    format!("point input `{name}` is not available in a timeline expression"),
                ));
            }
            return self.read_input(def);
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
                let def = INPUTS
                    .iter()
                    .find(|d| d.ns == ns && d.name == name)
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
                return self.read_input(def).map(Some);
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
        if idx.len() == n && idx.iter().zip(0u8..).all(|(i, k)| *i == k) {
            return Ok(Val { ty, ..v });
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
        self.release(v);
        let dst = self.alloc()?;
        self.emit("swizzle", dst, &[v.reg], &[packed])?;
        Ok(Val {
            reg: dst,
            ty,
            own: Own::Temp,
        })
    }
}
