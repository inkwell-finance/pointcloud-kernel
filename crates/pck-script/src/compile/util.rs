//! Shared helpers of the code generator: the point input table, type arithmetic, error
//! construction and swizzle parsing.

use pck_core::abi::VM_MAX_STEPS;
use pck_core::isa;

use crate::error::ScriptError;
use crate::ir::Ty;
use crate::parser::Ast;

pub(super) struct InputDef {
    pub ns: &'static str,
    pub name: &'static str,
    pub reg: u8,
    pub ty: Ty,
    pub lane: Option<u8>,
}

const fn input(
    ns: &'static str,
    name: &'static str,
    reg: u8,
    ty: Ty,
    lane: Option<u8>,
) -> InputDef {
    InputDef {
        ns,
        name,
        reg,
        ty,
        lane,
    }
}

/// The point I/O contract (ARCHITECTURE section 4.7).
pub(super) const INPUTS: &[InputDef] = &[
    input("a", "pos", 0, Ty::Vec3, None),
    input("a", "normal", 1, Ty::Vec3, None),
    input("a", "color", 2, Ty::Vec3, None),
    input("a", "alpha", 2, Ty::Scalar, Some(3)),
    input("b", "pos", 3, Ty::Vec3, None),
    input("b", "normal", 4, Ty::Vec3, None),
    input("b", "color", 5, Ty::Vec3, None),
    input("b", "alpha", 5, Ty::Scalar, Some(3)),
    input("", "seed", 6, Ty::Vec4, None),
    input("", "t", 7, Ty::Scalar, Some(0)),
    input("", "time", 7, Ty::Scalar, Some(1)),
    input("", "u_atom", 7, Ty::Scalar, Some(2)),
    input("", "u_point", 7, Ty::Scalar, Some(3)),
    input("", "size", 0, Ty::Scalar, Some(3)),
];

/// Number of components of a type.
pub(super) fn ncomp(ty: Ty) -> usize {
    match ty {
        Ty::Scalar => 1,
        Ty::Vec2 => 2,
        Ty::Vec3 => 3,
        Ty::Vec4 => 4,
    }
}

pub(super) fn ty_of(n: usize) -> Option<Ty> {
    match n {
        1 => Some(Ty::Scalar),
        2 => Some(Ty::Vec2),
        3 => Some(Ty::Vec3),
        4 => Some(Ty::Vec4),
        _ => None,
    }
}

/// Builds a [`ScriptError::Type`] at `at` (line, column).
pub(super) fn type_err(at: (u32, u32), message: impl Into<String>) -> ScriptError {
    ScriptError::Type {
        line: at.0,
        col: at.1,
        message: message.into(),
    }
}

pub(super) fn pos_of(a: &Ast) -> (u32, u32) {
    (a.line, a.col)
}

/// The type an operation over `types` produces: the widest, every other one scalar or equal.
pub(super) fn broadcast_ty(types: &[Ty], at: (u32, u32)) -> Result<Ty, ScriptError> {
    let widest = types
        .iter()
        .copied()
        .max_by_key(|t| ncomp(*t))
        .unwrap_or(Ty::Scalar);
    match types.iter().find(|t| **t != Ty::Scalar && **t != widest) {
        Some(other) => Err(type_err(
            at,
            format!(
                "operand types {widest:?} and {other:?} do not match (only a scalar broadcasts)"
            ),
        )),
        None => Ok(widest),
    }
}

/// Checks that `code` stays within the instruction limit of the ISA.
pub(super) fn check_len(code: &[u32]) -> Result<(), ScriptError> {
    let (mut pc, mut count) = (0usize, 0u32);
    while pc < code.len() {
        count += 1;
        if count > VM_MAX_STEPS {
            return Err(ScriptError::Limit(format!(
                "program exceeds {VM_MAX_STEPS} instructions"
            )));
        }
        pc = isa::decode(code, pc)?.1;
    }
    Ok(())
}

/// Maps a swizzle string such as `zy` or `rgb` to component indices.
pub(super) fn swizzle_indices(text: &str, at: (u32, u32)) -> Result<Vec<u8>, ScriptError> {
    let idx = text
        .chars()
        .map(|c| match c {
            'x' | 'r' => Some(0u8),
            'y' | 'g' => Some(1),
            'z' | 'b' => Some(2),
            'w' | 'a' => Some(3),
            _ => None,
        })
        .collect::<Option<Vec<u8>>>();
    match idx {
        Some(i) if (1..=4).contains(&i.len()) => Ok(i),
        _ => Err(type_err(
            at,
            format!("`{text}` is not a swizzle or a known input"),
        )),
    }
}
