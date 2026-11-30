//! Shared helpers of the code generator: type arithmetic, error construction and swizzle parsing.

use crate::error::ScriptError;
use crate::ir::Ty;
use crate::parser::Ast;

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
