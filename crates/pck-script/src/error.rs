//! Typed script errors with source positions.

use pck_core::CoreError;

/// Everything that can go wrong while compiling or running a script.
#[derive(Debug, thiserror::Error)]
pub enum ScriptError {
    /// The source text is not valid script syntax.
    #[error("parse error at {line}:{col}: {message}")]
    Parse {
        /// 1-based line.
        line: u32,
        /// 1-based column.
        col: u32,
        /// What was expected or found.
        message: String,
    },
    /// The source parses but is ill-typed or refers to unknown names.
    #[error("type error at {line}:{col}: {message}")]
    Type {
        /// 1-based line.
        line: u32,
        /// 1-based column.
        col: u32,
        /// What is wrong.
        message: String,
    },
    /// A fixed resource limit was exceeded (params, registers, instructions, inline depth).
    #[error("script limit exceeded: {0}")]
    Limit(String),
    /// The generated program was rejected by the shared ISA.
    #[error("invalid program: {0}")]
    Core(#[from] CoreError),
}
