//! pck-script: one script per object.
//!
//! [`compile()`] turns script source into a [`CompiledScript`]: a GPU point program in the shared
//! ISA and a host-side timeline. [`runtime::Runtime`] steps every object's timeline as an
//! independent cooperative task on its own virtual clock. See `docs/ARCHITECTURE.md` section 8.

pub mod compile;
pub mod error;
pub mod ir;
pub mod lexer;
pub mod parser;
pub mod prelude;
pub mod runtime;

pub use compile::compile;
pub use error::ScriptError;
pub use ir::{CompiledScript, Ease, Expr, ParamDecl, PointProgram, Stmt, Target, Ty};
