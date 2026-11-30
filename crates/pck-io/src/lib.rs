//! pck-io: every way geometry enters or leaves pointcloud-kernel.
//!
//! File importers and exporters behind the [`pck_core::traits::Importer`] and
//! [`pck_core::traits::Exporter`] traits, procedural generators behind
//! [`procedural::Generator`], and the [`Registry`] that dispatches by content sniffing,
//! extension, or `proc:` URI. See `docs/ARCHITECTURE.md` section 5.

mod earcut;
pub mod export;
pub mod formats;
pub mod procedural;
pub mod registry;
pub mod util;

pub use pck_core::error::IoError;
pub use pck_core::traits::{Exporter, ImportOptions, Importer};
pub use registry::Registry;
