//! Typed errors for baking and transport.

use pck_core::CoreError;

/// Everything that can go wrong while baking an atlas or computing a transport.
#[derive(Debug, thiserror::Error)]
pub enum BakeError {
    /// The asset has no geometry with positive mass.
    #[error("asset has no geometry with positive mass")]
    Empty,
    /// A bake or transport option is out of its valid range.
    #[error("invalid option: {0}")]
    InvalidOption(String),
    /// The input asset violates the asset model invariants.
    #[error("invalid asset: {0}")]
    Asset(#[from] CoreError),
    /// The produced atlas failed its own validation; this is a bake bug.
    #[error("baked atlas failed validation: {0}")]
    Atlas(String),
    /// The two atlases given to transport cannot be matched.
    #[error("transport input mismatch: {0}")]
    Transport(String),
}
