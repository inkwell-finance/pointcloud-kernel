//! Typed errors shared across the kernel.

use thiserror::Error;

/// Invariant violations detected by pck-core data structures.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CoreError {
    /// A scene asset violates an invariant (index range, attribute length, finiteness, hierarchy).
    #[error("invalid asset: {0}")]
    InvalidAsset(String),
    /// An atlas violates an invariant.
    #[error("invalid atlas: {0}")]
    InvalidAtlas(String),
    /// A script program is malformed.
    #[error("invalid program: {0}")]
    InvalidProgram(String),
    /// A transport plan is malformed.
    #[error("invalid transport: {0}")]
    InvalidTransport(String),
}

/// Errors produced by importers and exporters.
#[derive(Debug, Error)]
pub enum IoError {
    /// Underlying filesystem or stream failure.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// The requested format or feature is not supported.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// The input could not be parsed.
    #[error("{format} parse error at byte {offset}: {message}")]
    Parse {
        /// Format name, e.g. `"obj"`.
        format: &'static str,
        /// Byte offset (or line number when the format is textual) of the failure.
        offset: u64,
        /// Human-readable description.
        message: String,
    },
    /// The parsed data produced an invalid asset.
    #[error("invalid data: {0}")]
    Invalid(#[from] CoreError),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_messages_are_specific() {
        assert_eq!(
            CoreError::InvalidAsset("bad index".into()).to_string(),
            "invalid asset: bad index"
        );
        let e = IoError::Parse {
            format: "obj",
            offset: 12,
            message: "bad token".into(),
        };
        assert_eq!(e.to_string(), "obj parse error at byte 12: bad token");
    }

    #[test]
    fn from_conversions() {
        let e: IoError = CoreError::InvalidAtlas("x".into()).into();
        assert!(matches!(e, IoError::Invalid(CoreError::InvalidAtlas(_))));
        let io = std::io::Error::new(std::io::ErrorKind::NotFound, "gone");
        let e: IoError = io.into();
        assert!(matches!(e, IoError::Io(_)));
    }
}
