//! The error type of the `pck` binary: typed engine errors plus command-line and file failures.

use pck_engine::EngineError;

/// Everything a `pck` command can fail with.
#[derive(Debug, thiserror::Error)]
pub enum CliError {
    /// The engine (or a subsystem below it) reported an error.
    #[error(transparent)]
    Engine(#[from] EngineError),
    /// The arguments are inconsistent in a way the argument parser cannot express.
    #[error("usage: {0}")]
    Usage(String),
    /// Reading or writing a file failed.
    #[error("{path}: {source}")]
    File {
        /// Path that failed.
        path: String,
        /// Underlying error.
        source: std::io::Error,
    },
    /// Encoding an output image failed.
    #[error("image {path}: {message}")]
    Image {
        /// Path that failed.
        path: String,
        /// Encoder message.
        message: String,
    },
    /// The window system or the presentation surface failed.
    #[error("window: {0}")]
    Window(String),
    /// A measurement ran to completion and at least one of its checks failed.
    #[error("{0} check(s) failed")]
    ChecksFailed(usize),
}

/// Result of a `pck` command.
pub type CliResult = Result<(), CliError>;
