//! Typed engine errors.

use pck_bake::BakeError;
use pck_core::{CoreError, IoError};
use pck_gpu::GpuError;
use pck_script::ScriptError;

/// Everything that can go wrong in the engine layer.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// Import or export failed.
    #[error("io: {0}")]
    Io(#[from] IoError),
    /// Baking or transport failed.
    #[error("bake: {0}")]
    Bake(#[from] BakeError),
    /// A script failed to compile or run.
    #[error("script: {0}")]
    Script(#[from] ScriptError),
    /// The GPU kernel reported an error.
    #[error("gpu: {0}")]
    Gpu(#[from] GpuError),
    /// A core invariant was violated.
    #[error("core: {0}")]
    Core(#[from] CoreError),
    /// The scene file has a version this build does not read.
    #[error("unsupported scene version {found}; this build reads version {supported}")]
    UnsupportedVersion {
        /// Version found in the file.
        found: i64,
        /// Version this build supports.
        supported: i64,
    },
    /// The scene file is syntactically or semantically invalid.
    #[error("invalid scene: {0}")]
    Scene(String),
    /// A referenced asset id does not exist.
    #[error("unknown asset `{0}`")]
    UnknownAsset(String),
    /// A referenced object does not exist.
    #[error("unknown object `{0}`")]
    UnknownObject(String),
    /// An engine or render setting is out of range.
    #[error("invalid configuration: {0}")]
    Config(String),
    /// A file could not be read or written.
    #[error("{path}: {source}")]
    File {
        /// Path that failed.
        path: String,
        /// Underlying error.
        source: std::io::Error,
    },
    /// A background job failed; the message carries the original error text.
    #[error("job failed: {0}")]
    Job(String),
    /// An event log does not match the run it is replayed against.
    #[error("replay mismatch: {0}")]
    Replay(String),
}
