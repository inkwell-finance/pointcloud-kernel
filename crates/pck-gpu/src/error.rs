//! Typed errors of the GPU kernel.

/// Everything that can go wrong in `pck-gpu`.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// No hardware adapter is available.
    #[error("no suitable hardware GPU adapter found")]
    NoAdapter,
    /// The device request failed.
    #[error("device request failed: {0}")]
    RequestDevice(String),
    /// A required feature or limit is missing.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// A shader failed to compose or validate.
    #[error("shader `{name}`: {message}")]
    Shader {
        /// Shader module name.
        name: String,
        /// Compiler or validator message.
        message: String,
    },
    /// An allocation was refused because it would exceed the memory budget.
    #[error(
        "memory budget exceeded: requested {requested} bytes with {live} live, budget {budget}"
    )]
    Budget {
        /// Bytes requested.
        requested: u64,
        /// Bytes live before the request.
        live: u64,
        /// The budget in bytes.
        budget: u64,
    },
    /// A resource would exceed a device limit.
    #[error("{what} of {bytes} bytes exceeds the device limit of {limit} bytes")]
    TooLarge {
        /// What was being sized.
        what: &'static str,
        /// Requested size in bytes.
        bytes: u64,
        /// Limit in bytes.
        limit: u64,
    },
    /// A buffer readback failed.
    #[error("readback failed: {0}")]
    Readback(String),
    /// The caller passed an invalid argument.
    #[error("invalid input: {0}")]
    InvalidInput(String),
}
