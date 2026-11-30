//! pck-core: the shared contract of pointcloud-kernel.
//!
//! Asset model, baked atlas, GPU ABI (one source for Rust and WGSL layouts), bit-exact hashing,
//! the CPU reference sampler that defines what a logical point is, the transport data type, and
//! the script instruction set. See `docs/ARCHITECTURE.md` section 4.

// `gpu_struct!` names this crate as `pck_core` in the bytemuck derive attribute, which must also
// resolve when the macro is used inside this crate.
extern crate self as pck_core;

pub mod abi;
pub mod asset;
pub mod atlas;
pub mod error;
pub mod hash;
pub mod isa;
pub mod math;
pub mod reference;
pub mod sample;
#[cfg(feature = "testing")]
pub mod testing;
pub mod traits;
pub mod transport;

pub use bytemuck;
pub use error::{CoreError, IoError};
pub use glam;
pub use isa::MathProfile;

/// Number of logical CPUs this process may run on: the size of its affinity mask where the
/// system reports one, otherwise the number of logical CPUs. Never 0.
///
/// A process confined to a few cores (a container, a job object, `start /affinity`) must size
/// its thread pools from this, not from the machine's CPU count.
pub fn allowed_cpus() -> usize {
    let logical = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    match core_affinity::get_core_ids() {
        Some(ids) if !ids.is_empty() => ids.len(),
        _ => logical,
    }
}

/// Default worker count for bounded parallel pools: `allowed_cpus().saturating_sub(2).max(1)`,
/// capped by `RAYON_NUM_THREADS` when set to a positive integer.
pub fn bounded_pool_threads() -> usize {
    let auto = allowed_cpus().saturating_sub(2).max(1);
    match std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        Some(cap) => auto.min(cap),
        None => auto,
    }
}
