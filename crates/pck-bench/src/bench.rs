//! Benchmarks of the acceptance rubric: paced timing, per-frame validity counts, workload R,
//! the N sweep and the address oracle. Workload D, G5 overflow, L and memory benches live in
//! their own submodules.

pub mod address;
pub mod d;
pub use pck_verify::disturb;
pub mod l;
pub mod memory;
pub mod overflow;
pub mod r;
pub mod sweep;
pub mod sysmon;
pub use pck_verify::timing;
pub use pck_verify::validity;
