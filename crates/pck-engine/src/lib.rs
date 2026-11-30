//! pck-engine: the layer that turns scene files, scripts and assets into frames.
//!
//! Scene description and validation, background import/bake/transport jobs with a replayable
//! event log, the asset store, per-object GPU state assembly and the [`Engine`] facade.
//! See `docs/ARCHITECTURE.md` section 9.
//!
//! The subsystem crates are re-exported so an application depends on this crate alone.

pub mod assets;
pub mod camera;
pub mod engine;
pub mod error;
pub mod events;
pub mod jobs;
pub mod objects;
pub mod os;
pub mod pace;
pub mod scene;

pub use engine::{Engine, EngineOptions, EngineStats, PhaseTimes, StepReport};
pub use error::EngineError;

pub use pck_bake as bake;
pub use pck_core as core;
pub use pck_gpu as gpu;
pub use pck_io as io;
pub use pck_script as script;
