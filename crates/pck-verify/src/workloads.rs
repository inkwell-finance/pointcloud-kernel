//! The frozen acceptance workloads R, D(K), V, M and L as reproducible scene builders.
//!
//! Every builder writes its asset files into a caller-supplied directory with deterministic
//! bytes and returns a [`Workload`] whose scene passes `SceneDesc::validate` with absolute
//! asset paths. The recipes follow `docs/RUBRIC.md` section 2 literally; whatever a recipe
//! leaves to the caller is listed in [`Workload::notes`].

mod common;
mod d;
mod glb;
mod l;
mod m;
mod r;
mod shapes;
mod surface;
mod v;

use std::path::PathBuf;

use pck_engine::scene::SceneDesc;

pub use d::workload_d;
pub use l::{workload_l_mesh, workload_l_points};
pub use m::{workload_m, workload_m_assets, workload_m_memory_asset};
pub use r::workload_r;
pub use surface::r_grid;
pub use v::{v_textured_cube_asset, workload_v, VCase};

/// A built workload: its scene, the asset files written and the recipe notes.
#[derive(Clone, Debug)]
pub struct Workload {
    /// Short recipe name, for example `R`, `D64` or `V-cube`.
    pub name: String,
    /// The scene, valid under `SceneDesc::validate`, with absolute asset paths.
    pub scene: SceneDesc,
    /// Asset files written for this workload.
    pub files: Vec<PathBuf>,
    /// What the recipe fixes and what the caller must still vary (camera perturbation,
    /// resolution, hierarchy level, morph parameter).
    pub notes: String,
}
