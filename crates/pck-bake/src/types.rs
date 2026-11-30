//! Types shared by the bake stages.

use pck_core::abi::GpuPrim;
use pck_core::math::Aabb;

/// How a point cloud's sampling mass is distributed over its points.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PointMass {
    /// Mass `π r²` per surfel: uniform coverage of the reconstructed surface.
    #[default]
    Area,
    /// One unit per input point: preserves the measured point distribution.
    Equal,
}

/// Options for [`crate::bake_asset`].
#[derive(Clone, Debug, PartialEq)]
pub struct BakeOptions {
    /// `P`: the atlas has `2^P` leaf atoms. Valid range 1..=20.
    pub atoms_log2: u32,
    /// Hard cap on geometry prims after subdivision. Input prims are never dropped: an input
    /// larger than the cap is an error, the cap only stops further subdivision.
    pub max_prims: usize,
    /// Neighbour count for surfel normal and radius estimation.
    pub surfel_k: usize,
    /// Subdivide textured triangles until each covers at most 8 texels.
    pub texel_subdivide: bool,
    /// Triangles are subdivided until each has area at most
    /// `total_area / (prims_per_leaf * 2^atoms_log2)`; valid range `0.25..=16`. Sampling is exact
    /// for any value; larger values make leaves more compact and cost memory traffic per sample.
    pub prims_per_leaf: f32,
    /// Mass model for point clouds.
    pub point_mass: PointMass,
    /// Worker threads for the parallel stages; 0 = all logical cores.
    pub threads: usize,
}

impl Default for BakeOptions {
    fn default() -> Self {
        Self {
            atoms_log2: 14,
            max_prims: 64_000_000,
            surfel_k: 12,
            texel_subdivide: true,
            prims_per_leaf: 1.0,
            point_mass: PointMass::Area,
            threads: 0,
        }
    }
}

/// Which correspondence [`crate::compute_transport`] builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TransportMode {
    /// Minimise mean squared leaf displacement (exact up to `exact_max`, sparse auction beyond).
    #[default]
    Optimal,
    /// Identity coupling of the two Hilbert orders. Ablation baseline.
    Hilbert,
    /// Identity permutation for inputs with a known 1:1 leaf correspondence.
    Index,
}

/// Options for [`crate::compute_transport`].
#[derive(Clone, Debug, PartialEq)]
pub struct TransportOptions {
    /// Correspondence to build.
    pub mode: TransportMode,
    /// Largest leaf count solved exactly on the full cost matrix.
    pub exact_max: u32,
    /// Leaves per exactly solved block of the multiscale transport, as a power of two.
    pub block_log2: u32,
    /// Refinement sweeps of the multiscale transport above `exact_max`.
    pub sweeps: u32,
}

impl Default for TransportOptions {
    fn default() -> Self {
        Self {
            mode: TransportMode::Optimal,
            exact_max: 2048,
            block_log2: 6,
            sweeps: 6,
        }
    }
}

/// A flattened asset: geometry prims in 3D Hilbert order with their sampling mass.
///
/// Invariants: the three vectors have equal length; every mass is finite and positive;
/// `surfel[i]` tells whether `prims[i]` is a surfel (true) or a triangle (false).
#[derive(Clone, Debug)]
pub struct Soup {
    /// Geometry prims, Hilbert-sorted by centroid.
    pub prims: Vec<GpuPrim>,
    /// Per prim: surfel (true) or triangle (false).
    pub surfel: Vec<bool>,
    /// Per prim: sampling mass (area times weight), f64 for stable accumulation.
    pub mass: Vec<f64>,
    /// Bounds of all prim geometry.
    pub bounds: Aabb,
}
