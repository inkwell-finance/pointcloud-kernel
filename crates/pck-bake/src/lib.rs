//! pck-bake: turns an imported asset into a GPU-ready atlas and computes morph transport.
//!
//! Pipeline: [`build_soup`] flattens, subdivides, estimates surfels and Hilbert-sorts;
//! [`bake_soup`] cuts the mass into equal atoms, builds the hierarchy and proxies.
//! [`compute_transport`] matches the atoms of two atlases. See `docs/ARCHITECTURE.md` section 6.

pub mod atoms;
pub mod bake;
pub mod error;
pub mod exact;
pub mod hilbert;
pub mod proxy;
pub mod soup;
pub mod subdivide;
pub mod surfel;
pub mod transport;
pub mod types;

pub use bake::{bake_asset, bake_soup};
pub use error::BakeError;
pub use soup::build_soup;
pub use transport::compute_transport;
pub use types::{BakeOptions, Soup, TransportOptions};
