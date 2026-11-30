//! pck-gpu: the GPU kernel of pointcloud-kernel.
//!
//! Device setup, scene buffers, the shader composer, and the compute passes that evaluate,
//! rasterize, resolve and post-process implicit point fields. See `docs/ARCHITECTURE.md`
//! section 7.

pub mod context;
pub mod error;
pub mod kernel;
pub mod passes;
pub mod post;
pub mod probe;
pub mod profiler;
pub mod records;
pub mod scene;
pub mod shader;
pub mod targets;
pub mod work;

pub use context::{ContextOptions, GpuCaps, GpuContext};
pub use error::GpuError;
pub use kernel::{Blend, FrameParams, FrameStats, GroupDesc, Kernel, KernelConfig, RasterMode};
pub use pck_core::MathProfile;
pub use scene::{AtlasHandle, SceneBuffers};
pub use shader::ShaderComposer;
