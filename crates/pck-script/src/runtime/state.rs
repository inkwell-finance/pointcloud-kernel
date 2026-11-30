//! Public value types of the runtime: object ids, observable object state, events and the host trait.

use std::sync::Arc;

/// Identifies an object inside a [`super::Runtime`]; ids are sequential from 0 and never reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObjectId(pub u32);

/// Everything the renderer needs to know about one object at the end of a step.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectState {
    /// Object name given at spawn.
    pub name: String,
    /// Asset id currently shown.
    pub source: String,
    /// Morph target while morphing.
    pub target: Option<String>,
    /// Eased morph parameter in `[0, 1)`; 0 when not morphing.
    pub morph_t: f32,
    /// Script parameters `p0..p7`.
    pub params: [[f32; 4]; 8],
    /// Translation.
    pub position: [f32; 3],
    /// Euler XYZ rotation in degrees.
    pub rotation: [f32; 3],
    /// Per-axis scale.
    pub scale: [f32; 3],
    /// Sample density multiplier.
    pub density: f32,
    /// Additive energy multiplier.
    pub energy: f32,
    /// Object-local seconds.
    pub time: f32,
    /// Local clock scale.
    pub speed: f32,
    /// True while paused: no time passes and no task runs.
    pub paused: bool,
    /// True once the root task has ended.
    pub finished: bool,
}

/// Something that happened during a step. Names are shared `Arc<str>`s interned once per
/// script statement, so producing an event never allocates.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// A morph began running.
    MorphStarted {
        /// Object.
        object: ObjectId,
        /// Source asset.
        from: Arc<str>,
        /// Target asset.
        to: Arc<str>,
    },
    /// A morph finished; `to` is now the source.
    MorphCompleted {
        /// Object.
        object: ObjectId,
        /// Previous source asset.
        from: Arc<str>,
        /// New source asset.
        to: Arc<str>,
    },
    /// A `signal` statement ran.
    Signal {
        /// Emitting object.
        object: ObjectId,
        /// Signal name.
        name: Arc<str>,
    },
    /// A `morph` or `load` statement began waiting for an asset.
    AssetRequested {
        /// Requesting object.
        object: ObjectId,
        /// Asset id.
        asset: Arc<str>,
    },
}

/// The runtime's view of the asset system. Called on the stepping thread in ascending object
/// order; `false` means "not yet" and the host is expected to start the work.
pub trait Host {
    /// Is `asset` loaded and ready to render?
    fn asset_ready(&mut self, object: ObjectId, asset: &str) -> bool;
    /// Is the transport from `from` to `to` baked and ready?
    fn transport_ready(&mut self, object: ObjectId, from: &str, to: &str) -> bool;
    /// A counter the host advances whenever an asset or transport becomes ready (a delivery).
    /// While it is unchanged, the runtime does not ask again about a task whose last answer was
    /// "not ready". The value is part of the runtime snapshot, so it must be replay-stable: the
    /// same delivery history must give the same counter. The default, `u64::MAX`, means the
    /// host does not track deliveries: every waiting task is asked every step.
    fn generation(&self) -> u64 {
        u64::MAX
    }
}

/// Options applied when spawning an object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpawnOptions {
    /// Local seconds to pre-advance the object at spawn.
    pub phase: f32,
    /// Initial clock scale.
    pub speed: f32,
    /// Initial position.
    pub position: [f32; 3],
    /// Initial rotation, Euler XYZ degrees.
    pub rotation: [f32; 3],
    /// Initial scale.
    pub scale: [f32; 3],
}

impl Default for SpawnOptions {
    fn default() -> Self {
        Self {
            phase: 0.0,
            speed: 1.0,
            position: [0.0; 3],
            rotation: [0.0; 3],
            scale: [1.0; 3],
        }
    }
}
