//! Per-object GPU state: the object table, shared program/pool/permutation heap slots and the
//! per-frame assembly of `GpuObject` records.
//!
//! The table owns what lives for the whole run (script code and constant pools in the word
//! heap, morph permutations, identity maps). [`ObjectTable::build`] turns the runtime's
//! observable [`ObjectState`]s plus the camera into the `GpuObject` array of one frame.
//! See `docs/ARCHITECTURE.md` sections 4.2, 4.6, 7.5 and 9.

mod build;
mod shapes;

use std::collections::HashMap;
use std::sync::Arc;

use pck_core::abi::GpuObject;
use pck_core::transport::Transport;
use pck_gpu::passes::raster::Program;
use pck_gpu::scene::SceneBuffers;
use pck_gpu::GpuContext;
use pck_script::runtime::{Event, ObjectId, ObjectState};
use pck_script::CompiledScript;

use crate::assets::AssetStore;
use crate::camera::Camera;
use crate::error::EngineError;
use crate::scene::{BlendDesc, ObjectDesc, RenderDesc};

/// Identifies one raster/evaluation group of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GroupKey {
    /// True for additive blending.
    pub additive: bool,
    /// Point program pipeline this group runs (`Unscripted`, `Vm`, or `Jit(hash)`).
    pub program: Program,
}

/// Everything a frame update reads besides the object states.
pub struct FrameInputs<'a> {
    /// The asset store.
    pub assets: &'a AssetStore,
    /// The camera.
    pub camera: &'a Camera,
    /// Render settings.
    pub render: &'a RenderDesc,
    /// Whether the specialized program of a `(shape_hash, additive)` pair has every raster variant
    /// needed for the current frame installed.
    pub jit_ready: &'a dyn Fn(u64, bool) -> bool,
    /// Changes whenever an asset becomes ready or a transport is installed; cached
    /// asset-dependent results of objects whose assets were already resolved stay valid, the
    /// others are looked up again.
    pub asset_epoch: u64,
    /// Treat a morph at `t <= 0` as the pure source field (target stripped).
    pub canonical: bool,
}

/// The result of [`ObjectTable::update`].
#[derive(Clone, Debug, Default)]
pub struct FrameObjects {
    /// One record per table entry, in table order.
    pub objects: Vec<GpuObject>,
    /// `groups[i]` is the key of group index `i`.
    pub groups: Vec<GroupKey>,
    /// Total node instances over all objects.
    pub instance_count: u32,
    /// Sum of `2^(P + q)` over the drawn objects.
    pub logical_points: u128,
    /// Sum of the prims of every distinct asset referenced by an object with a ready atlas.
    pub resident_prims: u64,
    /// Objects with at least one node instance.
    pub visible_objects: u32,
}

/// A distinct non-empty shape program, for the kernel's JIT requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramInfo {
    /// `isa::shape_hash` of the program.
    pub shape_hash: u64,
    /// The shape bytecode.
    pub code: Vec<u32>,
}

/// Run-long state of one object.
struct Entry {
    id: ObjectId,
    desc: ObjectDesc,
    q: u32,
    code_base: u32,
    code_len: u32,
    pool_base: u32,
    /// The constant pool the object references (its key in `pool_bases`).
    pool: Vec<u32>,
    /// Shape hash when the script has code.
    shape: Option<u64>,
    bound_k: f32,
    /// The shape program reads `b.*` inputs, so B matters even at morph parameter 0.
    uses_b: bool,
    /// The shape program reads `time` (`r7.y`), so advancing `anim[1]` invalidates accumulation.
    reads_time: bool,
    perm_base: Option<u32>,
    perm: Option<Arc<Transport>>,
    /// Shared identity map this object uses (`None` = identity permutation, no map).
    ident_map: Option<usize>,
    ident_base: Option<u32>,
    /// Cached asset-dependent part of the record (see `build.rs`).
    part: Option<build::AssetPart>,
    /// Cached placement-dependent part of the record.
    placed: Option<build::Placed>,
    /// Version of the placement part the output slot currently holds (`0` = none).
    out_ver: u64,
}

/// Permutation cache key: `(from, to, fitted, identity of the transport Arc)`.
type PermKey = (Arc<str>, Arc<str>, bool, usize);
/// Permutation cache value: heap base of the uploaded words and the transport kept alive.
type PermSlot = (u32, Arc<Transport>);

/// One shared identity map: its words, where they live in the word heap and how many objects
/// use it. Policy: a map is kept while any object references it; when the last reference goes
/// its heap range is recycled, so the heap holds at most the maps referenced at one time (one
/// per distinct composition in flight) however many morph cycles run.
struct MapSlot {
    words: Vec<u32>,
    base: u32,
    refs: u32,
    live: bool,
}

/// All objects of a scene and the heap slots they share.
#[derive(Default)]
pub struct ObjectTable {
    entries: Vec<Entry>,
    index: HashMap<ObjectId, usize>,
    code_bases: HashMap<u64, shapes::Shared>,
    pool_bases: HashMap<Vec<u32>, shapes::Shared>,
    perm_bases: HashMap<PermKey, PermSlot>,
    programs: Vec<ProgramInfo>,
    /// Whether any object blends `[opaque, additive]`.
    blends: [bool; 2],
    /// Output buffers of the last update, reused across frames.
    frame: FrameObjects,
    /// Camera and render settings of the last update (placement cache key).
    view: Option<(Camera, RenderDesc)>,
    /// Increments whenever `view` changes.
    view_epoch: u64,
    /// Generation counter of asset-dependent cache parts.
    next_gen: u64,
    /// Epoch counter of the compatibility `build`.
    legacy_epoch: u64,
    /// Shared composed identity maps (content-addressed by composition, deduplicated by content).
    maps: Vec<MapSlot>,
    /// `(previous map, transport identity) -> composed map`; `None` is the identity permutation.
    composed: HashMap<(Option<usize>, usize), Option<usize>>,
    /// Heap ranges `(base, length)` of freed maps, reused for new maps of the same length.
    free_ranges: Vec<(u32, usize)>,
    /// True when the ids of the entries are not ascending in table order.
    unordered: bool,
}

impl ObjectTable {
    /// An empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an object: uploads its shape code and constant pool once per distinct content.
    ///
    /// `q` is `desc.points_per_atom_log2(atoms_log2)`, which caps at 31 when `points` asks for
    /// more than `2^(atoms_log2 + 31)` points. A failed upload leaves the table unchanged.
    pub fn add(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        desc: &ObjectDesc,
        script: &CompiledScript,
        id: ObjectId,
        atoms_log2: u32,
    ) -> Result<(), EngineError> {
        if self.index.contains_key(&id) {
            return Err(EngineError::Config(format!(
                "object id {} is already in the table",
                id.0
            )));
        }
        let (code_base, pool_base) = self.acquire_script(ctx, scene, script)?;
        self.blends[usize::from(desc.blend == BlendDesc::Additive)] = true;
        self.index.insert(id, self.entries.len());
        let entry = Self::entry(id, desc, script, atoms_log2, code_base, pool_base);
        self.entries.push(entry);
        self.refresh_order();
        Ok(())
    }

    /// Number of objects.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the table has no objects.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// True when the object at table slot `slot` has a point program that reads `time`.
    pub fn reads_time(&self, slot: usize) -> bool {
        self.entries.get(slot).is_some_and(|e| e.reads_time)
    }

    /// Distinct non-empty shape programs in first-use order.
    pub fn programs(&self) -> Vec<ProgramInfo> {
        self.programs.clone()
    }

    /// Returns `(has_opaque, has_additive)` across all objects using `shape_hash`.
    pub fn program_blends(&self, shape_hash: u64) -> (bool, bool) {
        let mut has_opaque = false;
        let mut has_additive = false;
        for entry in &self.entries {
            if entry.shape == Some(shape_hash) {
                if entry.desc.blend == BlendDesc::Additive {
                    has_additive = true;
                } else {
                    has_opaque = true;
                }
            }
        }
        (has_opaque, has_additive)
    }

    /// Runtime id and name of the object at table slot `slot`, if in range.
    pub fn slot_entry(&self, slot: usize) -> Option<(ObjectId, &str)> {
        let entry = self.entries.get(slot)?;
        Some((entry.id, entry.desc.name.as_str()))
    }

    /// Reacts to a runtime event: morph start installs the transport permutation, morph
    /// completion composes the identity map. Other events are ignored.
    pub fn on_event(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        assets: &AssetStore,
        event: &Event,
        render: &RenderDesc,
    ) -> Result<(), EngineError> {
        match event {
            Event::MorphStarted { object, from, to } => {
                let slot = self.slot(*object)?;
                let fitted = self.entries[slot].desc.fit.is_some();
                let transport = assets.transport(from, to, fitted).ok_or_else(|| {
                    EngineError::Config(format!(
                        "no transport from asset `{from}` to asset `{to}` is available"
                    ))
                })?;
                let key = (
                    from.clone(),
                    to.clone(),
                    fitted,
                    Arc::as_ptr(transport) as usize,
                );
                let base = match self.perm_bases.get(&key) {
                    Some((base, _)) => *base,
                    None => {
                        let base = scene.add_words(ctx, &transport.perm)?;
                        // The cache keeps the Arc alive so its address is never reused.
                        self.perm_bases.insert(key, (base, Arc::clone(transport)));
                        base
                    }
                };
                let entry = &mut self.entries[slot];
                entry.perm_base = Some(base);
                entry.perm = Some(Arc::clone(transport));
            }
            Event::MorphCompleted { object, .. } => {
                let slot = self.slot(*object)?;
                let perm = self.entries[slot].perm.take();
                self.entries[slot].perm_base = None;
                if let (true, Some(perm)) = (render.identity_maps, perm) {
                    let prev = self.entries[slot].ident_map;
                    let key = (prev, Arc::as_ptr(&perm) as usize);
                    let next = match self.composed.get(&key) {
                        Some(&next) => next,
                        None => {
                            let before: Vec<u32> = match prev {
                                Some(m) => self.maps[m].words.clone(),
                                None => (0..perm.perm.len() as u32).collect(),
                            };
                            let words = Transport::compose_ident(&before, &perm.perm);
                            let identity = words.iter().enumerate().all(|(i, &w)| w as usize == i);
                            let next = if identity {
                                None
                            } else if let Some(i) =
                                self.maps.iter().position(|m| m.live && m.words == words)
                            {
                                Some(i)
                            } else {
                                Some(self.new_map(ctx, scene, words)?)
                            };
                            self.composed.insert(key, next);
                            next
                        }
                    };
                    self.retain_map(next);
                    self.release_map(prev);
                    let base = next.map(|m| self.maps[m].base);
                    let entry = &mut self.entries[slot];
                    entry.ident_map = next;
                    entry.ident_base = base;
                }
            }
            Event::Signal { .. } | Event::AssetRequested { .. } => {}
        }
        Ok(())
    }

    fn slot(&self, id: ObjectId) -> Result<usize, EngineError> {
        self.index
            .get(&id)
            .copied()
            .ok_or_else(|| EngineError::UnknownObject(format!("#{}", id.0)))
    }

    /// CPU copy of the identity map of `id`; `None` while it is the identity.
    pub fn ident(&self, id: ObjectId) -> Option<&[u32]> {
        let map = self.entries[*self.index.get(&id)?].ident_map?;
        Some(self.maps[map].words.as_slice())
    }

    /// Adds a reference to a shared identity map.
    fn retain_map(&mut self, id: Option<usize>) {
        if let Some(m) = id {
            self.maps[m].refs += 1;
        }
    }

    /// Drops a reference; a map nobody uses any more frees its heap range for reuse and every
    /// composition cache entry that mentions it.
    fn release_map(&mut self, id: Option<usize>) {
        let Some(m) = id else {
            return;
        };
        let slot = &mut self.maps[m];
        slot.refs -= 1;
        if slot.refs == 0 {
            slot.live = false;
            self.free_ranges.push((slot.base, slot.words.len()));
            self.composed
                .retain(|(prev, _), next| *prev != Some(m) && *next != Some(m));
        }
    }

    /// Stores `words` as a new shared map, reusing a freed heap range of the same length when
    /// there is one, and returns its id.
    fn new_map(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        words: Vec<u32>,
    ) -> Result<usize, EngineError> {
        let base = match self
            .free_ranges
            .iter()
            .position(|(_, len)| *len == words.len())
        {
            Some(i) => {
                let (base, _) = self.free_ranges.swap_remove(i);
                scene.update_words(ctx, base, &words)?;
                base
            }
            None => scene.add_words(ctx, &words)?,
        };
        let slot = MapSlot {
            words,
            base,
            refs: 0,
            live: true,
        };
        if let Some(i) = self.maps.iter().position(|m| !m.live) {
            self.maps[i] = slot;
            Ok(i)
        } else {
            self.maps.push(slot);
            Ok(self.maps.len() - 1)
        }
    }

    /// The transport permutation of the morph in progress.
    pub fn perm(&self, id: ObjectId) -> Option<&[u32]> {
        let t = self.entries[*self.index.get(&id)?].perm.as_ref()?;
        Some(&t.perm)
    }

    /// Compatibility form of [`ObjectTable::update`]: states in any order; every call
    /// invalidates the asset-dependent caches of objects whose assets were not ready, and the
    /// result is copied out.
    pub fn build(
        &mut self,
        states: &[(ObjectId, ObjectState)],
        assets: &AssetStore,
        camera: &Camera,
        render: &RenderDesc,
        jit_ready: &dyn Fn(u64) -> bool,
    ) -> FrameObjects {
        self.legacy_epoch += 1;
        let inputs = FrameInputs {
            assets,
            camera,
            render,
            jit_ready: &|hash, _| jit_ready(hash),
            asset_epoch: self.legacy_epoch,
            canonical: false,
        };
        self.update_by_id(states.iter().map(|(id, s)| (*id, s)), &inputs)
            .clone()
    }

    /// Assembles the `GpuObject` array of one frame into the table's own buffers and returns
    /// them. `states` yields one entry per table entry, in table order (`None` for an object
    /// without state). Per-object results are cached; see `build.rs`.
    pub fn update<'a>(
        &mut self,
        states: impl Iterator<Item = Option<&'a ObjectState>>,
        inputs: &FrameInputs<'_>,
    ) -> &FrameObjects {
        build::update(self, states, inputs);
        &self.frame
    }

    /// [`ObjectTable::update`] for states tagged with their object id, in any order.
    pub fn update_by_id<'a>(
        &mut self,
        states: impl Iterator<Item = (ObjectId, &'a ObjectState)>,
        inputs: &FrameInputs<'_>,
    ) -> &FrameObjects {
        let mut by_slot: Vec<Option<&ObjectState>> = vec![None; self.entries.len()];
        for (id, s) in states {
            if let Some(&slot) = self.index.get(&id) {
                by_slot[slot] = Some(s);
            }
        }
        self.update(by_slot.into_iter(), inputs)
    }

    /// The records of the last update.
    pub fn frame(&self) -> &FrameObjects {
        &self.frame
    }
}
