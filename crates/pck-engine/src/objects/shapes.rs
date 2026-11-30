//! Shared word-heap slots of the object table (shape code, constant pools), entry creation and
//! in-place script replacement.
//!
//! Code and pool slots are reference counted by the objects using them. When the last user goes
//! (an object's script was replaced), the heap range is recycled for the next upload of the same
//! length and the shape leaves [`ObjectTable::programs`], so replacing scripts any number of
//! times keeps the heap and the program list bounded by what is in use.

use pck_core::abi::NONE;
use pck_gpu::scene::SceneBuffers;
use pck_gpu::GpuContext;
use pck_script::runtime::ObjectId;
use pck_script::CompiledScript;

use super::{Entry, ObjectTable, ProgramInfo};
use crate::error::EngineError;
use crate::scene::{BlendDesc, ObjectDesc};

/// A heap range shared by the objects that reference it.
pub(super) struct Shared {
    base: u32,
    len: usize,
    refs: u32,
}

/// Uploads `words` into the smallest freed range that holds them, else appends. Returns the
/// base and the capacity of the range, which its owner frees as a whole.
fn alloc(
    free: &mut Vec<(u32, usize)>,
    ctx: &GpuContext,
    scene: &mut SceneBuffers,
    words: &[u32],
) -> Result<(u32, usize), EngineError> {
    let best = free
        .iter()
        .enumerate()
        .filter(|(_, (_, len))| *len >= words.len())
        .min_by_key(|(_, (_, len))| *len)
        .map(|(i, _)| i);
    if let Some(i) = best {
        let (base, cap) = free[i];
        scene.update_words(ctx, base, words)?;
        free.swap_remove(i);
        return Ok((base, cap));
    }
    Ok((scene.add_words(ctx, words)?, words.len()))
}

impl ObjectTable {
    /// Takes a reference on the code and pool slots of `script`, uploading what is new.
    /// Returns `(code_base, pool_base)`; on error nothing stays referenced.
    pub(super) fn acquire_script(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        script: &CompiledScript,
    ) -> Result<(u32, u32), EngineError> {
        let point = &script.point;
        let mut code_base = 0;
        if !point.code.is_empty() {
            code_base = match self.code_bases.get_mut(&point.shape_hash) {
                Some(slot) => {
                    slot.refs += 1;
                    slot.base
                }
                None => {
                    let (base, cap) = alloc(&mut self.free_ranges, ctx, scene, &point.code)?;
                    self.code_bases.insert(
                        point.shape_hash,
                        Shared {
                            base,
                            len: cap,
                            refs: 1,
                        },
                    );
                    self.programs.push(ProgramInfo {
                        shape_hash: point.shape_hash,
                        code: point.code.clone(),
                    });
                    base
                }
            };
        }
        let mut pool_base = NONE;
        if !point.pool.is_empty() {
            let base = match self.pool_bases.get_mut(&point.pool) {
                Some(slot) => {
                    slot.refs += 1;
                    Ok(slot.base)
                }
                None => alloc(&mut self.free_ranges, ctx, scene, &point.pool).map(|(base, cap)| {
                    self.pool_bases.insert(
                        point.pool.clone(),
                        Shared {
                            base,
                            len: cap,
                            refs: 1,
                        },
                    );
                    base
                }),
            };
            match base {
                Ok(base) => pool_base = base,
                Err(e) => {
                    self.release_code((!point.code.is_empty()).then_some(point.shape_hash));
                    return Err(e);
                }
            }
        }
        Ok((code_base, pool_base))
    }

    /// Drops a reference on a code slot; the last one frees the range and the program.
    fn release_code(&mut self, shape: Option<u64>) {
        let Some(hash) = shape else {
            return;
        };
        let Some(slot) = self.code_bases.get_mut(&hash) else {
            return;
        };
        slot.refs = slot.refs.saturating_sub(1);
        if slot.refs == 0 {
            let (base, len) = (slot.base, slot.len);
            self.code_bases.remove(&hash);
            self.free_ranges.push((base, len));
            self.programs.retain(|p| p.shape_hash != hash);
        }
    }

    /// Drops a reference on a pool slot; the last one frees the range.
    fn release_pool(&mut self, pool: &[u32]) {
        let Some(slot) = self.pool_bases.get_mut(pool) else {
            return;
        };
        slot.refs = slot.refs.saturating_sub(1);
        if slot.refs == 0 {
            let (base, len) = (slot.base, slot.len);
            self.pool_bases.remove(pool);
            self.free_ranges.push((base, len));
        }
    }

    /// A fresh entry for `id` with no cached records, permutation or identity map.
    pub(super) fn entry(
        id: ObjectId,
        desc: &ObjectDesc,
        script: &CompiledScript,
        atoms_log2: u32,
        code_base: u32,
        pool_base: u32,
    ) -> Entry {
        let point = &script.point;
        Entry {
            id,
            desc: desc.clone(),
            q: desc.points_per_atom_log2(atoms_log2),
            code_base,
            code_len: point.code.len() as u32,
            pool_base,
            pool: point.pool.clone(),
            shape: (!point.code.is_empty()).then_some(point.shape_hash),
            bound_k: point.bound,
            uses_b: point.uses_b,
            reads_time: point.reads_time,
            perm_base: None,
            perm: None,
            ident_map: None,
            ident_base: None,
            part: None,
            placed: None,
            out_ver: 0,
        }
    }

    /// Recomputes whether the entry ids ascend in table order.
    pub(super) fn refresh_order(&mut self) {
        self.unordered = !self.entries.windows(2).all(|w| w[0].id < w[1].id);
    }

    /// Replaces the script (and description) of object `old` in place and renames it `new`.
    ///
    /// The object keeps its table slot, so its GPU record index and the draw order of the
    /// other objects do not change. The points keep their identity: the identity map and its
    /// reference stay with the entry. The morph permutation in progress is dropped (a morph
    /// that continues is started again by the runtime event of the respawned object); every
    /// cached record part is invalidated. The old script's heap slots are released only after
    /// the new ones are held, so an identical script reuses its slots. On error the table is
    /// unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn rebind(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        old: ObjectId,
        new: ObjectId,
        desc: &ObjectDesc,
        script: &CompiledScript,
        atoms_log2: u32,
    ) -> Result<(), EngineError> {
        let slot = self.slot(old)?;
        if new != old && self.index.contains_key(&new) {
            return Err(EngineError::Config(format!(
                "object id {} is already in the table",
                new.0
            )));
        }
        let (code_base, pool_base) = self.acquire_script(ctx, scene, script)?;
        let mut fresh = Self::entry(new, desc, script, atoms_log2, code_base, pool_base);
        let previous = &mut self.entries[slot];
        fresh.ident_map = previous.ident_map;
        fresh.ident_base = previous.ident_base;
        let old_shape = previous.shape;
        let old_pool = std::mem::take(&mut previous.pool);
        self.entries[slot] = fresh;
        self.index.remove(&old);
        self.index.insert(new, slot);
        self.blends[usize::from(desc.blend == BlendDesc::Additive)] = true;
        self.release_code(old_shape);
        self.release_pool(&old_pool);
        self.refresh_order();
        Ok(())
    }

    /// Replaces only the point program (and description) of object `id` in place without
    /// changing its runtime id or disturbing morph permutations, identity maps or cached asset
    /// handles.
    ///
    /// Acquires the new code and constant-pool heap slots before mutating any state, so an error
    /// leaves the table completely intact. Releases the old code and pool slots only after the
    /// swap, so identical shapes or pools reuse their heap slots without re-uploading. Preserves
    /// [`ObjectTable::ascending`].
    pub fn replace_point(
        &mut self,
        ctx: &GpuContext,
        scene: &mut SceneBuffers,
        id: ObjectId,
        desc: &ObjectDesc,
        script: &CompiledScript,
    ) -> Result<(), EngineError> {
        let slot = self.slot(id)?;
        let (code_base, pool_base) = self.acquire_script(ctx, scene, script)?;
        let point = &script.point;
        let entry = &mut self.entries[slot];
        let old_shape = entry.shape;
        let old_pool = std::mem::replace(&mut entry.pool, point.pool.clone());
        entry.desc = desc.clone();
        entry.code_base = code_base;
        entry.code_len = point.code.len() as u32;
        entry.pool_base = pool_base;
        entry.shape = (!point.code.is_empty()).then_some(point.shape_hash);
        entry.bound_k = point.bound;
        entry.uses_b = point.uses_b;
        entry.reads_time = point.reads_time;
        entry.placed = None;
        entry.out_ver = 0;
        self.blends[usize::from(desc.blend == BlendDesc::Additive)] = true;
        self.release_code(old_shape);
        self.release_pool(&old_pool);
        Ok(())
    }

    /// The table slot (index into the GPU object records) of `id`.
    pub fn slot_of(&self, id: ObjectId) -> Option<usize> {
        self.index.get(&id).copied()
    }

    /// The description the object was added (or last rebound) with.
    pub fn desc(&self, id: ObjectId) -> Option<&ObjectDesc> {
        Some(&self.entries[self.slot_of(id)?].desc)
    }

    /// True when the entry ids ascend in table order, i.e. when the runtime's states (which
    /// iterate in ascending id order) line up with the table entries one to one.
    pub fn ascending(&self) -> bool {
        !self.unordered
    }
}

impl ObjectTable {
    /// Returns every object to its spawn morph state after the runtime restarted: permutations
    /// dropped, identity maps released (their heap ranges recycled by reference count) and all
    /// cached record parts invalidated. Shared code, pools and transports stay uploaded.
    pub fn reset_morphs(&mut self) {
        for slot in 0..self.entries.len() {
            let map = self.entries[slot].ident_map.take();
            self.release_map(map);
            let e = &mut self.entries[slot];
            e.ident_base = None;
            e.perm = None;
            e.perm_base = None;
            e.part = None;
            e.placed = None;
            e.out_ver = 0;
        }
    }
}
