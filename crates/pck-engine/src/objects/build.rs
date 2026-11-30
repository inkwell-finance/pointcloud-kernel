//! Per-frame assembly of the `GpuObject` records, the LOD choice and the group assignment.
//!
//! The record of an object is split by what it depends on, and each part is cached in the
//! object's table entry:
//!
//! * [`AssetPart`]: atlas handles, fit transforms and statistics of the source (and target)
//!   asset. Invalidated by a changed source/target name, a new asset epoch (an asset became
//!   ready or a transport was installed), or a changed permutation / identity-map slot.
//! * [`Placed`]: model matrices, bounds, LOD level, visibility and the static record fields.
//!   Invalidated by a new [`AssetPart`], a changed transform or density, or a changed camera or
//!   render setting.
//!
//! Per frame only the dynamic fields (morph phase, time, params, energy), the instance offset
//! and the group index are written. The produced bytes equal what recomputing everything from
//! scratch gives.

use glam::{Mat4, Vec3};
use pck_core::abi::{
    GpuObject, ITEM_SAMPLES, MAX_GROUPS, NONE, OBJ_MORPHING, OBJ_TWO_SIDED, OBJ_UNLIT,
};
use pck_core::math::{normal_matrix_3x4, sphere_merge};
use pck_gpu::passes::raster::Program;
use pck_gpu::AtlasHandle;
use pck_script::runtime::ObjectState;

use super::{Entry, FrameInputs, GroupKey, ObjectTable};
use crate::assets::AssetInfo;
use crate::camera::Camera;
use crate::scene::{BlendDesc, ExecDesc};

/// The fields of an asset's statistics the record needs.
#[derive(Clone, Copy)]
struct Brief {
    fit_center: [f32; 3],
    fit_radius: f32,
    total_area: f64,
    prims: u64,
}

fn brief(info: &AssetInfo) -> Brief {
    Brief {
        fit_center: info.fit_center,
        fit_radius: info.fit_radius,
        total_area: info.total_area,
        prims: info.prims,
    }
}

/// One ready asset as an object sees it.
#[derive(Clone, Copy)]
struct Side {
    handle: AtlasHandle,
    brief: Brief,
    fit: Mat4,
}

/// Asset-dependent part of an object's record (see the module docs).
pub(super) struct AssetPart {
    epoch: u64,
    gen: u64,
    source: String,
    target: Option<String>,
    perm_base: Option<u32>,
    ident_base: Option<u32>,
    a: Option<Side>,
    t: Option<Side>,
}

/// `Entry::out_ver` value of an output slot holding the record of an object without a ready asset.
const BASE_VER: u64 = u64::MAX;

/// Placement-dependent part of an object's record (see the module docs).
pub(super) struct Placed {
    part_gen: u64,
    view_epoch: u64,
    /// Unique version of this placement; an output slot holding it needs only dynamic patches.
    ver: u64,
    transform: [f32; 9],
    density: f32,
    rec: GpuObject,
    drawn: bool,
    logical: u128,
}

/// `T(position) * Rz * Ry * Rx * S(scale)` from the object's current transform.
fn placement(st: &ObjectState) -> Mat4 {
    let r = st.rotation;
    Mat4::from_translation(Vec3::from(st.position))
        * Mat4::from_rotation_z(r[2].to_radians())
        * Mat4::from_rotation_y(r[1].to_radians())
        * Mat4::from_rotation_x(r[0].to_radians())
        * Mat4::from_scale(Vec3::from(st.scale))
}

/// Largest column length of the upper 3x3 of `m`.
fn max_scale(m: &Mat4) -> f32 {
    m.x_axis
        .truncate()
        .length()
        .max(m.y_axis.truncate().length())
        .max(m.z_axis.truncate().length())
}

/// World sphere `[x, y, z, r]` of an asset's fit sphere under `model`.
fn world_sphere(model: &Mat4, b: &Brief) -> [f32; 4] {
    let c = model.transform_point3(Vec3::from(b.fit_center));
    [c.x, c.y, c.z, b.fit_radius * max_scale(model)]
}

/// World units squared per leaf atom: `total_area * s^2 / M`.
fn leaf_area(b: &Brief, s: f32, atoms_log2: u32) -> f32 {
    (b.total_area * f64::from(s) * f64::from(s) / (1u64 << atoms_log2) as f64) as f32
}

/// The group index of `key`, adding it when new. Specialized (`Jit`) and `Unscripted` keys are
/// admitted only while room remains for the `Vm` keys of every blend in the table; otherwise
/// the object falls back to the `Vm` key of its blend, which always fits.
fn group_index(groups: &mut Vec<GroupKey>, key: GroupKey, blends: [bool; 2]) -> u32 {
    let vm = |additive: bool| GroupKey {
        additive,
        program: Program::Vm,
    };
    if let Some(i) = groups.iter().position(|k| *k == key) {
        return i as u32;
    }
    let mut key = key;
    if key.program != Program::Vm {
        let reserved = [false, true]
            .into_iter()
            .filter(|&a| blends[usize::from(a)] && !groups.contains(&vm(a)))
            .count();
        if groups.len() + 1 + reserved > MAX_GROUPS as usize {
            key = vm(key.additive);
            if let Some(i) = groups.iter().position(|k| *k == key) {
                return i as u32;
            }
        }
    }
    groups.push(key);
    (groups.len() - 1) as u32
}

/// Everything about the frame that does not vary per object.
struct Frame<'a> {
    camera: &'a Camera,
    aspect: f32,
    focal: f32,
    spp: f64,
    budget: u64,
}

impl Frame<'_> {
    /// The level whose nodes each receive about `ITEM_SAMPLES` samples.
    fn auto_level(&self, p: u32, area: f64, s: f32, center: Vec3, density: f32) -> u32 {
        let depth = self.camera.view_depth(center).max(self.camera.near);
        let ratio = f64::from(self.focal) / f64::from(depth);
        let mut expected =
            self.spp * area * f64::from(s) * f64::from(s) * ratio * ratio * f64::from(density);
        if self.budget > 0 {
            expected = expected.min(self.budget as f64);
        }
        let m = (1u64 << p) as f64;
        let level = (m * f64::from(ITEM_SAMPLES) / expected.max(1.0))
            .log2()
            .round();
        level.clamp(0.0, f64::from(p)) as u32
    }
}

/// The record of an object that has no state or whose asset is not ready.
fn base_record(entry: &Entry) -> GpuObject {
    let desc = &entry.desc;
    GpuObject {
        ids: [NONE, desc.seed, entry.code_base, entry.code_len],
        mode: [0, u32::from(desc.blend == BlendDesc::Additive), 0, NONE],
        ext: [entry.pool_base, 0, 0, 0],
        lod: [0, 0, 0, entry.q],
        shade: [0.0, 0.0, desc.point_size, 0.0],
        ..GpuObject::default()
    }
}

/// Recomputes the asset part when its key changed; true when it was recomputed.
fn ensure_part(
    entry: &mut Entry,
    source: &str,
    target: Option<&str>,
    inputs: &FrameInputs<'_>,
    next_gen: &mut u64,
) -> bool {
    // An asset only ever goes from unresolved to ready, so a part whose assets are all
    // resolved stays valid across epochs; unresolved parts look again when the epoch moves.
    let valid = entry.part.as_ref().is_some_and(|p| {
        let resolved = p.a.is_some() && (p.target.is_none() || p.t.is_some());
        (p.epoch == inputs.asset_epoch || resolved)
            && p.source == source
            && p.target.as_deref() == target
            && p.perm_base == entry.perm_base
            && p.ident_base == entry.ident_base
    });
    if valid {
        return false;
    }
    *next_gen += 1;
    let side = |name: &str| -> Option<Side> {
        Some(Side {
            handle: inputs.assets.handle(name)?,
            brief: brief(inputs.assets.info(name)?),
            fit: inputs.assets.fit_matrix(name).unwrap_or(Mat4::IDENTITY),
        })
    };
    let a = side(source);
    let t = if a.is_some() {
        target.and_then(side)
    } else {
        None
    };
    entry.part = Some(AssetPart {
        epoch: inputs.asset_epoch,
        gen: *next_gen,
        source: source.to_owned(),
        target: target.map(str::to_owned),
        perm_base: entry.perm_base,
        ident_base: entry.ident_base,
        a,
        t,
    });
    true
}

/// Computes the placement part for the current asset part.
fn make_placed(
    entry: &Entry,
    part: &AssetPart,
    st: &ObjectState,
    frame: &Frame<'_>,
    view_epoch: u64,
    ver: u64,
) -> Option<Placed> {
    let a = part.a.as_ref()?;
    let desc = &entry.desc;
    let mut obj = base_record(entry);
    let morph = part.t.as_ref().zip(part.perm_base);
    let fit_for = |s: &Side| {
        desc.fit
            .map_or(Mat4::IDENTITY, |f| Mat4::from_scale(Vec3::splat(f)) * s.fit)
    };
    let o = placement(st);
    let model_a = o * fit_for(a);
    let s_a = max_scale(&model_a);
    let mut sphere = world_sphere(&model_a, &a.brief);
    let (model_b, handle_b, area_b) = match morph {
        Some((b, base)) => {
            let model_b = o * fit_for(b);
            sphere = sphere_merge(sphere, world_sphere(&model_b, &b.brief));
            obj.ids[0] = base;
            obj.mode[2] |= OBJ_MORPHING;
            let s_b = max_scale(&model_b);
            (
                model_b,
                b.handle,
                leaf_area(&b.brief, s_b, b.handle.atoms_log2),
            )
        }
        None => (
            model_a,
            a.handle,
            leaf_area(&a.brief, s_a, a.handle.atoms_log2),
        ),
    };
    obj.model_a = model_a.to_cols_array_2d();
    obj.model_b = model_b.to_cols_array_2d();
    obj.norm_a = normal_matrix_3x4(&model_a);
    obj.norm_b = normal_matrix_3x4(&model_b);
    obj.atlas_a = a.handle.as_abi();
    obj.atlas_b = handle_b.as_abi();
    if desc.two_sided {
        obj.mode[2] |= OBJ_TWO_SIDED;
    }
    if desc.unlit {
        obj.mode[2] |= OBJ_UNLIT;
    }
    obj.mode[3] = entry.ident_base.unwrap_or(NONE);
    let density = desc.density * st.density;
    let displacement = entry.bound_k * sphere[3];
    obj.anim[2] = density;
    obj.anim[3] = displacement;
    obj.shade = [
        leaf_area(&a.brief, s_a, a.handle.atoms_log2),
        area_b,
        desc.point_size,
        0.0,
    ];
    obj.bound = [sphere[0], sphere[1], sphere[2], sphere[3] + displacement];
    let center = Vec3::new(sphere[0], sphere[1], sphere[2]);
    let p = a.handle.atoms_log2;
    let level = match desc.level {
        Some(l) => l.min(p),
        None => frame.auto_level(p, a.brief.total_area, s_a, center, density),
    };
    let drawn = desc.visible
        && frame
            .camera
            .sphere_visible(center, obj.bound[3], frame.aspect);
    let instances = if drawn {
        (1u64 << p >> level) as u32
    } else {
        0
    };
    obj.lod = [0, level, instances, entry.q];
    Some(Placed {
        part_gen: part.gen,
        view_epoch,
        ver,
        transform: transform_key(st),
        density,
        rec: obj,
        drawn,
        logical: if drawn { 1u128 << (p + entry.q) } else { 0 },
    })
}

fn transform_key(st: &ObjectState) -> [f32; 9] {
    let (p, r, s) = (st.position, st.rotation, st.scale);
    [p[0], p[1], p[2], r[0], r[1], r[2], s[0], s[1], s[2]]
}

/// Brings the cached parts of `entry` up to date for `st`; true when the object has a ready
/// asset and therefore a placement part.
fn prepare(
    entry: &mut Entry,
    st: &ObjectState,
    inputs: &FrameInputs<'_>,
    frame: &Frame<'_>,
    counters: &mut Counters,
) -> bool {
    // A bound target stays bound at any parameter; only a program that never reads `b`
    // renders the pure source at t <= 0 (mix(a, b, 0) = a exactly), so B can be dropped.
    let target = if inputs.canonical && st.morph_t <= 0.0 && !entry.uses_b {
        None
    } else {
        st.target.as_deref()
    };
    if ensure_part(entry, &st.source, target, inputs, &mut counters.next_gen) {
        counters.resident_dirty = true;
    }
    let density = entry.desc.density * st.density;
    let key = transform_key(st);
    let Some(part_gen) = entry.part.as_ref().map(|p| p.gen) else {
        return false;
    };
    let fresh = entry.placed.as_ref().is_some_and(|p| {
        p.part_gen == part_gen
            && p.view_epoch == counters.view_epoch
            && p.transform == key
            && p.density == density
    });
    if !fresh {
        counters.next_gen += 1;
        let ver = counters.next_gen;
        let Some(part) = entry.part.as_ref() else {
            return false;
        };
        entry.placed = make_placed(entry, part, st, frame, counters.view_epoch, ver);
    }
    entry.placed.is_some()
}

/// Mutable counters shared by the per-object steps of one update.
struct Counters {
    next_gen: u64,
    view_epoch: u64,
    resident_dirty: bool,
}

/// Rebuilds the table's frame buffers for the states given in table order.
pub(super) fn update<'a>(
    table: &mut ObjectTable,
    mut states: impl Iterator<Item = Option<&'a ObjectState>>,
    inputs: &FrameInputs<'_>,
) {
    let render = inputs.render;
    if table
        .view
        .as_ref()
        .is_none_or(|(c, r)| c != inputs.camera || r != render)
    {
        table.view_epoch += 1;
        table.view = Some((*inputs.camera, render.clone()));
    }
    let frame = Frame {
        camera: inputs.camera,
        aspect: render.width as f32 / render.height.max(1) as f32,
        focal: inputs.camera.focal_px(render.height),
        spp: f64::from(render.resolved_target_spp()),
        budget: render.resolved_sample_budget(),
    };
    let force_vm = render.exec == ExecDesc::Vm;
    let blends = table.blends;
    let mut counters = Counters {
        next_gen: table.next_gen,
        view_epoch: table.view_epoch,
        resident_dirty: false,
    };
    let n = table.entries.len();
    let out = &mut table.frame;
    if out.objects.len() != n {
        out.objects.resize(n, GpuObject::default());
    }
    out.groups.clear();
    out.instance_count = 0;
    out.logical_points = 0;
    out.visible_objects = 0;
    let mut jit_memo: Option<(u64, bool, bool)> = None;
    for (slot, entry) in table.entries.iter_mut().enumerate() {
        let state = states.next().flatten();
        let ready = state.filter(|st| prepare(entry, st, inputs, &frame, &mut counters));
        let obj = &mut out.objects[slot];
        // When the output slot already holds this placement version, only the dynamic fields
        // below are written; otherwise the whole template is copied first.
        let (drawn, logical) = match (ready, entry.placed.as_ref()) {
            (Some(st), Some(p)) => {
                if entry.out_ver != p.ver {
                    *obj = p.rec;
                    entry.out_ver = p.ver;
                }
                if p.rec.mode[2] & OBJ_MORPHING != 0 {
                    obj.anim[0] = st.morph_t;
                }
                obj.anim[1] = st.time;
                obj.params = st.params;
                obj.shade[3] = entry.desc.energy * st.energy;
                (p.drawn, p.logical)
            }
            _ => {
                if entry.out_ver != BASE_VER {
                    *obj = base_record(entry);
                    entry.out_ver = BASE_VER;
                }
                (false, 0)
            }
        };
        obj.lod[0] = out.instance_count;
        out.instance_count = out.instance_count.saturating_add(obj.lod[2]);
        obj.mode[0] = 0;
        if drawn {
            let additive = entry.desc.blend == BlendDesc::Additive;
            let program = match entry.shape {
                Some(_) if force_vm => Program::Vm,
                Some(h) => {
                    let ready = match jit_memo {
                        Some((m, a, v)) if m == h && a == additive => v,
                        _ => {
                            let v = (inputs.jit_ready)(h, additive);
                            jit_memo = Some((h, additive, v));
                            v
                        }
                    };
                    if ready {
                        Program::Jit(h)
                    } else {
                        Program::Vm
                    }
                }
                None if force_vm => Program::Vm,
                None => Program::Unscripted,
            };
            let key = GroupKey { additive, program };
            obj.mode[0] = group_index(&mut out.groups, key, blends);
            out.logical_points += logical;
            out.visible_objects += 1;
        }
    }
    table.next_gen = counters.next_gen;
    if counters.resident_dirty {
        let mut names: Vec<&str> = Vec::new();
        let mut prims = 0u64;
        for part in table.entries.iter().filter_map(|e| e.part.as_ref()) {
            let named = [
                (&part.a, Some(part.source.as_str())),
                (&part.t, part.target.as_deref()),
            ];
            for (side, name) in named {
                if let (Some(side), Some(name)) = (side, name) {
                    if !names.contains(&name) {
                        names.push(name);
                        prims += side.brief.prims;
                    }
                }
            }
        }
        table.frame.resident_prims = prims;
    }
}
