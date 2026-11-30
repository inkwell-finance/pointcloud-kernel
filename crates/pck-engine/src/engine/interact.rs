//! Interaction helpers for windowed front ends: picking rays, dragging, dropped files.
//!
//! The geometry functions are pure (rays and spheres in world space); the `Engine` methods only
//! combine them with the runtime's object states and the last built object records.

use glam::Vec3;
use pck_gpu::passes::raster::CaptureRecord;
use pck_script::runtime::{ObjectId, SpawnOptions};

use super::{setup, Engine};
use crate::camera::Camera;
use crate::error::EngineError;
use crate::scene::{AssetDesc, ObjectDesc};

/// Fraction of the view height a dropped object spans, as a bounding-sphere diameter.
pub const DROP_FILL: f32 = 0.7;

/// Radius in pixels searched around the cursor when its own pixel has no sample.
pub const PICK_RADIUS_PX: u32 = 3;

/// The object whose capture record wins at pixel `(x, y)` of a `width`-pixel-wide frame, as a
/// table slot. A record on the pixel itself beats any record nearby; with no record on the pixel
/// the nearest pixel within `radius` decides. Among records on the deciding pixel the smallest
/// view depth wins (the raster resolve keeps the nearest depth). Equal depth keys, compared like
/// the 31-bit key of the high-quality resolve, are broken by the smallest `(object, leaf, j)`:
/// the record carries neither the facing bit nor the shading payload the resolve would use, and
/// an exact tie between different surfaces has measure zero.
pub fn winning_object(
    records: &[CaptureRecord],
    width: u32,
    x: u32,
    y: u32,
    radius: u32,
) -> Option<u32> {
    let width = width.max(1);
    let limit = i64::from(radius) * i64::from(radius);
    records
        .iter()
        .filter_map(|r| {
            let dx = i64::from(r.pix % width) - i64::from(x);
            let dy = i64::from(r.pix / width) - i64::from(y);
            let d2 = dx * dx + dy * dy;
            (d2 <= limit).then_some((d2, r.depth_bits & 0xFFFF_FFFE, r.object, r.leaf, r.j))
        })
        .min()
        .map(|(_, _, object, _, _)| object)
}

/// A world-space ray with a unit direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// Start point.
    pub origin: Vec3,
    /// Unit direction.
    pub dir: Vec3,
}

/// The world bounding sphere of one object, as last built.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectSphere {
    /// Runtime id of the object.
    pub id: ObjectId,
    /// Object name.
    pub name: String,
    /// World sphere `[x, y, z, radius]`.
    pub sphere: [f32; 4],
}

/// Normalized device coordinates (`x` right, `y` up, both in `[-1, 1]`) of a window pixel.
pub fn window_to_ndc(x: f32, y: f32, width: u32, height: u32) -> [f32; 2] {
    [
        2.0 * x / width.max(1) as f32 - 1.0,
        1.0 - 2.0 * y / height.max(1) as f32,
    ]
}

/// The world ray through `ndc` for a frame of the given `aspect`; `None` for a degenerate camera.
pub fn cursor_ray(camera: &Camera, aspect: f32, ndc: [f32; 2]) -> Option<Ray> {
    let inverse = camera.view_proj(aspect).inverse();
    let near = inverse.project_point3(Vec3::new(ndc[0], ndc[1], 0.0));
    let far = inverse.project_point3(Vec3::new(ndc[0], ndc[1], 1.0));
    let dir = (far - near).normalize_or_zero();
    (dir != Vec3::ZERO && dir.is_finite() && near.is_finite()).then_some(Ray { origin: near, dir })
}

/// Distance along `ray` to the first point of the sphere at or after the origin.
fn hit_distance(ray: &Ray, sphere: [f32; 4]) -> Option<f32> {
    let centre = Vec3::new(sphere[0], sphere[1], sphere[2]);
    let oc = ray.origin - centre;
    let b = oc.dot(ray.dir);
    let c = oc.dot(oc) - sphere[3] * sphere[3];
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let root = disc.sqrt();
    [-b - root, -b + root].into_iter().find(|t| *t >= 0.0)
}

/// Index of the nearest sphere the ray hits; spheres of zero, negative or non-finite radius and
/// spheres entirely behind the origin never hit. Ties go to the lower index.
pub fn pick(ray: &Ray, spheres: &[[f32; 4]]) -> Option<usize> {
    spheres
        .iter()
        .enumerate()
        .filter(|(_, s)| s[3] > 0.0 && s.iter().all(|v| v.is_finite()))
        .filter_map(|(i, s)| hit_distance(ray, *s).map(|t| (i, t)))
        .fold(None, |best: Option<(usize, f32)>, (i, t)| match best {
            Some((_, bt)) if bt <= t => best,
            _ => Some((i, t)),
        })
        .map(|(i, _)| i)
}

/// Where the ray meets the plane through `point` with `normal`; `None` when parallel or behind.
pub fn plane_hit(ray: &Ray, point: Vec3, normal: Vec3) -> Option<Vec3> {
    let denom = normal.dot(ray.dir);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (point - ray.origin).dot(normal) / denom;
    (t >= 0.0).then(|| ray.origin + ray.dir * t)
}

/// Position in front of the camera (at the look-at distance) and the fit radius that makes a
/// dropped object span [`DROP_FILL`] of the view height there.
pub fn drop_placement(camera: &Camera) -> ([f32; 3], f32) {
    let to_target = camera.target - camera.eye;
    let distance = to_target.length().max(1e-3);
    let forward = if to_target.length_squared() > 0.0 {
        to_target / distance
    } else {
        Vec3::NEG_Z
    };
    let half_height = distance * (camera.fov_y_deg.to_radians() * 0.5).tan();
    let position = camera.eye + forward * distance;
    (position.to_array(), 0.5 * DROP_FILL * half_height)
}

impl Engine {
    /// The generation the script host reports: asset and transport deliveries plus explicit
    /// transport installs. Replay-relevant, and unchanged by `restart_scripts`.
    pub fn host_generation(&self) -> u64 {
        self.host_generation
    }

    /// Returns every script to its spawn state (same object ids) and the frame pipeline to its
    /// post-construction state, so later steps and frames equal those of a freshly settled
    /// engine. Resets: runtime (`restart_all`), morph permutations and identity maps, cached
    /// records, pending events, the accumulation counter and history. Keeps baked assets,
    /// transports, uploaded heap data, compiled JIT pipelines and the host's delivery
    /// generation and ready caches. Queued spawn events are processed at once.
    ///
    /// # Errors
    /// A GPU upload failure while processing the re-queued spawn events.
    pub fn restart_scripts(&mut self) -> Result<(), EngineError> {
        self.runtime.restart_all();
        self.objects.reset_morphs();
        self.carry.clear();
        self.prev = Default::default();
        self.force_reset = true;
        self.pick_dirty = true;
        self.accum_frame = 0;
        self.touch_assets();
        self.process_events()?;
        self.carry.clear();
        Ok(())
    }

    /// World bounding spheres of the objects as of the last built frame. Objects whose atlas is
    /// not ready yet have radius 0 and are skipped.
    pub fn object_spheres(&self) -> Vec<ObjectSphere> {
        let records = self.gpu_objects();
        self.runtime
            .states()
            .filter_map(|(id, state)| {
                let slot = self.objects.slot_of(id)?;
                let sphere = records.get(slot)?.bound;
                (sphere[3] > 0.0).then(|| ObjectSphere {
                    id,
                    name: state.name.clone(),
                    sphere,
                })
            })
            .collect()
    }

    /// The object of table slot `slot` (the `object` of a pick or capture record), if it has a
    /// bounding sphere. Runs in O(1) directly from the table slot without scanning other objects.
    pub fn object_at_slot(&self, slot: usize) -> Option<ObjectSphere> {
        let (id, name) = self.objects.slot_entry(slot)?;
        let sphere = self.gpu_objects().get(slot)?.bound;
        (sphere[3] > 0.0).then(|| ObjectSphere {
            id,
            name: name.to_owned(),
            sphere,
        })
    }

    /// Exact picking: the table slot of the object visible at pixel `(x, y)` of the frame, or
    /// `None` for background (nothing within [`PICK_RADIUS_PX`] pixels).
    ///
    /// When the last rendered opaque frame is still current (no state mutations since `render` and
    /// no additive groups in that frame), resolves in O(1) via [`pck_gpu::Kernel::pick_at`] from
    /// the finalized visibility buffer without allocating a capture buffer. Otherwise falls back
    /// to a diagnostic capture pass of the current state (`accum_frame - 1`, saturating).
    ///
    /// # Errors
    /// [`EngineError::Gpu`] when the GPU pick or fallback capture fails; [`EngineError::Config`]
    /// when a fallback capture's valid-sample counter exceeds the records read back.
    pub fn pick_exact(&mut self, x: u32, y: u32) -> Result<Option<usize>, EngineError> {
        let (width, height) = (self.scene.render.width, self.scene.render.height);
        if x >= width || y >= height {
            return Ok(None);
        }
        if !self.pick_dirty && !self.last_render_has_additive {
            if let Some(mode) = self.last_render_mode {
                let slot = self.kernel.pick_at(
                    &self.ctx,
                    &self.buffers,
                    &self.group_descs,
                    mode,
                    x,
                    y,
                    PICK_RADIUS_PX,
                )?;
                return Ok(slot.map(|o| o as usize));
            }
        }
        let records = self.capture_at(self.accum_frame.saturating_sub(1))?;
        let valid = self.kernel.stats(&self.ctx)?.valid;
        if usize::try_from(valid).is_ok_and(|v| v > records.len()) {
            return Err(EngineError::Config(format!(
                "capture truncated: {valid} valid samples, {} records read back",
                records.len()
            )));
        }
        Ok(winning_object(&records, width, x, y, PICK_RADIUS_PX).map(|o| o as usize))
    }

    /// Sets an object's position directly. Rotation and scale, their bindings and tweens keep
    /// running; a running position tween is rebased to continue from the new value, but a
    /// position *binding* stays installed and overrides this on the next step (callers that
    /// drag rewrite the position after every step). False for an unknown id.
    pub fn move_object(&mut self, id: ObjectId, position: [f32; 3]) -> bool {
        let moved = self.runtime.set_position(id, position);
        if moved {
            self.pick_dirty = true;
        }
        moved
    }

    /// Replaces the script of the object `object` (from the scene file or added at run time)
    /// with `source`.
    ///
    /// The source is compiled and validated first, so an error leaves the old script running.
    /// When the new script has identical `param` declarations and `timeline` (a `point`-only
    /// edit), the point program is swapped in place without respawning: the object keeps its
    /// [`ObjectId`], local clock, mutated parameter values, active tasks/tweens/bindings,
    /// morph permutation and ascending table order (`objects_ascending`).
    ///
    /// When the `timeline` or `param` declarations changed, the runtime object is respawned under
    /// a new [`ObjectId`] (restarting the timeline at time 0 and parameters at defaults while
    /// preserving asset, source, transform, clock speed, paused flag, morph state and identity
    /// map) and its object-table entry is rebound in place at the same slot.
    ///
    /// # Errors
    /// A script compile error, [`EngineError::UnknownAsset`] when the new script references an
    /// unregistered asset id, [`EngineError::UnknownObject`], or a GPU upload error; the old
    /// object is left untouched in all of them. A prior morph that cannot be restarted (its target
    /// failed to load) is reported after the script was already replaced.
    pub fn replace_script(&mut self, object: &str, source: &str) -> Result<(), EngineError> {
        let script = pck_script::compile(source)?;
        crate::scene::check_targets(&|id| self.assets.status(id).is_some(), &script.timeline)?;
        let unknown = || EngineError::UnknownObject(object.to_string());
        let old = self.object_id(object).ok_or_else(unknown)?;
        let mut desc = self.objects.desc(old).cloned().ok_or_else(unknown)?;
        desc.script = Some(source.to_string());
        if self.runtime.timeline_params_eq(old, &script) {
            self.objects
                .replace_point(&self.ctx, &mut self.buffers, old, &desc, &script)?;
            if let Some(d) = self.scene.objects.iter_mut().find(|d| d.name == object) {
                d.script = Some(source.to_string());
            }
            self.jit.dirty = true;
            self.force_reset = true;
            self.pick_dirty = true;
            return Ok(());
        }
        let state = self.runtime.state(old).cloned().ok_or_else(unknown)?;
        let id = self.runtime.spawn(
            &state.name,
            &state.source,
            &script,
            SpawnOptions {
                phase: 0.0,
                speed: state.speed,
                position: state.position,
                rotation: state.rotation,
                scale: state.scale,
            },
        );
        let atoms_log2 = self.scene.render.atoms_log2;
        if let Err(e) = self.objects.rebind(
            &self.ctx,
            &mut self.buffers,
            old,
            id,
            &desc,
            &script,
            atoms_log2,
        ) {
            self.runtime.remove(id);
            return Err(e);
        }
        self.runtime.remove(old);
        self.by_name.insert(object.to_string(), id);
        self.set_fitted(id, desc.fit.is_some());
        if let Some(d) = self.scene.objects.iter_mut().find(|d| d.name == object) {
            d.script = Some(source.to_string());
        }
        self.jit.dirty = true;
        self.force_reset = true;
        self.pick_dirty = true;
        self.touch_assets();
        if state.paused {
            self.runtime.set_paused(id, true);
        }
        if let Some(target) = &state.target {
            self.set_morph(object, Some(target), state.morph_t)?;
        }
        Ok(())
    }

    /// Imports `uri` (a file path or `proc:` spec) on the background pool and spawns it as a new
    /// object in front of the camera; returns the new object's name. The object appears once the
    /// asset is ready; an import failure is reported by a later `step` as an error naming the
    /// returned asset id (`dropped_<n>`).
    pub fn spawn_dropped(&mut self, uri: &str) -> Result<String, EngineError> {
        let mut n = 1u32;
        while self.assets.status(&format!("dropped_{n}")).is_some()
            || self.by_name.contains_key(&format!("dropped_{n}"))
        {
            n += 1;
        }
        let id = format!("dropped_{n}");
        let desc = match uri.strip_prefix("proc:") {
            Some(spec) => AssetDesc {
                proc: Some(spec.to_string()),
                ..AssetDesc::default()
            },
            None => AssetDesc {
                path: Some(uri.to_string()),
                ..AssetDesc::default()
            },
        };
        let spec = setup::asset_spec(&id, &desc, &self.scene.render)?;
        self.add_asset(&id, spec)?;
        let (position, radius) = drop_placement(&self.camera);
        self.add_object(ObjectDesc {
            name: id.clone(),
            source: id.clone(),
            position,
            fit: Some(radius),
            two_sided: true,
            ..ObjectDesc::default()
        })?;
        Ok(id)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn record(object: u32, pix: u32, depth: f32) -> CaptureRecord {
        CaptureRecord {
            object,
            leaf: 0,
            j: 0,
            pix,
            depth_bits: depth.to_bits(),
        }
    }

    #[test]
    fn winning_object_takes_nearest_depth_on_the_pixel() {
        let records = [record(0, 5, 9.0), record(1, 5, 2.0), record(2, 5, 4.0)];
        assert_eq!(winning_object(&records, 4, 1, 1, 0), Some(1));
    }

    #[test]
    fn own_pixel_beats_a_nearer_neighbour_and_radius_limits_the_search() {
        let records = [record(0, 5, 9.0), record(1, 6, 1.0)];
        assert_eq!(winning_object(&records, 4, 1, 1, 3), Some(0));
        assert_eq!(winning_object(&records[1..], 4, 1, 1, 3), Some(1));
        assert_eq!(winning_object(&records[1..], 4, 1, 1, 0), None);
        assert_eq!(winning_object(&[], 4, 1, 1, 3), None);
    }

    #[test]
    fn equal_depth_ties_go_to_the_lower_object() {
        let records = [record(3, 5, 2.0), record(1, 5, 2.0)];
        assert_eq!(winning_object(&records, 4, 1, 1, 0), Some(1));
    }
    use crate::scene::CameraDesc;

    fn ray_x() -> Ray {
        Ray {
            origin: Vec3::new(-10.0, 0.0, 0.0),
            dir: Vec3::X,
        }
    }

    #[test]
    fn pick_returns_nearest_hit() {
        let spheres = [
            [5.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [-5.0, 0.0, 0.0, 1.0],
        ];
        assert_eq!(pick(&ray_x(), &spheres), Some(2));
    }

    #[test]
    fn pick_misses_and_ignores_empty_spheres() {
        let spheres = [
            [0.0, 3.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [-20.0, 0.0, 0.0, 1.0],
        ];
        assert_eq!(pick(&ray_x(), &spheres), None);
        assert_eq!(pick(&ray_x(), &[]), None);
    }

    #[test]
    fn pick_from_inside_hits_the_far_side() {
        let ray = Ray {
            origin: Vec3::ZERO,
            dir: Vec3::Z,
        };
        assert_eq!(pick(&ray, &[[0.0, 0.0, 0.0, 2.0]]), Some(0));
    }

    #[test]
    fn centre_ray_looks_at_the_target() {
        let camera = Camera::from_desc(&CameraDesc::default());
        let ray = cursor_ray(&camera, 16.0 / 9.0, [0.0, 0.0]).unwrap();
        assert!(ray.dir.dot(Vec3::NEG_Z) > 0.999);
        assert_eq!(pick(&ray, &[[0.0, 0.0, 0.0, 0.5]]), Some(0));
        let edge = cursor_ray(&camera, 16.0 / 9.0, [1.0, 0.0]).unwrap();
        assert_eq!(pick(&edge, &[[0.0, 0.0, 0.0, 0.5]]), None);
    }

    #[test]
    fn window_corners_map_to_ndc() {
        assert_eq!(window_to_ndc(0.0, 0.0, 100, 50), [-1.0, 1.0]);
        assert_eq!(window_to_ndc(100.0, 50.0, 100, 50), [1.0, -1.0]);
    }

    #[test]
    fn plane_hit_finds_the_crossing() {
        let ray = Ray {
            origin: Vec3::new(1.0, 2.0, 10.0),
            dir: Vec3::NEG_Z,
        };
        let hit = plane_hit(&ray, Vec3::ZERO, Vec3::Z).unwrap();
        assert!((hit - Vec3::new(1.0, 2.0, 0.0)).length() < 1e-6);
        assert_eq!(plane_hit(&ray, Vec3::new(0.0, 0.0, 20.0), Vec3::Z), None);
        assert_eq!(plane_hit(&ray, Vec3::ZERO, Vec3::X), None);
    }

    #[test]
    fn drop_lands_on_the_view_axis_and_fits_the_view() {
        let camera = Camera::from_desc(&CameraDesc::default());
        let (position, radius) = drop_placement(&camera);
        assert!(Vec3::from(position).length() < 1e-5);
        let half_height = 3.0 * (22.5f32).to_radians().tan();
        assert!(radius > 0.0 && radius < half_height);
    }
}
