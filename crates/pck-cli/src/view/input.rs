//! Viewer input beyond the camera: key signals, exact click picking and dragging objects.
//!
//! Precedence rule: a plain click never changes an object's transform. Once the cursor has moved
//! more than `DRAG_THRESHOLD` pixels with an object picked, the user's position wins: the
//! position is written after every engine step while the button is down. Rotation and scale
//! scripts are untouched and a running position tween is rebased to continue from the dropped
//! position (`Runtime::set_position`). A position *binding* stays installed, so an object whose
//! script binds position snaps back on release.

use glam::Vec3;
use pck_engine::engine::interact::{cursor_ray, pick, plane_hit, window_to_ndc, Ray};
use pck_engine::Engine;
use winit::keyboard::KeyCode;

/// Pixels the cursor must travel with the button down before a press becomes a drag.
const DRAG_THRESHOLD: f64 = 4.0;

/// The script signal a key raises: `key_3` ... `key_9`, `key_0`, `key_f1` ... `key_f12`.
pub fn key_signal(code: KeyCode) -> Option<&'static str> {
    Some(match code {
        KeyCode::Digit0 => "key_0",
        KeyCode::Digit3 => "key_3",
        KeyCode::Digit4 => "key_4",
        KeyCode::Digit5 => "key_5",
        KeyCode::Digit6 => "key_6",
        KeyCode::Digit7 => "key_7",
        KeyCode::Digit8 => "key_8",
        KeyCode::Digit9 => "key_9",
        KeyCode::F1 => "key_f1",
        KeyCode::F2 => "key_f2",
        KeyCode::F3 => "key_f3",
        KeyCode::F4 => "key_f4",
        KeyCode::F5 => "key_f5",
        KeyCode::F6 => "key_f6",
        KeyCode::F7 => "key_f7",
        KeyCode::F8 => "key_f8",
        KeyCode::F9 => "key_f9",
        KeyCode::F10 => "key_f10",
        KeyCode::F11 => "key_f11",
        KeyCode::F12 => "key_f12",
        _ => return None,
    })
}

/// A button-down on an object.
struct Grab {
    id: pck_engine::script::runtime::ObjectId,
    name: String,
    start: (f64, f64),
    /// Object position minus the point where the cursor ray met the drag plane.
    offset: Vec3,
    plane_point: Vec3,
    plane_normal: Vec3,
    /// The object's position while dragged; `Some` once the press became a drag.
    dragged_to: Option<[f32; 3]>,
}

/// Selection and drag state.
#[derive(Default)]
pub struct Interaction {
    picked: Option<String>,
    grab: Option<Grab>,
}

fn ray_at(engine: &Engine, cursor: (f64, f64), window: (u32, u32)) -> Option<Ray> {
    let render = &engine.scene().render;
    let aspect = render.width as f32 / render.height.max(1) as f32;
    let ndc = window_to_ndc(cursor.0 as f32, cursor.1 as f32, window.0, window.1);
    cursor_ray(engine.camera(), aspect, ndc)
}

impl Interaction {
    /// Name of the picked object, if any.
    pub fn picked(&self) -> Option<&str> {
        self.picked.as_deref()
    }

    /// Left button down at `cursor`. Returns true when an object was hit (the press then
    /// belongs to the object, not to the orbit camera).
    ///
    /// The hit comes from O(1) visibility-ID picking via `Engine::pick_exact` (with O(1)
    /// `Engine::object_at_slot` lookup, falling back to a diagnostic capture only when needed).
    /// Only when exact picking fails is the bounding-sphere `pick` used instead, with a warning.
    pub fn press(&mut self, engine: &mut Engine, cursor: (f64, f64), window: (u32, u32)) -> bool {
        self.grab = None;
        self.picked = None;
        let Some(ray) = ray_at(engine, cursor, window) else {
            return false;
        };
        let render = &engine.scene().render;
        let scale =
            |c: f64, w: u32, n: u32| (c / f64::from(w.max(1)) * f64::from(n)).max(0.0) as u32;
        let (px, py) = (
            scale(cursor.0, window.0, render.width),
            scale(cursor.1, window.1, render.height),
        );
        let hit = match engine.pick_exact(px, py) {
            Ok(slot) => slot.and_then(|s| engine.object_at_slot(s)),
            Err(e) => {
                eprintln!("warning: exact picking unavailable ({e}); using bounding spheres");
                let objects = engine.object_spheres();
                let spheres: Vec<[f32; 4]> = objects.iter().map(|o| o.sphere).collect();
                pick(&ray, &spheres).and_then(|i| objects.into_iter().nth(i))
            }
        };
        let Some(hit) = hit else {
            return false;
        };
        let hit = &hit;
        let Some(state) = engine.runtime().state(hit.id) else {
            return false;
        };
        let centre = Vec3::new(hit.sphere[0], hit.sphere[1], hit.sphere[2]);
        let camera = engine.camera();
        let normal = (camera.target - camera.eye).normalize_or(Vec3::NEG_Z);
        let at = plane_hit(&ray, centre, normal).unwrap_or(centre);
        self.picked = Some(hit.name.clone());
        self.grab = Some(Grab {
            id: hit.id,
            name: hit.name.clone(),
            start: cursor,
            offset: Vec3::from(state.position) - at,
            plane_point: centre,
            plane_normal: normal,
            dragged_to: None,
        });
        true
    }

    /// Cursor moved with the left button down on an object: moves it in the camera-facing plane.
    pub fn motion(&mut self, engine: &mut Engine, cursor: (f64, f64), window: (u32, u32)) {
        let Some(ray) = ray_at(engine, cursor, window) else {
            return;
        };
        let Some(grab) = &mut self.grab else {
            return;
        };
        let travelled = (cursor.0 - grab.start.0).hypot(cursor.1 - grab.start.1);
        if grab.dragged_to.is_none() && travelled < DRAG_THRESHOLD {
            return;
        }
        if let Some(hit) = plane_hit(&ray, grab.plane_point, grab.plane_normal) {
            let position = (hit + grab.offset).to_array();
            grab.dragged_to = Some(position);
            engine.move_object(grab.id, position);
        }
    }

    /// Re-applies the dragged position after an engine step so the user's position wins.
    pub fn enforce(&self, engine: &mut Engine) {
        if let Some(Grab {
            id,
            dragged_to: Some(position),
            ..
        }) = &self.grab
        {
            engine.move_object(*id, *position);
        }
    }

    /// Left button up. A press that never became a drag raises `click_<object name>`.
    pub fn release(&mut self, engine: &mut Engine) {
        if let Some(grab) = self.grab.take() {
            if grab.dragged_to.is_none() {
                engine.raise_signal(&format!("click_{}", grab.name));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_keys_map_to_signal_names() {
        assert_eq!(key_signal(KeyCode::Digit3), Some("key_3"));
        assert_eq!(key_signal(KeyCode::Digit0), Some("key_0"));
        assert_eq!(key_signal(KeyCode::F12), Some("key_f12"));
        assert_eq!(key_signal(KeyCode::Digit1), None);
        assert_eq!(key_signal(KeyCode::Space), None);
        assert_eq!(key_signal(KeyCode::KeyR), None);
    }
}
