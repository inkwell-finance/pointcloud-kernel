//! Orbit camera controller around the initial look-at target (+Y up).

use glam::Vec3;
use pck_engine::camera::Camera;

/// Spherical camera state derived from the camera the scene started with.
pub struct Orbit {
    base: Camera,
    yaw: f32,
    pitch: f32,
    distance: f32,
}

impl Orbit {
    /// Orbit state reproducing `base`.
    pub fn new(base: Camera) -> Self {
        let offset = base.eye - base.target;
        let distance = offset.length().max(1e-4);
        Self {
            base,
            yaw: offset.x.atan2(offset.z),
            pitch: (offset.y / distance).clamp(-1.0, 1.0).asin(),
            distance,
        }
    }

    /// Back to the initial camera.
    pub fn reset(&mut self) {
        *self = Self::new(self.base);
    }

    /// Rotates by a mouse drag of `dx`, `dy` pixels.
    pub fn rotate(&mut self, dx: f32, dy: f32) {
        const SENSITIVITY: f32 = 0.005;
        const LIMIT: f32 = 1.55;
        self.yaw -= dx * SENSITIVITY;
        self.pitch = (self.pitch + dy * SENSITIVITY).clamp(-LIMIT, LIMIT);
    }

    /// Moves toward (`lines > 0`) or away from the target by an exponential step per wheel line.
    pub fn dolly(&mut self, lines: f32) {
        self.distance = (self.distance * (-0.1 * lines).exp()).max(1e-4);
    }

    /// The current camera.
    pub fn camera(&self) -> Camera {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let direction = Vec3::new(cp * sy, sp, cp * cy);
        Camera {
            eye: self.base.target + direction * self.distance,
            ..self.base
        }
    }
}
