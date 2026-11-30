//! The camera: view and projection matrices, focal length in pixels and frustum tests.
//!
//! Matrices follow the right-handed, depth 0..1, +Y-up-in-NDC convention used by the shaders
//! (`glam::camera::rh::proj::directx`). Visibility tests are done analytically in camera space so culling a
//! thousand objects costs a few multiplications each.

use glam::{Mat4, Vec3};
use pck_core::abi::GpuGlobals;

use crate::scene::CameraDesc;

/// A look-at perspective camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Eye position.
    pub eye: Vec3,
    /// Look-at target.
    pub target: Vec3,
    /// Up vector.
    pub up: Vec3,
    /// Vertical field of view in degrees.
    pub fov_y_deg: f32,
    /// Near plane distance.
    pub near: f32,
    /// Far plane distance.
    pub far: f32,
}

impl Camera {
    /// The camera described by a scene file.
    pub fn from_desc(desc: &CameraDesc) -> Self {
        Self {
            eye: Vec3::from(desc.eye),
            target: Vec3::from(desc.target),
            up: Vec3::from(desc.up),
            fov_y_deg: desc.fov_y_deg,
            near: desc.near,
            far: desc.far,
        }
    }

    /// World to view matrix.
    pub fn view(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(self.eye, self.target, self.up)
    }

    /// View to clip matrix for the given aspect ratio (width / height).
    pub fn proj(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::directx::perspective(
            self.fov_y_deg.to_radians(),
            aspect,
            self.near,
            self.far,
        )
    }

    /// World to clip matrix.
    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        self.proj(aspect) * self.view()
    }

    /// Focal length in pixels for a viewport `height` pixels tall.
    pub fn focal_px(&self, height: u32) -> f32 {
        self.proj(1.0).y_axis.y * height as f32 * 0.5
    }

    /// Orthonormal `(right, up, forward)` of the camera.
    fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let f = (self.target - self.eye).normalize_or_zero();
        let r = f.cross(self.up).normalize_or_zero();
        (r, r.cross(f), f)
    }

    /// Distance of `world` along the viewing direction; positive in front of the camera.
    pub fn view_depth(&self, world: Vec3) -> f32 {
        (world - self.eye).dot(self.basis().2)
    }

    /// Conservative sphere versus frustum test against the left, right, bottom, top and near
    /// planes (the far plane never culls). A sphere is rejected only when it lies entirely
    /// outside one plane.
    pub fn sphere_visible(&self, center: Vec3, radius: f32, aspect: f32) -> bool {
        let (r, u, f) = self.basis();
        let d = center - self.eye;
        let (x, y, z) = (d.dot(r), d.dot(u), d.dot(f));
        if z + radius < self.near {
            return false;
        }
        let tan_y = (0.5 * self.fov_y_deg.to_radians()).tan();
        let tan_x = tan_y * aspect;
        let norm_x = (1.0 + tan_x * tan_x).sqrt();
        let norm_y = (1.0 + tan_y * tan_y).sqrt();
        let inside_x = tan_x * z - x.abs();
        let inside_y = tan_y * z - y.abs();
        inside_x >= -radius * norm_x && inside_y >= -radius * norm_y
    }

    /// Writes `view`, `proj`, `view_proj`, `cam_pos.xyz` and `viewport` of the globals.
    pub fn fill_globals(&self, g: &mut GpuGlobals, width: u32, height: u32) {
        let aspect = width as f32 / height.max(1) as f32;
        let view = self.view();
        let proj = self.proj(aspect);
        g.view = view.to_cols_array_2d();
        g.proj = proj.to_cols_array_2d();
        g.view_proj = (proj * view).to_cols_array_2d();
        g.cam_pos[0] = self.eye.x;
        g.cam_pos[1] = self.eye.y;
        g.cam_pos[2] = self.eye.z;
        g.viewport = [
            width as f32,
            height as f32,
            proj.y_axis.y * height as f32 * 0.5,
            self.near,
        ];
    }
}

type Vec3d = [f64; 3];

fn dot(a: Vec3d, b: Vec3d) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3d, b: Vec3d) -> Vec3d {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(a: Vec3d) -> Vec3d {
    let l = dot(a, a).sqrt();
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [1.0, 0.0, 0.0]
    }
}

/// Unit vector from the target toward the eye at `yaw` and `pitch` degrees: yaw 0 looks down
/// `-Z` from `+Z`, positive pitch looks down from above.
fn eye_direction(yaw_deg: f32, pitch_deg: f32) -> Vec3d {
    let (yaw, pitch) = (
        f64::from(yaw_deg).to_radians(),
        f64::from(pitch_deg).to_radians(),
    );
    [
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        yaw.cos() * pitch.cos(),
    ]
}

/// Camera-right and camera-up vectors for the eye direction `dir`.
fn camera_axes(dir: Vec3d) -> (Vec3d, Vec3d) {
    let forward = [-dir[0], -dir[1], -dir[2]];
    let right = normalize(cross(forward, [0.0, 1.0, 0.0]));
    (right, cross(right, forward))
}

/// Camera for the V framing from bounds: fits the eight corners of the box, see
/// [`fit_camera_points`]. Suitable only when the box itself is what must span `fill`.
pub fn fit_camera(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    yaw_deg: f32,
    pitch_deg: f32,
    fov_y_deg: f32,
    fill: f32,
) -> CameraDesc {
    let corners: Vec<[f32; 3]> = (0..8u32)
        .map(|k| {
            [
                if k & 1 == 0 {
                    bounds_min[0]
                } else {
                    bounds_max[0]
                },
                if k & 2 == 0 {
                    bounds_min[1]
                } else {
                    bounds_max[1]
                },
                if k & 4 == 0 {
                    bounds_min[2]
                } else {
                    bounds_max[2]
                },
            ]
        })
        .collect();
    fit_camera_points(&corners, yaw_deg, pitch_deg, fov_y_deg, fill)
}

/// Camera for the V framing of actual geometry: orbits the centre of the points' bounds by
/// `yaw_deg` and `pitch_deg` (yaw 0 looks down `-Z`, positive pitch looks down) and dollies
/// until the perspective-projected extent of the points themselves (the silhouette of the
/// mesh, not its bounding box) spans `fill` of the image height. Near and far are `0.1` and
/// `100` unless the fitted distance needs more room.
pub fn fit_camera_points(
    points: &[[f32; 3]],
    yaw_deg: f32,
    pitch_deg: f32,
    fov_y_deg: f32,
    fill: f32,
) -> CameraDesc {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in points {
        for ((l, h), c) in lo.iter_mut().zip(hi.iter_mut()).zip(p) {
            *l = l.min(f64::from(*c));
            *h = h.max(f64::from(*c));
        }
    }
    let centre = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let rel: Vec<Vec3d> = points
        .iter()
        .map(|p| {
            [
                f64::from(p[0]) - centre[0],
                f64::from(p[1]) - centre[1],
                f64::from(p[2]) - centre[2],
            ]
        })
        .collect();
    let radius = rel
        .iter()
        .map(|r| dot(*r, *r))
        .fold(0.0, f64::max)
        .sqrt()
        .max(1e-6);
    let dir = eye_direction(yaw_deg, pitch_deg);
    let (right, up) = camera_axes(dir);
    let tan_half = (f64::from(fov_y_deg).to_radians() * 0.5).tan();
    // Projected extents `(x_min, x_max, y_min, y_max)` in units of `tan(fov/2)` at depth 1
    // when the eye is `d` from the aim point, which is the bounds centre shifted by `a` along
    // camera-right and `b` along camera-up (the view direction never changes).
    let extents = |d: f64, a: f64, b: f64| -> [f64; 4] {
        let mut e = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for r in &rel {
            let depth = (d - dot(*r, dir)) * tan_half;
            let (x, y) = ((dot(*r, right) - a) / depth, (dot(*r, up) - b) / depth);
            e = [e[0].min(x), e[1].max(x), e[2].min(y), e[3].max(y)];
        }
        e
    };
    let (mut a, mut b, mut d) = (0.0f64, 0.0f64, radius);
    for _ in 0..200 {
        let (mut near_d, mut far_d) = (radius * (1.0 + 1e-9), radius * 1e5 + 10.0);
        for _ in 0..100 {
            let mid = 0.5 * (near_d + far_d);
            let e = extents(mid, a, b);
            if 0.5 * (e[3] - e[2]) > f64::from(fill) {
                near_d = mid;
            } else {
                far_d = mid;
            }
        }
        d = 0.5 * (near_d + far_d);
        // Re-aim by the measured offset of the extent midpoint from the image centre.
        let e = extents(d, a, b);
        let (mx, my) = (0.5 * (e[0] + e[1]), 0.5 * (e[2] + e[3]));
        a += mx * d * tan_half;
        b += my * d * tan_half;
        if mx.abs() < 1e-9 && my.abs() < 1e-9 {
            break;
        }
    }
    let aim: Vec3d = [
        centre[0] + a * right[0] + b * up[0],
        centre[1] + a * right[1] + b * up[1],
        centre[2] + a * right[2] + b * up[2],
    ];
    CameraDesc {
        eye: [
            (aim[0] + d * dir[0]) as f32,
            (aim[1] + d * dir[1]) as f32,
            (aim[2] + d * dir[2]) as f32,
        ],
        target: aim.map(|c| c as f32),
        up: [0.0, 1.0, 0.0],
        fov_y_deg,
        near: (0.5 * (d - radius)).min(0.1) as f32,
        far: (2.0 * (d + radius)).max(100.0) as f32,
    }
}
