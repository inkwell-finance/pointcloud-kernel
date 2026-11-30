//! V-framing camera fit for the long thin L strips: iterates distance and aim on projected
//! points like `workloads::fit_camera_points`, but the dolly lower bound is the forward depth
//! of the nearest point instead of the bounding radius, so a thin strip may be approached as
//! closely as it needs, and near/far come from the forward depths of every strip point.

use glam::Vec3;

use pck_engine::camera::Camera;
use pck_engine::scene::CameraDesc;

/// Fit sample size cap (before the extreme points are added).
pub(super) const FIT_SAMPLES: usize = 4096;

type V3 = [f64; 3];

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: V3) -> V3 {
    let l = dot(a, a).sqrt().max(1e-12);
    a.map(|v| v / l)
}

/// Deterministic fit sample: every `stride`-th point (at most [`FIT_SAMPLES`]) plus the points
/// extreme along the three axes and the four xy diagonals. Returns the sample.
pub(super) fn fit_sample(points: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let stride = points.len().div_ceil(FIT_SAMPLES).max(1);
    let mut out: Vec<[f32; 3]> = points.iter().step_by(stride).copied().collect();
    let dirs: [V3; 14] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [-1.0, -1.0, 1.0],
    ];
    for d in dirs {
        let key = |p: &&[f32; 3]| dot(d, p.map(f64::from));
        if let Some(best) = points.iter().max_by(|a, b| key(a).total_cmp(&key(b))) {
            out.push(*best);
        }
    }
    out
}

/// Camera at yaw/pitch (degrees) whose projected extent of `sample` is centred and spans `fill`
/// of the image height; near and far come from the forward depths of `all`.
pub(super) fn fit(
    sample: &[[f32; 3]],
    all: &[[f32; 3]],
    yaw_deg: f32,
    pitch_deg: f32,
    fov_y_deg: f32,
    fill: f32,
) -> CameraDesc {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in sample {
        for ((l, h), &v) in lo.iter_mut().zip(hi.iter_mut()).zip(p) {
            *l = l.min(f64::from(v));
            *h = h.max(f64::from(v));
        }
    }
    let centre = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
    let rel: Vec<V3> = sample
        .iter()
        .map(|p| [0, 1, 2].map(|k| f64::from(p[k]) - centre[k]))
        .collect();
    let (yaw, pitch) = (
        f64::from(yaw_deg).to_radians(),
        f64::from(pitch_deg).to_radians(),
    );
    let dir = [
        yaw.sin() * pitch.cos(),
        pitch.sin(),
        yaw.cos() * pitch.cos(),
    ];
    let right = unit(cross([-dir[0], -dir[1], -dir[2]], [0.0, 1.0, 0.0]));
    let up = cross(right, [-dir[0], -dir[1], -dir[2]]);
    let tan_half = (f64::from(fov_y_deg).to_radians() * 0.5).tan();
    let scale = (0..3).map(|k| hi[k] - lo[k]).fold(1e-6, f64::max);
    let min_d = rel
        .iter()
        .map(|r| dot(*r, dir))
        .fold(f64::NEG_INFINITY, f64::max)
        + 1e-4 * scale;
    let extents = |d: f64, a: f64, b: f64| -> ([f64; 4], [f64; 4]) {
        let mut e = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut ed = [1.0f64; 4];
        for r in &rel {
            let depth = (d - dot(*r, dir)) * tan_half;
            let (x, y) = ((dot(*r, right) - a) / depth, (dot(*r, up) - b) / depth);
            if x < e[0] {
                e[0] = x;
                ed[0] = depth;
            }
            if x > e[1] {
                e[1] = x;
                ed[1] = depth;
            }
            if y < e[2] {
                e[2] = y;
                ed[2] = depth;
            }
            if y > e[3] {
                e[3] = y;
                ed[3] = depth;
            }
        }
        (e, ed)
    };
    let (mut a, mut b, mut d) = (0.0f64, 0.0f64, min_d);
    for _ in 0..200 {
        let (mut near_d, mut far_d) = (min_d, min_d + scale * 1e5 + 10.0);
        for _ in 0..100 {
            let mid = 0.5 * (near_d + far_d);
            let (e, _) = extents(mid, a, b);
            if 0.5 * (e[3] - e[2]) > f64::from(fill) {
                near_d = mid;
            } else {
                far_d = mid;
            }
        }
        d = 0.5 * (near_d + far_d);
        let (e, ed) = extents(d, a, b);
        let (mx, my) = (0.5 * (e[0] + e[1]), 0.5 * (e[2] + e[3]));
        a += mx / (0.5 * (1.0 / ed[0] + 1.0 / ed[1]));
        b += my / (0.5 * (1.0 / ed[2] + 1.0 / ed[3]));
        if mx.abs() < 1e-9 && my.abs() < 1e-9 {
            break;
        }
    }
    let aim = [0, 1, 2].map(|k| centre[k] + a * right[k] + b * up[k]);
    let eye = [0, 1, 2].map(|k| aim[k] + d * dir[k]);
    let fwd = [-dir[0], -dir[1], -dir[2]];
    let depths = all
        .iter()
        .map(|p| dot([0, 1, 2].map(|k| f64::from(p[k]) - eye[k]), fwd));
    let (dmin, dmax) = depths.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
        (l.min(v), h.max(v))
    });
    CameraDesc {
        eye: eye.map(|v| v as f32),
        target: aim.map(|v| v as f32),
        up: [0.0, 1.0, 0.0],
        fov_y_deg,
        near: (0.5 * dmin).clamp(1e-4, 0.1) as f32,
        far: (2.0 * dmax).max(100.0) as f32,
    }
}

/// Projected extent of `points` under `cam` on a `w x h` image, in pixels:
/// `(centre_x, centre_y, height)` with y downward from the top edge.
pub(super) fn projected(points: &[[f32; 3]], cam: &CameraDesc, w: u32, h: u32) -> (f64, f64, f64) {
    let vp = Camera::from_desc(cam).view_proj(w as f32 / h as f32);
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for p in points {
        let c = vp * Vec3::from(*p).extend(1.0);
        let x = (f64::from(c.x / c.w) * 0.5 + 0.5) * f64::from(w);
        let y = (0.5 - f64::from(c.y / c.w) * 0.5) * f64::from(h);
        x0 = x0.min(x);
        x1 = x1.max(x);
        y0 = y0.min(y);
        y1 = y1.max(y);
    }
    (0.5 * (x0 + x1), 0.5 * (y0 + y1), y1 - y0)
}
