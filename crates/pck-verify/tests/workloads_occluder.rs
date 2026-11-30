//! The V occluder fixture: projected centre offset, disjoint depth intervals and visible exclusive regions.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::{Path, PathBuf};

use glam::Vec3;
use pck_core::asset::SceneAsset;
use pck_core::traits::ImportOptions;
use pck_engine::camera::Camera;
use pck_io::Registry;
use pck_verify::workloads::{workload_v, VCase};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pck-occluder-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn import(path: &Path) -> SceneAsset {
    Registry::with_defaults()
        .import(path, &ImportOptions::default())
        .unwrap()
}

/// Pixel position of a world point under `cam` on a `w x h` image.
fn project(cam: &Camera, w: u32, h: u32, p: Vec3) -> (f32, f32) {
    let c = cam.view_proj(w as f32 / h as f32) * p.extend(1.0);
    (
        (c.x / c.w * 0.5 + 0.5) * w as f32,
        (0.5 - c.y / c.w * 0.5) * h as f32,
    )
}

fn asset_path(scene: &pck_engine::scene::SceneDesc, id: &str) -> PathBuf {
    PathBuf::from(scene.assets[id].path.clone().unwrap())
}

#[test]
fn occluder_offsets_and_depth_intervals() {
    let dir = scratch("occluder");
    let (width, height) = (640u32, 360u32);
    for yaw in [17.0f32, 53.0] {
        let w = workload_v(&dir, VCase::Occluder, yaw, width, height).unwrap();
        let asset = import(&asset_path(&w.scene, "shape"));
        let positions = &asset.meshes[0].positions;
        assert_eq!(positions.len(), 24 + 129 * 65);
        let cam = Camera::from_desc(&w.scene.camera);
        let (cube, sphere) = positions.split_at(24);
        let centre = |ps: &[[f32; 3]]| {
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for p in ps {
                for ((l, h), c) in lo.iter_mut().zip(hi.iter_mut()).zip(p) {
                    *l = l.min(*c);
                    *h = h.max(*c);
                }
            }
            Vec3::new(lo[0] + hi[0], lo[1] + hi[1], lo[2] + hi[2]) * 0.5
        };
        let (cc, sc) = (centre(cube), centre(sphere));
        let (cube_x, _) = project(&cam, width, height, cc);
        let (sphere_x, _) = project(&cam, width, height, sc);
        let fwd = (cam.target - cam.eye).normalize();
        let r = fwd.cross(cam.up).normalize().abs();
        let cube_width = 2.0 * (r.x + r.y + r.z) * cam.focal_px(height) / cam.view_depth(cc);
        let ratio = (sphere_x - cube_x).abs() / cube_width;
        assert!(
            (ratio - 0.35).abs() < 2e-3,
            "yaw {yaw}: offset {ratio} cube widths"
        );
        let far_cube = cube
            .iter()
            .map(|p| cam.view_depth(Vec3::from(*p)))
            .fold(f32::NEG_INFINITY, f32::max);
        let near_sphere = sphere
            .iter()
            .map(|p| cam.view_depth(Vec3::from(*p)))
            .fold(f32::INFINITY, f32::min);
        assert!(far_cube < near_sphere, "yaw {yaw}: depth intervals overlap");
        assert!((cam.view_depth(sc) - cam.view_depth(cc) - 3.0).abs() < 1e-3);
    }
}

/// Which analytic shapes the ray through pixel `(px, py)` hits: bit 0 cube, bit 1 sphere.
fn occluder_label(cam: &Camera, w: u32, h: u32, sc: Vec3, px: f32, py: f32) -> u8 {
    let fwd = (cam.target - cam.eye).normalize();
    let right = fwd.cross(cam.up).normalize();
    let up = right.cross(fwd);
    let t = (cam.fov_y_deg.to_radians() * 0.5).tan();
    let nx = (2.0 * px / w as f32 - 1.0) * t * w as f32 / h as f32;
    let ny = (1.0 - 2.0 * py / h as f32) * t;
    let d = fwd + right * nx + up * ny;
    let mut label = 0u8;
    // Cube [-1, 1]^3 by the slab method.
    let (mut lo, mut hi) = (0.0f32, f32::INFINITY);
    for k in 0..3 {
        let (o, dk) = (cam.eye[k], d[k]);
        let (a, b) = ((-1.0 - o) / dk, (1.0 - o) / dk);
        lo = lo.max(a.min(b));
        hi = hi.min(a.max(b));
    }
    if lo <= hi {
        label |= 1;
    }
    // Unit sphere at `sc`.
    let oc = cam.eye - sc;
    let (bq, cq) = (oc.dot(d), oc.length_squared() - 1.0);
    if bq * bq - d.length_squared() * cq >= 0.0 {
        label |= 2;
    }
    label
}

#[test]
fn occluder_regions_are_each_visible() {
    let dir = scratch("occluder_regions");
    let (width, height) = (1920u32, 1080u32);
    for yaw in [17.0f32, 53.0] {
        let wl = workload_v(&dir, VCase::Occluder, yaw, width, height).unwrap();
        assert_eq!(wl.scene.objects.len(), 2);
        let asset = import(&asset_path(&wl.scene, "back"));
        let ps = &asset.meshes[0].positions;
        let sc = ps.iter().fold(Vec3::ZERO, |a, p| a + Vec3::from(*p)) / ps.len() as f32;
        let cam = Camera::from_desc(&wl.scene.camera);
        let mut counts = [0u32; 4];
        let step = 2usize;
        for y in (0..height as usize).step_by(step) {
            for x in (0..width as usize).step_by(step) {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let label =
                    |dx: f32, dy: f32| occluder_label(&cam, width, height, sc, fx + dx, fy + dy);
                let l = label(0.0, 0.0);
                // A 4 px margin: every ring point must carry the same label.
                let stable = [
                    (-4.0, -4.0),
                    (0.0, -4.0),
                    (4.0, -4.0),
                    (-4.0, 0.0),
                    (4.0, 0.0),
                    (-4.0, 4.0),
                    (0.0, 4.0),
                    (4.0, 4.0),
                ]
                .iter()
                .all(|(dx, dy)| label(*dx, *dy) == l);
                if stable {
                    counts[l as usize] += 1;
                }
            }
        }
        let px = |n: u32| n * (step * step) as u32;
        let (front, back, overlap) = (px(counts[1]), px(counts[2]), px(counts[3]));
        assert!(
            front >= 2000 && back >= 2000 && overlap >= 2000,
            "yaw {yaw}: front-exclusive {front}, back-exclusive {back}, overlap {overlap} px"
        );
    }
}
