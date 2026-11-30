//! CPU reference oracle: rasterizer exactness, shading, textures and the RUBRIC §3 metrics.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use glam::Mat4;
use pck_core::asset::{Material, MeshData, SceneAsset, Texture};
use pck_verify::verify::{
    depth_agreement, metrics, mse_ring, psnr, rasterize, srgb_patch_code, temporal_error,
    RefCamera, RefImage, RefLight,
};

const LIT: RefLight = RefLight {
    dir: [0.0, 0.0, 1.0],
    ambient: 0.2,
    unlit: false,
};
const UNLIT: RefLight = RefLight {
    dir: [0.0, 0.0, 1.0],
    ambient: 0.2,
    unlit: true,
};

fn persp(w: u32, h: u32) -> RefCamera {
    RefCamera {
        view: Mat4::IDENTITY,
        proj: glam::camera::rh::proj::directx::perspective(
            45f32.to_radians(),
            w as f32 / h as f32,
            0.1,
            100.0,
        ),
        width: w,
        height: h,
        near: 0.1,
    }
}

/// Axis-aligned quad of half-size `s` at `z` (corners: TL, TR, BL, BR as seen by the camera).
fn quad(s: f32, z: f32) -> MeshData {
    MeshData {
        positions: vec![[-s, s, z], [s, s, z], [-s, -s, z], [s, -s, z]],
        indices: vec![0, 2, 1, 1, 2, 3],
        normals: Some(vec![[0.0, 0.0, 1.0]; 4]),
        ..MeshData::default()
    }
}

fn with_color(mut m: MeshData, c: [[u8; 4]; 4]) -> MeshData {
    m.colors = Some(c.to_vec());
    m
}

fn render(m: MeshData, cam: &RefCamera, light: &RefLight) -> RefImage {
    rasterize(&SceneAsset::single_mesh(m), Mat4::IDENTITY, cam, light)
}

#[test]
fn triangle_coverage_is_exact() {
    let cam = RefCamera {
        view: Mat4::IDENTITY,
        proj: Mat4::IDENTITY,
        width: 4,
        height: 4,
        near: 0.1,
    };
    let tri = MeshData {
        positions: vec![[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]],
        indices: vec![0, 1, 2],
        ..MeshData::default()
    };
    let img = render(tri, &cam, &UNLIT);
    for y in 0..4usize {
        for x in 0..4usize {
            let want = match x.cmp(&y) {
                std::cmp::Ordering::Less => 1.0,
                std::cmp::Ordering::Greater => 0.0,
                // 28 strictly inside + 8 on the inclusive diagonal edge.
                std::cmp::Ordering::Equal => 36.0 / 64.0,
            };
            let p = y * 4 + x;
            assert!((img.coverage[p] - want).abs() < 1e-6, "cov ({x},{y})");
            for c in 0..3 {
                assert!((img.color[p][c] - want).abs() < 1e-6, "col ({x},{y})");
            }
        }
    }
}

#[test]
fn quad_depth_and_area() {
    let cam = persp(64, 64);
    let img = render(quad(0.5, -3.0), &cam, &UNLIT);
    let mut area = 0.0f64;
    for (&c, &d) in img.coverage.iter().zip(&img.depth) {
        area += f64::from(c);
        if c > 0.0 && d > 0.0 {
            assert!((d - 3.0).abs() < 1e-5);
        }
    }
    let side = 1.0 / (3.0 * f64::from(22.5f32.to_radians()).tan()) * 32.0;
    let want = side * side;
    assert!((area - want).abs() / want < 0.01, "area {area} vs {want}");
    assert_eq!(img.depth[0], 0.0);
}

#[test]
fn nearest_surface_wins() {
    let cam = persp(64, 64);
    let red = with_color(quad(0.5, -2.0), [[255, 0, 0, 255]; 4]);
    let blue = with_color(quad(4.0, -4.0), [[0, 0, 255, 255]; 4]);
    let asset = SceneAsset {
        meshes: vec![blue, red],
        ..SceneAsset::default()
    };
    let img = rasterize(&asset, Mat4::IDENTITY, &cam, &UNLIT);
    let p = 32 * 64 + 32;
    assert!((0..3).all(|c| (img.color[p][c] - [1.0, 0.0, 0.0][c]).abs() < 1e-6));
    assert!((img.depth[p] - 2.0).abs() < 1e-5);
    // A pixel outside the red quad sees the blue one.
    let q = 32 * 64 + 4;
    assert!(img.color[q][2] > 0.99 && img.color[q][0] == 0.0);
    assert!((img.depth[q] - 4.0).abs() < 1e-5);
}

#[test]
fn shading_terms() {
    let cam = persp(64, 64);
    let p = 32 * 64 + 32;
    let white = [[255u8; 4]; 4];
    let img = render(with_color(quad(0.5, -3.0), white), &cam, &LIT);
    assert!((img.color[p][1] - 1.0).abs() < 1e-6);
    let a60 = 60f32.to_radians();
    let light = RefLight {
        dir: [a60.sin(), 0.0, a60.cos()],
        ..LIT
    };
    let img = render(with_color(quad(0.5, -3.0), white), &cam, &light);
    let want = 0.2 + 0.8 * 0.5;
    assert!((img.color[p][0] - want).abs() < 1e-5);
    let mut back = with_color(quad(0.5, -3.0), white);
    back.normals = Some(vec![[0.0, 0.0, -1.0]; 4]);
    let img = render(back, &cam, &LIT);
    assert!((img.color[p][2] - 0.2).abs() < 1e-6);
}

#[test]
fn colors_interpolate_in_linear_light() {
    let cam = persp(64, 64);
    let b = [0, 0, 0, 255];
    let w = [255, 255, 255, 255];
    let img = render(with_color(quad(0.5, -3.0), [b, w, b, w]), &cam, &UNLIT);
    let mid = (img.color[32 * 64 + 31][0] + img.color[32 * 64 + 32][0]) / 2.0;
    assert!((mid - 0.5).abs() < 0.02, "mid {mid}");
}

#[test]
fn texture_bilinear_clamp_at_texel_centres() {
    let cam = persp(64, 64);
    let mut m = quad(1.0, -3.0);
    m.uvs = Some(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]);
    m.material = Some(0);
    let asset = SceneAsset {
        meshes: vec![m],
        materials: vec![Material {
            base_color: [1.0; 4],
            base_color_texture: Some(0),
            ..Material::default()
        }],
        textures: vec![Texture {
            width: 2,
            height: 2,
            rgba8: vec![
                255, 0, 0, 255, 0, 255, 0, 255, // red, green
                0, 0, 255, 255, 255, 255, 255, 255, // blue, white
            ],
        }],
        ..SceneAsset::default()
    };
    let img = rasterize(&asset, Mat4::IDENTITY, &cam, &UNLIT);
    let at = |x: usize, y: usize| img.color[y * 64 + x];
    let near = |c: [f32; 3], w: [f32; 3]| (0..3).all(|i| (c[i] - w[i]).abs() < 0.05);
    assert!(near(at(19, 19), [1.0, 0.0, 0.0]));
    assert!(near(at(45, 19), [0.0, 1.0, 0.0]));
    assert!(near(at(19, 45), [0.0, 0.0, 1.0]));
    assert!(near(at(45, 45), [1.0, 1.0, 1.0]));
    assert!(near(at(32, 32), [0.5, 0.5, 0.5]));
}

fn rect_image(w: u32, h: u32, x0: u32, x1: u32, y0: u32, y1: u32) -> RefImage {
    let n = (w * h) as usize;
    let mut img = RefImage {
        width: w,
        height: h,
        color: vec![[0.0; 3]; n],
        coverage: vec![0.0; n],
        depth: vec![0.0; n],
    };
    for y in y0..y1 {
        for x in x0..x1 {
            let p = (y * w + x) as usize;
            img.coverage[p] = 1.0;
            img.depth[p] = 2.0;
        }
    }
    img
}

fn rgba(img: &RefImage, off: f32) -> Vec<[f32; 4]> {
    img.color
        .iter()
        .map(|c| [c[0] + off, c[1] + off, c[2] + off, 1.0])
        .collect()
}

#[test]
fn metrics_hand_computed() {
    let g = rect_image(100, 60, 10, 50, 10, 35); // 1000 pixels
    let col = rgba(&g, 0.0);
    let m = metrics(&g, &col, &g.depth, &g.depth);
    assert_eq!((m.g_pixels, m.s_pixels), (1000, 1000));
    assert_eq!(m.hole_fraction, 0.0);
    assert_eq!(m.iou, 1.0);
    assert!(m.psnr_db.is_infinite());
    assert_eq!(m.raw_coverage, 1.0);

    let mut holed = g.depth.clone();
    for x in 20..30 {
        holed[20 * 100 + x] = 0.0;
    }
    let m = metrics(&g, &col, &holed, &g.depth);
    assert_eq!(m.hole_fraction, 0.01);

    let shifted = rect_image(100, 60, 11, 51, 10, 35);
    let m = metrics(&g, &col, &shifted.depth, &g.depth);
    assert!((m.iou - 975.0 / 1025.0).abs() < 1e-12);
    assert!((m.hole_fraction - 25.0 / 1000.0).abs() < 1e-12);

    let m = metrics(&g, &rgba(&g, 0.1), &g.depth, &holed);
    assert!((m.psnr_db - 20.0).abs() < 1e-6, "psnr {}", m.psnr_db);
    assert_eq!(m.raw_coverage, 0.99);

    let empty = rect_image(4, 4, 0, 0, 0, 0);
    let m = metrics(&empty, &rgba(&empty, 0.0), &empty.depth, &empty.depth);
    assert_eq!((m.hole_fraction, m.iou), (0.0, 1.0));
    assert!(m.psnr_db.is_infinite());
    assert!((psnr(0.01) - 20.0).abs() < 1e-12);
}

#[test]
fn mse_ring_covers_g_and_exterior_ring() {
    let g = rect_image(20, 20, 8, 12, 8, 12); // 16 pixels
    let mut col = rgba(&g, 0.0);
    // Error 1.0 on a pixel in the 2-px ring, and one outside it.
    col[8 * 20 + 6] = [1.0; 4];
    col[8 * 20 + 3] = [1.0; 4];
    // Region = 8x8 = 64 pixels; one with error 1 in every channel.
    assert!((mse_ring(&g, &col, 2) - 1.0 / 64.0).abs() < 1e-12);
    assert!((mse_ring(&g, &col, 0)).abs() < 1e-12);
}

#[test]
fn depth_agreement_ignores_silhouette() {
    let cam = persp(64, 64);
    let r = render(quad(0.5, -3.0), &cam, &UNLIT);
    assert_eq!(depth_agreement(&r, &r.depth, 2), 1.0);
    let mut bad_edge = r.depth.clone();
    for y in 0..64usize {
        for x in 0..64usize {
            if x <= 20 || x >= 43 || y <= 20 || y >= 43 {
                bad_edge[y * 64 + x] = 0.0;
            }
        }
    }
    assert_eq!(depth_agreement(&r, &bad_edge, 2), 1.0);
    assert!(depth_agreement(&r, &bad_edge, 0) < 1.0);
    let off: Vec<f32> = r.depth.iter().map(|d| d * 1.02).collect();
    assert_eq!(depth_agreement(&r, &off, 2), 0.0);
}

#[test]
fn srgb_codes_round_trip() {
    let decode = |c: u8| {
        let v = f64::from(c) / 255.0;
        (if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }) as f32
    };
    for code in [0u8, 10, 11, 32, 64, 128, 200, 255] {
        assert_eq!(srgb_patch_code(decode(code)), code);
    }
    assert_eq!(srgb_patch_code(0.5), 188);
}

#[test]
fn temporal_error_measures_flicker() {
    let mut prev = rect_image(4, 4, 0, 4, 0, 4);
    let mut cur = prev.clone();
    prev.color.iter_mut().for_each(|c| *c = [0.2; 3]);
    cur.color.iter_mut().for_each(|c| *c = [0.5; 3]);
    let (ip, ic) = (rgba(&prev, 0.0), rgba(&cur, 0.0));
    assert!(temporal_error(&ip, &ic, &prev, &cur).abs() < 1e-7);
    let flicker = rgba(&cur, 0.1);
    let e = temporal_error(&ip, &flicker, &prev, &cur);
    assert!((e - 0.1).abs() < 1e-6, "e {e}");
    assert!(e.is_finite());
}

#[test]
fn empty_regions_never_pass() {
    let empty = rect_image(8, 8, 0, 0, 0, 0);
    assert!(depth_agreement(&empty, &empty.depth, 2).is_nan());
    assert_eq!(
        pck_verify::verify::depth_agreement_counts(&empty, &empty.depth, 2),
        (0, 0)
    );
    let col = rgba(&empty, 0.0);
    assert!(mse_ring(&empty, &col, 2).is_nan());
    assert!(temporal_error(&col, &col, &empty, &empty).is_nan());
}
