//! Real-GPU tests of facing-consistent HQ accumulation: a hidden back-facing neighbour within the
//! depth tolerance must not leak into the visible face, while same-facing surfaces still average.
//! The resolved colour is `acc rgb / count / ACC_SCALE`, read straight from the accumulators.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "raster/rig.rs"]
mod rig;

use glam::{Mat4, Vec3, Vec4};
use pck_core::abi::{GLOBAL_PLAIN_TOLERANCE, OBJ_UNLIT};
use pck_gpu::passes::raster::{Program, RasterVariant};
use rig::*;

const HQ: [(RasterVariant, Program); 2] = [
    (RasterVariant::HqDepth, Program::Vm),
    (RasterVariant::HqColor, Program::Vm),
];
/// Recession angle of the hidden neighbour: grazing, so it stays within the 1% tolerance for the
/// first ~30% of its width.
const TILT: f32 = 0.1;

/// The neighbour quad sharing the edge `x = 0` of the visible quad and receding behind it.
/// `front` chooses whether its normal faces the camera (a hidden front-facing surface) or away.
fn neighbour(front: bool) -> Mat4 {
    let (s, c) = TILT.sin_cos();
    let u = Vec4::new(c, 0.0, -s, 0.0);
    let v = Vec4::new(0.0, 1.0, 0.0, 0.0);
    if front {
        // local x -> u, local y -> v: normal u x v = (sin, 0, cos), toward the camera.
        Mat4::from_cols(u, v, Vec4::new(s, 0.0, c, 0.0), Vec4::W)
    } else {
        // local x -> v, local y -> u: normal v x u = (-sin, 0, -cos), away from the camera.
        Mat4::from_cols(v, u, Vec4::new(-s, 0.0, -c, 0.0), Vec4::W)
    }
}

/// Renders the visible quad A (colour A, facing the camera) and the neighbour B (colour B).
fn crease(rig: &mut Rig, b_front: bool) {
    let (pa, pb) = (rig.const_program(COL_A), rig.const_program(COL_B));
    let a = rig.object(pa, OBJ_UNLIT, [0.0; 3]);
    let mut b = rig.object(pb, OBJ_UNLIT, [0.0; 3]);
    let m = neighbour(b_front);
    b.model_a = m.to_cols_array_2d();
    b.norm_a = pck_core::math::normal_matrix_3x4(&m);
    rig.set_scene(vec![a, b], [0.0, 0.0, 1.0, 0.2], 0.01);
    rig.set_items(&full_items(&[0, 1], M_DENSE));
    rig.run(&HQ);
}

/// Mean linear colour and sample count of pixel `i` from the accumulators.
fn mean(acc: &[u32], i: usize) -> ([f32; 3], u32) {
    let n = acc[5 * i + 3];
    let m = |c: usize| acc[5 * i + c] as f32 / n.max(1) as f32 / 65535.0;
    ([m(0), m(1), m(2)], n)
}

/// Pixels of the 8 px band inside A's left edge (the crease), away from the other edges.
fn band(rig: &Rig) -> Vec<usize> {
    let r = rig.rect([0.0; 3]);
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let (xf, yf) = (x as f32, y as f32);
            if xf >= r.x0 + 1.0 && xf <= r.x0 + 9.0 && yf >= r.y0 + 2.0 && yf + 1.0 <= r.y1 - 2.0 {
                out.push((y * W + x) as usize);
            }
        }
    }
    out
}

#[test]
fn hidden_back_facing_neighbour_does_not_leak_into_the_visible_face() {
    let mut rig = Rig::new(ctx());
    crease(&mut rig, false);
    let acc = rig.acc();
    let pixels = band(&rig);
    assert!(pixels.len() > 500, "{} band pixels", pixels.len());
    for i in pixels {
        let (rgb, n) = mean(&acc, i);
        assert!(n > 0, "no samples at pixel {i}");
        for (got, want) in rgb.iter().zip(COL_A) {
            assert!(
                (got - want).abs() <= 1.0 / 255.0,
                "pixel ({}, {}): mean {rgb:?} vs colour A {COL_A:?}",
                i as u32 % W,
                i as u32 / W
            );
        }
    }
}

#[test]
fn hidden_front_facing_neighbour_within_tolerance_still_averages() {
    let mut rig = Rig::new(ctx());
    crease(&mut rig, true);
    let acc = rig.acc();
    let mut mixed = 0;
    let pixels = band(&rig);
    for &i in &pixels {
        let (rgb, n) = mean(&acc, i);
        assert!(n > 0);
        let (a, b) = (COL_A[0], COL_B[0]);
        if (rgb[0] - a).abs() > 0.02 && (rgb[0] - b).abs() > 0.02 && rgb[0] > a && rgb[0] < b {
            mixed += 1;
        }
    }
    assert!(
        mixed * 10 >= pixels.len() * 9,
        "{mixed} of {} band pixels are a mix of both faces",
        pixels.len()
    );
}

/// The visible quad A, optionally turned around its centre so it faces away from the camera.
fn single(rig: &mut Rig, flipped: bool) {
    let p = rig.const_program(COL_A);
    let mut a = rig.object(p, OBJ_UNLIT, [0.0; 3]);
    if flipped {
        let m = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0))
            * Mat4::from_rotation_y(std::f32::consts::PI);
        a.model_a = m.to_cols_array_2d();
        a.norm_a = pck_core::math::normal_matrix_3x4(&m);
    }
    rig.set_scene(vec![a], [0.0, 0.0, 1.0, 0.2], 0.01);
    rig.set_items(&full_items(&[0], M_DENSE));
    rig.run(&HQ);
}

#[test]
fn a_quad_seen_from_behind_resolves_with_the_same_counts() {
    let mut rig = Rig::new(ctx());
    let r = rig.rect([0.0; 3]);
    let inside = |x: u32, y: u32| r.covers(x, y, 2.0);
    single(&mut rig, false);
    let front = rig.acc();
    single(&mut rig, true);
    let back = rig.acc();
    let (mut nf, mut nb) = (0u64, 0u64);
    for y in 0..H {
        for x in 0..W {
            if inside(x, y) {
                let i = (y * W + x) as usize;
                assert!(back[5 * i + 3] > 0, "back-facing pixel ({x}, {y}) is empty");
                let (rgb, _) = mean(&back, i);
                assert!((rgb[0] - COL_A[0]).abs() <= 1.0 / 255.0);
                nf += u64::from(front[5 * i + 3]);
                nb += u64::from(back[5 * i + 3]);
            }
        }
    }
    let ratio = nb as f64 / nf as f64;
    assert!(
        (ratio - 1.0).abs() <= 0.05,
        "count ratio back/front {ratio}"
    );
}

#[test]
fn depth_keys_differ_from_the_facing_bit_only() {
    let mut rig = Rig::new(ctx());
    let r = rig.rect([0.0; 3]);
    single(&mut rig, false);
    let (front_raw, front) = (
        rig.targets.read_inv(rig.ctx).unwrap(),
        rig.targets.read_inv_hq(rig.ctx).unwrap(),
    );
    single(&mut rig, true);
    let (back_raw, back) = (
        rig.targets.read_inv(rig.ctx).unwrap(),
        rig.targets.read_inv_hq(rig.ctx).unwrap(),
    );
    let mut checked = 0;
    for y in 0..H {
        for x in 0..W {
            if r.covers(x, y, 2.0) {
                let i = (y * W + x) as usize;
                assert_eq!(front_raw[i] & 1, 1, "front facing bit at ({x}, {y})");
                assert_eq!(back_raw[i] & 1, 0, "back facing bit at ({x}, {y})");
                assert_eq!(front[i], back[i], "masked key at ({x}, {y})");
                assert!((depth_of(front[i]) - 3.0).abs() <= 1e-5);
                checked += 1;
            }
        }
    }
    assert!(checked > 5_000);
}

#[test]
fn portable_path_matches_the_64_bit_path_on_the_crease() {
    assert!(
        ctx().caps.int64_atomics,
        "needs 64-bit atomics on the default context"
    );
    let mut wide = Rig::new(ctx());
    let mut portable = Rig::new(ctx_no64());
    crease(&mut wide, false);
    crease(&mut portable, false);
    assert_eq!(wide.acc(), portable.acc(), "accumulators");
    assert_eq!(
        wide.targets.read_inv(wide.ctx).unwrap(),
        portable.targets.read_inv(portable.ctx).unwrap(),
        "depth keys"
    );
}

#[test]
fn plain_tolerance_flag_restores_the_leak_only_inside_the_tolerance_zone() {
    let mut rig = Rig::new(ctx());
    crease(&mut rig, false);
    let facing = rig.acc();
    rig.flags = GLOBAL_PLAIN_TOLERANCE;
    crease(&mut rig, false);
    let plain = rig.acc();
    let r = rig.rect([0.0; 3]);
    let (mut leaked, mut band_pixels, mut identical) = (0, 0, 0);
    for y in 0..H {
        for x in 0..W {
            let (xf, yf) = (x as f32, y as f32);
            if !(xf >= r.x0 + 1.0
                && xf + 1.0 <= r.x1 - 2.0
                && yf >= r.y0 + 2.0
                && yf + 1.0 <= r.y1 - 2.0)
            {
                continue;
            }
            let i = (y * W + x) as usize;
            if xf <= r.x0 + 9.0 {
                band_pixels += 1;
                let (rgb, _) = mean(&plain, i);
                leaked += usize::from((rgb[0] - COL_A[0]).abs() > 0.02);
            } else if xf >= r.x0 + 45.0 {
                // Beyond the tolerance zone of the hidden neighbour both rules agree exactly.
                assert_eq!(
                    plain[5 * i..5 * i + 5],
                    facing[5 * i..5 * i + 5],
                    "({x}, {y})"
                );
                identical += 1;
            }
        }
    }
    assert!(band_pixels > 500 && identical > 5_000);
    assert!(
        leaked * 10 >= band_pixels * 9,
        "{leaked} of {band_pixels} band pixels leak with the plain tolerance"
    );
}
