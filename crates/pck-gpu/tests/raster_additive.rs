//! Real-GPU tests of the ADDITIVE raster variant: single-pixel energy, soft sprites, occlusion by
//! opaque depth, and point sizes set by the point program.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "raster/rig.rs"]
mod rig;

use pck_core::abi::{GpuObject, GpuWorkItem, ENERGY_SCALE, OBJ_UNLIT};
use pck_core::reference::eval_address;
use pck_gpu::passes::raster::{Program, RasterVariant};
use rig::*;

/// Colour of the additive objects: linear rgb and alpha.
const COLOR: [f32; 4] = [0.25, 0.5, 0.75, 0.6];
/// The object's energy factor (`shade.w`).
const ENERGY: f32 = 0.75;
const ADD: [(RasterVariant, Program); 1] = [(RasterVariant::Additive, Program::Vm)];

fn alpha() -> f32 {
    COLOR[3] * ENERGY
}

/// An unlit additive object with the constant colour and the given point size.
fn additive(rig: &mut Rig, size: f32, t: [f32; 3]) -> GpuObject {
    let prog = rig.const_program(COLOR);
    let mut o = rig.object(prog, OBJ_UNLIT, t);
    o.shade[2] = size;
    o.shade[3] = ENERGY;
    o.mode[1] = 1;
    o
}

fn energy(rig: &Rig) -> Vec<u32> {
    rig.read_words(rig.targets.energy_buffer(), (W * H * 4) as usize)
}

fn one_sample() -> GpuWorkItem {
    GpuWorkItem {
        object: 0,
        node: 0,
        tile: 0,
        m: 1,
    }
}

/// Expected energy words `[r, g, b, a^2]` of one sample at `(fx, fy)` with the given size.
fn expected_energy(fx: f32, fy: f32, size: f32, rgb: [f32; 3], a: f32) -> Vec<[u32; 4]> {
    let mut out = vec![[0u32; 4]; (W * H) as usize];
    let mut add = |x: u32, y: u32, w: f32| {
        let wa = a * w;
        let e = &mut out[(y * W + x) as usize];
        for (slot, c) in e.iter_mut().zip(rgb) {
            *slot += (c * wa * ENERGY_SCALE).round() as u32;
        }
        e[3] += (wa * wa * ENERGY_SCALE).round() as u32;
    };
    if size <= 1.0 {
        add((fx as u32).min(W - 1), (fy as u32).min(H - 1), 1.0);
    } else {
        let r = size.min(32.0) / 2.0;
        for y in 0..H {
            for x in 0..W {
                let (dx, dy) = (x as f32 + 0.5 - fx, y as f32 + 0.5 - fy);
                let dist = (dx * dx + dy * dy).sqrt();
                if dist <= r {
                    let t = (dist / r).clamp(0.0, 1.0);
                    add(x, y, 1.0 - t * t * (3.0 - 2.0 * t));
                }
            }
        }
    }
    out
}

/// Draws the single sample of `obj` additively and returns its pixel-space centre and the energy.
fn draw_sample(rig: &mut Rig, obj: GpuObject) -> ((f32, f32), Vec<u32>) {
    rig.set_scene(vec![obj], [0.0, 0.0, 1.0, 0.2], 0.0);
    rig.set_items(&[one_sample()]);
    let (valid, recs) = capture_run(rig);
    assert_eq!((valid, recs.len()), (1, 1));
    let ro = rig.cpu_ref(0);
    let p = eval_address(&ro, recs[0].leaf, recs[0].j, None).unwrap();
    let (fx, fy, _) = project(&rig.vp, p.pos);
    rig.run(&ADD);
    ((fx, fy), energy(rig))
}

/// Compares the GPU energy with the CPU model of one sprite, pixel by pixel (+-1 code), and
/// returns the number of non-zero pixels.
fn assert_sprite(centre: (f32, f32), size: f32, got: &[u32]) -> usize {
    let rgb = [COLOR[0], COLOR[1], COLOR[2]];
    let want = expected_energy(centre.0, centre.1, size, rgb, alpha());
    let mut nonzero = 0;
    for (i, (g, w)) in got.chunks_exact(4).zip(&want).enumerate() {
        for (c, (a, b)) in g.iter().zip(w).enumerate() {
            assert!(
                a.abs_diff(*b) <= 1,
                "pixel ({}, {}) channel {c}: gpu {a} cpu {b}",
                i as u32 % W,
                i as u32 / W,
            );
        }
        nonzero += usize::from(g.iter().any(|&v| v != 0));
    }
    nonzero
}

#[test]
fn single_pixel_energy_sums_exactly() {
    let mut rig = Rig::new(ctx());
    let obj = additive(&mut rig, 0.0, [0.8, 0.0, 0.0]);
    rig.set_scene(vec![obj], [0.0, 0.0, 1.0, 0.2], 0.0);
    rig.set_items(&full_items(&[0], M_FULL));
    let (valid, _) = capture_run(&rig);
    let in_view = cpu_in_view(&rig, M_FULL);
    assert!(
        (valid as usize).abs_diff(in_view) <= 2 && valid < 64 * M_FULL,
        "{valid} valid, cpu {in_view}"
    );
    rig.run(&ADD);
    let e = energy(&rig);
    let a = alpha();
    let each = COLOR.map(|c| (c * a * ENERGY_SCALE).round() as u64);
    let alpha_each = (a * a * ENERGY_SCALE).round() as u64;
    for (c, per_sample) in each.iter().take(3).enumerate() {
        let sum: u64 = e.chunks_exact(4).map(|p| u64::from(p[c])).sum();
        assert_eq!(sum, u64::from(valid) * per_sample, "channel {c}");
    }
    let sum_a: u64 = e.chunks_exact(4).map(|p| u64::from(p[3])).sum();
    assert_eq!(sum_a, u64::from(valid) * alpha_each, "alpha channel");
}

#[test]
fn sprite_spreads_one_sample_over_a_soft_disc() {
    let mut rig = Rig::new(ctx());
    let obj = additive(&mut rig, 9.0, [0.0; 3]);
    let (centre, e) = draw_sample(&mut rig, obj);
    let nonzero = assert_sprite(centre, 9.0, &e);
    assert!(
        nonzero >= 40,
        "a 9 px sprite covers about 64 pixels, got {nonzero}"
    );

    let r = 4.5f32;
    let mut peak = (0u32, 0u32);
    let mut total = [0u64; 3];
    for (i, p) in e.chunks_exact(4).enumerate() {
        let (x, y) = (i as u32 % W, i as u32 / W);
        if p.iter().any(|&v| v != 0) {
            let (dx, dy) = (x as f32 + 0.5 - centre.0, y as f32 + 0.5 - centre.1);
            assert!(
                (dx * dx + dy * dy).sqrt() <= r + 1.0,
                "({x}, {y}) outside the sprite"
            );
        }
        if p[0] > e[4 * (peak.1 * W + peak.0) as usize] {
            peak = (x, y);
        }
        for (t, v) in total.iter_mut().zip(p) {
            *t += u64::from(*v);
        }
    }
    let centre_pix = (centre.0 as u32, centre.1 as u32);
    let at = |(x, y): (u32, u32)| e[4 * (y * W + x) as usize];
    assert!(
        at(centre_pix) >= at(peak),
        "maximum at the sample's own pixel"
    );
    let integral = 0.3 * std::f32::consts::PI * r * r;
    for (c, t) in total.iter().enumerate() {
        let want = f64::from(COLOR[c] * alpha() * ENERGY_SCALE * integral);
        assert!(
            (*t as f64 - want).abs() <= 0.15 * want,
            "channel {c}: total {t}, integral {want}"
        );
    }
}

#[test]
fn sprite_size_is_capped_and_unit_size_is_one_pixel() {
    let mut rig = Rig::new(ctx());
    for size in [1.0f32, 1.5, 100.0] {
        let obj = additive(&mut rig, size, [0.0; 3]);
        let (centre, e) = draw_sample(&mut rig, obj);
        let nonzero = assert_sprite(centre, size, &e);
        if size <= 1.0 {
            assert_eq!(nonzero, 1);
        } else if size > 32.0 {
            let r = 16.0f32;
            let far = e.chunks_exact(4).enumerate().any(|(i, p)| {
                let (dx, dy) = (
                    (i as u32 % W) as f32 + 0.5 - centre.0,
                    (i as u32 / W) as f32 + 0.5 - centre.1,
                );
                p[0] != 0 && (dx * dx + dy * dy).sqrt() > r + 1.0
            });
            assert!(!far, "radius is capped at 16 pixels");
        }
    }
}

#[test]
fn point_program_size_overrides_the_object_size() {
    let mut rig = Rig::new(ctx());
    for (shade_size, delta, size) in [(2.0f32, 7.0f32, 9.0f32), (9.0, -8.0, 1.0)] {
        let mut prog = Vec::new();
        isa_encode(&mut prog, COLOR, delta);
        let base = rig.add_words(&prog);
        let mut o = rig.object(
            (base, prog.len() as u32, pck_core::abi::NONE),
            OBJ_UNLIT,
            [0.0; 3],
        );
        o.shade[2] = shade_size;
        o.shade[3] = ENERGY;
        let (centre, e) = draw_sample(&mut rig, o);
        let nonzero = assert_sprite(centre, size, &e);
        assert_eq!(
            nonzero > 1,
            size > 1.0,
            "size {size} from the program, shade.z {shade_size}"
        );
    }
}

/// Program: colour register = `color`, point size += `delta`.
fn isa_encode(out: &mut Vec<u32>, color: [f32; 4], delta: f32) {
    use pck_core::isa;
    isa::encode(op("const4"), 2, &[], &color.map(f32::to_bits), out);
    isa::encode(op("const4"), 16, &[], &[0, 0, 0, delta.to_bits()], out);
    isa::encode(op("add"), 0, &[0, 16], &[], out);
}

/// Runs an opaque FAST depth pass of an object at `opaque_t`, then the additive samples of an
/// object at `add_t` on top of it, and compares with the additive pass alone.
fn occlusion_case(add_t: [f32; 3], opaque_t: [f32; 3], additive_is_nearer: bool) {
    let mut rig = Rig::new(ctx());
    let add_obj = additive(&mut rig, 0.0, add_t);
    let opaque_prog = rig.const_program(COL_B);
    let opaque = rig.object(opaque_prog, OBJ_UNLIT, opaque_t);
    rig.set_scene(vec![add_obj, opaque], [0.0, 0.0, 1.0, 0.2], 0.0);

    rig.set_items(&full_items(&[0], M_FULL));
    rig.run(&ADD);
    let baseline = energy(&rig);

    rig.set_items(&full_items(&[1], M_FULL));
    rig.run(&[(RasterVariant::FastDepth, Program::Vm)]);
    rig.set_items(&full_items(&[0], M_FULL));
    rig.run_keep(&ADD);
    let got = energy(&rig);

    let (add_rect, opq_rect) = (rig.rect(add_t), rig.rect(opaque_t));
    let (mut hidden, mut kept) = (0, 0);
    for y in 0..H {
        for x in 0..W {
            let i = 4 * (y * W + x) as usize;
            let (g, b) = (&got[i..i + 4], &baseline[i..i + 4]);
            if !add_rect.touches(x, y, 2.0) {
                assert_eq!(g, [0; 4], "no additive samples outside ({x}, {y})");
            } else if additive_is_nearer || !opq_rect.touches(x, y, 2.0) {
                assert_eq!(g, b, "unoccluded pixel ({x}, {y}) must add normally");
                kept += usize::from(add_rect.covers(x, y, 2.0));
            } else if opq_rect.covers(x, y, 2.0) {
                assert_eq!(g, [0; 4], "pixel ({x}, {y}) is behind the opaque surface");
                hidden += usize::from(b.iter().any(|&v| v != 0));
            }
        }
    }
    assert!(kept > 1_000, "only {kept} unoccluded pixels checked");
    if additive_is_nearer {
        assert_eq!(got, baseline, "additive in front adds everywhere");
    } else {
        assert!(hidden > 1_000, "only {hidden} occluded pixels checked");
    }
}

#[test]
fn additive_behind_opaque_depth_adds_nothing_where_covered() {
    occlusion_case([0.0, 0.0, 0.0], [-0.6, -0.6, 1.0], false);
}

#[test]
fn additive_in_front_of_opaque_depth_adds_everywhere() {
    occlusion_case([-0.6, -0.6, 1.0], [0.0, 0.0, 0.0], true);
}

#[test]
fn negative_alpha_additive_sprite_adds_zero_energy() {
    let mut rig = Rig::new(ctx());
    for size in [0.0f32, 9.0] {
        let prog = rig.const_program([0.5, 0.5, 0.5, -0.5]);
        let mut obj = rig.object(prog, OBJ_UNLIT, [0.0; 3]);
        obj.shade[2] = size;
        obj.shade[3] = 1.0;
        obj.mode[1] = 1;
        rig.set_scene(vec![obj], [0.0, 0.0, 1.0, 0.2], 0.0);
        rig.set_items(&[one_sample()]);
        rig.run(&ADD);
        let e = energy(&rig);
        assert!(
            e.iter().all(|&w| w == 0),
            "negative alpha size={size} added non-zero energy"
        );
    }
}
