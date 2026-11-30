//! Workload V fidelity suite (RUBRIC §2 workload V, §3 image oracle, gate-9 row 1).
//!
//! Every case renders exactly one frame with the shipped high-quality defaults of the workload,
//! then compares the product with the CPU rasterization of the original triangles (the files the
//! workload wrote, imported back with their node transforms; never the baked atlas).
//!
//! Depth note: `S` uses `Engine::read_depth` (depth after the default depth-aware hole fill,
//! before artistic post) and the raw pre-fill coverage uses `Engine::read_resolved_depth`; the
//! kernel documentation defines them this way.

pub(in crate::suite) mod fixture;
mod motion;
mod occluder;

use std::path::Path;

use fixture::{Fixture, Shot};

use super::image::{write_abs_diff, write_color, write_depth, write_mask};
use super::{Compare, Row, SuiteOptions, SuiteReport};
use crate::verify::{metrics, psnr, RefImage};
use crate::workloads::VCase;
use pck_engine::error::EngineError;

/// Display name of a case.
fn case_name(case: VCase) -> &'static str {
    match case {
        VCase::Cube => "V-cube",
        VCase::Sphere => "V-sphere",
        VCase::Torus => "V-torus",
        VCase::Occluder => "V-occluder",
        VCase::TexturedCube => "V-textured-cube",
    }
}

/// Rows of the standard fidelity metrics; `q_min` is the PSNR threshold of the case.
fn still_rows(
    report: &mut SuiteReport,
    fx: &mut Fixture,
    name: &str,
    reference: &RefImage,
    shot: &Shot,
    q_min: f64,
) -> Result<(), EngineError> {
    let m = metrics(reference, &shot.linear, &shot.filled, &shot.raw);
    let stats = fx.engine.stats()?;
    let cap = 16.0 * f64::from(fx.size.0) * f64::from(fx.size.1);
    report.push(Row::info(name, "reference G pixels", m.g_pixels as f64));
    report.push(Row::new(
        name,
        "reference G pixels (non-empty foreground)",
        m.g_pixels as f64,
        1.0,
        Compare::AtLeast,
    ));
    report.push(Row::info(name, "product S pixels", m.s_pixels as f64));
    let (mut s_outside_g, mut g_outside_s) = (0u64, 0u64);
    for (cov, d) in reference.coverage.iter().zip(&shot.filled) {
        let (g, s) = (*cov >= 0.5, *d > 0.0);
        s_outside_g += u64::from(s && !g);
        g_outside_s += u64::from(g && !s);
    }
    report.push(Row::info(name, "S pixels outside G", s_outside_g as f64));
    report.push(Row::info(name, "G pixels outside S", g_outside_s as f64));
    report.push(Row::info(
        name,
        "Q over interior only (dB)",
        interior_psnr(reference, &shot.linear),
    ));
    report.push(Row::new(
        name,
        "hole fraction h",
        m.hole_fraction,
        0.001,
        Compare::AtMost,
    ));
    report.push(Row::new(
        name,
        "silhouette IoU I",
        m.iou,
        0.99,
        Compare::AtLeast,
    ));
    report.push(Row::new(
        name,
        "shaded PSNR Q (dB)",
        m.psnr_db,
        q_min,
        Compare::AtLeast,
    ));
    report.push(Row::new(
        name,
        "raw pre-fill coverage",
        m.raw_coverage,
        0.75,
        Compare::AtLeast,
    ));
    report.push(Row::info(
        name,
        "issued samples",
        f64::from(stats.samples_issued),
    ));
    report.push(Row::new(
        name,
        "issued samples (cap 16 W H)",
        f64::from(stats.samples_issued),
        cap,
        Compare::AtMost,
    ));
    report.push(Row::info(
        name,
        "logical points log2",
        (stats.logical_points as f64).log2(),
    ));
    Ok(())
}

/// PSNR (dB) over the pixels at least 2 px inside `G` (`G` eroded by 2, Chebyshev), where the
/// product's linear colour is compared with the reference colour.
fn interior_psnr(reference: &RefImage, linear: &[[f32; 4]]) -> f64 {
    let (w, h) = (reference.width as i64, reference.height as i64);
    let in_g = |x: i64, y: i64| {
        x >= 0 && y >= 0 && x < w && y < h && reference.coverage[(y * w + x) as usize] >= 0.5
    };
    let (mut sq, mut n) = (0.0f64, 0u64);
    for y in 0..h {
        for x in 0..w {
            let inside = (-2..=2).all(|dy| (-2..=2).all(|dx| in_g(x + dx, y + dy)));
            if !inside {
                continue;
            }
            let p = (y * w + x) as usize;
            n += 1;
            for (a, b) in linear[p].iter().zip(&reference.color[p]) {
                sq += (f64::from(*a) - f64::from(*b)).powi(2);
            }
        }
    }
    if n == 0 {
        f64::INFINITY
    } else {
        psnr(sq / (3.0 * n as f64))
    }
}

fn slug(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

/// Writes product, reference, absolute difference, raw and filled masks and the product depth.
fn write_images(
    opts: &SuiteOptions,
    report: &mut SuiteReport,
    name: &str,
    reference: &RefImage,
    shot: &Shot,
) -> Result<(), EngineError> {
    let (w, h) = (reference.width, reference.height);
    let dir = opts.out_dir.join("v");
    let stem = slug(name);
    let product: Vec<[f32; 3]> = shot.linear.iter().map(|c| [c[0], c[1], c[2]]).collect();
    let mut put = |suffix: &str, write: &dyn Fn(&Path) -> Result<(), EngineError>| {
        let file = format!("{stem}_{suffix}.png");
        write(&dir.join(&file))?;
        report.artifacts.push(format!("v/{file}"));
        Ok::<(), EngineError>(())
    };
    put("product", &|p| {
        write_color(p, w, h, product.iter().copied())
    })?;
    put("reference", &|p| {
        write_color(p, w, h, reference.color.iter().copied())
    })?;
    put("diff", &|p| {
        write_abs_diff(p, w, h, &product, &reference.color)
    })?;
    put("raw_mask", &|p| {
        write_mask(p, w, h, shot.raw.iter().map(|d| *d > 0.0))
    })?;
    put("filled_mask", &|p| {
        write_mask(p, w, h, shot.filled.iter().map(|d| *d > 0.0))
    })?;
    put("depth", &|p| write_depth(p, w, h, &shot.filled))
}

/// One (case, yaw) view: standard rows, the images and the case-specific extras.
fn run_view(
    opts: &SuiteOptions,
    report: &mut SuiteReport,
    case: VCase,
    yaw: f32,
) -> Result<(), EngineError> {
    let name = format!("{} yaw {yaw}", case_name(case));
    let mut fx = fixture::open(opts, &opts.context, case, yaw)?;
    let reference = fx.reference();
    let shot = fx.shoot()?;
    let q_min = if case == VCase::TexturedCube {
        35.0
    } else {
        30.0
    };
    still_rows(report, &mut fx, &name, &reference, &shot, q_min)?;
    let cam = fx.ref_cam();
    let fr = fixture::framing(&fixture::world_points(&fx.asset), &cam);
    let image_h = f64::from(fx.size.1);
    report.push(Row::info(
        &name,
        "silhouette columns outside the frame, left (px)",
        fr.left_overflow,
    ));
    report.push(Row::info(
        &name,
        "silhouette columns outside the frame, right (px)",
        fr.right_overflow,
    ));
    report.push(Row::info(
        &name,
        "foreground height / image height",
        fr.height_px / image_h,
    ));
    report.push(Row::new(
        &name,
        "foreground height error vs 0.8 H (px)",
        (fr.height_px - 0.8 * image_h).abs(),
        1.0,
        Compare::AtMost,
    ));
    if opts.write_images {
        write_images(opts, report, &name, &reference, &shot)?;
    }
    if case == VCase::Occluder {
        let (front, back) = occluder::split(&fx.asset, &fx.ref_cam())?;
        let (front_ref, back_ref) = (fx.reference_of(&front), fx.reference_of(&back));
        occluder::depth_rows(report, &name, &reference, (&front_ref, &back_ref), &shot);
        if yaw == 17.0 {
            occluder::edl_rows(&mut fx, report, &name, &reference, &shot)?;
        }
    }
    if matches!(case, VCase::Sphere | VCase::Torus) && yaw == 17.0 && !opts.quick {
        motion::rows(&mut fx, report, &name, yaw)?;
    }
    Ok(())
}

/// The portable path: the occluder depth rows on a device without 64-bit atomics.
fn run_portable(
    opts: &SuiteOptions,
    report: &mut SuiteReport,
    yaw: f32,
) -> Result<(), EngineError> {
    let name = format!("{} yaw {yaw} (no int64)", case_name(VCase::Occluder));
    let context = pck_gpu::ContextOptions {
        force_no_int64: true,
        ..opts.context.clone()
    };
    let mut fx = fixture::open(opts, &context, VCase::Occluder, yaw)?;
    let reference = fx.reference();
    let shot = fx.shoot()?;
    let (front, back) = occluder::split(&fx.asset, &fx.ref_cam())?;
    let (front_ref, back_ref) = (fx.reference_of(&front), fx.reference_of(&back));
    occluder::depth_rows(report, &name, &reference, (&front_ref, &back_ref), &shot);
    Ok(())
}

/// Runs the V suite.
///
/// Full: cube, sphere, torus, occluder and textured cube at yaw 17 and 53 (pitch 19), motion
/// for sphere and torus (starting at yaw 17), the EDL check on the occluder at yaw 17 and the
/// occluder repeated without 64-bit atomics. `quick`: cube and occluder at yaw 17 (no motion,
/// no texture, no portable repeat).
///
/// # Errors
/// Any [`EngineError`] from building, rendering or reading back a case.
pub fn run(opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    let mut report = SuiteReport::new("v");
    let (cases, yaws): (&[VCase], &[f32]) = if opts.quick {
        (&[VCase::Cube, VCase::Occluder], &[17.0])
    } else {
        (
            &[
                VCase::Cube,
                VCase::Sphere,
                VCase::Torus,
                VCase::Occluder,
                VCase::TexturedCube,
            ],
            &[17.0, 53.0],
        )
    };
    for &case in cases {
        for &yaw in yaws {
            run_view(opts, &mut report, case, yaw)?;
        }
    }
    if !opts.quick {
        for &yaw in yaws {
            run_portable(opts, &mut report, yaw)?;
        }
    }
    report.notes.push(
        "Oracle: CPU rasterization of the triangles imported back from the written workload \
         files (8x8 subsamples, linear RGB, nearest depth, black background); S = depth after \
         the default depth-aware hole fill (Engine::read_depth), raw coverage uses the depth \
         straight after resolve (Engine::read_resolved_depth)."
            .into(),
    );
    report.notes.push(
        "Leakage: pixels where the cube-only reference covers the pixel (>= 1/2, nearer than \
         the sphere) but the product's filled depth equals the sphere-only reference depth \
         within 1%; cube and sphere are the two welded connected components of the imported \
         geometry."
            .into(),
    );
    report.notes.push(
        "Framing (RUBRIC line 47): \"fit union orthogonally to image center by camera dolly until \
         bounding box height = 80% of image +/- 1 pixel\", measured on the projected mesh \
         vertices; the height row is gated at 1 px. Horizontal overflow of the silhouette \
         (info rows) occurs only for the torus, which is wider than 16:9 at that height."
            .into(),
    );
    report.notes.push(
        "Motion: 120 frames, yaw 17 + 0.25 degrees per frame, one render per frame with a \
         fresh reference; temporal error is the nearest-rank 95th percentile over consecutive \
         pairs; duplicates are byte-identical consecutive outputs."
            .into(),
    );
    Ok(report)
}
