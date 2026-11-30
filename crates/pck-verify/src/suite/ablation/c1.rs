//! C1: the stratified implicit sample order against independent hashed sampling.
//!
//! Candidate: Owen-scrambled bit-reversed ordinals with Morton-nested in-leaf coordinates
//! (`SamplerDesc::Owen`). Baseline: independent uniform hashing (`SamplerDesc::Hashed`), the
//! usual stochastic subsampling. Same scene, camera, budget and seeds; only the flag differs.

use glam::Mat4;
use pck_core::traits::ImportOptions;
use pck_io::Registry;

use super::common::{
    engine_for, first_is_candidate, push_benefit, push_input_hash, save_png, seed_base, Triple,
    RUNS,
};
use crate::suite::{Row, SuiteOptions, SuiteReport};
use crate::verify::{metrics, rasterize, RefCamera, RefImage, RefLight};
use crate::workloads::{workload_v, VCase};
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::scene::{RenderDesc, SamplerDesc};

/// Yaw of the V view the ablation renders.
const YAW_DEG: f32 = 17.0;
/// Samples per reference-covered pixel the measurement is capped at.
const SAMPLES_PER_COVERED_PIXEL: u64 = 2;
/// Cap on a reported PSNR so that identical images stay finite in the report.
const PSNR_CAP_DB: f64 = 200.0;

/// One rendered configuration of one sampler.
struct Shot {
    /// Reference-covered pixels without raw (pre-fill) depth, over reference-covered pixels.
    raw_hole: f64,
    /// Shaded PSNR with the shipped defaults (hole fill on, default budget).
    psnr_db: f64,
    /// Final pixels of the shipped-defaults render.
    pixels: Vec<u8>,
}

fn covered_pixels(reference: &RefImage) -> u64 {
    reference.coverage.iter().filter(|&&c| c >= 0.5).count() as u64
}

fn raw_hole_fraction(reference: &RefImage, raw_depth: &[f32]) -> f64 {
    let (mut g, mut holes) = (0u64, 0u64);
    for (c, d) in reference.coverage.iter().zip(raw_depth) {
        if *c >= 0.5 {
            g += 1;
            holes += u64::from(*d <= 0.0);
        }
    }
    if g == 0 {
        0.0
    } else {
        holes as f64 / g as f64
    }
}

/// Renders one frame of `render` (stepped by zero time) on a clean target.
fn render_once(engine: &mut Engine, render: RenderDesc) -> Result<(), EngineError> {
    engine.set_render(render)?;
    engine.step(0.0)?;
    engine.render()
}

fn shoot(
    engine: &mut Engine,
    base: &RenderDesc,
    reference: &RefImage,
    sampler: SamplerDesc,
    seed: u32,
    budget: u64,
) -> Result<Shot, EngineError> {
    // Primary metric: opaque HQ, hole fill off, 2 samples per covered pixel.
    let primary = RenderDesc {
        hole_fill: false,
        sampler,
        seed,
        progressive: true,
        sample_budget: Some(budget),
        ..base.clone()
    };
    render_once(engine, primary)?;
    let raw_hole = raw_hole_fraction(reference, &engine.read_resolved_depth()?);
    // Secondary metric: the shipped defaults of the workload.
    let shipped = RenderDesc {
        sampler,
        seed,
        progressive: true,
        ..base.clone()
    };
    render_once(engine, shipped)?;
    let color = engine.read_linear()?;
    let filled = engine.read_depth()?;
    let raw = engine.read_resolved_depth()?;
    let m = metrics(reference, &color, &filled, &raw);
    Ok(Shot {
        raw_hole,
        psnr_db: m.psnr_db.min(PSNR_CAP_DB),
        pixels: engine.read_pixels()?,
    })
}

fn case_name(case: VCase) -> &'static str {
    match case {
        VCase::Sphere => "C1 V-sphere yaw 17",
        VCase::Torus => "C1 V-torus yaw 17",
        VCase::Cube => "C1 V-cube yaw 17",
        VCase::Occluder => "C1 V-occluder yaw 17",
        VCase::TexturedCube => "C1 V-textured-cube yaw 17",
    }
}

fn one_case(opts: &SuiteOptions, case: VCase, report: &mut SuiteReport) -> Result<(), EngineError> {
    let name = case_name(case);
    let workload = workload_v(
        &opts.out_dir.join("ablation_c1"),
        case,
        YAW_DEG,
        opts.width,
        opts.height,
    )?;
    let file = workload
        .files
        .first()
        .ok_or_else(|| EngineError::Config(format!("{name}: workload wrote no file")))?;
    let asset = Registry::with_defaults().import(file, &ImportOptions::default())?;
    let render = workload.scene.render.clone();
    let files = workload.files.clone();
    let mut engine = engine_for(opts, workload.scene)?;
    push_input_hash(
        report,
        name,
        super::common::input_hash(engine.scene(), &files, "")?,
    );
    let camera = *engine.camera();
    let reference = rasterize(
        &asset,
        Mat4::IDENTITY,
        &RefCamera {
            view: camera.view(),
            proj: camera.proj(opts.width as f32 / opts.height as f32),
            width: opts.width,
            height: opts.height,
            near: camera.near,
        },
        &RefLight {
            dir: render.light_dir,
            ambient: render.ambient,
            unlit: false,
        },
    );
    let g = covered_pixels(&reference);
    let budget = SAMPLES_PER_COVERED_PIXEL * g;
    report.push(Row::info(name, "reference-covered pixels G", g as f64));
    report.push(Row::info(
        name,
        "sample cap (2 per covered pixel)",
        budget as f64,
    ));

    let (mut hole_c, mut hole_b): (Triple, Triple) = ([0.0; RUNS], [0.0; RUNS]);
    let (mut psnr_c, mut psnr_b): (Triple, Triple) = ([0.0; RUNS], [0.0; RUNS]);
    for run in 0..RUNS {
        let order = if first_is_candidate(run) {
            [SamplerDesc::Owen, SamplerDesc::Hashed]
        } else {
            [SamplerDesc::Hashed, SamplerDesc::Owen]
        };
        for sampler in order {
            let shot = shoot(
                &mut engine,
                &render,
                &reference,
                sampler,
                seed_base(opts) + run as u32,
                budget,
            )?;
            let (hole, psnr) = if sampler == SamplerDesc::Owen {
                (&mut hole_c, &mut psnr_c)
            } else {
                (&mut hole_b, &mut psnr_b)
            };
            hole[run] = shot.raw_hole;
            psnr[run] = shot.psnr_db;
            if run == 0 {
                let tag = if sampler == SamplerDesc::Owen {
                    "owen"
                } else {
                    "hashed"
                };
                let file = format!(
                    "ablation_c1_{}_{tag}.png",
                    name.split(' ').nth(1).unwrap_or("v")
                );
                save_png(opts, report, &file, &shot.pixels)?;
            }
        }
    }
    push_benefit(report, name, "raw hole fraction", &hole_c, &hole_b);
    for (run, (c, b)) in psnr_c.iter().zip(&psnr_b).enumerate() {
        report.push(Row::info(
            name,
            &format!("candidate shaded PSNR dB run {run}"),
            *c,
        ));
        report.push(Row::info(
            name,
            &format!("baseline shaded PSNR dB run {run}"),
            *b,
        ));
    }
    Ok(())
}

/// Runs C1 on the V sphere (and, outside `quick`, the V torus).
pub(super) fn run(opts: &SuiteOptions, report: &mut SuiteReport) -> Result<(), EngineError> {
    one_case(opts, VCase::Sphere, report)?;
    if !opts.quick {
        one_case(opts, VCase::Torus, report)?;
    }
    Ok(())
}
