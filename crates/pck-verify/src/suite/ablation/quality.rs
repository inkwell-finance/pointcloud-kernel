//! The paired-run loop of the image-quality ablations (C7, C8): shaded PSNR against the oracle
//! with a render toggle on (candidate) and off (baseline), plus guard rows.

use super::common::{first_is_candidate, push_gain, push_input_hash, seed_base, Triple, RUNS};
use super::vq::{Shot, Vq};
use crate::suite::{Compare, Row, SuiteOptions, SuiteReport};
use crate::workloads::VCase;
use pck_engine::error::EngineError;
use pck_engine::scene::RenderDesc;

/// Absolute slack of the hole-fraction and IoU guards (a handful of pixels at 1080p).
const GUARD_SLACK: f64 = 0.002;

/// What a quality ablation toggles and which extra guard it carries.
pub(super) struct Toggle {
    /// Contribution tag used in case names, for example `C7`.
    pub tag: &'static str,
    /// Sets the mechanism on.
    pub on: fn(RenderDesc) -> RenderDesc,
    /// Sets the mechanism off.
    pub off: fn(RenderDesc) -> RenderDesc,
    /// Depth bytes must be identical with the mechanism on and off.
    pub depth_identical: bool,
}

/// Yaws of the seed: 17, plus 53 for the seed-29 repeat.
pub(super) fn yaws(opts: &SuiteOptions) -> Vec<f32> {
    if opts.seed != 17 {
        vec![17.0, 53.0]
    } else {
        vec![17.0]
    }
}

fn case_label(case: VCase) -> &'static str {
    match case {
        VCase::Cube => "V-cube",
        VCase::Sphere => "V-sphere",
        VCase::Torus => "V-torus",
        VCase::Occluder => "V-occluder",
        VCase::TexturedCube => "V-textured-cube",
    }
}

/// Runs one toggle on `cases` at every yaw of the seed.
pub(super) fn run(
    opts: &SuiteOptions,
    report: &mut SuiteReport,
    toggle: &Toggle,
    cases: &[VCase],
) -> Result<(), EngineError> {
    for &case in cases {
        for yaw in yaws(opts) {
            let name = format!("{} {} yaw {yaw}", toggle.tag, case_label(case));
            let mut vq = Vq::open(opts, case, yaw)?;
            push_input_hash(report, &name, vq.fingerprint()?);
            let mut on: Vec<Shot> = Vec::new();
            let mut off: Vec<Shot> = Vec::new();
            for run in 0..RUNS {
                let seed = seed_base(opts) + run as u32;
                let order = if first_is_candidate(run) {
                    [true, false]
                } else {
                    [false, true]
                };
                for candidate in order {
                    let f = if candidate { toggle.on } else { toggle.off };
                    let shot = vq.shoot(seed, f)?;
                    if candidate {
                        on.push(shot);
                    } else {
                        off.push(shot);
                    }
                }
            }
            push_rows(report, &name, toggle, &on, &off);
        }
    }
    Ok(())
}

fn triple(shots: &[Shot], f: impl Fn(&Shot) -> f64) -> Triple {
    let mut out = [0.0; RUNS];
    for (o, s) in out.iter_mut().zip(shots) {
        *o = f(s);
    }
    out
}

fn push_rows(report: &mut SuiteReport, name: &str, toggle: &Toggle, on: &[Shot], off: &[Shot]) {
    let q = |s: &Shot| s.metrics.psnr_db;
    push_gain(
        report,
        name,
        "shaded PSNR dB",
        &triple(on, q),
        &triple(off, q),
    );
    type Guard<'a> = (&'a str, fn(&Shot) -> f64, f64);
    let guards: [Guard<'_>; 2] = [
        ("hole fraction h", |s| s.metrics.hole_fraction, 1.0),
        ("silhouette IoU", |s| s.metrics.iou, -1.0),
    ];
    for (label, f, sign) in guards {
        let (c, b) = (triple(on, f), triple(off, f));
        for (run, (c, b)) in c.iter().zip(&b).enumerate() {
            // A positive worsening is a loss: higher h and lower IoU are worse.
            let worse = sign * (c - b);
            report.push(Row::new(
                name,
                &format!("guard {label} worsening run {run}"),
                worse,
                GUARD_SLACK,
                Compare::AtMost,
            ));
        }
    }
    if toggle.depth_identical {
        for (run, (c, b)) in on.iter().zip(off).enumerate() {
            let differing = c
                .depth
                .iter()
                .zip(&b.depth)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            report.push(Row::new(
                name,
                &format!("guard depth values differing run {run}"),
                differing as f64,
                0.0,
                Compare::Exactly,
            ));
        }
    }
}
