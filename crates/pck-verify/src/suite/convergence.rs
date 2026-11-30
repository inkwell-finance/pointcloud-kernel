//! Convergence suite (RUBRIC §3 "Convergence"): progressive accumulation of a static mesh
//! against the triangle reference, over scramble seeds.
//!
//! Setup per case: every V shape at yaw 17 and 53, pitch 19; `progressive = true`,
//! sample cap `B = W H / 2`, `render.seed` = the scramble seed (changing it resets the history),
//! no camera or object motion. After `f` accumulated frames the foreground MSE against the
//! reference is taken over the fixed set `G` plus a two-pixel exterior ring and averaged over
//! the seeds; PSNR is computed from the mean MSE.

use super::image::{write_color, write_depth};
use super::v::fixture::{open, Fixture};
use super::{Compare, Row, SuiteOptions, SuiteReport};
use crate::verify::{mse_ring, psnr};
use crate::workloads::VCase;
use pck_engine::error::EngineError;
use pck_engine::scene::RenderDesc;

/// Exterior ring around `G`, in pixels.
const RING_PX: u32 = 2;
/// Accumulated frame counts at which the error is measured.
const COUNTS: [u32; 7] = [1, 2, 4, 8, 16, 32, 64];
/// Seeds and frame counts used by `quick`.
const QUICK_SEEDS: u32 = 4;
const QUICK_MAX_FRAMES: u32 = 16;
/// Number of accumulated frames compared for repeats (seed 0).
const AUDIT_FRAMES: u32 = 4;

/// Mean MSE per frame count over the seeds, plus the accumulated images of seed 0 for the audit.
struct Sweep {
    mean_mse: Vec<f64>,
    audit: Vec<Vec<[f32; 4]>>,
    sets: Vec<Vec<(u32, u32, u32)>>,
    last_seed0: Vec<[f32; 4]>,
}

fn sweep(fx: &mut Fixture, seeds: u32, counts: &[u32]) -> Result<Sweep, EngineError> {
    let reference = fx.reference();
    let max = counts.iter().copied().max().unwrap_or(1);
    let budget = u64::from(fx.size.0) * u64::from(fx.size.1) / 2;
    let base = RenderDesc {
        progressive: true,
        sample_budget: Some(budget),
        ..fx.render.clone()
    };
    let mut sums = vec![0.0f64; counts.len()];
    let mut out = Sweep {
        mean_mse: Vec::new(),
        audit: Vec::new(),
        sets: Vec::new(),
        last_seed0: Vec::new(),
    };
    for seed in 0..seeds {
        fx.engine.set_render(RenderDesc {
            seed,
            ..base.clone()
        })?;
        for f in 1..=max {
            if seed == 0 && f <= AUDIT_FRAMES {
                let mut set: Vec<(u32, u32, u32)> = fx
                    .engine
                    .capture_at(f - 1)?
                    .iter()
                    .map(|r| (r.object, r.leaf, r.j))
                    .collect();
                set.sort_unstable();
                set.dedup();
                out.sets.push(set);
            }
            fx.engine.render()?;
            let wanted = counts.iter().position(|&c| c == f);
            let audited = seed == 0 && f <= AUDIT_FRAMES;
            if wanted.is_none() && !audited && !(seed == 0 && f == max) {
                continue;
            }
            let linear = fx.engine.read_linear()?;
            if let Some(i) = wanted {
                sums[i] += mse_ring(&reference, &linear, RING_PX);
            }
            if seed == 0 {
                if audited {
                    out.audit.push(linear.clone());
                }
                if f == max {
                    out.last_seed0 = linear;
                }
            }
        }
    }
    out.mean_mse = sums.iter().map(|s| s / f64::from(seeds.max(1))).collect();
    Ok(out)
}

fn rows(report: &mut SuiteReport, name: &str, counts: &[u32], s: &Sweep) {
    let psnrs: Vec<f64> = s.mean_mse.iter().map(|m| psnr(*m)).collect();
    for (f, (m, p)) in counts.iter().zip(s.mean_mse.iter().zip(&psnrs)) {
        report.push(Row::info(name, &format!("mean MSE at f={f}"), *m));
        report.push(Row::info(name, &format!("PSNR at f={f} (dB)"), *p));
    }
    let non_finite = s.mean_mse.iter().filter(|m| !m.is_finite()).count();
    report.push(Row::new(
        name,
        "non-finite mean MSE values (empty G or ring)",
        non_finite as f64,
        0.0,
        Compare::Exactly,
    ));
    let increases = s.mean_mse.windows(2).filter(|w| w[1] > w[0]).count();
    report.push(Row::new(
        name,
        "doublings where mean MSE increased",
        increases as f64,
        0.0,
        Compare::Exactly,
    ));
    let (first, last) = (
        psnrs.first().copied().unwrap_or(0.0),
        psnrs.last().copied().unwrap_or(0.0),
    );
    if psnrs.iter().all(|p| *p >= 40.0) {
        let min = psnrs.iter().copied().fold(f64::INFINITY, f64::min);
        report.push(Row::new(
            name,
            "all PSNR values >= 40 dB (minimum, dB)",
            min,
            40.0,
            Compare::AtLeast,
        ));
    } else {
        let label = format!(
            "PSNR(f={}) - PSNR(1) (dB)",
            counts.last().copied().unwrap_or(1)
        );
        report.push(Row::new(name, &label, last - first, 3.0, Compare::AtLeast));
    }
    let repeats = s.audit.windows(2).filter(|w| w[0] == w[1]).count();
    report.push(Row::new(
        name,
        "accumulated frames identical to the previous frame (seed 0, frames 1-4)",
        repeats as f64,
        0.0,
        Compare::Exactly,
    ));
    let same_sets = s.sets.windows(2).filter(|w| w[0] == w[1]).count();
    report.push(Row::new(
        name,
        "frames whose sample address set repeats the previous frame's (capture_at, seed 0)",
        same_sets as f64,
        0.0,
        Compare::Exactly,
    ));
    report.push(Row::info(
        name,
        "distinct addresses in the frame-1 capture",
        s.sets.first().map_or(0, Vec::len) as f64,
    ));
}

/// Runs the convergence suite on the static cube, sphere and torus at yaw 17.
///
/// Full: 16 seeds (0..15), counts 1, 2, 4, 8, 16, 32, 64. `quick`: the cube only, 4 seeds,
/// counts up to 16.
///
/// # Errors
/// Any [`EngineError`] from building, rendering or reading back a case.
pub fn run(opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    let mut report = SuiteReport::new("convergence");
    let all = [
        VCase::Cube,
        VCase::Sphere,
        VCase::Torus,
        VCase::Occluder,
        VCase::TexturedCube,
    ];
    let (cases, yaws, seeds, counts): (&[VCase], &[f32], u32, &[u32]) = if opts.quick {
        let n = COUNTS
            .iter()
            .take_while(|c| **c <= QUICK_MAX_FRAMES)
            .count();
        (&[VCase::Cube], &[17.0], QUICK_SEEDS, &COUNTS[..n])
    } else {
        (&all, &[17.0, 53.0], 16, &COUNTS)
    };
    for (case, yaw) in cases
        .iter()
        .flat_map(|c| yaws.iter().map(move |y| (*c, *y)))
    {
        let name = format!(
            "{} yaw {yaw}",
            match case {
                VCase::Cube => "V-cube",
                VCase::Sphere => "V-sphere",
                VCase::Torus => "V-torus",
                VCase::Occluder => "V-occluder",
                VCase::TexturedCube => "V-textured-cube",
            }
        );
        let slug = name.to_lowercase().replace(' ', "_");
        let mut fx = open(opts, &opts.context, case, yaw)?;
        let result = sweep(&mut fx, seeds, counts)?;
        rows(&mut report, &name, counts, &result);
        if opts.write_images && !result.last_seed0.is_empty() {
            let max = counts.last().copied().unwrap_or(1);
            let dir = opts.out_dir.join("convergence");
            let (w, h) = fx.size;
            let rgb = result.last_seed0.iter().map(|c| [c[0], c[1], c[2]]);
            let file = format!("{slug}_seed0_f{max}.png");
            write_color(&dir.join(&file), w, h, rgb)?;
            report.artifacts.push(format!("convergence/{file}"));
            let reference = fx.reference();
            let file = format!("{slug}_reference.png");
            write_color(&dir.join(&file), w, h, reference.color.iter().copied())?;
            report.artifacts.push(format!("convergence/{file}"));
            let file = format!("{slug}_reference_depth.png");
            write_depth(&dir.join(&file), w, h, &reference.depth)?;
            report.artifacts.push(format!("convergence/{file}"));
        }
    }
    report.notes.push(format!(
        "Seeds 0..{} via render.seed (set_render resets accumulation); cap B = W H / 2 \
         (render.sample_budget); progressive = true; target spp and every other setting are the \
         shipped V defaults; metric = mse_ring over G plus a {RING_PX}-pixel Chebyshev ring.",
        seeds - 1
    ));
    if opts.quick {
        report.notes.push(format!(
            "quick mode reduces the run to the cube, {QUICK_SEEDS} seeds and frame counts up to \
             {QUICK_MAX_FRAMES}."
        ));
    }
    report.notes.push(
        "Address-set audit: Engine::capture_at(f - 1) records every sample address (object, leaf, \
         j) the sampler issues for accumulated frame f of seed 0 (frames 1-4); each set must \
         differ from the previous frame's. The accumulated image of each of those frames must \
         also differ from the previous one, so a repeated draw or a blend towards a stored \
         image would show. Accumulation weights are not observable through the public API and \
         are covered only by the monotone MSE rows."
            .into(),
    );
    Ok(report)
}
