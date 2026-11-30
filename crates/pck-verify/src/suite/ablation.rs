//! Novelty ablations (RUBRIC section 5): every claimed contribution is measured against its
//! best implemented alternative on the same inputs, budget, camera and settings.
//!
//! The primary metric, case and toggle of each contribution are written into the report notes
//! (and `ablation_registration.txt`) before the first measurement. Each contribution then
//! yields three candidate values, three baseline values and, per pair, a row against the
//! rubric's minimum benefit. See `docs/NOVELTY.md` for loci, predictions and results.

mod c1;
mod c2;
mod c3;
mod c4;
mod c5;
mod c6;
mod c7;
mod c8;
mod common;
mod quality;
mod vq;

use crate::suite::{SuiteOptions, SuiteReport};
use pck_engine::error::EngineError;

/// The registration of every contribution that runs under `opts`, one note per contribution.
fn registration(opts: &SuiteOptions) -> Vec<String> {
    let rotate = if opts.seed != 17 {
        " Seed 29: the M target is additionally rotated 13 degrees about Z."
    } else {
        ""
    };
    let c1_cases = if opts.quick {
        "V-sphere"
    } else {
        "V-sphere and V-torus"
    };
    let mut notes = vec![format!(
        "C1 registered before measuring: stratified implicit sample order (Owen-scrambled \
         bit-reversed ordinals + Morton-nested in-leaf coordinates). Toggle: \
         render.sampler = owen (candidate) vs hashed (baseline, independent hashed sampling). \
         Case: workload {c1_cases} at yaw 17, opaque HQ, hole fill off, cap 2 samples per \
         reference-covered pixel, scramble seeds 0/1/2 (render.seed with progressive on). \
         Primary metric: raw hole fraction (reference-covered pixels without raw depth), \
         lower is better, minimum benefit 10% relative. Secondary: shaded PSNR with shipped \
         defaults."
    )];
    notes.push(format!(
        "C2 registered before measuring: equal-mass atom transport by assignment. Toggle: \
         render.transport = optimal (candidate) vs hilbert and index (baseline = the better of \
         the two per pair). Case: workload M, {}, P=8. Primary metric: transport cost D = \
         mean squared world leaf-centre displacement, lower is better, minimum benefit 10% \
         relative.{rotate}",
        if opts.quick {
            "pair cube->torus"
        } else {
            "every ordered non-identical pair of the five inputs"
        }
    ));
    if !opts.quick {
        notes.push(
            "C3 registered before measuring: exact error-diffused sample budget. Toggle: \
             render.budget = exact (candidate) vs rounded (baseline, per-node rounding of the \
             scaled request). Case: workload D(1000) at 1080p, level 2, B = W*H and the stress \
             budget B/512, 8 captures per run. Invariant: issued samples within [B - nodes, B] \
             and zero visible objects with zero issued samples; counterexamples must be >= 1 \
             on the baseline and 0 on the candidate in each of three runs."
                .to_owned(),
        );
        notes.push(
            "C4 registered before measuring: constant-pool program specialization. Toggle: \
             render.exec = jit (candidate, scripts differing only in literals share one \
             pipeline through shape_hash) vs vm (baseline, generic GPU VM, same scripts). \
             Case: workload D(1000) at 1080p, level 2. Primary metric: GPU frame time p50 \
             over 240 frames, lower is better, minimum benefit 10% relative. Guards (the two backends contract multiply-adds differently, so a projected position can \
             differ in the last ulp; address and depth are the point values, the pixel is derived \
             from a float projection): captured addresses (object, leaf, j) identical, depth within \
             1e-5 relative joined by address, fraction of samples in a different pixel <= 1e-5, \
             candidate image PSNR against the baseline image >= 48 dB; pipelines compiled <= distinct shapes."
                .to_owned(),
        );
        notes.push(
            "C5 registered before measuring: identity-preserving chained morphs. Toggle: \
             render.identity_maps = true (candidate) vs false (baseline, re-seeding at each \
             handoff). Case: workload M cube->torus->cloud at P=8. Invariant: probed \
             identity of every leaf of the final target equals the cube leaf carried there \
             by the composed transports; counterexamples >= 1 on the baseline, 0 on the \
             candidate."
                .to_owned(),
        );
    }
    let seed_note = if opts.seed != 17 {
        "Seed 29: scramble seeds 29, 30, 31 and the additional yaw 53 view."
    } else {
        "Scramble seeds 0, 1, 2."
    };
    notes.push(format!(
        "C7 registered before measuring: facing-consistent tolerance accumulation. Toggle: \
         render.facing_accumulation = true (candidate) vs false (baseline, every sample within \
         the depth tolerance averaged). Case: workload {} at yaw 17, shipped HQ settings, other \
         mechanisms on. Primary metric: shaded PSNR Q against the CPU triangle oracle, minimum \
         benefit 1 dB. Guards: hole fraction and silhouette IoU not worse (slack 0.002). \
         {seed_note}",
        if opts.quick {
            "V-cube"
        } else {
            "V-cube and V-occluder"
        }
    ));
    if !opts.quick {
        notes.push(
            "C6 registered before measuring: leaf-coherent tile enumeration. Toggle: \
             render.enumeration = leaf (candidate) vs ordinal (baseline, consecutive ordinals \
             per work item). Case: workload R (P=19, q=22, level 8, B = W*H, JIT). Registered \
             primary case: 3840x2160 (16 samples per leaf), gated; 1920x1080 (4 samples per leaf) \
             is reported as information because the gain scales with samples per leaf and is \
             within the noise of a 1.5 ms frame. 240 warm-up frames and 1440 timed frames per \
             run, three alternated repeats. Primary metric: GPU frame time p50, minimum \
             benefit 10% relative. \
             Guards: resolved depth and colour bytes identical at three frames, issued samples \
             equal. Seed 29: render seed 29 and the camera perturbed by x offset \
             0.1 sin(2 pi f / 120) (R has no seeded input)."
                .to_owned(),
        );
        notes.push(format!(
            "C8 registered before measuring: coverage resolve of silhouette pixels. Toggle: \
             render.coverage_aa = true (candidate) vs false (baseline). Case: workloads V-sphere \
             and V-torus at yaw 17, shipped HQ settings, other mechanisms on. Primary metric: \
             shaded PSNR Q against the CPU triangle oracle, minimum benefit 1 dB. Guards: \
             resolved depth bit-identical, hole fraction and IoU unchanged (slack 0.002). \
             {seed_note}"
        ));
    }
    notes
}

/// Runs the ablations. `opts.quick` runs C1 on the sphere and C2 on one pair at `opts`
/// resolution; the full run adds the torus, all M pairs and C3, C4 and C5 (D(1000) at 1080p).
///
/// # Errors
/// Any engine, bake, scene or device error aborts the suite.
pub fn run(opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    let mut report = SuiteReport::new("ablation");
    report.notes.extend(registration(opts));
    report.notes.push(format!(
        "Input seed {}: every object seed is shifted by seed - 17 (point identities, jitter), scramble seeds start at {}, M targets are rotated 13 degrees about Z (C2 cost, C5 transports) and R gets the camera perturbation for any seed other than 17; each case records an input hash (note and information row) so two seeds provably differ.",
        opts.seed,
        if opts.seed == 17 { 0 } else { opts.seed }
    ));
    std::fs::create_dir_all(&opts.out_dir).map_err(|source| EngineError::File {
        path: opts.out_dir.display().to_string(),
        source,
    })?;
    let file = opts.out_dir.join("ablation_registration.txt");
    std::fs::write(&file, report.notes.join("\n")).map_err(|source| EngineError::File {
        path: file.display().to_string(),
        source,
    })?;
    report
        .artifacts
        .push("ablation_registration.txt".to_owned());
    c1::run(opts, &mut report)?;
    c2::run(opts, &mut report)?;
    c7::run(opts, &mut report)?;
    if !opts.quick {
        c3::run(opts, &mut report)?;
        c4::run(opts, &mut report)?;
        c5::run(opts, &mut report)?;
        c6::run(opts, &mut report)?;
        c8::run(opts, &mut report)?;
    }
    Ok(report)
}
