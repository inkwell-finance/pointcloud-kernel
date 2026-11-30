//! C3: the exact error-diffused sample budget against per-node rounding of the scaled request.
//!
//! Workload D(1000) at 1080p, hierarchy level [`LEVEL`], fast mode. The candidate is
//! `BudgetDesc::Exact`, the baseline `BudgetDesc::Rounded`. The invariants (ARCHITECTURE
//! section 7.5): the issued samples lie in `[B - nodes, B]` and no visible object receives zero
//! samples. A counterexample is a captured frame outside that interval plus every object that
//! has no captured sample in a frame (all 1000 objects are in view by the D recipe).

use super::common::{
    engine_for, first_is_candidate, input_hash, push_input_hash, push_invariant, Triple, RUNS,
};
use crate::suite::{Row, SuiteOptions, SuiteReport};
use crate::workloads::workload_d;
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::scene::{BudgetDesc, RenderDesc};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
/// Objects of the workload.
const OBJECTS: u32 = 1000;
/// Hierarchy level: the finest whose node-instance count (`1000 * 2^(9 - level)`) fits the
/// default work-item capacity of 2^18 with a factor of two to spare.
const LEVEL: u32 = 2;
/// Captures per run, evenly spaced over one 240-step cycle.
const CAPTURES: u32 = 8;
/// Steps between captures (240 / 8).
const STEPS_BETWEEN: u32 = 30;
/// Steps by which each run shifts its capture times.
const RUN_OFFSET_STEPS: u32 = 10;
/// The stress case issues `B / STRESS_DIVISOR` samples, fewer than a few per object.
const STRESS_DIVISOR: u64 = 512;

/// Counters of one mode over the captures of one run and case.
#[derive(Clone, Copy, Default)]
struct Tally {
    out_of_range: u32,
    missing: u32,
    issued_over_budget: f64,
    covered: f64,
    frames: u32,
}

impl Tally {
    fn counterexamples(&self) -> f64 {
        f64::from(self.out_of_range + self.missing)
    }

    fn mean(&self, sum: f64) -> f64 {
        sum / f64::from(self.frames.max(1))
    }
}

fn measure(engine: &mut Engine, budget: u64, tally: &mut Tally) -> Result<(), EngineError> {
    engine.render()?;
    let stats = engine.stats()?;
    let nodes: u64 = engine
        .gpu_objects()
        .iter()
        .map(|o| u64::from(o.lod[2]))
        .sum();
    let issued = u64::from(stats.samples_issued);
    if issued > budget || issued + nodes < budget {
        tally.out_of_range += 1;
    }
    tally.issued_over_budget += issued as f64 / budget as f64;
    let depth = engine.read_resolved_depth()?;
    tally.covered += depth.iter().filter(|d| **d > 0.0).count() as f64 / depth.len().max(1) as f64;
    let mut seen = vec![false; OBJECTS as usize];
    for record in engine.capture()? {
        if let Some(s) = seen.get_mut(record.object as usize) {
            *s = true;
        }
    }
    tally.missing += seen.iter().filter(|s| !**s).count() as u32;
    tally.frames += 1;
    Ok(())
}

fn mode_render(base: &RenderDesc, mode: BudgetDesc, budget: u64) -> RenderDesc {
    RenderDesc {
        budget: mode,
        sample_budget: Some(budget),
        ..base.clone()
    }
}

/// Runs C3 (skipped by `quick`).
pub(super) fn run(opts: &SuiteOptions, report: &mut SuiteReport) -> Result<(), EngineError> {
    let workload = workload_d(
        &opts.out_dir.join("ablation_c3"),
        OBJECTS,
        WIDTH,
        HEIGHT,
        LEVEL,
    )?;
    let base = workload.scene.render.clone();
    let full = u64::from(WIDTH) * u64::from(HEIGHT);
    let budgets = [full, full / STRESS_DIVISOR];
    let files = workload.files.clone();
    let mut engine = engine_for(opts, workload.scene)?;
    push_input_hash(
        report,
        "C3 D1000 1080p level 2",
        input_hash(engine.scene(), &files, "")?,
    );
    let dt = base.dt;
    // [run][budget case][candidate, baseline]
    let mut tallies = [[[Tally::default(); 2]; 2]; RUNS];
    for (run, per_case) in tallies.iter_mut().enumerate() {
        for _ in 0..RUN_OFFSET_STEPS {
            engine.step(dt)?;
        }
        for _ in 0..CAPTURES {
            for _ in 0..STEPS_BETWEEN {
                engine.step(dt)?;
            }
            for (&budget, pair) in budgets.iter().zip(per_case.iter_mut()) {
                let modes = if first_is_candidate(run) {
                    [BudgetDesc::Exact, BudgetDesc::Rounded]
                } else {
                    [BudgetDesc::Rounded, BudgetDesc::Exact]
                };
                for mode in modes {
                    engine.set_render(mode_render(&base, mode, budget))?;
                    let slot = usize::from(mode == BudgetDesc::Rounded);
                    measure(&mut engine, budget, &mut pair[slot])?;
                }
            }
        }
    }
    let case = "C3 D1000 1080p level 2";
    let total = |slot: usize| -> Triple {
        let mut out = [0.0; RUNS];
        for (o, per_case) in out.iter_mut().zip(&tallies) {
            *o = per_case
                .iter()
                .map(|pair| pair[slot].counterexamples())
                .sum();
        }
        out
    };
    push_invariant(report, case, "counterexamples", &total(0), &total(1));
    for (c, label) in [(0usize, "B = W*H"), (1, "B = W*H/512 (stress)")] {
        for (run, per_case) in tallies.iter().enumerate() {
            for (slot, who) in [(0usize, "candidate exact"), (1, "baseline rounded")] {
                let t = &per_case[c][slot];
                let name = format!("{case} {label}");
                report.push(Row::info(
                    &name,
                    &format!("{who} frames outside [B-nodes,B] run {run}"),
                    f64::from(t.out_of_range),
                ));
                report.push(Row::info(
                    &name,
                    &format!("{who} objects with zero samples (sum over 8 captures) run {run}"),
                    f64::from(t.missing),
                ));
                report.push(Row::info(
                    &name,
                    &format!("{who} mean issued / B run {run}"),
                    t.mean(t.issued_over_budget),
                ));
                report.push(Row::info(
                    &name,
                    &format!("{who} mean covered pixel fraction run {run}"),
                    t.mean(t.covered),
                ));
            }
        }
    }
    Ok(())
}
