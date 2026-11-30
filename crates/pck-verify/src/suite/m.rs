//! Workload M: transport optimality, bitwise endpoints, interpolation, relabeling, chain,
//! hierarchy and large-N address probes (`docs/RUBRIC.md` workload M and gate G4).
//!
//! Oracles are independent of the code under test: an own Hungarian solver (f64, full cost
//! matrix), the CPU reference sampler for endpoint samples, and the R block's interpolation
//! algebra written out in the private `oracle` module.

pub mod assign;
mod chain;
mod extra;
mod oracle;
mod pair;
mod rig;

use super::{SuiteOptions, SuiteReport};
use pck_engine::error::EngineError;

const NAMES: [&str; 5] = ["cube", "torus", "cloud", "cloud2", "scene"];

/// The ordered pairs of the run: all 25, or cube->torus, cloud->scene and scene->scene in
/// quick mode.
fn pairs(quick: bool) -> Vec<(&'static str, &'static str)> {
    if quick {
        return vec![("cube", "torus"), ("cloud", "scene"), ("scene", "scene")];
    }
    NAMES
        .iter()
        .flat_map(|a| NAMES.iter().map(move |b| (*a, *b)))
        .collect()
}

/// Runs the M protocol at `P = 8, q = 4` (plus `P = 6, 9` optimality and, outside quick mode,
/// `P = 14, q = 28` address probes).
///
/// # Errors
/// Engine, device, import or file errors; failing thresholds are rows, not errors.
pub fn run(opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    let mut report = SuiteReport::new("M");
    let inputs = rig::inputs(opts)?;
    for (from, to) in pairs(opts.quick) {
        pair::run_pair(opts, &inputs, from, to, &mut report)?;
        if from != to {
            for p in [6, 9] {
                pair::gap_at(opts, &inputs, from, to, p, &mut report)?;
            }
        }
    }
    extra::relabeling(opts, &inputs, &mut report)?;
    chain::chain(opts, &inputs, &mut report)?;
    chain::hierarchy(opts, &inputs, &mut report)?;
    if opts.quick {
        report.notes.push(
            "quick: three pairs only and the P=14, q=28 address probes are skipped".to_owned(),
        );
    } else {
        extra::large_n(opts, &inputs, &mut report)?;
    }
    report.notes.push(
        "readbacks: raw depth keys are the visibility target words (Engine::read_raw_depth_keys, \
         before resolve), then resolved depth, resolved colour and final pixels"
            .to_owned(),
    );
    report.notes.push(
        "endpoint target-only object: asset self-morph through set_transport(perm) so the \
         identity map is the transported one; relabel holdout draws at level 0"
            .to_owned(),
    );
    Ok(report)
}

/// Runs the full (non-quick) endpoint, probe and relabel path for one ordered pair at the
/// small size. The whole matrix is [`run`]; this keeps its code path under test cheaply.
///
/// # Errors
/// Any engine error, prefixed with the pair, size and step that raised it.
pub fn full_pair(opts: &SuiteOptions, from: &str, to: &str) -> Result<SuiteReport, EngineError> {
    let inputs = rig::inputs(opts)?;
    let mut report = SuiteReport::new("M-full-pair");
    extra::full_pair(opts, &inputs, (from, to), &mut report)?;
    Ok(report)
}
