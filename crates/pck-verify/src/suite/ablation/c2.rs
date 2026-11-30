//! C2: equal-mass atom transport by assignment against Hilbert-order and index pairing.
//!
//! Workload M at `P = 8`. The candidate is `TransportMode::Optimal`; the baseline of each pair
//! is the better of `TransportMode::Hilbert` and `TransportMode::Index`. All three are computed
//! by the product's `compute_transport` on the product's baked atlases and fit transforms; the
//! cost `D` is re-evaluated here from world leaf centres in double precision.

use glam::Mat4;
use pck_bake::types::TransportMode;
use pck_bake::{compute_transport, TransportOptions};
use pck_core::atlas::Atlas;

use super::common::{
    holdout_rotation, input_hash, memory_content, memory_engine, push_benefit, push_input_hash,
    radius_rows, Triple, RUNS,
};
use crate::suite::{Row, SuiteOptions, SuiteReport};
use pck_engine::error::EngineError;
use pck_engine::scene::{ObjectDesc, RenderDesc, SceneDesc};

/// Atoms per object, log2.
const ATOMS_LOG2: u32 = 8;

type Points = Vec<[f64; 3]>;

/// World positions of the leaf centres of `atlas` under `xf`, in double precision.
fn world_centres(atlas: &Atlas, xf: Mat4) -> Points {
    let m = xf.to_cols_array().map(f64::from);
    atlas
        .leaf_centers()
        .iter()
        .map(|p| {
            let p = p.map(f64::from);
            [0, 1, 2].map(|i| m[i] * p[0] + m[4 + i] * p[1] + m[8 + i] * p[2] + m[12 + i])
        })
        .collect()
}

/// `D = sum |A_i - B_perm(i)|^2 / M`.
fn transport_cost(a: &Points, b: &Points, perm: &[u32]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(perm)
        .map(|(pa, &t)| {
            let pb = b[t as usize];
            (0..3).map(|i| (pa[i] - pb[i]).powi(2)).sum::<f64>()
        })
        .sum();
    sum / a.len() as f64
}

/// Cost of one mode on one pair.
fn mode_cost(
    (a, xa): (&Atlas, Mat4),
    (b, xb): (&Atlas, Mat4),
    mode: TransportMode,
) -> Result<f64, EngineError> {
    let opts = TransportOptions {
        mode,
        ..TransportOptions::default()
    };
    let transport = compute_transport(a, xa, b, xb, &opts)?;
    Ok(transport_cost(
        &world_centres(a, xa),
        &world_centres(b, xb),
        &transport.perm,
    ))
}

/// The M inputs, in the order of `workload_m_assets`; all are in-memory assets.
const INPUTS: [&str; 5] = ["cube", "torus", "cloud", "cloud2", "scene"];

fn scene(opts: &SuiteOptions) -> SceneDesc {
    let mut scene = SceneDesc {
        render: RenderDesc {
            width: opts.width,
            height: opts.height,
            atoms_log2: ATOMS_LOG2,
            ..RenderDesc::default()
        },
        ..SceneDesc::default()
    };
    for name in INPUTS {
        scene.objects.push(ObjectDesc {
            name: name.to_owned(),
            source: name.to_owned(),
            q: Some(4),
            fit: Some(1.0),
            ..ObjectDesc::default()
        });
    }
    scene
}

/// Runs C2 on every ordered non-identical M pair (cube -> torus only in `quick`).
pub(super) fn run(opts: &SuiteOptions, report: &mut SuiteReport) -> Result<(), EngineError> {
    let engine = memory_engine(opts, scene(opts), &INPUTS, ATOMS_LOG2)?;
    radius_rows(report, &INPUTS)?;
    let rotation = holdout_rotation(opts);
    push_input_hash(
        report,
        "C2 M inputs",
        input_hash(
            engine.scene(),
            &[],
            &format!(
                "{} {:?}",
                memory_content(&INPUTS)?,
                rotation.to_cols_array()
            ),
        )?,
    );
    let names: Vec<&str> = INPUTS.to_vec();
    let mut pairs = Vec::new();
    for from in &names {
        for to in &names {
            if from != to {
                pairs.push((*from, *to));
            }
        }
    }
    if opts.quick {
        pairs.retain(|&(f, t)| f == "cube" && t == "torus");
    }
    for (from, to) in pairs {
        let case = format!("C2 M-{from}-{to} P=8");
        let missing = |id: &str| EngineError::UnknownAsset(id.to_owned());
        let a = engine
            .assets()
            .atlas(from)
            .ok_or_else(|| missing(from))?
            .as_ref();
        let b = engine
            .assets()
            .atlas(to)
            .ok_or_else(|| missing(to))?
            .as_ref();
        let xa = engine
            .assets()
            .fit_matrix(from)
            .ok_or_else(|| missing(from))?;
        let xb = rotation * engine.assets().fit_matrix(to).ok_or_else(|| missing(to))?;
        let (mut cand, mut base): (Triple, Triple) = ([0.0; RUNS], [0.0; RUNS]);
        for (c, b_cost) in cand.iter_mut().zip(base.iter_mut()) {
            *c = mode_cost((a, xa), (b, xb), TransportMode::Optimal)?;
            let hilbert = mode_cost((a, xa), (b, xb), TransportMode::Hilbert)?;
            let index = mode_cost((a, xa), (b, xb), TransportMode::Index)?;
            *b_cost = hilbert.min(index);
        }
        push_benefit(report, &case, "transport cost D", &cand, &base);
        let index = mode_cost((a, xa), (b, xb), TransportMode::Index)?;
        report.push(Row::info(&case, "index pairing D (baseline member)", index));
    }
    Ok(())
}
