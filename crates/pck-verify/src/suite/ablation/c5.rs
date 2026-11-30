//! C5: identity-preserving chained morphs against re-seeding at each handoff.
//!
//! The product switch is `RenderDesc::identity_maps`: when a morph completes the object keeps
//! the identity seeds of the points it carried (`Transport::compose_ident`), so a point keeps
//! its identity through A -> B -> C. With the switch off the completed target is installed
//! with fresh identities (leaf `l` is seeded as `l`). The oracle is independent of the
//! product's composition: after cube -> torus -> cloud the point that sits at leaf `c` of the
//! cloud must carry the identity `a` of the cube leaf with `perm_bc[perm_ab[a]] = c`.
//! A counterexample is a leaf whose probed `ident_leaf` differs from that identity.

use pck_gpu::records::GpuProbeQuery;

use super::common::{
    holdout_rotation, input_hash, memory_content, memory_engine, push_input_hash, push_invariant,
    radius_rows, seed_base, Triple, RUNS,
};
use crate::suite::{SuiteOptions, SuiteReport};
use pck_bake::{compute_transport, TransportOptions};
use pck_engine::error::EngineError;
use pck_engine::scene::{ObjectDesc, RenderDesc, SceneDesc};

const ATOMS_LOG2: u32 = 8;
const LEAVES: u32 = 1 << ATOMS_LOG2;
const CHAIN: [&str; 3] = ["cube", "torus", "cloud"];

fn scene(opts: &SuiteOptions, identity_maps: bool, seed: u32) -> Result<SceneDesc, EngineError> {
    let mut scene = SceneDesc {
        render: RenderDesc {
            width: opts.width,
            height: opts.height,
            atoms_log2: ATOMS_LOG2,
            identity_maps,
            seed,
            ..RenderDesc::default()
        },
        ..SceneDesc::default()
    };
    scene.objects.push(ObjectDesc {
        name: "chain".to_owned(),
        source: CHAIN[0].to_owned(),
        q: Some(4),
        fit: Some(1.0),
        ..ObjectDesc::default()
    });
    Ok(scene)
}

/// Leaves of the final target whose probed identity is wrong after the chain.
fn counterexamples(
    opts: &SuiteOptions,
    identity_maps: bool,
    seed: u32,
) -> Result<(f64, u64), EngineError> {
    let mut engine = memory_engine(opts, scene(opts, identity_maps, seed)?, &CHAIN, ATOMS_LOG2)?;
    // Holdout: the M target is rotated, so the transports are solved against the rotated
    // target and installed through the public API before the morphs.
    let rotation = holdout_rotation(opts);
    if opts.seed != 17 {
        // Only the object's source is baked at start; request the other chain assets now.
        for id in CHAIN {
            engine.assets_mut().request(id)?;
        }
        if !engine.settle(120_000)? {
            return Err(EngineError::Config(
                "C5: chain assets did not settle".to_owned(),
            ));
        }
        for pair in CHAIN.windows(2) {
            let atlas = |id: &str| {
                engine.assets().atlas(id).cloned().ok_or_else(|| {
                    EngineError::Config(format!("C5: atlas of asset `{id}` is not baked"))
                })
            };
            let fit = |id: &str| {
                engine.assets().fit_matrix(id).ok_or_else(|| {
                    EngineError::Config(format!("C5: fit matrix of asset `{id}` is missing"))
                })
            };
            let (a, b) = (atlas(pair[0])?, atlas(pair[1])?);
            let (fa, fb) = (fit(pair[0])?, fit(pair[1])?);
            let t = compute_transport(&a, fa, &b, rotation * fb, &TransportOptions::default())?;
            engine.set_transport(pair[0], pair[1], true, t)?;
        }
    }
    let hash = input_hash(
        engine.scene(),
        &[],
        &format!("{} {:?}", memory_content(&CHAIN)?, rotation.to_cols_array()),
    )?;
    engine.set_morph("chain", Some(CHAIN[1]), 1.0)?;
    engine.set_morph("chain", Some(CHAIN[2]), 1.0)?;
    let perm = |from: &str, to: &str| {
        engine
            .assets()
            .transport(from, to, true)
            .map(|t| t.perm.clone())
            .ok_or_else(|| EngineError::Config(format!("no transport {from} -> {to}")))
    };
    let (ab, bc) = (perm(CHAIN[0], CHAIN[1])?, perm(CHAIN[1], CHAIN[2])?);
    let mut expected = vec![0u32; LEAVES as usize];
    for (a, &b) in ab.iter().enumerate() {
        let c = bc.get(b as usize).copied().unwrap_or(b);
        if let Some(slot) = expected.get_mut(c as usize) {
            *slot = a as u32;
        }
    }
    let queries: Vec<GpuProbeQuery> = (0..LEAVES)
        .map(|leaf| GpuProbeQuery {
            object: 0,
            a: leaf,
            b: 0,
            flags: 0,
        })
        .collect();
    let wrong = engine
        .probe(&queries)?
        .iter()
        .filter(|e| expected.get(e.leaf as usize) != Some(&e.ident_leaf))
        .count();
    Ok((wrong as f64, hash))
}

/// Runs C5 on the chain cube -> torus -> cloud (skipped by `quick`).
pub(super) fn run(opts: &SuiteOptions, report: &mut SuiteReport) -> Result<(), EngineError> {
    radius_rows(report, &CHAIN)?;
    let (mut cand, mut base): (Triple, Triple) = ([0.0; RUNS], [0.0; RUNS]);
    for (run, (c, b)) in cand.iter_mut().zip(base.iter_mut()).enumerate() {
        let seed = seed_base(opts) + run as u32;
        let (wrong_on, hash) = counterexamples(opts, true, seed)?;
        *c = wrong_on;
        *b = counterexamples(opts, false, seed)?.0;
        if run == 0 {
            push_input_hash(report, "C5 M cube->torus->cloud P=8", hash);
        }
    }
    push_invariant(
        report,
        "C5 M cube->torus->cloud P=8",
        "leaves with wrong identity",
        &cand,
        &base,
    );
    Ok(())
}
