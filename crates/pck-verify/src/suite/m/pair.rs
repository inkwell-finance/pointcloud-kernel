//! The per-pair protocol: transport rows, optimality, endpoints, intermediate times.

use glam::Vec3;
use pck_bake::TransportOptions;
use pck_core::transport::Transport;
use pck_gpu::records::{GpuPointEval, GpuProbeQuery};

use super::assign::solve;
use super::oracle::{interpolate, max_error, Oracle};
use super::rig::{
    build, differing, new_engine, push_differences, settle, shoot, write_png, Case, Inputs,
};
use crate::suite::{Compare, Row, SuiteOptions, SuiteReport};
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;

/// Every address `(leaf, j)` of an object with `2^p` leaves and `2^q` points per leaf.
pub(super) fn exhaustive(p: u32, q: u32) -> Vec<(u32, u32)> {
    (0..1u32 << p)
        .flat_map(|leaf| (0..1u32 << q).map(move |j| (leaf, j)))
        .collect()
}

/// Probe queries of object 0 for the addresses.
pub(super) fn queries(addresses: &[(u32, u32)]) -> Vec<GpuProbeQuery> {
    addresses
        .iter()
        .map(|&(leaf, j)| GpuProbeQuery {
            object: 0,
            a: leaf,
            b: j,
            flags: 0,
        })
        .collect()
}

/// Missing plus duplicated (or out-of-range) targets of a permutation.
fn permutation_defects(perm: &[u32]) -> u64 {
    let mut seen = vec![false; perm.len()];
    let mut bad = 0u64;
    for &target in perm {
        match seen.get_mut(target as usize) {
            Some(slot) if !*slot => *slot = true,
            _ => bad += 1,
        }
    }
    bad + seen.iter().filter(|s| !**s).count() as u64
}

/// World-space leaf centres of the named asset (fitted to unit bounding radius).
fn leaf_world(engine: &Engine, id: &str) -> Result<Vec<[f64; 3]>, EngineError> {
    let atlas = engine
        .assets()
        .atlas(id)
        .ok_or_else(|| EngineError::UnknownAsset(id.to_string()))?;
    let fit = engine
        .assets()
        .fit_matrix(id)
        .ok_or_else(|| EngineError::UnknownAsset(id.to_string()))?;
    Ok(atlas
        .leaf_centers()
        .iter()
        .map(|c| {
            fit.transform_point3(Vec3::from(*c))
                .to_array()
                .map(f64::from)
        })
        .collect())
}

fn dist2(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]) * (a[i] - b[i])).sum()
}

/// Rows `D`, `D*` and the gap (or the absolute bound when `D* <= 1e-12`) of one permutation.
fn optimality_rows(
    report: &mut SuiteReport,
    case: &str,
    a: &[[f64; 3]],
    b: &[[f64; 3]],
    perm: &[u32],
) {
    let n = a.len();
    let cost: Vec<f64> = a
        .iter()
        .flat_map(|x| b.iter().map(move |y| dist2(x, y)))
        .collect();
    let d = perm
        .iter()
        .enumerate()
        .map(|(i, &k)| cost[i * n + k as usize])
        .sum::<f64>()
        / n as f64;
    let dstar = solve(&cost, n).1 / n as f64;
    report.push(Row::info(case, "cost D", d));
    report.push(Row::info(case, "optimal cost D*", dstar));
    if dstar <= 1e-12 {
        report.push(Row::new(
            case,
            "cost D (D* <= 1e-12)",
            d,
            1e-12,
            Compare::AtMost,
        ));
    } else {
        report.push(Row::new(
            case,
            "gap D / D* - 1",
            d / dstar - 1.0,
            0.15,
            Compare::AtMost,
        ));
    }
}

/// Transport optimality of one non-identical pair at a different `P` on a transport-only engine.
pub(super) fn gap_at(
    opts: &SuiteOptions,
    inputs: &Inputs,
    from: &str,
    to: &str,
    p: u32,
    report: &mut SuiteReport,
) -> Result<(), EngineError> {
    let assets = [("source", from), ("target", to)];
    let case = Case {
        assets: &assets,
        source: "source",
        p,
        q: 4,
        level: None,
    };
    let (mut engine, _) = new_engine(opts, inputs, &case)?;
    engine.assets_mut().request_transport(
        "source",
        "target",
        true,
        &TransportOptions::default(),
    )?;
    settle(&mut engine)?;
    let perm = engine
        .assets()
        .transport("source", "target", true)
        .ok_or_else(|| EngineError::Config("transport was not delivered".into()))?
        .perm
        .clone();
    let (a, b) = (
        leaf_world(&engine, "source")?,
        leaf_world(&engine, "target")?,
    );
    optimality_rows(report, &format!("M-{from}-{to} P={p}"), &a, &b, &perm);
    Ok(())
}

/// Intermediate rows at `t`: GPU probe of every address against the interpolation oracle.
pub(super) fn intermediate(
    engine: &mut Engine,
    oracle: &Oracle,
    addresses: &[(u32, u32)],
    t: f32,
) -> Result<f32, EngineError> {
    let gpu: Vec<GpuPointEval> = engine.probe(&queries(addresses))?;
    let mut worst = 0.0f32;
    for (g, &(leaf, j)) in gpu.iter().zip(addresses) {
        let (a, b) = oracle.endpoints(leaf, j)?;
        worst = worst.max(max_error(g, &interpolate(t, &a, &b)));
    }
    Ok(worst)
}

/// All rows of one ordered pair at `P = 8`, `q = 4`.
pub(super) fn run_pair(
    opts: &SuiteOptions,
    inputs: &Inputs,
    from: &str,
    to: &str,
    report: &mut SuiteReport,
) -> Result<(), EngineError> {
    let name = format!("M-{from}-{to}");
    let assets = [("source", from), ("target", to)];
    let case = |source: &'static str| Case {
        assets: &assets,
        source,
        p: 8,
        q: 4,
        level: None,
    };
    let source_only = [("source", from)];
    let mut e0 = build(
        opts,
        inputs,
        &Case {
            assets: &source_only,
            ..case("source")
        },
    )?;
    let shot_source = shoot(&mut e0)?;
    drop(e0);

    let mut e1 = build(opts, inputs, &case("source"))?;
    e1.set_morph("morph", Some("target"), 0.0)?;
    settle(&mut e1)?;
    let shot_zero = shoot(&mut e1)?;
    push_differences(
        report,
        &format!("{name} t=0 vs source-only"),
        differing(&shot_source, &shot_zero),
    );

    // Transport: the permutation the engine uses.
    let transport = e1
        .assets()
        .transport("source", "target", true)
        .ok_or_else(|| EngineError::Config("transport was not delivered".into()))?
        .clone();
    report.push(Row::new(
        &name,
        "duplicate or missing targets",
        permutation_defects(&transport.perm) as f64,
        0.0,
        Compare::Exactly,
    ));
    let (wa, wb) = (leaf_world(&e1, "source")?, leaf_world(&e1, "target")?);
    optimality_rows(report, &format!("{name} P=8"), &wa, &wb, &transport.perm);

    // Intermediate times and local-index preservation.
    let addresses = exhaustive(8, 4);
    e1.set_morph("morph", Some("target"), 0.5)?;
    e1.render()?;
    let oracle = Oracle::new(&e1, "morph", "source", "target")?;
    let mut changed = 0u64;
    for (g, &(leaf, j)) in e1.probe(&queries(&addresses))?.iter().zip(&addresses) {
        let ok = g.valid == 1
            && g.leaf == leaf
            && g.j == j
            && transport.perm.get(leaf as usize) == Some(&g.leaf_b);
        changed += u64::from(!ok);
    }
    report.push(Row::new(
        &name,
        "local index / target leaf mismatches",
        changed as f64,
        0.0,
        Compare::Exactly,
    ));
    for t in [0.25f32, 0.5, 0.75] {
        e1.set_morph("morph", Some("target"), t)?;
        let worst = intermediate(&mut e1, &oracle, &addresses, t)?;
        report.push(Row::new(
            &name,
            &format!("t={t} max abs error (pos/normal/colour)"),
            f64::from(worst),
            1e-5,
            Compare::AtMost,
        ));
        if t == 0.5 && opts.write_images {
            e1.render()?;
            write_png(
                &image_path(opts, &name, 50),
                opts.width,
                opts.height,
                &e1.read_pixels()?,
            )?;
        }
    }
    if opts.write_images {
        write_png(
            &image_path(opts, &name, 0),
            opts.width,
            opts.height,
            &shot_zero.pixels,
        )?;
    }

    // Completed morph against a target-only object carrying the transported identity.
    e1.set_morph("morph", Some("target"), 1.0)?;
    settle(&mut e1)?;
    let shot_done = shoot(&mut e1)?;
    let target_only = [("source", to)];
    let mut e2 = build(
        opts,
        inputs,
        &Case {
            assets: &target_only,
            ..case("source")
        },
    )?;
    e2.set_transport(
        "source",
        "source",
        true,
        Transport {
            perm: transport.perm.clone(),
            mean_sq_cost: transport.mean_sq_cost,
            identity_mean_sq_cost: transport.identity_mean_sq_cost,
        },
    )?;
    e2.set_morph("morph", Some("source"), 1.0)?;
    settle(&mut e2)?;
    let shot_target = shoot(&mut e2)?;
    push_differences(
        report,
        &format!("{name} t=1 vs target-only"),
        differing(&shot_done, &shot_target),
    );
    if opts.write_images {
        write_png(
            &image_path(opts, &name, 100),
            opts.width,
            opts.height,
            &shot_done.pixels,
        )?;
    }
    drop(e2);

    // First settled frame after the completed morph, clocks held.
    e1.step(0.0)?;
    settle(&mut e1)?;
    let shot_settled = shoot(&mut e1)?;
    push_differences(
        report,
        &format!("{name} t=1 vs settled frame"),
        differing(&shot_done, &shot_settled),
    );
    Ok(())
}

fn image_path(opts: &SuiteOptions, name: &str, percent: u32) -> std::path::PathBuf {
    opts.out_dir
        .join("m")
        .join(format!("{name}_t{percent:03}.png"))
}
