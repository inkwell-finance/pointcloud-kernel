//! The chained morph cube -> first cloud -> scene and the hierarchy check of the scene object.

use glam::{Mat4, Vec3};
use pck_core::transport::Transport;

use super::oracle::Oracle;
use super::pair::{exhaustive, queries};
use super::rig::{build, Case, Inputs};
use crate::suite::{Compare, Row, SuiteOptions, SuiteReport};
use pck_engine::error::EngineError;

/// Chain rows: identity follows the point across both handoffs.
pub(super) fn chain(
    opts: &SuiteOptions,
    inputs: &Inputs,
    report: &mut SuiteReport,
) -> Result<(), EngineError> {
    let assets = [("a", "cube"), ("b", "cloud"), ("c", "scene")];
    let case = Case {
        assets: &assets,
        source: "a",
        p: 8,
        q: 4,
        level: None,
    };
    let mut engine = build(opts, inputs, &case)?;
    let addresses = exhaustive(8, 4);
    let steps = [("a", "b", Some("c")), ("b", "c", None)];
    let name = "M-chain cube-cloud-scene";
    let mut composed: Vec<u32> = (0..256).collect();
    for (from, to, next) in steps {
        engine.set_morph("morph", Some(to), 0.5)?;
        engine.render()?;
        let oracle = Oracle::new(&engine, "morph", from, to)?;
        let before = engine.probe(&queries(&addresses))?;
        composed = Transport::compose_ident(&composed, &oracle.perm);
        engine.set_morph("morph", Some(to), 1.0)?;
        if let Some(next) = next {
            engine.set_morph("morph", Some(next), 0.0)?;
        }
        // The point (leaf, j) of the morph now lives at (perm[leaf], j) of the new source.
        let moved: Vec<(u32, u32)> = addresses
            .iter()
            .map(|&(leaf, j)| (oracle.perm.get(leaf as usize).copied().unwrap_or(leaf), j))
            .collect();
        let after = engine.probe(&queries(&moved))?;
        let mut changed = 0u64;
        let mut worst = 0.0f32;
        for ((b, a), &(leaf, j)) in before.iter().zip(&after).zip(&addresses) {
            changed += u64::from(b.seed != a.seed || b.ident_leaf != a.ident_leaf);
            let (_, end) = oracle.endpoints(leaf, j)?;
            for (x, y) in end.pos.iter().zip(&a.pos) {
                worst = worst.max((x - y).abs());
            }
        }
        let case = format!("{name} handoff {from}->{to}");
        report.push(Row::new(
            &case,
            "seed words changed across the handoff",
            changed as f64,
            0.0,
            Compare::Exactly,
        ));
        report.push(Row::new(
            &case,
            "max |pos(t=1) - pos(next t=0)|",
            f64::from(worst),
            1e-5,
            Compare::AtMost,
        ));
    }
    // After both handoffs the identity of every leaf equals the composed transports.
    let leaves: Vec<(u32, u32)> = (0..256).map(|leaf| (leaf, 0)).collect();
    let wrong = engine
        .probe(&queries(&leaves))?
        .iter()
        .filter(|e| composed.get(e.leaf as usize) != Some(&e.ident_leaf))
        .count();
    report.push(Row::new(
        name,
        "ident_leaf != composed transports",
        wrong as f64,
        0.0,
        Compare::Exactly,
    ));
    Ok(())
}

/// Hierarchy rows: the flattened scene object holds both cube instances and the cloud.
pub(super) fn hierarchy(
    opts: &SuiteOptions,
    inputs: &Inputs,
    report: &mut SuiteReport,
) -> Result<(), EngineError> {
    let assets = [("source", "scene")];
    let case = Case {
        assets: &assets,
        source: "source",
        p: 8,
        q: 12,
        level: None,
    };
    let mut engine = build(opts, inputs, &case)?;
    engine.render()?;
    // The capture buffer holds 2^22 records; keep the diagnostic frame below it at any size.
    let bounded = pck_engine::scene::RenderDesc {
        sample_budget: Some(2_000_000),
        ..engine.scene().render.clone()
    };
    engine.set_render(bounded)?;
    let records = engine.capture()?;
    let stride = (records.len() / 150_000).max(1);
    let wanted: Vec<(u32, u32)> = records
        .iter()
        .step_by(stride)
        .filter(|r| r.object == 0)
        .map(|r| (r.leaf, r.j))
        .collect();
    let evals = engine.probe(&queries(&wanted))?;
    let fit = engine
        .assets()
        .fit_matrix("source")
        .ok_or_else(|| EngineError::UnknownAsset("source".into()))?;
    let parent = Mat4::from_rotation_y(20f32.to_radians());
    let left = fit * parent * Mat4::from_translation(Vec3::new(-1.5, 0.0, 0.0));
    let right = fit * parent * Mat4::from_translation(Vec3::new(1.5, 0.0, 0.0));
    let cloud = fit;
    // Component membership in the component's own frame: unit cube, unit sphere plus the
    // explicit surfel radius 0.04 of the in-memory cloud.
    let inside_cube = |m: &Mat4, p: Vec3| {
        let l = m.inverse().transform_point3(p);
        l.abs().max_element() <= 0.5 + 1e-3
    };
    let inside_cloud = |p: Vec3| cloud.inverse().transform_point3(p).length() <= 1.04 + 1e-3;
    let mut counts = [0u64; 3];
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for e in evals.iter().filter(|e| e.valid == 1) {
        let p = Vec3::from(e.pos);
        lo = lo.min(p);
        hi = hi.max(p);
        counts[0] += u64::from(inside_cube(&left, p));
        counts[1] += u64::from(inside_cube(&right, p));
        counts[2] += u64::from(inside_cloud(p));
    }
    let name = "M-hierarchy scene";
    for (label, n) in ["left cube", "right cube", "cloud"].iter().zip(counts) {
        report.push(Row::new(
            name,
            &format!("captured samples in {label}"),
            n as f64,
            1.0,
            Compare::AtLeast,
        ));
    }
    // Union of the component bounds computed from the generator recipe.
    let (mut ulo, mut uhi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for (m, half) in [(&left, 0.5f32), (&right, 0.5), (&cloud, 1.0)] {
        for corner in 0..8u32 {
            let c = Vec3::new(
                if corner & 1 == 0 { -half } else { half },
                if corner & 2 == 0 { -half } else { half },
                if corner & 4 == 0 { -half } else { half },
            );
            let w = m.transform_point3(c);
            ulo = ulo.min(w);
            uhi = uhi.max(w);
        }
    }
    let deviation = (lo - ulo)
        .abs()
        .max_element()
        .max((hi - uhi).abs().max_element());
    let diagonal = (uhi - ulo).length();
    report.push(Row::new(
        name,
        "sample bounds vs recipe union / diagonal",
        f64::from(deviation / diagonal),
        0.02,
        Compare::AtMost,
    ));
    report.push(Row::info(
        name,
        "probed captured samples",
        evals.len() as f64,
    ));
    Ok(())
}
