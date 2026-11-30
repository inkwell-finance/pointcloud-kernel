//! Original-geometry framing of the M pairs and the seeded rigid-transform holdout.
//!
//! Framing uses the imported mesh vertices and cloud points of both assets (instance transforms
//! applied) mapped by the engine's fit matrices, never baked leaf centres. The holdout applies a
//! deterministic rotation (seed-derived axis and angle), non-unit scale and translation to the
//! target scene's root nodes (so hierarchical scenes stay hierarchical) and bakes it once per
//! (target, `P`).

use std::sync::Arc;

use glam::{Mat4, Quat, Vec3};
use pck_bake::{bake_asset, BakeOptions};
use pck_core::asset::{Geometry, Node, SceneAsset};
use pck_core::atlas::Atlas;
use pck_io::ImportOptions;

use super::super::assign::SplitMix64;
use super::super::rig::{memory_asset, new_engine, settle, Case, Inputs};
use super::ctx;
use crate::suite::SuiteOptions;
use pck_engine::assets::{AssetSource, AssetSpec};
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;

/// The in-memory M input: the asset the suite bakes (clouds carry explicit radius 0.04). The
/// holdout transform multiplies the root nodes, and the baker multiplies point radii by the
/// node scale (`pck-bake` soup), so radii scale with the holdout's uniform scale without any
/// extra step here.
pub(super) fn load(_inputs: &Inputs, name: &str) -> Result<SceneAsset, EngineError> {
    memory_asset(name)
}

/// Every mesh vertex and cloud point of `asset` with its instance transform applied.
pub(super) fn original_points(asset: &SceneAsset) -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    for (geometry, m) in asset.instances() {
        let positions: &[[f32; 3]] = match geometry {
            Geometry::Mesh(k) => asset.meshes.get(k).map(|x| x.positions.as_slice()),
            Geometry::Points(k) => asset.points.get(k).map(|x| x.positions.as_slice()),
        }
        .unwrap_or(&[]);
        out.extend(
            positions
                .iter()
                .map(|p| m.transform_point3(Vec3::from(*p)).to_array()),
        );
    }
    out
}

/// The original projected geometry of a pair in the fitted world frame: both assets' vertices
/// and points mapped by the engine's fit matrix of their asset ids.
pub(super) fn pair_points(
    engine: &Engine,
    source: (&str, &SceneAsset),
    target: (&str, &SceneAsset),
) -> Result<Vec<[f32; 3]>, EngineError> {
    let mut out = Vec::new();
    for (id, asset) in [source, target] {
        let fit = engine
            .assets()
            .fit_matrix(id)
            .ok_or_else(|| EngineError::UnknownAsset(id.to_string()))?;
        out.extend(
            original_points(asset)
                .iter()
                .map(|p| fit.transform_point3(Vec3::from(*p)).to_array()),
        );
    }
    Ok(out)
}

/// The deterministic rigid transform of a holdout seed.
fn rigid(seed: u32) -> Mat4 {
    let mut rng = SplitMix64::new(u64::from(seed) ^ 0x401D_0017);
    let mut unit = || (rng.next_u64() >> 40) as f32 / 16_777_216.0;
    let axis = Vec3::new(unit() * 2.0 - 1.0, unit() * 2.0 - 1.0, unit() * 2.0 - 1.0);
    let axis = if axis.length() < 1e-3 {
        Vec3::Y
    } else {
        axis.normalize()
    };
    let angle = 0.4 + unit() * 2.4;
    let scale = 0.7 + unit() * 0.7;
    let shift = Vec3::new(unit() - 0.5, unit() - 0.5, unit() - 0.5);
    Mat4::from_scale_rotation_translation(
        Vec3::splat(scale),
        Quat::from_axis_angle(axis, angle),
        shift,
    )
}

/// `asset` under the seed's rigid transform: applied to every root node, or to a new root node
/// holding all geometry when the asset has no hierarchy.
fn transformed(asset: &SceneAsset, seed: u32) -> SceneAsset {
    let t = rigid(seed);
    let mut out = asset.clone();
    if out.nodes.is_empty() {
        let mut geometry: Vec<Geometry> = (0..out.meshes.len()).map(Geometry::Mesh).collect();
        geometry.extend((0..out.points.len()).map(Geometry::Points));
        out.nodes.push(Node {
            name: "holdout_root".into(),
            parent: None,
            local: t,
            geometry,
        });
    } else {
        for n in out.nodes.iter_mut().filter(|n| n.parent.is_none()) {
            n.local = t * n.local;
        }
    }
    out
}

/// A transformed target and its atlas, baked once.
pub(super) struct Holdout {
    /// The seed that produced the transform.
    pub seed: u32,
    /// The transformed scene (original vertices for framing).
    pub asset: Arc<SceneAsset>,
    /// Its atlas at the requested `P`.
    pub atlas: Arc<Atlas>,
}

/// Transforms and bakes the named input at `P = atoms_log2`.
pub(super) fn make_holdout(
    inputs: &Inputs,
    name: &str,
    seed: u32,
    atoms_log2: u32,
) -> Result<Holdout, EngineError> {
    let asset = transformed(&load(inputs, name)?, seed);
    let atlas = bake_asset(
        &asset,
        &BakeOptions {
            atoms_log2,
            ..BakeOptions::default()
        },
    )?;
    Ok(Holdout {
        seed,
        asset: Arc::new(asset),
        atlas: Arc::new(atlas),
    })
}

/// Which engine of a pair to build.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    /// Source and target declared, the object starts as the source.
    Morph,
    /// Only the source.
    SourceOnly,
    /// Only the target, as the object's source asset.
    TargetOnly,
}

/// A settled engine of `kind` for the pair; with a holdout the target is the transformed baked
/// atlas, installed with `add_asset` before the object is added.
pub(super) fn engine_for(
    opts: &SuiteOptions,
    inputs: &Inputs,
    pair: (&str, &str),
    size: (u32, u32),
    kind: Kind,
    hold: Option<&Holdout>,
) -> Result<Engine, EngineError> {
    let (from, to) = pair;
    let (p, q) = size;
    let plain = |assets: &[(&str, &str)]| {
        super::super::rig::build(
            opts,
            inputs,
            &Case {
                assets,
                source: "source",
                p,
                q,
                level: None,
            },
        )
    };
    let Some(h) = hold.filter(|_| kind != Kind::SourceOnly) else {
        return match kind {
            Kind::Morph => plain(&[("source", from), ("target", to)]),
            Kind::SourceOnly => plain(&[("source", from)]),
            Kind::TargetOnly => plain(&[("source", to)]),
        };
    };
    type Files<'a> = Vec<(&'a str, &'a str)>;
    type Baked<'a> = (&'a str, &'a Arc<Atlas>);
    let (files, baked): (Files<'_>, Baked<'_>) = match kind {
        Kind::Morph => (vec![("source", from)], ("target", &h.atlas)),
        _ => (vec![], ("source", &h.atlas)),
    };
    // The scene validates against file assets only: declare a placeholder, then re-point the
    // object at the in-memory atlas.
    let mut declared = files;
    declared.push(("unused", "cube"));
    let (mut engine, mut desc) = new_engine(
        opts,
        inputs,
        &Case {
            assets: &declared,
            source: "unused",
            p,
            q,
            level: None,
        },
    )?;
    desc.source = "source".into();
    engine.add_asset(
        baked.0,
        AssetSpec {
            source: AssetSource::Baked(Arc::clone(baked.1)),
            import: ImportOptions::default(),
            bake: BakeOptions {
                atoms_log2: p,
                ..BakeOptions::default()
            },
        },
    )?;
    engine.add_object(desc)?;
    ctx(settle(&mut engine), "holdout engine settle")?;
    Ok(engine)
}
