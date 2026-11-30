//! The relabeling holdout and the all-pairs address probes (G4): every ordered pair of the five
//! M inputs at both sizes (`P = 8, q = 4` and `P = 14, q = 28`) and both V views.

use pck_core::asset::SceneAsset;

use super::assign::SplitMix64;
use super::oracle::{max_error, Oracle};
use super::pair::{exhaustive, intermediate, queries};
use super::rig::{differing, push_differences, settle, shoot, Inputs, Shot};
use crate::suite::v::fixture::{framing, ref_camera};
use crate::suite::{Compare, Row, SuiteOptions, SuiteReport};
use pck_engine::camera::{fit_camera_points, Camera};
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;

mod holdout;
mod relabel;

use holdout::{engine_for, load, make_holdout, pair_points, Holdout, Kind};
pub(super) use relabel::relabeling;

/// The five M inputs.
const NAMES: [&str; 5] = ["cube", "torus", "cloud", "cloud2", "scene"];
/// The two V views (yaw in degrees; pitch 19).
const VIEWS: [f32; 2] = [17.0, 53.0];
/// The two sizes `(P, q)`.
const SIZES: [(u32, u32); 2] = [(8, 4), (14, 28)];
/// Sampled addresses per pair when the address space is too large to enumerate.
const SAMPLES: usize = 4096;
/// Largest address space that is enumerated exhaustively.
const EXHAUSTIVE_LOG2: u32 = 20;
/// The largest float below one: the largest morph parameter that keeps the morph pinned.
const BELOW_ONE: f32 = 0.999_999_94;

/// Every ordered pair of the five inputs.
fn all_pairs() -> Vec<(&'static str, &'static str)> {
    NAMES
        .iter()
        .flat_map(|a| NAMES.iter().map(move |b| (*a, *b)))
        .collect()
}

/// Points the engine camera at the V framing of yaw `yaw`.
fn set_view(engine: &mut Engine, yaw: f32, pts: &[[f32; 3]]) {
    let desc = fit_camera_points(pts, yaw, 19.0, 45.0, 0.8);
    engine.set_camera(Camera::from_desc(&desc));
}

/// Addresses to probe at size `(p, q)`: every address when the space has at most 2^20 of them,
/// else `SAMPLES` from a SplitMix64 stream (half uniform over the whole range, half with the
/// matched prefix `j < 16`) plus the three extreme corners.
fn probe_addresses(p: u32, q: u32, seed: u64) -> Vec<(u32, u32)> {
    if p + q <= EXHAUSTIVE_LOG2 {
        return exhaustive(p, q);
    }
    let mut rng = SplitMix64::new(seed);
    (0..SAMPLES)
        .map(|i| {
            let leaf = rng.below(1 << p) as u32;
            let j = if i % 2 == 0 {
                rng.below(1 << q) as u32
            } else {
                rng.below(16) as u32
            };
            (leaf, j)
        })
        .chain([(0, 0), (0, (1 << q) - 1), ((1 << p) - 1, (1 << q) - 1)])
        .collect()
}

/// Shoots the current state of `engine` in every view.
fn shoot_views(
    engine: &mut Engine,
    views: &[f32],
    pts: &[[f32; 3]],
) -> Result<Vec<Shot>, EngineError> {
    views
        .iter()
        .map(|&yaw| {
            set_view(engine, yaw, pts);
            shoot(engine)
        })
        .collect()
}

/// Union height rows per view: projected original vertices and the decoded mask (resolved depth
/// above zero) of the source and target endpoint frames, each against 0.8 H within 1 px.
fn height_rows(
    report: &mut SuiteReport,
    name: &str,
    opts: &SuiteOptions,
    pts: &[[f32; 3]],
    frames: (&[Shot], &[Shot], bool),
) {
    let (w, h) = (opts.width as usize, opts.height);
    let want = 0.8 * f64::from(h);
    for (v, &yaw) in VIEWS.iter().enumerate() {
        let desc = fit_camera_points(pts, yaw, 19.0, 45.0, 0.8);
        let cam = ref_camera(&Camera::from_desc(&desc), (opts.width, opts.height));
        let verts = framing(pts, &cam).height_px;
        let rows: Vec<usize> = [&frames.0[v], &frames.1[v]]
            .iter()
            .flat_map(|s| s.depth.iter().enumerate())
            .filter(|(_, d)| **d > 0.0)
            .map(|(p, _)| p / w)
            .collect();
        let mask = match (rows.iter().min(), rows.iter().max()) {
            (Some(lo), Some(hi)) => (hi - lo + 1) as f64,
            _ => 0.0,
        };
        let case = format!("{name} yaw {yaw}");
        report.push(Row::info(
            &case,
            "union height from projected original vertices (px)",
            verts,
        ));
        report.push(Row::new(
            &case,
            "union height error vs 0.8 H, projected original vertices (px)",
            (verts - want).abs(),
            1.0,
            Compare::AtMost,
        ));
        report.push(Row::info(
            &case,
            "union height from decoded endpoint masks (px)",
            mask,
        ));
        let metric = "union height error vs 0.8 H, decoded endpoint masks (px)";
        if frames.2 {
            report.push(Row::new(
                &case,
                metric,
                (mask - want).abs(),
                1.0,
                Compare::AtMost,
            ));
        } else {
            report.push(Row::info(&case, metric, (mask - want).abs()));
        }
    }
}

/// Everything one ordered pair must satisfy at one size, in every view, framed on the original
/// geometry of both shapes:
///
/// * pre-completion: pinned-`t` field probes (`t = 0 .. 1 - 2^-24`) at the transported
///   addresses against the interpolation oracle, and `t = 0` against a source-only object;
/// * completed state: readbacks against a target-only object carrying the transported
///   identity, a field probe of the completed object at the target's own addresses with the
///   identity map applied, and the first settled frame.
fn probe_pair(
    opts: &SuiteOptions,
    inputs: &Inputs,
    pair: (&str, &str),
    size: (u32, u32),
    hold: Option<&Holdout>,
    report: &mut SuiteReport,
) -> Result<(), EngineError> {
    let (from, to) = pair;
    let (p, q) = size;
    let mut e1 = engine_for(opts, inputs, pair, size, Kind::Morph, hold)?;
    let tag = hold.map_or(String::new(), |h| format!(" holdout {}", h.seed));
    let name = format!("M-{from}-{to} P={p} q={q}{tag}");
    let views = view_list(VIEWS.len());
    // Assets are requested lazily: pin the morph at 0 so the target asset and the transport
    // are delivered before anything reads the target's atlas.
    ctx(
        e1.set_morph("morph", Some("target"), 0.0),
        "set_morph(target, 0) before framing",
    )?;
    settle(&mut e1)?;
    let source_asset = load(inputs, from)?;
    let target_loaded;
    let target_asset: &SceneAsset = match hold {
        Some(h) => &h.asset,
        None => {
            target_loaded = load(inputs, to)?;
            &target_loaded
        }
    };
    let pts = ctx(
        pair_points(&e1, ("source", &source_asset), ("target", target_asset)),
        "pair_points",
    )?;
    let mut e0 = engine_for(opts, inputs, pair, size, Kind::SourceOnly, hold)?;
    let source_shots = shoot_views(&mut e0, &views, &pts)?;
    drop(e0);

    // Pure endpoint t = 0 against the source-only object (before any completion: completing
    // rebases the object onto the target asset for good).
    e1.set_morph("morph", Some("target"), 0.0)?;
    settle(&mut e1)?;
    for (v, shot) in shoot_views(&mut e1, &views, &pts)?.iter().enumerate() {
        let yaw = views[v];
        push_differences(
            report,
            &format!("{name} yaw {yaw} pinned t=0 vs source-only"),
            differing(&source_shots[v], shot),
        );
    }

    e1.set_morph("morph", Some("target"), 0.5)?;
    settle(&mut e1)?;
    e1.render()?;
    let oracle = Oracle::new(&e1, "morph", "source", "target")?;
    let seed = u64::from(opts.seed) ^ ((u64::from(p) << 32) | u64::from(q));
    let addresses = probe_addresses(p, q, seed);
    let invalid = e1
        .probe(&queries(&addresses))?
        .iter()
        .filter(|e| e.valid != 1)
        .count();
    report.push(Row::info(&name, "probed addresses", addresses.len() as f64));
    report.push(Row::new(
        &name,
        "pre-completion probe: invalid points",
        invalid as f64,
        0.0,
        Compare::Exactly,
    ));
    // Pre-completion field probes at pinned parameters: the object is still the source with the
    // transport in force, so address (leaf, j) is the SOURCE address. `1 - 2^-24` is the largest
    // pinned parameter (`e = 1` for every seed); it is not a substitute for completion, which
    // `set_morph(.., 1.0)` performs below.
    for (t, label) in [
        (0.0f32, "0"),
        (0.25, "0.25"),
        (0.5, "0.5"),
        (0.75, "0.75"),
        (BELOW_ONE, "1-2^-24 (largest pinned)"),
    ] {
        e1.set_morph("morph", Some("target"), t)?;
        let worst = intermediate(&mut e1, &oracle, &addresses, t)?;
        report.push(Row::new(
            &name,
            &format!(
                "pre-completion pinned t={label} field probe, transported addresses, max abs error"
            ),
            f64::from(worst),
            1e-5,
            Compare::AtMost,
        ));
    }
    let transport = e1
        .assets()
        .transport("source", "target", true)
        .ok_or_else(|| EngineError::Config("transport was not delivered".into()))?
        .clone();

    // Completion: the object is rebased onto the target asset; address (leaf', j) is now the
    // target's own address and the source leaf `leaf` of the pair lives at `perm[leaf]`.
    e1.set_morph("morph", Some("target"), 1.0)?;
    settle(&mut e1)?;
    let done = shoot_views(&mut e1, &views, &pts)?;
    let surfaces = |a: &SceneAsset| a.points.is_empty() && !a.meshes.is_empty();
    let gate_mask = p >= 14 && surfaces(&source_asset) && surfaces(target_asset);
    height_rows(report, &name, opts, &pts, (&source_shots, &done, gate_mask));
    report.push(Row::new(
        &name,
        "completed readback bytes compared (non-empty)",
        done.first().map_or(0, |s| s.pixels.len()) as f64,
        1.0,
        Compare::AtLeast,
    ));
    let completed_addr: Vec<(u32, u32)> = addresses
        .iter()
        .map(|&(leaf, j)| {
            (
                transport.perm.get(leaf as usize).copied().unwrap_or(leaf),
                j,
            )
        })
        .collect();
    let got = e1.probe(&queries(&completed_addr))?;
    report.push(Row::new(
        &name,
        "completed: invalid probed points",
        got.iter().filter(|e| e.valid != 1).count() as f64,
        0.0,
        Compare::Exactly,
    ));
    let mut worst = 0.0f32;
    for (g, &(leaf, j)) in got.iter().zip(&addresses) {
        let (_, b) = oracle.endpoints(leaf, j)?;
        let want = (b.pos, b.normal, [b.color[0], b.color[1], b.color[2]]);
        worst = worst.max(max_error(g, &want));
    }
    report.push(Row::info(
        &name,
        "completed field probe addresses",
        completed_addr.len() as f64,
    ));
    report.push(Row::new(
        &name,
        "completed field probe at target addresses (identity map applied), max abs error",
        f64::from(worst),
        1e-5,
        Compare::AtMost,
    ));
    let mut e2 = engine_for(opts, inputs, pair, size, Kind::TargetOnly, hold)?;
    e2.set_transport("source", "source", true, (*transport).clone())?;
    e2.set_morph("morph", Some("source"), 1.0)?;
    settle(&mut e2)?;
    for (v, shot) in shoot_views(&mut e2, &views, &pts)?.iter().enumerate() {
        let yaw = views[v];
        push_differences(
            report,
            &format!("{name} yaw {yaw} completed vs target-only"),
            differing(&done[v], shot),
        );
    }
    drop(e2);

    // First settled frame after the completed morph, clocks held.
    e1.step(0.0)?;
    settle(&mut e1)?;
    for (v, shot) in shoot_views(&mut e1, &views, &pts)?.iter().enumerate() {
        let yaw = views[v];
        push_differences(
            report,
            &format!("{name} yaw {yaw} completed vs first settled frame"),
            differing(&done[v], shot),
        );
    }
    Ok(())
}

/// The first `n` views.
fn view_list(n: usize) -> Vec<f32> {
    VIEWS.iter().copied().take(n).collect()
}

/// G4 address and endpoint probes for every ordered pair of the five inputs at `P = 8, q = 4`
/// (all 4096 addresses) and `P = 14, q = 28` (sampled addresses), in both views; with
/// `opts.holdout_seed` the same checks repeat with a rigidly transformed target (bakes reused
/// per transformed asset and size).
pub(super) fn large_n(
    opts: &SuiteOptions,
    inputs: &Inputs,
    report: &mut SuiteReport,
) -> Result<(), EngineError> {
    for size in SIZES {
        for from in NAMES {
            for to in NAMES {
                ctx(
                    probe_pair(opts, inputs, (from, to), size, None, report),
                    &format!("M {from}->{to} P={} q={}: probe", size.0, size.1),
                )?;
            }
        }
    }
    if let Some(seed) = opts.holdout_seed {
        for size in SIZES {
            for to in NAMES {
                let hold = ctx(
                    make_holdout(inputs, to, seed, size.0),
                    &format!("M holdout {seed}: bake {to} P={}", size.0),
                )?;
                for from in NAMES {
                    ctx(
                        probe_pair(opts, inputs, (from, to), size, Some(&hold), report),
                        &format!(
                            "M {from}->{to} holdout {seed} P={} q={}: probe",
                            size.0, size.1
                        ),
                    )?;
                }
            }
        }
        report.notes.push(format!(
            "Holdout seed {seed}: the target of every pair is rotated (seed-derived axis and \
             angle), scaled (0.7..1.4) and translated before baking; hierarchical scenes keep \
             their node tree (the transform multiplies the root nodes)."
        ));
    }
    report.notes.push(
        "Decoded-mask height rows are gated only at P=14, q=28 and only for pairs whose assets \
         are both surfaces; at P=8, q=4 (4096 points) and for point-set assets (cloud, cloud2, \
         the scene's cloud component) a sparse sampling cannot reach the extreme projected \
         vertices, so the mask is a few pixels shorter than the geometry by construction and the \
         row is information. The projected-vertex height row (the rubric's bounding-box rule, \
         RUBRIC line 47) is gated everywhere."
            .into(),
    );
    Ok(())
}

/// Prefixes an engine error with the case it came from, so a failure names pair, size and step.
pub(super) fn ctx<T>(r: Result<T, EngineError>, what: &str) -> Result<T, EngineError> {
    r.map_err(|e| EngineError::Config(format!("{what}: {e}")))
}

/// The non-quick code path for one ordered pair at `P = 8, q = 4`: the endpoint, probe and
/// settled-frame checks (as in `large_n`) and the relabel holdout in the first view.
pub(super) fn full_pair(
    opts: &SuiteOptions,
    inputs: &Inputs,
    pair: (&str, &str),
    report: &mut SuiteReport,
) -> Result<(), EngineError> {
    let size = SIZES[0];
    let at = format!("M {}->{} P={} q={}", pair.0, pair.1, size.0, size.1);
    ctx(
        probe_pair(opts, inputs, pair, size, None, report),
        &format!("{at}: probe"),
    )?;
    ctx(
        relabel::relabel_pair(opts, inputs, pair, size, &VIEWS[..1], report),
        &format!("{at}: relabel"),
    )
}
