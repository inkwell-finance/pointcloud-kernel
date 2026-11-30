//! Shared pieces of the ablation suite: engine construction, paired-run rows and PNG output.

use pck_gpu::GpuContext;

use crate::suite::{Compare, Row, SuiteOptions, SuiteReport};
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::error::EngineError;
use pck_engine::scene::SceneDesc;

/// Paired runs per contribution (scramble seeds 0, 1, 2 for image metrics, three repeats for
/// time metrics).
pub(super) const RUNS: usize = 3;

/// One value per paired run.
pub(super) type Triple = [f64; RUNS];

/// Steps `Engine::settle` may take before an asset is declared stuck.
const SETTLE_STEPS: u32 = 2_000_000;

/// Minimum relative improvement of a primary metric (RUBRIC section 5, Novelty).
pub(super) const MIN_RELATIVE_BENEFIT: f64 = 0.10;

/// Opens a device, builds the engine for `scene` and waits until every asset is resident.
///
/// The input seed reaches every fixture here: each object's seed is shifted by `opts.seed - 17`
/// (the recipe default is 17), so seed 29 renders different point identities, jitter and
/// per-object scripts' seeds than seed 17.
pub(super) fn engine_for(opts: &SuiteOptions, mut scene: SceneDesc) -> Result<Engine, EngineError> {
    for object in &mut scene.objects {
        object.seed = object.seed.wrapping_add(opts.seed.wrapping_sub(17));
    }
    let ctx = GpuContext::new_blocking(&opts.context)?;
    let mut engine = Engine::new(ctx, scene, EngineOptions::default())?;
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Config(
            "ablation: assets did not settle".to_owned(),
        ));
    }
    Ok(engine)
}

/// Relative improvement `(baseline - candidate) / baseline` of a lower-is-better metric; 0 when
/// the baseline is already zero (nothing to improve).
pub(super) fn relative_improvement(baseline: f64, candidate: f64) -> f64 {
    if baseline <= 1e-12 {
        0.0
    } else {
        (baseline - candidate) / baseline
    }
}

/// Pushes the three candidate values, the three baseline values and, per pair, the relative
/// improvement of the lower-is-better metric against the rubric's 10% minimum.
pub(super) fn push_benefit(
    report: &mut SuiteReport,
    case: &str,
    metric: &str,
    candidate: &Triple,
    baseline: &Triple,
) {
    for (run, v) in candidate.iter().enumerate() {
        report.push(Row::info(
            case,
            &format!("candidate {metric} run {run}"),
            *v,
        ));
    }
    for (run, v) in baseline.iter().enumerate() {
        report.push(Row::info(case, &format!("baseline {metric} run {run}"), *v));
    }
    for (run, (c, b)) in candidate.iter().zip(baseline).enumerate() {
        report.push(Row::new(
            case,
            &format!("benefit {metric} run {run} (relative)"),
            relative_improvement(*b, *c),
            MIN_RELATIVE_BENEFIT,
            Compare::AtLeast,
        ));
    }
}

/// Pushes the counterexample counts of an invariant ablation: per pair the baseline must have at
/// least one counterexample and the candidate none.
pub(super) fn push_invariant(
    report: &mut SuiteReport,
    case: &str,
    metric: &str,
    candidate: &Triple,
    baseline: &Triple,
) {
    for (run, (c, b)) in candidate.iter().zip(baseline).enumerate() {
        report.push(Row::info(case, &format!("baseline {metric} run {run}"), *b));
        report.push(Row::new(
            case,
            &format!("invariant baseline counterexamples run {run}"),
            *b,
            1.0,
            Compare::AtLeast,
        ));
        report.push(Row::info(
            case,
            &format!("candidate {metric} run {run}"),
            *c,
        ));
        report.push(Row::new(
            case,
            &format!("invariant candidate counterexamples run {run}"),
            *c,
            0.0,
            Compare::Exactly,
        ));
    }
}

/// Writes an RGBA8 image into the output directory when images are enabled and records it.
pub(super) fn save_png(
    opts: &SuiteOptions,
    report: &mut SuiteReport,
    name: &str,
    pixels: &[u8],
) -> Result<(), EngineError> {
    if !opts.write_images {
        return Ok(());
    }
    std::fs::create_dir_all(&opts.out_dir).map_err(|source| EngineError::File {
        path: opts.out_dir.display().to_string(),
        source,
    })?;
    let path = opts.out_dir.join(name);
    image::save_buffer(
        &path,
        pixels,
        opts.width,
        opts.height,
        image::ColorType::Rgba8,
    )
    .map_err(|e| EngineError::Config(format!("{}: {e}", path.display())))?;
    report.artifacts.push(name.to_owned());
    Ok(())
}

/// Alternates the order of two variants between runs so neither always goes first.
pub(super) fn first_is_candidate(run: usize) -> bool {
    run.is_multiple_of(2)
}

/// Minimum PSNR gain of a quality benefit (RUBRIC section 5, Novelty), in dB.
pub(super) const MIN_PSNR_GAIN_DB: f64 = 1.0;

/// Pushes the three candidate and baseline values of a higher-is-better PSNR metric and, per
/// pair, the gain in dB against the rubric's 1 dB minimum.
pub(super) fn push_gain(
    report: &mut SuiteReport,
    case: &str,
    metric: &str,
    candidate: &Triple,
    baseline: &Triple,
) {
    for (run, v) in candidate.iter().enumerate() {
        report.push(Row::info(
            case,
            &format!("candidate {metric} run {run}"),
            *v,
        ));
    }
    for (run, v) in baseline.iter().enumerate() {
        report.push(Row::info(case, &format!("baseline {metric} run {run}"), *v));
    }
    for (run, (c, b)) in candidate.iter().zip(baseline).enumerate() {
        report.push(Row::new(
            case,
            &format!("benefit {metric} run {run} (dB gain)"),
            c - b,
            MIN_PSNR_GAIN_DB,
            Compare::AtLeast,
        ));
    }
}

/// Like [`push_benefit`] but every row is informational: the case is reported, not gated.
pub(super) fn push_benefit_info(
    report: &mut SuiteReport,
    case: &str,
    metric: &str,
    candidate: &Triple,
    baseline: &Triple,
) {
    for (run, v) in candidate.iter().enumerate() {
        report.push(Row::info(
            case,
            &format!("candidate {metric} run {run}"),
            *v,
        ));
    }
    for (run, v) in baseline.iter().enumerate() {
        report.push(Row::info(case, &format!("baseline {metric} run {run}"), *v));
    }
    for (run, (c, b)) in candidate.iter().zip(baseline).enumerate() {
        report.push(Row::info(
            case,
            &format!("benefit {metric} run {run} (relative, information)"),
            relative_improvement(*b, *c),
        ));
    }
}

/// First scramble seed of the paired runs: 0 for the recipe seed 17, else the input seed.
pub(super) fn seed_base(opts: &SuiteOptions) -> u32 {
    if opts.seed == 17 {
        0
    } else {
        opts.seed
    }
}

/// FNV-1a 64 over the bytes of `files`, the serialized scene as the engine runs it and `extra`.
pub(super) fn input_hash(
    scene: &SceneDesc,
    files: &[std::path::PathBuf],
    extra: &str,
) -> Result<u64, EngineError> {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for f in files {
        let bytes = std::fs::read(f).map_err(|source| EngineError::File {
            path: f.display().to_string(),
            source,
        })?;
        eat(&bytes);
    }
    eat(serde_json::to_string(scene)
        .map_err(|e| EngineError::Config(format!("scene hash: {e}")))?
        .as_bytes());
    eat(extra.as_bytes());
    Ok(h)
}

/// Records the input hash of a case as a note and as an information row (low 52 bits, exact in
/// an `f64`), so two seeds provably ran on different inputs.
pub(super) fn push_input_hash(report: &mut SuiteReport, case: &str, hash: u64) {
    report.notes.push(format!(
        "input hash {case} seed-dependent fixture: {hash:016x}"
    ));
    report.push(Row::info(
        case,
        "input hash (low 52 bits)",
        (hash & ((1u64 << 52) - 1)) as f64,
    ));
}

/// Holdout rotation of the M target: 13 degrees about Z for every input seed except the recipe
/// seed 17.
pub(super) fn holdout_rotation(opts: &SuiteOptions) -> glam::Mat4 {
    if opts.seed == 17 {
        glam::Mat4::IDENTITY
    } else {
        glam::Mat4::from_rotation_z(13f32.to_radians())
    }
}

/// Builds an engine whose scene assets are the in-memory M inputs `names` (clouds with the
/// explicit radius 0.04; files cannot carry radii), baked at `atoms_log2`. The scene's objects
/// are added after the assets are defined; the input seed shifts every object seed as in
/// [`engine_for`].
pub(super) fn memory_engine(
    opts: &SuiteOptions,
    mut scene: SceneDesc,
    names: &[&str],
    atoms_log2: u32,
) -> Result<Engine, EngineError> {
    let objects = std::mem::take(&mut scene.objects);
    scene.assets.clear();
    let ctx = GpuContext::new_blocking(&opts.context)?;
    let mut engine = Engine::new(ctx, scene, EngineOptions::default())?;
    for name in names {
        engine.add_asset(
            name,
            pck_engine::assets::AssetSpec {
                source: pck_engine::assets::AssetSource::Memory(std::sync::Arc::new(
                    crate::workloads::workload_m_memory_asset(name)?,
                )),
                import: pck_core::traits::ImportOptions::default(),
                bake: pck_bake::BakeOptions {
                    atoms_log2,
                    ..pck_bake::BakeOptions::default()
                },
            },
        )?;
    }
    for mut object in objects {
        object.seed = object.seed.wrapping_add(opts.seed.wrapping_sub(17));
        engine.add_object(object)?;
    }
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Config(
            "ablation: assets did not settle".to_owned(),
        ));
    }
    Ok(engine)
}

/// Text fingerprint of the content (positions, normals, radii, colours, indices, node
/// matrices) of the in-memory M inputs `names`, for [`input_hash`].
pub(super) fn memory_content(names: &[&str]) -> Result<String, EngineError> {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for b in bytes {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for name in names {
        let a = crate::workloads::workload_m_memory_asset(name)?;
        eat(name.as_bytes());
        for m in &a.meshes {
            eat(bytemuck::cast_slice(&m.positions));
            eat(bytemuck::cast_slice(&m.indices));
            if let Some(n) = &m.normals {
                eat(bytemuck::cast_slice(n));
            }
            if let Some(c) = &m.colors {
                eat(bytemuck::cast_slice(c));
            }
        }
        for p in &a.points {
            eat(bytemuck::cast_slice(&p.positions));
            if let Some(n) = &p.normals {
                eat(bytemuck::cast_slice(n));
            }
            if let Some(r) = &p.radii {
                eat(bytemuck::cast_slice(r));
            }
            if let Some(c) = &p.colors {
                eat(bytemuck::cast_slice(c));
            }
        }
        for n in &a.nodes {
            eat(bytemuck::cast_slice(&n.local.to_cols_array()));
        }
    }
    Ok(format!("memory-assets={h:016x}"))
}

/// Gated rows: every point cloud of the in-memory M inputs `names` carries exactly radius 0.04.
pub(super) fn radius_rows(report: &mut SuiteReport, names: &[&str]) -> Result<(), EngineError> {
    for name in names {
        let a = crate::workloads::workload_m_memory_asset(name)?;
        let worst = a
            .points
            .iter()
            .map(|p| {
                p.radii.as_ref().map_or(f64::INFINITY, |r| {
                    r.iter()
                        .map(|v| (f64::from(*v) - 0.04).abs())
                        .fold(if r.is_empty() { f64::INFINITY } else { 0.0 }, f64::max)
                })
            })
            .fold(0.0, f64::max);
        if !a.points.is_empty() {
            report.push(Row::new(
                &format!("M-input {name}"),
                "explicit point radius (max abs error vs 0.04)",
                worst,
                1e-6,
                Compare::AtMost,
            ));
        }
    }
    Ok(())
}
