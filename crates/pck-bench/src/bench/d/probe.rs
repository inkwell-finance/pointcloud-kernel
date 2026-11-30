//! Untimed probes of workload D: per-object independence and distinct object-local state.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use pck_gpu::passes::raster::CaptureRecord;

use super::{cell_rect, grid, Rect};
use pck_engine::engine::Engine;
use pck_engine::error::EngineError;
use pck_engine::scene::SceneDesc;
use pck_verify::d_select::settled_engine;
use pck_verify::suite::SuiteOptions;

/// Wall-clock limit of one wait for background jobs.
const IDLE_TIMEOUT: Duration = Duration::from_secs(120);
/// First step the probe looks at; later steps are searched until the object is mid-morph.
const PROBE_START: u32 = 130;
/// Steps searched past [`PROBE_START`] before giving up.
const PROBE_SEARCH: u32 = 1200;
/// The colour multiplier bound to the probed object in the changed state.
const PROBE_MULT: f32 = 0.25;

/// Result of the independence and distinct-state probes.
#[derive(Clone, Debug)]
pub(super) struct Probe {
    /// Index of the object whose parameters are changed.
    pub object: u32,
    /// Engine step at which the probe ran (the object is mid-morph there).
    pub step: u64,
    /// Morph phase of the object before and after the change.
    pub phases: (f32, f32),
    /// Changed pixels inside that object's cell.
    pub inside: u64,
    /// Changed pixels outside it.
    pub outside: u64,
    /// Objects whose captured sample count differs between the two states.
    pub objects_differing: u32,
    /// Issued samples of the changed state minus the base state.
    pub issued_diff: i64,
    /// Smallest Chebyshev distance (px) from a changed outside pixel to the cell, NaN if none.
    pub min_distance: f64,
    /// Distinct cells containing a changed outside pixel.
    pub cells_touched: u32,
    /// Distinct `(morph, multiplier)` states among the K objects at the probe step.
    pub distinct_states: u32,
    /// Distinct script source texts among the K objects.
    pub distinct_texts: u32,
}

/// Where the changed pixels are.
struct Changes {
    inside: u64,
    outside: u64,
    min_distance: f64,
    cells: BTreeSet<(u32, u32)>,
}

/// Compares two RGBA8 images (any channel) against the cell `rect` of a `k`-object layout.
fn count_changes(a: &[u8], b: &[u8], size: (u32, u32), k: u32, rect: Rect) -> Changes {
    let (width, height) = size;
    let (columns, rows) = grid(k, width, height);
    let mut out = Changes {
        inside: 0,
        outside: 0,
        min_distance: f64::NAN,
        cells: BTreeSet::new(),
    };
    let mut nearest = u32::MAX;
    for (index, (pa, pb)) in a.chunks_exact(4).zip(b.chunks_exact(4)).enumerate() {
        if pa == pb {
            continue;
        }
        let (x, y) = (index as u32 % width, index as u32 / width);
        if x >= rect.x0 && x < rect.x1 && y >= rect.y0 && y < rect.y1 {
            out.inside += 1;
            continue;
        }
        out.outside += 1;
        let dx = rect.x0.saturating_sub(x).max(x.saturating_sub(rect.x1 - 1));
        let dy = rect.y0.saturating_sub(y).max(y.saturating_sub(rect.y1 - 1));
        nearest = nearest.min(dx.max(dy));
        let col = (u64::from(x) * u64::from(columns) / u64::from(width)) as u32;
        let row = (u64::from(y) * u64::from(rows) / u64::from(height)) as u32;
        out.cells.insert((col, row));
    }
    if out.outside > 0 {
        out.min_distance = f64::from(nearest);
    }
    out
}

/// Captured samples per object id.
fn per_object(records: &[CaptureRecord], k: u32) -> Vec<u32> {
    let mut counts = vec![0u32; k as usize];
    for r in records {
        if let Some(c) = counts.get_mut(r.object as usize) {
            *c += 1;
        }
    }
    counts
}

/// Renders the current state and returns `(pixels, issued, samples per object)`.
fn observe(engine: &mut Engine, k: u32) -> Result<(Vec<u8>, u32, Vec<u32>), EngineError> {
    engine.render()?;
    let issued = engine.stats()?.frame.issued;
    let pixels = engine.read_pixels()?;
    let counts = per_object(&engine.capture()?, k);
    Ok((pixels, issued, counts))
}

/// Steps with `dt = 0` (1 ms apart) until a report shows no pending job and no upload.
fn wait_idle(engine: &mut Engine) -> Result<(), EngineError> {
    let start = Instant::now();
    loop {
        let report = engine.step(0.0)?;
        if report.pending_jobs == 0 && report.uploading_bytes == 0 {
            return Ok(());
        }
        if start.elapsed() > IDLE_TIMEOUT {
            return Err(EngineError::Config(format!(
                "engine still busy after {} s (pending jobs {}, uploading bytes {})",
                IDLE_TIMEOUT.as_secs(),
                report.pending_jobs,
                report.uploading_bytes
            )));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Steps one engine from [`PROBE_START`] until object `name` is mid-morph (a target and
/// `0 < morph_t < 1`).
fn advance_to_mid_morph(engine: &mut Engine, name: &str) -> Result<(), EngineError> {
    let dt = engine.scene().render.dt;
    let id = engine
        .object_id(name)
        .ok_or_else(|| EngineError::UnknownObject(name.to_owned()))?;
    for step in 0..PROBE_START + PROBE_SEARCH {
        if step >= PROBE_START {
            let mid = engine
                .runtime()
                .state(id)
                .is_some_and(|s| s.target.is_some() && s.morph_t > 0.05 && s.morph_t < 0.95);
            if mid {
                return Ok(());
            }
        }
        let report = engine.step(dt)?;
        if report.pending_jobs > 0 || report.uploading_bytes > 0 {
            wait_idle(engine)?;
        }
    }
    Err(EngineError::Config(format!(
        "object `{name}` was never mid-morph within {} steps",
        PROBE_START + PROBE_SEARCH
    )))
}

/// One engine at a step where the probed object is mid-morph: renders and captures the base
/// state, then — without stepping — keeps the object's source/target pair, moves its morph
/// phase by at least 0.2 and binds a different colour multiplier through `Runtime::set_morph`
/// and `Runtime::set_param`, and renders and captures again. Nothing advances time or
/// touches assets between the two states. Counts the changed pixels inside and outside the
/// object's cell and the distinct object-local states and script texts of the base state.
pub(super) fn run(scene: &SceneDesc, k: u32, opts: &SuiteOptions) -> Result<Probe, EngineError> {
    let object = k / 2;
    let name = format!("obj{object}");
    let mut engine = settled_engine(scene.clone(), opts)?;
    advance_to_mid_morph(&mut engine, &name)?;
    let id = engine
        .object_id(&name)
        .ok_or_else(|| EngineError::UnknownObject(name.clone()))?;
    let (target, phase, mult) = engine
        .runtime()
        .state(id)
        .and_then(|s| s.target.clone().map(|t| (t, s.morph_t, s.params[0][0])))
        .ok_or_else(|| EngineError::Config(format!("object `{name}` lost its morph")))?;
    let (base_pixels, base_issued, base_counts) = observe(&mut engine, k)?;

    let states: BTreeSet<(u32, u32)> = engine
        .runtime()
        .states()
        .map(|(_, s)| (s.morph_t.to_bits(), s.params[0][0].to_bits()))
        .collect();
    let texts: BTreeSet<&str> = engine
        .scene()
        .objects
        .iter()
        .map(|o| o.script.as_deref().unwrap_or(""))
        .collect();
    let (distinct_states, distinct_texts) = (states.len(), texts.len());
    let step = engine.step_index();

    let new_phase = if phase < 0.5 {
        phase + 0.4
    } else {
        phase - 0.4
    };
    let new_mult = if (mult - PROBE_MULT).abs() < 0.05 {
        1.0
    } else {
        PROBE_MULT
    };
    if !engine.runtime_mut().set_morph(id, Some(&target), new_phase)
        || !engine.runtime_mut().set_param(id, 0, [new_mult; 4])
    {
        return Err(EngineError::Config(format!(
            "object `{name}` rejected the probe parameters"
        )));
    }
    let (changed_pixels, changed_issued, changed_counts) = observe(&mut engine, k)?;

    let (width, height) = (scene.render.width, scene.render.height);
    let rect = cell_rect(object, k, width, height);
    let changes = count_changes(&base_pixels, &changed_pixels, (width, height), k, rect);
    let differing = base_counts
        .iter()
        .zip(&changed_counts)
        .filter(|(a, b)| a != b)
        .count();
    Ok(Probe {
        object,
        step,
        phases: (phase, new_phase),
        inside: changes.inside,
        outside: changes.outside,
        objects_differing: u32::try_from(differing).unwrap_or(u32::MAX),
        issued_diff: i64::from(changed_issued) - i64::from(base_issued),
        min_distance: changes.min_distance,
        cells_touched: u32::try_from(changes.cells.len()).unwrap_or(u32::MAX),
        distinct_states: u32::try_from(distinct_states).unwrap_or(u32::MAX),
        distinct_texts: u32::try_from(distinct_texts).unwrap_or(u32::MAX),
    })
}
