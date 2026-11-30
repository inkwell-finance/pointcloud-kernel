//! Untimed validity checks of workload D and the frozen choice of hierarchy level and backend.

use std::path::Path;

use pck_gpu::passes::raster::CaptureRecord;
use pck_gpu::GpuContext;

use crate::disturb::LoadMonitor;
use crate::suite::SuiteOptions;
use crate::timing::{time_runs_with, TimingOptions};
use crate::validity::FrameCounts;
use crate::workloads::workload_d;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::error::EngineError;
use pck_engine::scene::{ExecDesc, SceneDesc};

/// Steps `settle` may take before a workload is rejected as not loading.
const SETTLE_STEPS: u32 = 2_000_000;
/// Evenly spaced captures per validity cycle.
pub const CAPTURES: u32 = 8;
/// Untimed frames before a selection timing.
pub const SHORT_WARMUP: u32 = 24;
/// Frames of a selection timing.
pub const SHORT_FRAMES: u32 = 120;
/// Minimum issued samples as a fraction of the budget.
const MIN_ISSUED: f64 = 0.85;
/// Minimum combined hit-mask fraction of the viewport.
pub const MIN_MASK: f64 = 0.20;

/// The D(K) scene at `level` with `exec` and the viewport of `opts`.
pub fn scene_for(
    dir: &Path,
    k: u32,
    opts: &SuiteOptions,
    level: u32,
    exec: ExecDesc,
) -> Result<SceneDesc, EngineError> {
    let mut scene = workload_d(dir, k, opts.width, opts.height, level)?.scene;
    scene.render.exec = exec;
    Ok(scene)
}

/// An engine for `scene` on a fresh device, run until no asset job or compile is pending.
pub fn settled_engine(scene: SceneDesc, opts: &SuiteOptions) -> Result<Engine, EngineError> {
    let ctx = GpuContext::new_blocking(&opts.context)?;
    let mut engine = Engine::new(ctx, scene, EngineOptions::default())?;
    if !engine.settle(SETTLE_STEPS)? {
        return Err(EngineError::Config(
            "workload D did not settle (assets or programs still pending)".into(),
        ));
    }
    Ok(engine)
}

/// What one validity cycle observed.
#[derive(Clone, Debug, Default)]
pub struct Validity {
    /// Counters of every rendered frame of the cycle (the eight captured frames only unless
    /// every frame was requested).
    pub counts: Vec<FrameCounts>,
    /// True when every rendered frame issued within `[0.85 B, B]`.
    pub issued_ok: bool,
    /// Objects without an in-bounds depth hit, worst of the captures.
    pub missing_worst: u32,
    /// Fraction of the viewport hit by any object, worst of the captures.
    pub mask_min: f64,
    /// Frames after which the device reported an error.
    pub device_errors: u64,
}

impl Validity {
    /// True when all three constraints of the recipe hold.
    pub fn satisfied(&self) -> bool {
        self.issued_ok && self.missing_worst == 0 && self.mask_min >= MIN_MASK
    }
}

/// Parameters of a validity cycle.
pub struct Check {
    /// Objects of the scene.
    pub k: u32,
    /// Frames of the cycle.
    pub frames: u32,
    /// Step size.
    pub dt: f32,
    /// Render and read the counters of every frame, not only the captured ones.
    pub every_frame: bool,
}

/// What one capture shows.
struct Analysis {
    /// Objects of `k` with no in-bounds record.
    missing: u32,
    /// Fraction of the viewport with at least one record.
    mask: f64,
    /// Distinct in-bounds `(object, leaf, j)` records.
    distinct: u32,
}

fn analyse(records: &[CaptureRecord], k: u32, pixels: u64) -> Analysis {
    let mut hit = vec![false; k as usize];
    let mut mask = vec![false; pixels as usize];
    let mut triples: Vec<(u32, u32, u32)> = Vec::with_capacity(records.len());
    for r in records {
        if u64::from(r.pix) >= pixels {
            continue;
        }
        if let Some(h) = hit.get_mut(r.object as usize) {
            *h = true;
        }
        if let Some(m) = mask.get_mut(r.pix as usize) {
            *m = true;
        }
        triples.push((r.object, r.leaf, r.j));
    }
    triples.sort_unstable();
    triples.dedup();
    let covered = mask.iter().filter(|m| **m).count();
    Analysis {
        missing: u32::try_from(hit.iter().filter(|h| !**h).count()).unwrap_or(u32::MAX),
        mask: covered as f64 / pixels.max(1) as f64,
        distinct: u32::try_from(triples.len()).unwrap_or(u32::MAX),
    }
}

/// Steps `check.frames` frames; at eight evenly spaced frames renders, reads the counters and
/// takes a capture. Every captured frame must hit all `k` objects and the combined mask must
/// cover [`MIN_MASK`] of the viewport; every rendered frame must issue within `[0.85 B, B]`.
pub fn validate(engine: &mut Engine, check: &Check) -> Result<Validity, EngineError> {
    let render = &engine.scene().render;
    let budget = render.resolved_sample_budget() as f64;
    let pixels = u64::from(render.width) * u64::from(render.height);
    let frames = check.frames.max(CAPTURES);
    let stride = frames / CAPTURES;
    let mut out = Validity {
        issued_ok: true,
        mask_min: f64::INFINITY,
        ..Validity::default()
    };
    for f in 0..frames {
        engine.step(check.dt)?;
        let sampled = f.is_multiple_of(stride) && f / stride < CAPTURES;
        if !sampled && !check.every_frame {
            continue;
        }
        engine.render()?;
        let s = engine.stats()?.frame;
        let issued = f64::from(s.issued);
        out.issued_ok &= issued >= MIN_ISSUED * budget && issued <= budget;
        let mut valid_distinct = None;
        if sampled {
            let records = engine.capture()?;
            let a = analyse(&records, check.k, pixels);
            out.missing_worst = out.missing_worst.max(a.missing);
            out.mask_min = out.mask_min.min(a.mask);
            valid_distinct = Some(a.distinct);
        }
        if engine.ctx().take_device_error().is_some() {
            out.device_errors += 1;
        }
        out.counts.push(FrameCounts {
            requested: s.requested,
            issued: s.issued,
            items: s.items,
            overflow: s.overflow,
            proxy: s.proxy,
            visible: s.visible,
            valid_distinct,
        });
    }
    Ok(out)
}

/// Median completion interval of a short timed run of `engine`, in milliseconds.
fn short_p50(
    engine: &mut Engine,
    timing: &TimingOptions,
    monitor: &LoadMonitor,
) -> Result<f64, EngineError> {
    let short = TimingOptions {
        warmup_frames: SHORT_WARMUP,
        runs: 1,
        min_frames: SHORT_FRAMES,
        min_seconds: 0.0,
        cycle_frames: 1,
        dt: timing.dt,
        max_outstanding: timing.max_outstanding,
        max_fps: Some(0.0),
        stabilize_warmup: false,
    };
    let runs = time_runs_with(
        engine,
        &short,
        monitor,
        &mut |_: &mut Engine, _: u32| Ok(()),
    )?;
    runs.first()
        .map(|r| r.completion_ms.p50)
        .ok_or_else(|| EngineError::Config("selection timing returned no run".into()))
}

/// A hierarchy level as examined by the selection.
#[derive(Clone, Debug)]
pub struct LevelResult {
    /// Level examined.
    pub level: u32,
    /// Its validity cycle.
    pub validity: Validity,
    /// Short-run completion p50 (ms), measured only for levels that satisfy the constraints.
    pub completion_p50_ms: Option<f64>,
}

/// A backend as examined by the selection.
#[derive(Clone, Debug)]
pub struct ExecResult {
    /// Backend tried.
    pub exec: ExecDesc,
    /// Short-run completion p50 (ms); `None` when the backend failed.
    pub completion_p50_ms: Option<f64>,
    /// Why the backend failed.
    pub error: Option<String>,
}

/// The frozen choice and the table behind it.
#[derive(Clone, Debug)]
pub struct Selection {
    /// Chosen hierarchy level.
    pub level: u32,
    /// Chosen backend.
    pub exec: ExecDesc,
    /// Every level examined.
    pub levels: Vec<LevelResult>,
    /// Every backend tried (empty when the backend was given).
    pub execs: Vec<ExecResult>,
    /// True when the chosen level satisfies all constraints.
    pub constraints_met: bool,
}

/// What the caller fixed and what the selection must choose.
pub struct Request<'a> {
    /// Objects.
    pub k: u32,
    /// Fixed level, or `None` to search `0..=9`.
    pub level: Option<u32>,
    /// Fixed backend, or `None` to compare Jit and Vm.
    pub exec: Option<ExecDesc>,
    /// Timing settings (the short selection timings borrow `dt` and `max_outstanding`).
    pub timing: &'a TimingOptions,
    /// Load monitor shared by every timed block of the command.
    pub monitor: &'a LoadMonitor,
    /// Directory the workload files are written to.
    pub dir: &'a Path,
}

/// Chooses the level (lowest short-run completion p50 among those satisfying the constraints,
/// else the best coverage) and then the backend (lower short-run p50 of Jit and Vm).
pub fn select(req: &Request<'_>, opts: &SuiteOptions) -> Result<Selection, EngineError> {
    let search_exec = req.exec.unwrap_or(ExecDesc::Auto);
    let levels: Vec<u32> = req.level.map_or_else(|| (0..=9).collect(), |l| vec![l]);
    let mut results = Vec::new();
    for level in levels {
        let scene = scene_for(req.dir, req.k, opts, level, search_exec)?;
        let mut engine = settled_engine(scene, opts)?;
        let check = Check {
            k: req.k,
            frames: req.timing.cycle_frames,
            dt: req.timing.dt,
            every_frame: false,
        };
        let validity = validate(&mut engine, &check)?;
        let completion_p50_ms = if validity.satisfied() && req.level.is_none() {
            Some(short_p50(&mut engine, req.timing, req.monitor)?)
        } else {
            None
        };
        results.push(LevelResult {
            level,
            validity,
            completion_p50_ms,
        });
    }
    let found = if let Some(level) = req.level {
        results.iter().find(|r| r.level == level)
    } else {
        results
            .iter()
            .filter(|r| r.completion_p50_ms.is_some())
            .min_by(|a, b| {
                let key = |r: &LevelResult| r.completion_p50_ms.unwrap_or(f64::INFINITY);
                key(a).total_cmp(&key(b))
            })
            .or_else(|| {
                results.iter().min_by(|a, b| {
                    a.validity
                        .missing_worst
                        .cmp(&b.validity.missing_worst)
                        .then(b.validity.mask_min.total_cmp(&a.validity.mask_min))
                })
            })
    };
    let chosen =
        found.ok_or_else(|| EngineError::Config("no hierarchy level was examined".into()))?;
    let (level, constraints_met) = (chosen.level, chosen.validity.satisfied());

    let mut execs = Vec::new();
    let exec = match req.exec {
        Some(exec) => exec,
        None => {
            for exec in [ExecDesc::Jit, ExecDesc::Vm] {
                let attempt = scene_for(req.dir, req.k, opts, level, exec)
                    .and_then(|scene| settled_engine(scene, opts))
                    .and_then(|mut engine| short_p50(&mut engine, req.timing, req.monitor));
                execs.push(match attempt {
                    Ok(p50) => ExecResult {
                        exec,
                        completion_p50_ms: Some(p50),
                        error: None,
                    },
                    Err(e) => ExecResult {
                        exec,
                        completion_p50_ms: None,
                        error: Some(e.to_string()),
                    },
                });
            }
            let best = execs
                .iter()
                .filter_map(|r| r.completion_p50_ms.map(|p| (r.exec, p)))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            match best {
                Some((exec, _)) => exec,
                None => {
                    let reasons: Vec<String> = execs
                        .iter()
                        .map(|r| format!("{:?}: {}", r.exec, r.error.as_deref().unwrap_or("?")))
                        .collect();
                    return Err(EngineError::Config(format!(
                        "neither Jit nor Vm ran workload D ({})",
                        reasons.join("; ")
                    )));
                }
            }
        }
    };
    Ok(Selection {
        level,
        exec,
        levels: results,
        execs,
        constraints_met,
    })
}
