//! Device-memory bench: workload R and the L mesh and point files under a configured device
//! budget, with the ledger and the adapter's dedicated memory both checked against it, plus
//! the typed refusal of an asset that cannot fit.

use std::collections::BTreeMap;
use std::sync::Arc;

use pck_core::abi::GpuPrim;
use pck_core::atlas::Atlas;
use pck_gpu::context::MemoryLedger;
use pck_gpu::scene::SceneCapacity;
use pck_gpu::{ContextOptions, GpuContext, GpuError, SceneBuffers};

use super::l::views::{l_render_desc, new_engine, render_depth, settle_engine};
use super::l::{ensure_files, import_and_bake};
use super::sysmon::GpuSampler;
use pck_engine::camera::fit_camera;
use pck_engine::engine::{Engine, EngineOptions};
use pck_engine::error::EngineError;
use pck_verify::suite::{Compare, Row, SuiteOptions, SuiteReport};
use pck_verify::workloads::workload_r;

/// `P` of the L atlases.
const ATOMS_LOG2: u32 = 14;
/// Allowance of the adapter-memory delta over the budget (OS granularity), in GiB.
const ADAPTER_ALLOWANCE_GIB: f64 = 0.0625;
/// Frames of the R case.
const R_FRAMES: u32 = 240;

/// Arguments of the memory bench.
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryArgs {
    /// Device budget in GiB.
    pub budget_gib: f64,
    /// L mesh triangles in millions.
    pub triangles_m: f64,
    /// L points in millions.
    pub points_m: f64,
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn context_with(opts: &ContextOptions, budget: u64) -> ContextOptions {
    ContextOptions {
        memory_budget_bytes: Some(budget),
        ..opts.clone()
    }
}

fn is_budget_text(e: &EngineError) -> bool {
    matches!(e, EngineError::Job(m) if m.contains("memory budget exceeded"))
}

fn is_budget_typed(e: &EngineError) -> bool {
    matches!(e, EngineError::Gpu(GpuError::Budget { .. }))
}

/// Tries to reserve `atlas` in fresh scene buffers on `ctx`; returns the error it was refused
/// with, or `None` when it fitted.
fn reserve_atlas(ctx: &GpuContext, atlas: &Arc<Atlas>) -> (Option<GpuError>, Option<SceneBuffers>) {
    // Minimal fixed capacity, so that any atlas must grow the buffers.
    let minimal = SceneCapacity {
        prims: 0,
        fragments: 0,
        atoms: 0,
        words: 0,
        objects: 0,
    };
    match SceneBuffers::with_capacity(ctx, minimal) {
        Err(e) => (Some(e), None),
        Ok(mut buffers) => match buffers.begin_atlas(ctx, Arc::clone(atlas)) {
            Err(e) => (Some(e), Some(buffers)),
            Ok(_) => (None, Some(buffers)),
        },
    }
}

fn refusal_rows(
    report: &mut SuiteReport,
    case: &str,
    refusal: Option<&GpuError>,
    ledger: &MemoryLedger,
) {
    let typed = matches!(refusal, Some(GpuError::Budget { .. }));
    report.push(Row::new(
        case,
        "typed budget error returned",
        f64::from(u8::from(typed)),
        1.0,
        Compare::Exactly,
    ));
    if let Some(e) = refusal {
        report.notes.push(format!("{case}: refused with: {e}"));
    }
    if let Some(budget) = ledger.budget() {
        report.push(Row::new(
            case,
            "ledger peak GiB <= budget (refusal)",
            gib(ledger.peak_bytes()),
            gib(budget),
            Compare::AtMost,
        ));
    }
    report.push(Row::info(
        case,
        "ledger live GiB after refusal",
        gib(ledger.live_bytes()),
    ));
}

/// The refusal budget of `atlas`: half of its prim storage bytes. The scene buffers are
/// opened with minimal capacity, so reserving the atlas needs a prim buffer twice the budget
/// and must be refused for any bake density.
pub fn refusal_budget(atlas: &Atlas) -> u64 {
    (atlas.prims.len() * std::mem::size_of::<GpuPrim>() / 2) as u64
}

/// Exercises the refusal path: a device whose budget is [`refusal_budget`] (half the atlas's
/// prim bytes) is asked to reserve `atlas`; the row `typed budget error returned == 1` passes
/// only when the error is [`GpuError::Budget`], and the ledger peak must stay within the
/// budget. The budget is reported as an info row and in the case name.
///
/// # Errors
/// Device errors.
pub fn refusal_case(
    report: &mut SuiteReport,
    ctx_opts: &ContextOptions,
    case: &str,
    atlas: &Arc<Atlas>,
) -> Result<(), EngineError> {
    let budget = refusal_budget(atlas).max(1);
    let case = format!(
        "{case} (budget = half the atlas prim bytes = {:.1} MiB)",
        budget as f64 / (1u64 << 20) as f64
    );
    let ctx = GpuContext::new_blocking(&context_with(ctx_opts, budget))?;
    report.push(Row::info(&case, "refusal budget GiB", gib(budget)));
    let (refusal, _buffers) = reserve_atlas(&ctx, atlas);
    refusal_rows(report, &case, refusal.as_ref(), &ctx.ledger);
    Ok(())
}

/// Ledger rows of a case: peak against the budget and the live bytes per category.
fn ledger_rows(report: &mut SuiteReport, case: &str, ledger: &MemoryLedger, budget: u64) {
    report.push(Row::new(
        case,
        "ledger peak GiB <= budget",
        gib(ledger.peak_bytes()),
        gib(budget),
        Compare::AtMost,
    ));
    let mut by_category: BTreeMap<String, u64> = BTreeMap::new();
    for (label, bytes) in ledger.report() {
        let category = label.split('.').next().unwrap_or("").to_owned();
        *by_category.entry(category).or_default() += bytes;
    }
    for (category, bytes) in by_category {
        report.push(Row::info(
            case,
            &format!("ledger live GiB: {category}"),
            gib(bytes),
        ));
    }
}

/// Adapter rows of a case from the sampler started before the device was opened.
fn adapter_rows(
    report: &mut SuiteReport,
    case: &str,
    budget: u64,
    sampler: GpuSampler,
) -> Result<(), EngineError> {
    let metric = "adapter dedicated memory peak delta from idle GiB";
    match sampler.stop()? {
        (Some(idle), Some(peak)) => {
            let delta = peak.saturating_sub(idle) as f64 / 1024.0;
            report.push(Row::new(
                case,
                &format!("{metric} <= budget + 0.0625"),
                delta,
                gib(budget) + ADAPTER_ALLOWANCE_GIB,
                Compare::AtMost,
            ));
            report.push(Row::info(
                case,
                "adapter dedicated memory idle GiB",
                idle as f64 / 1024.0,
            ));
        }
        _ => {
            report.push(Row::info(case, metric, f64::NAN));
            report.notes.push(format!(
                "{case}: nvidia-smi is unavailable; adapter memory was not measured"
            ));
        }
    }
    Ok(())
}

fn fail(report: &mut SuiteReport, case: &str, what: &str, e: &EngineError) {
    report.push(Row::new(case, what, 0.0, 1.0, Compare::Exactly));
    report.notes.push(format!("{case}: {what} failed: {e}"));
}

/// Builds the R engine on `ctx`, waits for its assets and renders the 240 frames.
fn run_r(ctx: GpuContext, scene: pck_engine::scene::SceneDesc) -> Result<Engine, EngineError> {
    let mut engine = Engine::new(ctx, scene, EngineOptions::default())?;
    if !engine.settle(2_000_000)? {
        return Err(EngineError::Job("R assets never became ready".into()));
    }
    for _ in 0..R_FRAMES {
        engine.frame()?;
    }
    engine.read_pixels()?;
    Ok(engine)
}

/// Workload R for 240 frames at the suite resolution under the budget.
fn r_case(
    report: &mut SuiteReport,
    opts: &SuiteOptions,
    ctx_opts: &ContextOptions,
    budget: u64,
) -> Result<(), EngineError> {
    let case = format!("R {R_FRAMES} frames");
    let case = case.as_str();
    let dir = opts.out_dir.join("assets").join("memory_r");
    let workload = workload_r(&dir, opts.width, opts.height, 22)?;
    let sampler = GpuSampler::start();
    let ctx = GpuContext::new_blocking(ctx_opts)?;
    let ledger = ctx.ledger.clone();
    let outcome = run_r(ctx, workload.scene);
    match outcome {
        Ok(_engine) => {
            report.push(Row::new(
                case,
                "frames rendered",
                f64::from(R_FRAMES),
                f64::from(R_FRAMES),
                Compare::Exactly,
            ));
            ledger_rows(report, case, &ledger, budget);
        }
        Err(e) => {
            fail(report, case, "completed under budget", &e);
            report.push(Row::info(case, "ledger peak GiB", gib(ledger.peak_bytes())));
        }
    }
    adapter_rows(report, case, budget, sampler)
}

/// One L file as a rendered one-object scene under the budget; an asset that does not fit must
/// come back as a typed budget error.
fn l_case(
    report: &mut SuiteReport,
    opts: &SuiteOptions,
    ctx_opts: &ContextOptions,
    case: &str,
    atlas: &Arc<Atlas>,
) -> Result<(), EngineError> {
    let budget = ctx_opts.memory_budget_bytes.unwrap_or(u64::MAX);
    let sampler = GpuSampler::start();
    let ctx = GpuContext::new_blocking(ctx_opts)?;
    let ledger = ctx.ledger.clone();
    let render = l_render_desc(opts.width, opts.height, ATOMS_LOG2);
    let mut engine = match new_engine(ctx, render, Arc::clone(atlas)) {
        Ok(e) => e,
        Err(e) => {
            if is_budget_typed(&e) {
                report.push(Row::new(
                    case,
                    "typed budget error returned",
                    1.0,
                    1.0,
                    Compare::Exactly,
                ));
                report.notes.push(format!("{case}: refused with: {e}"));
                report.push(Row::new(
                    case,
                    "ledger peak GiB <= budget (refusal)",
                    gib(ledger.peak_bytes()),
                    gib(budget),
                    Compare::AtMost,
                ));
            } else {
                fail(report, case, "engine created", &e);
            }
            return adapter_rows(report, case, budget, sampler);
        }
    };
    match settle_engine(&mut engine) {
        Ok(()) => {
            let b = atlas.bounds;
            let cam = fit_camera(b.min, b.max, 17.0, 19.0, 45.0, 0.8);
            match render_depth(&mut engine, &cam) {
                Ok(depth) => {
                    let n = depth.iter().filter(|&&d| d > 0.0).count();
                    report.push(Row::new(
                        case,
                        "pixels with depth",
                        n as f64,
                        1.0,
                        Compare::AtLeast,
                    ));
                    ledger_rows(report, case, &ledger, budget);
                }
                Err(e) => fail(report, case, "render completed", &e),
            }
        }
        Err(e) if is_budget_text(&e) => {
            let (refusal, _buffers) = reserve_atlas(engine.ctx(), atlas);
            report
                .notes
                .push(format!("{case}: engine upload failed: {e}"));
            refusal_rows(report, case, refusal.as_ref(), &ledger);
        }
        Err(e) => fail(report, case, "asset ready", &e),
    }
    drop(engine);
    adapter_rows(report, case, budget, sampler)
}

/// Runs the memory bench under `args.budget_gib`: workload R for 240 frames, then the L mesh,
/// then the L points, each sequentially on a fresh device, and the deliberate 64 MiB refusal of
/// the L mesh.
///
/// # Errors
/// Import, bake, device or file errors; failed checks are failing rows.
pub fn run(args: &MemoryArgs, opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    let budget = (args.budget_gib * (1u64 << 30) as f64) as u64;
    if budget == 0 {
        return Err(EngineError::Config("memory budget must be positive".into()));
    }
    let to_count = |m: f64, what: &str| -> Result<u64, EngineError> {
        let n = (m * 1e6).round();
        if n.is_finite() && n >= 1.0 {
            Ok(n as u64)
        } else {
            Err(EngineError::Config(format!(
                "{what}: {m} million is not a usable count"
            )))
        }
    };
    let (m, n) = (
        to_count(args.triangles_m, "triangles")?,
        to_count(args.points_m, "points")?,
    );
    let (mesh, points) = ensure_files(&opts.out_dir, m, n)?;
    let ctx_opts = context_with(&opts.context, budget);
    let mut report = SuiteReport::new("bench-memory");
    report.notes.push(format!(
        "device budget {:.4} GiB; adapter memory from nvidia-smi memory.used (first GPU, ~200 ms \
         samples, idle = sample before the device opens); allowance {ADAPTER_ALLOWANCE_GIB} GiB",
        args.budget_gib
    ));
    r_case(&mut report, opts, &ctx_opts, budget)?;
    let mesh_atlas = import_and_bake(&mesh, ATOMS_LOG2, 0)?.atlas;
    l_case(
        &mut report,
        opts,
        &ctx_opts,
        &format!("L-mesh {}M", args.triangles_m),
        &mesh_atlas,
    )?;
    refusal_case(&mut report, &opts.context, "L-mesh refusal", &mesh_atlas)?;
    drop(mesh_atlas);
    let points_atlas = import_and_bake(&points, ATOMS_LOG2, 0)?.atlas;
    l_case(
        &mut report,
        opts,
        &ctx_opts,
        &format!("L-points {}M", args.points_m),
        &points_atlas,
    )?;
    Ok(report)
}
