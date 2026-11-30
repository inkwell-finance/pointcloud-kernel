//! Workload L bench: import and bake of the large grid fixtures with oracle checks, resource
//! peaks, strip renders and the cold-process bake speedup.

mod checks;
mod fit;
mod speedup;
pub mod views;

pub use speedup::{run_child, run_speedup, ChildTimes};

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use pck_bake::{bake_asset, BakeOptions};
use pck_core::asset::SceneAsset;
use pck_core::atlas::Atlas;
use pck_core::traits::ImportOptions;
use pck_gpu::GpuContext;
use pck_io::Registry;

use super::sysmon::{Monitor, Peaks};
use checks::{max_abs_diff, mesh_coverage, mesh_expect, points_bounds, points_coverage, Coverage};
use fit::projected;
use pck_engine::error::EngineError;
use pck_verify::suite::{Compare, Row, SuiteOptions, SuiteReport};
use pck_verify::workloads::{workload_l_mesh, workload_l_points};
use views::{
    clipped_mesh_height, engine_with_atlas, l_render_desc, mesh_strip, points_strip,
    reference_mask, render_depth, strip_camera, Strip, STRIP_VIEWS,
};

/// Arguments of the L bench.
#[derive(Clone, Debug, PartialEq)]
pub struct LArgs {
    /// Triangles in millions.
    pub triangles_m: f64,
    /// Points in millions.
    pub points_m: f64,
    /// Bake worker threads; 0 = all logical cores.
    pub workers: usize,
    /// `P` of the baked atlases and of the render.
    pub atoms_log2: u32,
    /// Render the first, middle and last strip after baking.
    pub render: bool,
    /// Child mode of the speedup measurement: time import and bake only.
    pub child: bool,
}

impl Default for LArgs {
    fn default() -> Self {
        Self {
            triangles_m: 2.0,
            points_m: 10.0,
            workers: 0,
            atoms_log2: 14,
            render: true,
            child: false,
        }
    }
}

/// Which fixture a case measures and how many primitives it holds.
#[derive(Clone, Copy)]
enum Kind {
    Mesh(u64),
    Points(u64),
}

pub(super) fn count(millions: f64, what: &str) -> Result<u64, EngineError> {
    let n = (millions * 1e6).round();
    if (1.0..4e9).contains(&n) {
        Ok(n as u64)
    } else {
        Err(EngineError::Config(format!(
            "{what}: {millions} million is not a usable count"
        )))
    }
}

/// Writes the two L files into `<out_dir>/assets` when absent; returns `(mesh, points)` paths.
///
/// # Errors
/// [`EngineError::Config`] for unusable counts; file errors from the generators.
pub fn ensure_files(
    dir: &Path,
    triangles: u64,
    points: u64,
) -> Result<(PathBuf, PathBuf), EngineError> {
    let dir = dir.join("assets");
    let mesh = dir.join(format!("l_mesh_{triangles}.ply"));
    let mesh = if mesh.exists() {
        mesh
    } else {
        workload_l_mesh(&dir, triangles)?
    };
    let pts = dir.join(format!("l_points_{points}.ply"));
    let pts = if pts.exists() {
        pts
    } else {
        workload_l_points(&dir, points)?
    };
    Ok((mesh, pts))
}

/// The bake options the engine's asset jobs use (scene-file defaults) at `P = atoms_log2` on
/// `workers` threads. The default prim limit (64 M) exceeds every L input, so nothing is
/// refused; subdivision never decimates.
pub fn bake_options(atoms_log2: u32, workers: usize) -> BakeOptions {
    BakeOptions {
        atoms_log2,
        threads: if workers == 0 {
            pck_engine::os::allowed_cpus()
        } else {
            workers
        },
        ..BakeOptions::default()
    }
}

/// One timed import and bake.
pub struct Timed {
    /// The imported scene.
    pub scene: SceneAsset,
    /// The baked atlas.
    pub atlas: Arc<Atlas>,
    /// Registry import wall seconds.
    pub import_s: f64,
    /// Bake wall seconds (pool creation included).
    pub bake_s: f64,
    /// Resource peaks during the import.
    pub import_peaks: Peaks,
    /// Resource peaks during the bake.
    pub bake_peaks: Peaks,
}

/// Imports `path` through the registry, then bakes it on `workers` threads, timing both and
/// sampling resources around each.
///
/// # Errors
/// Import, bake or sampler errors.
pub fn import_and_bake(path: &Path, atoms_log2: u32, workers: usize) -> Result<Timed, EngineError> {
    let registry = Registry::with_defaults();
    let monitor = Monitor::start(false);
    let t = Instant::now();
    let scene = registry.import(path, &ImportOptions::default());
    let import_s = t.elapsed().as_secs_f64();
    let import_peaks = monitor.stop()?;
    let scene = scene?;
    let opts = bake_options(atoms_log2, workers);
    let monitor = Monitor::start(false);
    let t = Instant::now();
    let atlas = bake_asset(&scene, &opts);
    let bake_s = t.elapsed().as_secs_f64();
    let bake_peaks = monitor.stop()?;
    Ok(Timed {
        scene,
        atlas: Arc::new(atlas?),
        import_s,
        bake_s,
        import_peaks,
        bake_peaks,
    })
}

fn timing_rows(report: &mut SuiteReport, case: &str, t: &Timed, workers: usize) {
    report.push(Row::info(case, "import seconds", t.import_s));
    report.push(Row::info(case, "bake seconds", t.bake_s));
    report.push(Row::info(case, "total seconds", t.import_s + t.bake_s));
    let peak = t
        .import_peaks
        .peak_working_set_bytes
        .max(t.bake_peaks.peak_working_set_bytes);
    report.push(Row::info(
        case,
        "peak working set GiB",
        peak as f64 / (1u64 << 30) as f64,
    ));
    let used = if workers == 0 {
        pck_engine::os::allowed_cpus()
    } else {
        workers
    };
    report.push(Row::info(case, "bake worker threads used", used as f64));
    let busy_cpus = t.bake_peaks.process_cpu_ms as f64 / 1000.0 / t.bake_s.max(1e-9);
    report.push(Row::info(
        case,
        "process CPU seconds during bake",
        t.bake_peaks.process_cpu_ms as f64 / 1000.0,
    ));
    report.push(Row::new(
        case,
        "process CPU time / wall time during bake >= 0.5 * workers",
        busy_cpus,
        0.5 * used as f64,
        Compare::AtLeast,
    ));
    report.push(Row::info(
        case,
        "system-wide logical CPUs >= 50% during bake (all processes)",
        t.bake_peaks.cpus_at_least(50.0) as f64,
    ));
    report.push(Row::info(
        case,
        "bake CPU samples (20 ms)",
        t.bake_peaks.samples as f64,
    ));
}

fn coverage_rows(
    report: &mut SuiteReport,
    case: &str,
    c: &Coverage,
    input: u64,
    exact: bool,
    atoms_log2: u32,
) {
    let geo = c.geometry_prims as f64;
    report.push(Row::info(
        case,
        "prims per leaf",
        geo / f64::from(1u32 << atoms_log2),
    ));
    if exact {
        report.push(Row::new(
            case,
            "baked geometry prims == input points",
            geo,
            input as f64,
            Compare::Exactly,
        ));
    } else {
        report.push(Row::new(
            case,
            "baked geometry prims >= input triangles",
            geo,
            input as f64,
            Compare::AtLeast,
        ));
    }
    let cap = BakeOptions::default().max_prims as f64;
    report.push(Row::new(
        case,
        "baked prims below max_prims",
        f64::from(u8::from(geo < cap)),
        1.0,
        Compare::Exactly,
    ));
    let zero = |report: &mut SuiteReport, metric: &str, v: u64| {
        report.push(Row::new(case, metric, v as f64, 0.0, Compare::Exactly));
    };
    zero(report, "input ids not represented", c.not_represented);
    zero(report, "baked prims decoding to no input id", c.stray);
    zero(report, "baked prims in no leaf fragment", c.unreferenced);
}

fn imported_counts(scene: &SceneAsset) -> (u64, u64, u64) {
    let tris = scene
        .meshes
        .iter()
        .map(|m| m.indices.len() / 3)
        .sum::<usize>();
    let verts = scene
        .meshes
        .iter()
        .map(|m| m.positions.len())
        .sum::<usize>();
    let pts = scene
        .points
        .iter()
        .map(|p| p.positions.len())
        .sum::<usize>();
    (tris as u64, verts as u64, pts as u64)
}

fn exactly(report: &mut SuiteReport, case: &str, metric: &str, got: u64, want: u64) {
    report.push(Row::new(
        case,
        metric,
        got as f64,
        want as f64,
        Compare::Exactly,
    ));
}

fn mesh_rows(report: &mut SuiteReport, case: &str, t: &Timed, m: u64) {
    let exp = mesh_expect(m);
    let (tris, verts, _) = imported_counts(&t.scene);
    exactly(report, case, "triangles imported", tris, m);
    exactly(report, case, "vertices imported", verts, exp.vertices);
    let tol = |report: &mut SuiteReport, metric: &str, v: f64| {
        report.push(Row::new(case, metric, v, 1e-4, Compare::AtMost));
    };
    tol(
        report,
        "imported bounds max abs diff",
        max_abs_diff(&t.scene.bounds(), &exp.all),
    );
    tol(
        report,
        "baked bounds max abs diff",
        max_abs_diff(&t.atlas.bounds, &exp.referenced),
    );
    tol(
        report,
        "baked area relative diff",
        (t.atlas.total_area - exp.area).abs() / exp.area,
    );
    report.push(Row::info(case, "input area", exp.area));
    coverage_rows(
        report,
        case,
        &mesh_coverage(&t.atlas, m),
        m,
        false,
        t.atlas.atoms_log2,
    );
}

fn points_rows(report: &mut SuiteReport, case: &str, t: &Timed, n: u64) {
    let (_, _, pts) = imported_counts(&t.scene);
    exactly(report, case, "points imported", pts, n);
    let want = points_bounds(n);
    report.push(Row::new(
        case,
        "imported bounds max abs diff",
        max_abs_diff(&t.scene.bounds(), &want),
        1e-4,
        Compare::AtMost,
    ));
    let margin = max_abs_diff(&t.atlas.bounds, &want);
    report.push(Row::info(
        case,
        "baked bounds margin (surfel radius)",
        margin,
    ));
    coverage_rows(
        report,
        case,
        &points_coverage(&t.atlas, n),
        n,
        true,
        t.atlas.atoms_log2,
    );
}

fn fail(report: &mut SuiteReport, case: &str, what: &str, e: &EngineError) {
    report.push(Row::new(case, what, 0.0, 1.0, Compare::Exactly));
    report.notes.push(format!("{case}: {what} failed: {e}"));
}

fn strip_for(kind: Kind, k: u32) -> Strip {
    match kind {
        Kind::Mesh(m) => mesh_strip(m, k),
        Kind::Points(n) => points_strip(n, k),
    }
}

/// Renders the first, middle and last strip of the baked file on an engine with the
/// configured device budget.
fn render_rows(
    report: &mut SuiteReport,
    opts: &SuiteOptions,
    args: &LArgs,
    case: &str,
    atlas: Arc<Atlas>,
    kind: Kind,
) -> Result<(), EngineError> {
    let ctx = GpuContext::new_blocking(&opts.context)?;
    let ledger = ctx.ledger.clone();
    let render = l_render_desc(opts.width, opts.height, args.atoms_log2);
    let mut engine = match engine_with_atlas(ctx, render, atlas) {
        Ok(e) => e,
        Err(e) => {
            fail(report, case, "render engine ready", &e);
            return Ok(());
        }
    };
    for (k, name) in STRIP_VIEWS {
        let label = format!("{case} {name} strip");
        let strip = strip_for(kind, k);
        let cam = strip_camera(&strip);
        let depth = match render_depth(&mut engine, &cam) {
            Ok(d) => d,
            Err(e) => {
                fail(report, &label, "render completed", &e);
                continue;
            }
        };
        let hit = |i: usize| depth.get(i).is_some_and(|&d| d > 0.0);
        let (px, py, ph) = projected(strip.positions(), &cam, opts.width, opts.height);
        let (w, h) = (f64::from(opts.width), f64::from(opts.height));
        let gate = |report: &mut SuiteReport, metric: &str, v: f64, want: f64, tol: f64| {
            report.push(Row::new(
                &label,
                metric,
                (v - want).abs(),
                tol,
                Compare::AtMost,
            ));
        };
        report.push(Row::info(&label, "projected height px", ph));
        gate(
            report,
            "projected height abs error vs 0.8 H px",
            ph,
            0.8 * h,
            1.0,
        );
        gate(report, "projected centre x abs error px", px, 0.5 * w, 1.0);
        gate(report, "projected centre y abs error px", py, 0.5 * h, 1.0);
        let (mut r0, mut r1) = (usize::MAX, 0usize);
        for (i, &d) in depth.iter().enumerate() {
            if d > 0.0 {
                let row = i / opts.width as usize;
                r0 = r0.min(row);
                r1 = r1.max(row);
            }
        }
        let mask_h = if r0 == usize::MAX {
            0.0
        } else {
            (r1 - r0 + 1) as f64
        };
        report.push(Row::info(&label, "decoded mask height px", mask_h));
        match kind {
            Kind::Mesh(m) => {
                let want_h = clipped_mesh_height(m, &cam, opts.width, opts.height);
                gate(
                    report,
                    "decoded mask height abs error vs reference px",
                    mask_h,
                    want_h,
                    2.0,
                );
            }
            Kind::Points(_) => report.notes.push(format!(
                "{label}: decoded-mask height is information for the sparse point set (extreme projected points are not guaranteed to be sampled), as in the M suite; the projected-point rows are gated"
            )),
        }
        report.push(Row::info(
            &label,
            "strip primitives",
            strip.primitives as f64,
        ));
        match kind {
            Kind::Mesh(_) => {
                let mask = reference_mask(&strip, &cam, opts.width, opts.height);
                let covered = mask.iter().filter(|&&g| g).count();
                let both = mask
                    .iter()
                    .enumerate()
                    .filter(|&(i, &g)| g && hit(i))
                    .count();
                report.push(Row::info(
                    &label,
                    "reference covered pixels",
                    covered as f64,
                ));
                report.push(Row::new(
                    &label,
                    "resolved depth on covered pixels",
                    both as f64 / covered.max(1) as f64,
                    0.2,
                    if covered == 0 {
                        Compare::Exactly
                    } else {
                        Compare::AtLeast
                    },
                ));
            }
            Kind::Points(_) => {
                let n = (0..depth.len()).filter(|&i| hit(i)).count();
                report.push(Row::new(
                    &label,
                    "pixels with depth",
                    n as f64,
                    1.0,
                    Compare::AtLeast,
                ));
            }
        }
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    report.push(Row::info(case, "ledger peak GiB", gib(ledger.peak_bytes())));
    if let Some(budget) = ledger.budget() {
        report.push(Row::new(
            case,
            "ledger peak GiB <= budget",
            gib(ledger.peak_bytes()),
            gib(budget),
            Compare::AtMost,
        ));
    }
    Ok(())
}

pub(super) fn millions(v: f64) -> String {
    format!("{v}M")
}

fn run_case(
    report: &mut SuiteReport,
    opts: &SuiteOptions,
    args: &LArgs,
    path: &Path,
    kind: Kind,
) -> Result<(), EngineError> {
    let case = match kind {
        Kind::Mesh(_) => format!("L-mesh {}", millions(args.triangles_m)),
        Kind::Points(_) => format!("L-points {}", millions(args.points_m)),
    };
    let t = import_and_bake(path, args.atoms_log2, args.workers)?;
    timing_rows(report, &case, &t, args.workers);
    match kind {
        Kind::Mesh(m) => mesh_rows(report, &case, &t, m),
        Kind::Points(n) => points_rows(report, &case, &t, n),
    }
    let Timed { atlas, .. } = t;
    if args.render {
        render_rows(report, opts, args, &case, atlas, kind)?;
    }
    Ok(())
}

/// Runs the L bench: for the mesh and the point file, a timed import, a timed bake with the
/// `Monitor` running, oracle checks against the recipe and (with `render`) three strip views.
///
/// Provenance: baked prims carry no source id, so each geometry prim is decoded to the input
/// id from its position in the recipe grid (cell and diagonal side for triangles, cell for
/// points), and every input id must be hit; the total baked area must equal the independently
/// summed input area for the mesh.
///
/// # Errors
/// Import, bake, device or file errors; a failed check is a failing row, not an error.
pub fn run(args: &LArgs, opts: &SuiteOptions) -> Result<SuiteReport, EngineError> {
    let (m, n) = (
        count(args.triangles_m, "triangles")?,
        count(args.points_m, "points")?,
    );
    let (mesh, points) = ensure_files(&opts.out_dir, m, n)?;
    let mut report = SuiteReport::new("bench-l");
    report.notes.push(format!(
        "CPU gate: this process's user+kernel CPU time over bake wall time (sysinfo) against half the workers used; the system-wide per-CPU count is informational and includes other programs; under an affinity restriction only allowed_cpus() CPUs are available. {m} triangles / {n} points, P={}, workers={} (0 = all {} logical CPUs), default bake options \
         (max_prims {}); no source id exists on baked prims, so coverage is decoded from prim \
         positions against the recipe grid; CPU utilisation is sampled every 20 ms with sysinfo",
        args.atoms_log2,
        args.workers,
        pck_engine::os::allowed_cpus(),
        BakeOptions::default().max_prims
    ));
    run_case(&mut report, opts, args, &mesh, Kind::Mesh(m))?;
    run_case(&mut report, opts, args, &points, Kind::Points(n))?;
    Ok(report)
}
