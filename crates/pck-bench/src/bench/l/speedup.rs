//! Cold-process speedup measurement of the L bench: child mode and the launcher.

use std::path::Path;
use std::process::Command;

use super::{count, ensure_files, import_and_bake, millions, LArgs};
use pck_engine::error::EngineError;
use pck_verify::suite::{Compare, Row, SuiteOptions, SuiteReport};

/// Cold processes launched per worker setting.
const RUNS: usize = 3;

/// Import and bake seconds of both files, one cold process.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChildTimes {
    /// Mesh import seconds.
    pub mesh_import_s: f64,
    /// Mesh bake seconds.
    pub mesh_bake_s: f64,
    /// Point file import seconds.
    pub points_import_s: f64,
    /// Point file bake seconds.
    pub points_bake_s: f64,
}

impl ChildTimes {
    /// The one JSON line a child prints.
    pub fn to_json_line(&self) -> String {
        serde_json::json!({
            "mesh_import_s": self.mesh_import_s,
            "mesh_bake_s": self.mesh_bake_s,
            "points_import_s": self.points_import_s,
            "points_bake_s": self.points_bake_s,
        })
        .to_string()
    }

    fn from_output(stdout: &str) -> Option<Self> {
        let line = stdout.lines().rev().find(|l| !l.trim().is_empty())?;
        let v: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
        let f = |k: &str| v.get(k).and_then(serde_json::Value::as_f64);
        Some(Self {
            mesh_import_s: f("mesh_import_s")?,
            mesh_bake_s: f("mesh_bake_s")?,
            points_import_s: f("points_import_s")?,
            points_bake_s: f("points_bake_s")?,
        })
    }
}

/// Child mode: imports and bakes both files once and returns the timings.
///
/// # Errors
/// Import, bake or file errors.
pub fn run_child(args: &LArgs, opts: &SuiteOptions) -> Result<ChildTimes, EngineError> {
    let (m, n) = (
        count(args.triangles_m, "triangles")?,
        count(args.points_m, "points")?,
    );
    let (mesh, points) = ensure_files(&opts.out_dir, m, n)?;
    let a = import_and_bake(&mesh, args.atoms_log2, args.workers)?;
    let (mesh_import_s, mesh_bake_s) = (a.import_s, a.bake_s);
    drop(a);
    let b = import_and_bake(&points, args.atoms_log2, args.workers)?;
    Ok(ChildTimes {
        mesh_import_s,
        mesh_bake_s,
        points_import_s: b.import_s,
        points_bake_s: b.bake_s,
    })
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s.get(s.len() / 2).copied().unwrap_or(f64::NAN)
}

fn launch(
    exe: &Path,
    args: &LArgs,
    opts: &SuiteOptions,
    workers: usize,
) -> Result<ChildTimes, EngineError> {
    let out = Command::new(exe)
        .args(["bench", "l", "--child", "--triangles-m"])
        .arg(args.triangles_m.to_string())
        .arg("--points-m")
        .arg(args.points_m.to_string())
        .arg("--workers")
        .arg(workers.to_string())
        .arg("--atoms-log2")
        .arg(args.atoms_log2.to_string())
        .arg("--out")
        .arg(&opts.out_dir)
        .output()
        .map_err(|e| EngineError::Job(format!("cannot launch {}: {e}", exe.display())))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    if !out.status.success() {
        return Err(EngineError::Job(format!(
            "child exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    ChildTimes::from_output(&stdout)
        .ok_or_else(|| EngineError::Job(format!("child printed no timing line: {stdout}")))
}

/// Cold-process speedup: launches `exe` three times with `--workers 1` and three times with
/// all allowed CPUs, each a fresh `bench l --child` process, and reports the median bake seconds
/// per file, the speedup (>= 3) and the import seconds separately.
///
/// # Errors
/// File errors, or [`EngineError::Job`] when a child fails or prints no timing line.
pub fn run_speedup(
    args: &LArgs,
    opts: &SuiteOptions,
    exe: &Path,
) -> Result<SuiteReport, EngineError> {
    let (m, n) = (
        count(args.triangles_m, "triangles")?,
        count(args.points_m, "points")?,
    );
    ensure_files(&opts.out_dir, m, n)?;
    let mut report = SuiteReport::new("bench-l-speedup");
    let mut runs: [Vec<ChildTimes>; 2] = [Vec::new(), Vec::new()];
    for (slot, workers) in [(0, 1usize), (1, pck_engine::os::allowed_cpus())] {
        for _ in 0..RUNS {
            runs[slot].push(launch(exe, args, opts, workers)?);
        }
    }
    let pick =
        |slot: usize, f: fn(&ChildTimes) -> f64| -> Vec<f64> { runs[slot].iter().map(f).collect() };
    type Pick = fn(&ChildTimes) -> f64;
    let files: [(String, Pick, Pick); 2] = [
        (
            format!("L-mesh {}", millions(args.triangles_m)),
            |t| t.mesh_bake_s,
            |t| t.mesh_import_s,
        ),
        (
            format!("L-points {}", millions(args.points_m)),
            |t| t.points_bake_s,
            |t| t.points_import_s,
        ),
    ];
    for (case, bake, import) in files {
        let (one, all) = (pick(0, bake), pick(1, bake));
        let (b1, ba) = (median(&one), median(&all));
        report.push(Row::info(&case, "median bake seconds, 1 worker", b1));
        report.push(Row::info(&case, "median bake seconds, all workers", ba));
        report.push(Row::new(
            &case,
            "bake speedup, all workers vs 1 worker",
            b1 / ba,
            3.0,
            Compare::AtLeast,
        ));
        report.push(Row::info(
            &case,
            "median import seconds, 1 worker run",
            median(&pick(0, import)),
        ));
        report.push(Row::info(
            &case,
            "median import seconds, all workers run",
            median(&pick(1, import)),
        ));
        report.notes.push(format!(
            "{case}: bake seconds 1 worker {one:?}, all workers {all:?}"
        ));
    }
    let host = sysinfo::System::new_with_specifics(
        sysinfo::RefreshKind::nothing().with_cpu(sysinfo::CpuRefreshKind::nothing()),
    )
    .cpus()
    .len();
    report.push(Row::info(
        "L speedup",
        "bake worker threads, all-workers runs (explicit --workers)",
        pck_engine::os::allowed_cpus() as f64,
    ));
    report.push(Row::info(
        "L speedup",
        "logical CPUs of the host (sysinfo)",
        host as f64,
    ));
    report.push(Row::info(
        "L speedup",
        "logical CPUs in process affinity mask",
        pck_engine::os::allowed_cpus() as f64,
    ));
    report.notes.push(format!(
        "{RUNS} cold processes per setting; OS file cache is not flushed; the all-workers runs \
         pass --workers = os::allowed_cpus(); under an affinity restriction the speedup is 1 \
         worker against allowed_cpus() workers and is not an all-cores result"
    ));
    Ok(report)
}
