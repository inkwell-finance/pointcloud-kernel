//! Settings file of workload D: the selected level and backend, keyed by a workload hash.

use serde_json::json;

use crate::d_select::{self as select, Request, Selection};
use crate::suite::SuiteOptions;
use crate::timing::TimingOptions;
use pck_engine::error::EngineError;
use pck_engine::scene::ExecDesc;

/// File name of the selected settings of D(`k`), written next to the benchmark output.
pub fn settings_file_name(k: u32) -> String {
    format!("d{k}_settings.json")
}

/// FNV-1a fingerprint of the D(`k`) workload at `width` x `height`: the scene description at
/// hierarchy level 0 with asset paths reduced to file names (so the output directory does not
/// matter) plus the bytes of the two grid mesh files. Used by `bench d` and `verify g5` alike.
///
/// # Errors
/// Workload construction or file errors.
pub fn workload_fingerprint(
    k: u32,
    width: u32,
    height: u32,
    dir: &std::path::Path,
) -> Result<String, EngineError> {
    let work = crate::workloads::workload_d(dir, k, width, height, 0)?;
    let mut scene = work.scene;
    for a in scene.assets.values_mut() {
        a.path = a.path.take().map(|p| {
            std::path::Path::new(&p)
                .file_name()
                .map_or(p.clone(), |n| n.to_string_lossy().into_owned())
        });
    }
    let mut bytes = scene.to_toml_string()?.into_bytes();
    for f in &work.files {
        bytes.extend(std::fs::read(f).map_err(|source| EngineError::File {
            path: f.display().to_string(),
            source,
        })?);
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    Ok(format!("{h:016x}"))
}

fn workload_hash(
    k: u32,
    opts: &SuiteOptions,
    dir: &std::path::Path,
) -> Result<String, EngineError> {
    workload_fingerprint(k, opts.width, opts.height, dir)
}

fn exec_name(e: ExecDesc) -> &'static str {
    match e {
        ExecDesc::Vm => "vm",
        ExecDesc::Jit => "jit",
        ExecDesc::Auto => "auto",
    }
}

/// Writes the selected level and backend, the timings that decided them and the workload hash.
pub fn write_settings(
    path: &std::path::Path,
    k: u32,
    opts: &SuiteOptions,
    dir: &std::path::Path,
    sel: &Selection,
) -> Result<(), EngineError> {
    let record = json!({
        "k": k, "width": opts.width, "height": opts.height,
        "level": sel.level, "exec": exec_name(sel.exec),
        "workload_hash": workload_hash(k, opts, dir)?,
        "levels": sel.levels.iter().map(|l| json!({"level": l.level})).collect::<Vec<_>>(),
        "backends": sel.execs.iter().map(|e| json!({"exec": exec_name(e.exec)})).collect::<Vec<_>>(),
    });
    let text = serde_json::to_string_pretty(&record)
        .map_err(|e| EngineError::Config(format!("settings: {e}")))?;
    std::fs::write(path, text).map_err(|source| EngineError::File {
        path: path.display().to_string(),
        source,
    })
}

/// Reads a settings file and verifies it was selected for this exact workload.
///
/// # Errors
/// [`EngineError::Config`] for a malformed file or a workload hash mismatch.
pub fn read_settings(
    path: &std::path::Path,
    k: u32,
    opts: &SuiteOptions,
    dir: &std::path::Path,
) -> Result<(u32, ExecDesc), EngineError> {
    let text = std::fs::read_to_string(path).map_err(|source| EngineError::File {
        path: path.display().to_string(),
        source,
    })?;
    let v: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| EngineError::Config(format!("{}: {e}", path.display())))?;
    let bad = || EngineError::Config(format!("{}: malformed settings", path.display()));
    let level = v["level"]
        .as_u64()
        .and_then(|l| u32::try_from(l).ok())
        .ok_or_else(bad)?;
    let exec = match v["exec"].as_str().ok_or_else(bad)? {
        "vm" => ExecDesc::Vm,
        "jit" => ExecDesc::Jit,
        "auto" => ExecDesc::Auto,
        _ => return Err(bad()),
    };
    if v["workload_hash"].as_str() != Some(workload_hash(k, opts, dir)?.as_str()) {
        return Err(EngineError::Config(format!(
            "{}: settings were selected for a different D({k}) workload (hash mismatch)",
            path.display()
        )));
    }
    Ok((level, exec))
}

/// Selects the D(`k`) settings once (the benchmark's untimed selection), writes them to
/// `out_dir/d<k>_settings.json` and returns them.
///
/// # Errors
/// Any engine, device or file error of the selection runs.
pub fn selected_settings(
    k: u32,
    dir: &std::path::Path,
    opts: &SuiteOptions,
) -> Result<(u32, ExecDesc), EngineError> {
    let timing = TimingOptions::default();
    let monitor = crate::disturb::LoadMonitor::start();
    monitor.wait_ready(std::time::Duration::from_secs(5));
    let request = Request {
        k,
        level: None,
        exec: None,
        timing: &timing,
        monitor: &monitor,
        dir,
    };
    let sel = select::select(&request, opts)?;
    write_settings(
        &opts.out_dir.join(settings_file_name(k)),
        k,
        opts,
        dir,
        &sel,
    )?;
    Ok((sel.level, sel.exec))
}
