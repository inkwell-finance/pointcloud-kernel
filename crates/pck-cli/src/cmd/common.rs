//! Flags and report handling shared by every measuring command (`verify`, `bench`).

use std::path::{Path, PathBuf};

use pck_engine::gpu::ContextOptions;
use pck_engine::os::ProcessPriority;
use pck_verify::suite::{SuiteOptions, SuiteReport};

use crate::error::{CliError, CliResult};

/// Flags shared by every measuring command.
#[derive(Clone, Debug, clap::Args)]
pub struct Common {
    /// Directory for generated assets, images and JSON reports.
    #[arg(long, default_value = "pck-out")]
    pub out: PathBuf,
    /// Output width in pixels.
    #[arg(long, default_value_t = 1920)]
    pub width: u32,
    /// Output height in pixels.
    #[arg(long, default_value_t = 1080)]
    pub height: u32,
    /// Run the portable path: do not use 64-bit shader atomics even when available.
    #[arg(long)]
    pub no_int64: bool,
    /// Device memory budget in GiB; allocations beyond it fail with a typed error.
    #[arg(long)]
    pub memory_budget_gib: Option<f64>,
    /// Reduced case list (documented per command).
    #[arg(long)]
    pub quick: bool,
    /// Input seed of seeded cases.
    #[arg(long, default_value_t = 17)]
    pub seed: u32,
    /// Holdout seed for `verify m`: repeats every pair with the target under a seed-derived
    /// rigid transform and non-unit scale (full run only).
    #[arg(long)]
    pub holdout_seed: Option<u32>,
    /// Do not write images.
    #[arg(long)]
    pub no_images: bool,
    /// Priority class of this process while it renders and measures.
    #[arg(long, value_enum, default_value_t = Priority::High)]
    pub priority: Priority,
}

/// Process priority class selectable on the command line.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Priority {
    /// Leave the priority class the process was started with untouched.
    Normal,
    /// Raise the process class to high (default; the paced frame thread additionally raises
    /// itself within the class regardless of this flag): scheduling noise from other
    /// desktop applications otherwise dominates frame intervals of a few milliseconds.
    High,
}

/// Applies `priority` to this process and prints what happened; a refusal is reported, not fatal.
pub fn apply_priority(priority: Priority) {
    let wanted = match priority {
        Priority::Normal => {
            eprintln!("process priority: inherited (unchanged)");
            return;
        }
        Priority::High => ProcessPriority::High,
    };
    match pck_engine::os::set_process_priority(wanted) {
        // On stderr: some commands print machine-readable lines on stdout.
        Ok(()) => eprintln!("process priority: {}", wanted.name()),
        Err(e) => eprintln!("process priority: unchanged ({e})"),
    }
}

impl Common {
    /// Device options selected by the flags.
    pub fn context(&self) -> ContextOptions {
        ContextOptions {
            force_no_int64: self.no_int64,
            memory_budget_bytes: self
                .memory_budget_gib
                .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64),
            ..ContextOptions::default()
        }
    }

    /// Suite options selected by the flags; also applies the process priority.
    pub fn suite_options(&self) -> SuiteOptions {
        apply_priority(self.priority);
        SuiteOptions {
            out_dir: self.out.clone(),
            width: self.width,
            height: self.height,
            context: self.context(),
            quick: self.quick,
            seed: self.seed,
            write_images: !self.no_images,
            holdout_seed: self.holdout_seed,
        }
    }
}

/// Prints `report` as text, writes `<out>/<name>.json` and fails when a row misses its threshold.
pub fn finish(report: &SuiteReport, out: &Path) -> CliResult {
    print!("{}", report.to_text());
    write_text(
        &out.join(format!("{}.json", report.name)),
        &report.to_json(),
    )?;
    match report.failures().len() {
        0 => Ok(()),
        n => Err(CliError::ChecksFailed(n)),
    }
}

/// Writes `text` to `path`, creating parent directories.
pub fn write_text(path: &Path, text: &str) -> CliResult {
    let file_error = |source| CliError::File {
        path: path.display().to_string(),
        source,
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(file_error)?;
    }
    std::fs::write(path, text).map_err(file_error)
}
