//! Self-measurement suites: the acceptance probes of `docs/RUBRIC.md` run through the public
//! engine API and reported as numbers against their thresholds.
//!
//! Every suite renders with the production pipeline and compares against an oracle that never
//! reads the product's own output (the CPU triangle rasterizer of [`crate::verify`], the CPU
//! reference sampler of `pck_core::reference`, closed-form equations). A suite never adjusts a
//! shipped default; it reports what the defaults achieve.

pub mod ablation;
pub mod convergence;
pub mod g5;
pub mod image;
pub mod m;
pub mod patches;
pub mod v;

use std::path::PathBuf;

use pck_gpu::ContextOptions;
use serde::Serialize;

/// Options shared by every suite.
#[derive(Clone, Debug)]
pub struct SuiteOptions {
    /// Directory for generated assets and written artifacts (images, JSON); created on demand.
    pub out_dir: PathBuf,
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Device options.
    pub context: ContextOptions,
    /// Reduced case list for tests (documented per suite); the full list is the default.
    pub quick: bool,
    /// Input seed of seeded cases (17 by default; ablations repeat with 29).
    pub seed: u32,
    /// Write the rendered, reference and difference images of every case as PNG files.
    pub write_images: bool,
    /// Holdout seed of the M suite: when set, every pair is repeated with the target under a
    /// seed-derived rigid transform and non-unit scale (full run only).
    pub holdout_seed: Option<u32>,
}

impl SuiteOptions {
    /// Full-size defaults (1920x1080, seed 17, images written) into `out_dir`.
    pub fn new(out_dir: PathBuf) -> Self {
        Self {
            out_dir,
            width: 1920,
            height: 1080,
            context: ContextOptions::default(),
            quick: false,
            seed: 17,
            write_images: true,
            holdout_seed: None,
        }
    }
}

/// How a measured value is compared with its threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Compare {
    /// Passes when `value >= threshold`.
    AtLeast,
    /// Passes when `value <= threshold`.
    AtMost,
    /// Passes when `value == threshold` exactly (counts of mismatches against zero).
    Exactly,
    /// Informational: always passes.
    Info,
}

/// One measured number of one case.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Row {
    /// Case name, for example `V-torus yaw 53`.
    pub case: String,
    /// Metric name, for example `hole fraction h`.
    pub metric: String,
    /// Measured value.
    pub value: f64,
    /// Threshold the value is compared with.
    pub threshold: f64,
    /// Comparison direction.
    pub compare: Compare,
}

impl Row {
    /// A row with every field given.
    pub fn new(case: &str, metric: &str, value: f64, threshold: f64, compare: Compare) -> Self {
        Self {
            case: case.to_owned(),
            metric: metric.to_owned(),
            value,
            threshold,
            compare,
        }
    }

    /// An informational row.
    pub fn info(case: &str, metric: &str, value: f64) -> Self {
        Self::new(case, metric, value, 0.0, Compare::Info)
    }

    /// True when the value satisfies its threshold. A NaN value never passes a comparison.
    pub fn passed(&self) -> bool {
        match self.compare {
            Compare::AtLeast => self.value >= self.threshold,
            Compare::AtMost => self.value <= self.threshold,
            Compare::Exactly => self.value == self.threshold,
            Compare::Info => true,
        }
    }
}

/// The result of one suite.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct SuiteReport {
    /// Suite name.
    pub name: String,
    /// Measured rows in case order.
    pub rows: Vec<Row>,
    /// Files written (images, traces), relative to the output directory where possible.
    pub artifacts: Vec<String>,
    /// Settings and recipe decisions a reader needs to reproduce the numbers.
    pub notes: Vec<String>,
}

impl SuiteReport {
    /// An empty report named `name`.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            ..Self::default()
        }
    }

    /// Appends a row.
    pub fn push(&mut self, row: Row) {
        self.rows.push(row);
    }

    /// True when every row passes.
    pub fn passed(&self) -> bool {
        self.rows.iter().all(Row::passed)
    }

    /// Rows that fail their threshold.
    pub fn failures(&self) -> Vec<&Row> {
        self.rows.iter().filter(|r| !r.passed()).collect()
    }

    /// Appends the rows, artifacts and notes of `other`.
    pub fn merge(&mut self, other: SuiteReport) {
        self.rows.extend(other.rows);
        self.artifacts.extend(other.artifacts);
        self.notes.extend(other.notes);
    }

    /// A fixed-width text table, one line per row, ending with a `PASS`/`FAIL` line.
    pub fn to_text(&self) -> String {
        let mut out = format!("suite {}\n", self.name);
        for r in &self.rows {
            let (op, mark) = match r.compare {
                Compare::AtLeast => (">=", if r.passed() { "ok" } else { "FAIL" }),
                Compare::AtMost => ("<=", if r.passed() { "ok" } else { "FAIL" }),
                Compare::Exactly => ("==", if r.passed() { "ok" } else { "FAIL" }),
                Compare::Info => ("", ""),
            };
            if r.compare == Compare::Info {
                out.push_str(&format!(
                    "  {:<34} {:<34} {:>14.6}\n",
                    r.case, r.metric, r.value
                ));
            } else {
                out.push_str(&format!(
                    "  {:<34} {:<34} {:>14.6} {} {:<12.6} {}\n",
                    r.case, r.metric, r.value, op, r.threshold, mark
                ));
            }
        }
        for n in &self.notes {
            out.push_str(&format!("  note: {n}\n"));
        }
        out.push_str(if self.passed() { "PASS\n" } else { "FAIL\n" });
        out
    }

    /// The report as pretty-printed JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"))
    }
}
