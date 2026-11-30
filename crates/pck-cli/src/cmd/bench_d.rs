//! `pck bench-d` and `pck bench-overflow`: workload D(K) timing with its validity, selection
//! and independence checks, and the work-item overflow probe on workload R.

use pck_bench::bench::d::{self, DArgs};
use pck_bench::bench::overflow::{self, OverflowArgs as EngineOverflow};
use pck_bench::bench::timing::TimingOptions;
use pck_engine::scene::ExecDesc;

use crate::cmd::common::{finish, Common};
use crate::error::{CliError, CliResult};

/// Execution backend of the timed runs.
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum Exec {
    /// Pick the faster of `jit` and `vm` on a short warm-up run.
    Auto,
    /// Specialized shader programs.
    Jit,
    /// Bytecode interpreter on the GPU.
    Vm,
}

impl Exec {
    /// `None` asks the benchmark to choose.
    fn desc(self) -> Option<ExecDesc> {
        match self {
            Exec::Auto => None,
            Exec::Jit => Some(ExecDesc::Jit),
            Exec::Vm => Some(ExecDesc::Vm),
        }
    }
}

/// Parses `--level`: `auto` or an integer.
fn parse_level(text: &str) -> Result<Option<u32>, CliError> {
    if text.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    text.parse::<u32>().map(Some).map_err(|_| {
        CliError::Usage(format!(
            "--level `{text}` is neither `auto` nor a level number"
        ))
    })
}

/// Arguments of `pck bench-d`.
#[derive(Clone, Debug, clap::Args)]
pub struct Args {
    /// Number of objects K.
    #[arg(long)]
    pub k: u32,
    /// Execution backend (`auto` compares jit and vm on a warm-up and freezes the faster).
    #[arg(long, value_enum, default_value = "auto")]
    pub exec: Exec,
    /// Hierarchy level `0..=9`, or `auto` to choose by the recipe's constraints and frame time.
    #[arg(long, default_value = "auto")]
    pub level: String,
    /// Minimum frames per run.
    #[arg(long)]
    pub frames: Option<u32>,
    /// Minimum wall seconds per run.
    #[arg(long)]
    pub seconds: Option<f64>,
    /// Timed runs.
    #[arg(long)]
    pub runs: Option<u32>,
    /// Warm-up frames.
    #[arg(long)]
    pub warmup: Option<u32>,
    /// Frame cadence of the gated runs: absent = the scene's `render.max_fps` (shipping
    /// default 250), 0 = unlimited.
    #[arg(long)]
    pub max_fps: Option<f32>,
    #[command(flatten)]
    pub common: Common,
}

/// Runs the D(K) benchmark.
pub fn run(args: Args) -> CliResult {
    let opts = args.common.suite_options();
    let base = TimingOptions::default();
    let d_args = DArgs {
        k: args.k,
        exec: args.exec.desc(),
        level: parse_level(&args.level)?,
        timing: TimingOptions {
            min_frames: args.frames.unwrap_or(base.min_frames),
            min_seconds: args.seconds.unwrap_or(base.min_seconds),
            runs: args.runs.unwrap_or(base.runs),
            warmup_frames: args.warmup.unwrap_or(base.warmup_frames),
            max_fps: args.max_fps,
            ..base
        },
    };
    let report = d::run(&d_args, &opts)?;
    finish(&report, &args.common.out)
}

/// Arguments of `pck bench-overflow`.
#[derive(Clone, Debug, clap::Args)]
pub struct OverflowArgs {
    /// Frames of each phase (one 240-frame cycle by default).
    #[arg(long, default_value_t = 240)]
    pub frames: u32,
    /// The forced work-item capacity is the measured demand divided by this.
    #[arg(long, default_value_t = 8)]
    pub divisor: u32,
    #[command(flatten)]
    pub common: Common,
}

/// Runs the work-item overflow probe.
pub fn run_overflow(args: OverflowArgs) -> CliResult {
    let opts = args.common.suite_options();
    let report = overflow::run(
        &EngineOverflow {
            frames: args.frames,
            divisor: args.divisor,
        },
        &opts,
    )?;
    finish(&report, &args.common.out)
}
