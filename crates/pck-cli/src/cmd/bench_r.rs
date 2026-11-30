//! `pck bench-r` and `pck bench-sweep`: workload R timing with its validity checks, and the N
//! sweep. Logical points, resident prims and samples are reported as separate numbers.

use pck_bench::bench::r::{self, RArgs};
use pck_bench::bench::sweep::{self, SweepArgs as EngineSweep};
use pck_bench::bench::timing::TimingOptions;
use pck_engine::scene::ExecDesc;

use crate::cmd::common::{finish, Common};
use crate::error::CliResult;

/// Execution backend.
#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum Exec {
    /// Specialized shader programs.
    Jit,
    /// Bytecode interpreter on the GPU.
    Vm,
}

impl Exec {
    fn desc(self) -> ExecDesc {
        match self {
            Exec::Jit => ExecDesc::Jit,
            Exec::Vm => ExecDesc::Vm,
        }
    }
}

/// Timing overrides shared by both commands.
#[derive(Clone, Debug, clap::Args)]
pub struct TimingFlags {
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
    /// Frame cadence in frames per second (absent: the scene's `render.max_fps`; 0: unlimited).
    #[arg(long)]
    pub max_fps: Option<f32>,
}

impl TimingFlags {
    fn apply(&self, base: TimingOptions) -> TimingOptions {
        TimingOptions {
            min_frames: self.frames.unwrap_or(base.min_frames),
            min_seconds: self.seconds.unwrap_or(base.min_seconds),
            runs: self.runs.unwrap_or(base.runs),
            warmup_frames: self.warmup.unwrap_or(base.warmup_frames),
            max_fps: self.max_fps.or(base.max_fps),
            ..base
        }
    }
}

/// Arguments of `pck bench-r`.
#[derive(Clone, Debug, clap::Args)]
pub struct Args {
    /// Execution backend.
    #[arg(long, value_enum, default_value = "jit")]
    pub exec: Exec,
    /// Object `q` (`N = 2^(19 + q)` logical points).
    #[arg(long, default_value_t = 22)]
    pub q: u32,
    #[command(flatten)]
    pub timing: TimingFlags,
    /// Skip the coverage, camera and channel-swap probes.
    #[arg(long)]
    pub no_probes: bool,
    #[command(flatten)]
    pub common: Common,
}

/// Runs the R benchmark.
pub fn run(args: Args) -> CliResult {
    let opts = args.common.suite_options();
    let r_args = RArgs {
        exec: args.exec.desc(),
        q: args.q,
        timing: args.timing.apply(TimingOptions::default()),
        probes: !args.no_probes,
    };
    let report = r::run(&r_args, &opts)?;
    finish(&report, &args.common.out)
}

/// Arguments of `pck bench-sweep`.
#[derive(Clone, Debug, clap::Args)]
pub struct SweepArgs {
    /// Execution backend.
    #[arg(long, value_enum, default_value = "jit")]
    pub exec: Exec,
    /// Values of `q`, comma separated (default `10,11,15,19,22,25,28,31`).
    #[arg(long, value_delimiter = ',')]
    pub qs: Option<Vec<u32>>,
    /// Addresses per address-oracle run.
    #[arg(long, default_value_t = 65_536)]
    pub addresses: usize,
    /// Capture every n-th phase of the 240-frame cycle for the valid-count reduction (1 = all).
    #[arg(long, default_value_t = 1)]
    pub phase_stride: u32,
    #[command(flatten)]
    pub timing: TimingFlags,
    #[command(flatten)]
    pub common: Common,
}

/// Runs the N sweep.
pub fn run_sweep(args: SweepArgs) -> CliResult {
    let opts = args.common.suite_options();
    let defaults = EngineSweep::default();
    let sweep_args = EngineSweep {
        exec: args.exec.desc(),
        qs: args.qs.unwrap_or(defaults.qs),
        timing: args.timing.apply(defaults.timing),
        addresses: args.addresses,
        phase_stride: args.phase_stride,
    };
    let report = sweep::run(&sweep_args, &opts)?;
    finish(&report, &args.common.out)
}
