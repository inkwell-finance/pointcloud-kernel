//! `pck bench l` and `pck bench memory`: workload L import/bake/stream measurements and the
//! device-memory budget bench.

use clap::Args as ClapArgs;
use pck_bench::bench::l::{self, LArgs};
use pck_bench::bench::memory::{self, MemoryArgs as EngineMemoryArgs};

use crate::cmd::common::{finish, Common};
use crate::error::{CliError, CliResult};

/// Arguments of `pck bench l`.
#[derive(Clone, Debug, ClapArgs)]
pub struct Args {
    /// Triangles of the L mesh, in millions.
    #[arg(long, default_value_t = 2.0)]
    pub triangles_m: f64,
    /// Points of the L point file, in millions.
    #[arg(long, default_value_t = 10.0)]
    pub points_m: f64,
    /// Bake worker threads; 0 = all logical cores.
    #[arg(long, default_value_t = 0)]
    pub workers: usize,
    /// `P`: the atlases have `2^P` leaf atoms.
    #[arg(long, default_value_t = 14)]
    pub atoms_log2: u32,
    /// Skip the strip renders.
    #[arg(long)]
    pub no_render: bool,
    /// Measure the cold-process bake speedup (three runs with 1 worker, three with all).
    #[arg(long)]
    pub speedup: bool,
    /// Internal: print one JSON line with import and bake seconds and nothing else.
    #[arg(long, hide = true)]
    pub child: bool,
    /// Flags shared by every measuring command.
    #[command(flatten)]
    pub common: Common,
}

/// Arguments of `pck bench memory`.
#[derive(Clone, Debug, ClapArgs)]
pub struct MemoryArgs {
    /// Device memory budget in GiB.
    #[arg(long)]
    pub budget_gib: f64,
    /// Triangles of the L mesh, in millions.
    #[arg(long, default_value_t = 10.0)]
    pub triangles_m: f64,
    /// Points of the L point file, in millions.
    #[arg(long, default_value_t = 50.0)]
    pub points_m: f64,
    /// Flags shared by every measuring command.
    #[command(flatten)]
    pub common: Common,
}

/// Runs `pck bench l`.
pub fn run(args: Args) -> CliResult {
    let opts = args.common.suite_options();
    let largs = LArgs {
        triangles_m: args.triangles_m,
        points_m: args.points_m,
        workers: args.workers,
        atoms_log2: args.atoms_log2,
        render: !args.no_render,
        child: args.child,
    };
    if args.child {
        let times = l::run_child(&largs, &opts)?;
        println!("{}", times.to_json_line());
        return Ok(());
    }
    let report = if args.speedup {
        let exe = std::env::current_exe()
            .map_err(|e| CliError::Usage(format!("cannot locate this executable: {e}")))?;
        l::run_speedup(&largs, &opts, &exe)?
    } else {
        l::run(&largs, &opts)?
    };
    finish(&report, &args.common.out)
}

/// Runs `pck bench memory`.
pub fn run_memory(args: MemoryArgs) -> CliResult {
    let opts = args.common.suite_options();
    let report = memory::run(
        &EngineMemoryArgs {
            budget_gib: args.budget_gib,
            triangles_m: args.triangles_m,
            points_m: args.points_m,
        },
        &opts,
    )?;
    finish(&report, &args.common.out)
}
