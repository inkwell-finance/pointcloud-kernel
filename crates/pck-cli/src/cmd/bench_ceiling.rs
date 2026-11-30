//! `pck bench ceiling`: the independent ceilings of workload R (raw atomic and direct kernel `C`)
//! against the product's `T_j` and `T_v`.

use pck_bench::ceiling::{self, CeilingArgs};

use crate::cmd::common::{finish, Common};
use crate::error::CliResult;

/// Arguments of `pck bench ceiling`.
#[derive(Clone, Debug, clap::Args)]
pub struct Args {
    /// Points per atom exponent `q` of workload R.
    #[arg(long, default_value_t = 22)]
    pub q: u32,
    /// Frame of the 240-frame R cycle whose work the ceilings use.
    #[arg(long, default_value_t = 60)]
    pub frame: u32,
    /// Timed runs per kernel choice.
    #[arg(long, default_value_t = 3)]
    pub repeats: u32,
    /// Prior same-device same-workload ceiling in samples per second (enters `C`).
    #[arg(long)]
    pub prior_ceiling: Option<f64>,
    #[command(flatten)]
    pub common: Common,
}

/// Runs `pck bench ceiling`.
pub fn run(args: Args) -> CliResult {
    let ceiling_args = CeilingArgs {
        q: args.q,
        frame: args.frame,
        repeats: args.repeats,
        prior_ceiling: args.prior_ceiling,
    };
    let report = ceiling::run(&ceiling_args, &args.common.suite_options())?;
    finish(&report, &args.common.out)
}
