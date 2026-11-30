//! `pck verify`: runs the acceptance measurement suites and fails when a row misses its threshold.

use pck_verify::suite::{self, SuiteOptions, SuiteReport};

use crate::cmd::common::{finish, write_text, Common};
use crate::error::CliResult;

/// The suites `pck verify` can run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum What {
    /// Workload V fidelity, occluder and motion tests.
    V,
    /// sRGB output patches and the 50:50 linear mix.
    Patches,
    /// Progressive convergence against the triangle reference.
    Convergence,
    /// Morph optimality, intermediate and chain tests.
    M,
    /// Gate G5 checks.
    G5,
    /// Ablations of the design.
    Ablation,
    /// Every suite above, in this order.
    All,
}

/// Arguments of `pck verify`.
#[derive(Clone, Debug, clap::Args)]
pub struct Args {
    /// Which suite to run.
    #[arg(value_enum)]
    pub what: What,
    /// Settings file written by `pck bench d --k 64` (`<out>/d64_settings.json`), used by the
    /// `g5` suite (and by `all`). Run the bench first, then
    /// `pck verify g5 --settings <out>/d64_settings.json`.
    #[arg(long)]
    pub settings: Option<std::path::PathBuf>,
    /// Flags shared by every measuring command.
    #[command(flatten)]
    pub common: Common,
}

fn run_one(
    what: What,
    opts: &SuiteOptions,
    settings: Option<&std::path::Path>,
) -> Result<SuiteReport, pck_engine::EngineError> {
    match what {
        What::V => suite::v::run(opts),
        What::Patches => suite::patches::run(opts),
        What::Convergence => suite::convergence::run(opts),
        What::M => suite::m::run(opts),
        What::G5 => suite::g5::run_with(opts, settings),
        What::Ablation => suite::ablation::run(opts),
        What::All => Err(pck_engine::EngineError::Config(
            "`all` is expanded into the individual suites before running".into(),
        )),
    }
}

/// Runs the chosen suite (or all of them), prints each report, writes its JSON and fails when
/// any row misses its threshold.
pub fn run(args: Args) -> CliResult {
    if args.settings.is_some() && !matches!(args.what, What::G5 | What::All) {
        return Err(crate::error::CliError::Usage(
            "--settings is only used by the g5 suite (and `all`)".into(),
        ));
    }
    let opts = args.common.suite_options();
    let settings = args.settings.as_deref();
    if args.what != What::All {
        let report = run_one(args.what, &opts, settings)?;
        return finish(&report, &args.common.out);
    }
    let mut merged = SuiteReport::new("verify");
    for what in [
        What::V,
        What::Patches,
        What::Convergence,
        What::M,
        What::G5,
        What::Ablation,
    ] {
        let report = run_one(what, &opts, settings)?;
        print!("{}", report.to_text());
        write_text(
            &args.common.out.join(format!("{}.json", report.name)),
            &report.to_json(),
        )?;
        merged.merge(report);
    }
    finish(&merged, &args.common.out)
}
