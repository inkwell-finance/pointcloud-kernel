//! `pck convert`: import a 3D file and export it in the format of the output extension.

use std::path::PathBuf;

use pck_engine::core::traits::ImportOptions;
use pck_engine::io::Registry;
use pck_engine::EngineError;

use crate::error::CliResult;

/// Arguments of `pck convert`.
#[derive(Clone, Debug, clap::Args)]
pub struct Args {
    /// Input 3D file or `proc:` spec.
    pub input: String,
    /// Output file; its extension selects the exporter (ply, xyz, las, obj, glb).
    pub output: PathBuf,
}

/// Runs `pck convert`.
pub fn run(args: Args) -> CliResult {
    let registry = Registry::with_defaults();
    let asset = registry
        .import_uri(&args.input, &ImportOptions::default())
        .map_err(EngineError::from)?;
    registry
        .export(&asset, &args.output)
        .map_err(EngineError::from)?;
    println!("wrote {}", args.output.display());
    Ok(())
}
