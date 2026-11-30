//! `pck`: view, render, convert, inspect, verify and benchmark point-cloud kernel scenes.

mod cmd;
mod error;
mod png;
mod view;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

use crate::error::CliResult;

/// The process allocator. Import, bake and transport jobs allocate gigabytes on worker threads
/// while the frame thread encodes frames; with the operating system's process heap those
/// allocations contend on shared locks and stall frames. mimalloc keeps per-thread heaps.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// The `pck` command line.
#[derive(Parser)]
#[command(name = "pck", version, about = "GPU point-cloud kernel command line")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// Top-level subcommands.
#[derive(Subcommand)]
enum Command {
    /// Print what a 3D file (or `proc:` spec) contains; optionally bake it.
    Info(cmd::info::Args),
    /// Convert a 3D file to another format chosen by the output extension.
    Convert(cmd::convert::Args),
    /// Render a scene or 3D file to PNG through the engine.
    Render(cmd::render::Args),
    /// Open a window presenting the engine output.
    View(cmd::view::Args),
    /// Run the acceptance verification suite.
    Verify(cmd::verify::Args),
    /// Run a benchmark.
    Bench {
        #[command(subcommand)]
        which: Bench,
    },
}

/// Benchmark subcommands.
#[derive(Subcommand)]
enum Bench {
    /// Workload R: interactive rendering throughput.
    R(cmd::bench_r::Args),
    /// Workload R: logical point count sweep.
    Sweep(cmd::bench_r::SweepArgs),
    /// Workload D: scripted dynamics.
    D(cmd::bench_d::Args),
    /// Workload D: sample budget overflow behaviour.
    Overflow(cmd::bench_d::OverflowArgs),
    /// Workload L: large scene loading.
    L(cmd::bench_l::Args),
    /// Workload L: device memory accounting.
    Memory(cmd::bench_l::MemoryArgs),
    /// Hardware throughput ceiling.
    Ceiling(cmd::bench_ceiling::Args),
}

fn dispatch(cli: Cli) -> CliResult {
    match cli.command {
        Command::Info(a) => cmd::info::run(a),
        Command::Convert(a) => cmd::convert::run(a),
        Command::Render(a) => cmd::render::run(a),
        Command::View(a) => cmd::view::run(a),
        Command::Verify(a) => cmd::verify::run(a),
        Command::Bench { which } => match which {
            Bench::R(a) => cmd::bench_r::run(a),
            Bench::Sweep(a) => cmd::bench_r::run_sweep(a),
            Bench::D(a) => cmd::bench_d::run(a),
            Bench::Overflow(a) => cmd::bench_d::run_overflow(a),
            Bench::L(a) => cmd::bench_l::run(a),
            Bench::Memory(a) => cmd::bench_l::run_memory(a),
            Bench::Ceiling(a) => cmd::bench_ceiling::run(a),
        },
    }
}

fn main() -> ExitCode {
    match dispatch(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
