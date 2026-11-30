# Reproducing the results

## Prerequisites

- The Rust toolchain pinned in `rust-toolchain.toml` (installed automatically by `rustup`).
- A Vulkan or DX12 GPU. The fast path needs 64-bit shader atomics. Without them, or to force the
  portable path on purpose, pass `--no-int64` to any `pck verify` / `pck bench` command.
- Python 3 (standard library only) for the evidence and fixture scripts.
- For timing steps: a machine with as little else running as possible (see below).

## Gate commands (in the rubric's order)

```
cargo build --release --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

On Windows PowerShell set the variable first: `$env:RUSTDOCFLAGS = "-D warnings"`.

## Evidence run

```
python tools/run_evidence.py --out evidence
python tools/make_benchmarks_md.py --evidence evidence --out docs/BENCHMARKS.md
```

- `python tools/run_evidence.py --list` prints every step with its exact command.
- `--only a,b` runs just those steps; `--skip a,b` leaves steps out; `--pck <path>` selects the
  executable (default `target/release/pck.exe`, else `target/release/pck`).
- `--quick` is a smoke run (short timing flags and each command's `--quick`); its numbers are not
  acceptance evidence.
- Steps run sequentially and write `evidence/<step>/log.txt` and the step's `<report name>.json`.
  `evidence/environment.json` records hardware, driver, binary hash and git state;
  `evidence/summary.json` records command, exit code, seconds, report files and failing rows per step.
- A failing row is recorded and does not stop later steps. The script exits non-zero only when a
  step fails to run.

### How long each step takes

Measured by the run: see `summary.json` and `evidence/RUNLOG.md` (field `seconds` per step); durations are run-log data, not claims. The bake speedup of `bench-l-speedup` is reported without a core count: bake worker threads and host CPUs are separate rows, and a speedup under a CPU affinity restriction is not an all-cores result.

### Steps that need a quiet GPU

All `bench-*` steps (`bench-ceiling`, `bench-r-*`, `bench-sweep`, `bench-d-*`, `bench-overflow`,
`bench-l-*`, `bench-memory-*`) measure time or device memory: run them with as little else as
possible using the GPU and the CPU cores, and record what else ran. The benchmarks cannot prove that
the GPU was idle: they record, never exclude, other-process load (see "Disturbed runs" below), and a
run that is not flagged is not a claim of an idle GPU. `verify-g5` and the time-based ablations
(the GPU frame-time cells of `verify-ablation-*`) are also timing-sensitive; the image, transport,
budget and identity checks of `verify-*` do not depend on frame time. `verify-g5` consumes the
level and backend that `bench-d-64` selected: `pck bench d --k 64 --out X` first, then
`pck verify g5 --settings X/d64_settings.json`.

### Where images and traces land

Each step writes images, traces and generated assets under `evidence/<step>/` (the step's
`--out`); the report JSON lists them in its `artifacts` array. Pass `--no-images` to a command to
skip image output.

## Fixture packs

```
python tools/gen_fixtures.py
python tools/gen_f_pack.py --out assets/f_pack
python tools/gen_f_pack.py --holdout-seed <seed> --out assets/f_pack_holdout_<seed>
```

`--holdout-seed` generates a held-out variant of the F pack with a different seed.

## Conditions that change timing results

- **Other GPU clients.** Frame intervals of a few milliseconds are sensitive to anything else using the GPU: a browser, a terminal emulator with GPU text rendering, screen capture or hardware-monitoring tools that poll the GPU. Close them for timing runs, or record their load (`Get-Counter '\GPU Engine(*engtype_3D)\Utilization Percentage'` on Windows, `nvidia-smi`) next to the results. Periodic disturbances from desktop applications show up as bursts of slow frames.
- **Process priority.** The command line raises its process to the High priority class by default. `--priority` sets the process class only (`--priority normal` leaves the inherited class untouched); the paced frame thread raises its own thread priority on its first paced frame, independently of that option. A deprioritised process on a busy desktop shows a much larger jitter ratio J than the default configuration, so completion-interval results of a deprioritised process do not describe the product. The measured values of a run are in its run log (`evidence/RUNLOG.md`), not in any claim.
- **Frame cadence.** Real-time loops start frames on a 4 ms grid by default (`render.max_fps = 250`; `--max-fps 0` free-runs). The cadence moves to the next slower multiple when 16 of the last 24 frames were late (`pace::LATE_FRAMES`) and back after a 240-frame window with at least 95 percent calm frames, the number of windows required doubling up to 8. Which multiple a workload settles on is a result of the run, not a constant. Every benchmark prints its free-running numbers in an `UNPACED (information)` block next to the gated, paced ones. GPU frame time is measured inside frames, but it is not independent of load or cadence: a lightly loaded card lowers its clock, so the same workload can show different GPU frame times on different cadences.
- **Allocator and background threads.** The `pck` binary uses mimalloc for per-thread allocation heaps. Background jobs run in one pool of `allowed CPUs - 2` threads at the lowest thread priority, where the allowed CPUs are the process affinity mask. Library users who embed `pck-engine` get the pool and the thread priorities, not the allocator.
- **Timing protocol.** Per command the order is fixed: the unpaced information block, then exactly 240 warm-up frames, then the gated runs with no idle gap (an information row reports the idle time before the warm-up). Gated rows use the worst run. The N sweep uses the worst run's p50 per N and never re-measures a point. A stabilising warm-up (continue until the GPU frame-time medians agree and the clock is high) exists only behind a non-default option; its results are exploratory and not acceptance evidence.
- **Ceilings.** `bench-ceiling` sweeps both reference kernels (atomic-only and direct) over workgroup sizes 64/128/256 and 1/4/8 lanes. Following the rubric, the matched ceiling C is the largest of: the best eligible validated direct-kernel throughput (`C_direct`, also reported by itself), the production JIT throughput, and a prior same-device ceiling passed with `--prior-ceiling` (the evidence run passes the independent reviewer's round-1 figure, recorded in the report).
- **Disturbed runs.** One disturbance monitor per command records, per run, the graphics clock and performance state at start and end, the GPU load of other processes (mean and maximum, sampled once per second) and the process priority class. A run is flagged disturbed by a fixed rule (other processes above 10% mean GPU load, or a start clock below half of the end clock, or a warm-up that hit its time limit). Flagged runs are never dropped or repeated, and 'not flagged' is not a claim of an idle GPU.
- **Test profile.** `cargo test` builds the workspace optimised (`[profile.dev] opt-level = 3`) because the tests bake and solve real workloads; the full suite is long-running and needs a hardware GPU.

## Shipped evidence

`evidence/` holds the JSON and text reports (per-step reports, raw frame times, `environment.json`, `summary.json`) of the run `docs/BENCHMARKS.md` was generated from; images and exported files of that run (about 6 GB) are not shipped and are regenerated by `tools/run_evidence.py`. `python tools/make_benchmarks_md.py --evidence evidence --out docs/BENCHMARKS.md` reproduces the document from the shipped reports. A partial rerun (`--only`, `--skip`) replaces only the records of the steps it runs.

`docs/BENCHMARKS.md` states only claims: every row is classified by `tools/make_benchmarks_md.py` as deterministic (printed with its value; a re-run must reproduce it exactly) or time-dependent (printed with its threshold and `meets threshold` / `DOES NOT MEET threshold`, never with a measured value; information rows are not printed). The measured values of the run, which vary with the scheduler and the device clock state by more than any reproduction tolerance, are written next to the JSON to `evidence/RUNLOG.md` (`--runlog <path>` selects another path) under the header "Measurements of one run on one machine. Not claims." A new metric without a classification rule stops the generator.
