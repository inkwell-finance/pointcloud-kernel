# pointcloud-kernel

A GPU-native point-cloud kernel written in Rust on wgpu. Scenes are imported from ordinary 3D
files (meshes and point clouds), baked into equal-mass atom atlases, morphed by atom
permutations, scripted per object, and rasterized by compute shaders. The `pck` binary views,
renders, converts, inspects, verifies and benchmarks the result.

Try the interactive demo from the repository root:

```sh
cargo run --release -p pck-cli -- view scenes/interactive.toml --priority normal
```

This is a development snapshot. Benchmark and verification commands are provided for
reproduction; this release does not claim final acceptance against the full rubric.

## What "scale" means here

Three different numbers describe the size of a frame. They are never merged, and every tool,
window title and report prints them under separate labels:

| Label | Meaning |
| --- | --- |
| `logical points (addressable)` | Implicit addresses `(object, leaf, j)` that the kernel can evaluate on demand. Per object this is `N = 2^P * 2^q`: `2^P` leaf atoms, each addressing `2^q` points. These points are **never stored**; a point exists only while a sample for it is being computed. |
| `resident prims (stored)` | The geometry primitives actually held in memory (baked atlases on the GPU). This counts stored geometry; scratch buffers, render targets and pools use further memory, which the benchmark reports separately. |
| `samples issued (this frame)` | The samples the frame scheduled. The sample budget `B` is the per-frame cap on this number, independent of the logical count; the number of valid distinct samples is reported separately and can be lower than the issued count. |

A statement such as "a trillion points" therefore always means addressable logical points, not
stored points and not the samples of one frame (`B` is a cap, not a count of samples drawn).

## Crates

```
crates/
  pck-core     contract: asset model, atlas, GPU ABI, hash, reference sampler, script ISA
  pck-io       importers, exporters, procedural generators, format registry
  pck-bake     asset -> atlas baking, surfel estimation, transport (morph correspondence)
  pck-script   script DSL compiler, CPU reference VM, async timeline runtime
  pck-gpu      wgpu kernel: scene buffers, cull/budget, compute raster, resolve, post
  pck-engine   scene files, async asset jobs, object state, Engine facade
  pck-verify   verification harness: workloads, CPU reference oracle, rubric suites, DAG check
  pck-bench    benchmark harness: paced R/D/L/memory benchmarks and throughput ceilings
  pck-cli      binary `pck`
```

Allowed dependency edges (anything else is a defect):

```
pck-io, pck-bake, pck-script, pck-gpu  ->  pck-core
pck-engine  ->  pck-core, pck-io, pck-bake, pck-script, pck-gpu
pck-verify  ->  pck-core, pck-io, pck-bake, pck-script, pck-gpu, pck-engine
pck-bench   ->  pck-core, pck-io, pck-bake, pck-script, pck-gpu, pck-engine, pck-verify
pck-cli     ->  pck-core, pck-engine, pck-verify, pck-bench
```

There are no sideways edges among `pck-io`, `pck-bake`, `pck-script` and `pck-gpu`. Applications
depend on `pck-engine`, which re-exports the others as `pck_engine::{core, io, bake, script, gpu}`.
`view`, `render` and every `bench` command go through the same `Engine::render` path.

## Build and test

Requires the Rust toolchain pinned in `rust-toolchain.toml` and a GPU with a Vulkan or DX12
driver.

```
cargo build --release -p pck-cli
cargo test --workspace
cargo test -p pck-cli
cargo clippy --workspace --all-targets -- -D warnings
```

The binary is `target/release/pck`.

## Command line

Inputs are a file path or a procedural spec such as `proc:torus` (`proc:<name>?key=value&...`).
Supported 3D formats are listed by the importer registry; export formats are PLY, XYZ, LAS, OBJ
and GLB, chosen by the output extension.

```
pck info <path> [--bake] [--atoms-log2 P] [--q Q]      contents of a file; with --bake, atlas leaves, resident prims, area, bytes
pck convert <in> <out>                                  import, then export in the format of <out>'s extension
pck render <input> --out image.png [--width W --height H] [--steps N] [--dt SEC]
           [--sequence DIR --frames N] [--depth-out depth.png] [--stats]
pck view <input> [--width W --height H] [--frames N]    interactive window
pck verify [--settings FILE] [--out DIR] [--quick] [--seed S] [--no-int64] [--memory-budget-gib G]
pck bench r        [common flags]                       workload R: interactive rendering
pck bench sweep    [common flags]                       workload R: logical point count sweep
pck bench d        [common flags]                       workload D: scripted dynamics
pck bench overflow [common flags]                       workload R: work-item capacity overflow
pck bench l        [common flags]                       workload L: large scene loading
pck bench memory   [common flags]                       workload L: device memory accounting
pck bench ceiling  [common flags]                       hardware throughput ceiling
```

`pck verify g5` can use the settings of workload D: run `pck bench d --k 64 --out X` first, then `pck verify g5 --settings X/d64_settings.json`.

Common flags of `verify` and `bench`: `--out DIR --width W --height H --no-int64
--memory-budget-gib G --quick --seed S --no-images`. Each run prints a table of rows (case,
metric, value, threshold), writes a JSON report into the output directory, and exits non-zero
when a row misses its threshold. Run `pck <command> --help` for the flags of a single command.

Real-time loops (the viewer and the benchmarks) start frames on an even grid of `render.max_fps` frames per second (default 250, a 4 ms grid; `--max-fps 0` free-runs). When 16 of the last 24 frames were late (`pace::LATE_FRAMES`) the cadence moves to the next slower multiple of the grid; it moves back after a 240-frame window in which at least 95 percent of the frames were calm, and the number of windows required doubles, up to 8, when a faster multiple has to be abandoned again. The frame thread raises its own thread priority on the first paced frame. `--priority` sets the process priority class only: the default is High, `--priority normal` leaves the inherited class untouched. A busy desktop preempts a free-running process for several frames at a time, so even delivery matters more than peak rate; benchmarks report the free-running numbers next to the paced ones. Priority matters for completion-interval results: a deprioritised process on a busy desktop shows a much larger jitter ratio J than the default configuration, so completion-interval results of a deprioritised process do not describe the product (the measured values of a run are in its run log, `evidence/RUNLOG.md`, which is not a set of claims). Offline image sequences from `pck render` are not paced and wait for background work (imports, bakes, morph transports) after every step, so their output depends only on the scene and the step count.

`pck view` controls: left-drag on empty space orbits, the wheel dollies, Space pauses and resumes
stepping, `1` selects fast mode, `2` high-quality mode, `R` resets the camera, Esc quits.
Keys `3`..`9`, `0` and `F1`..`F12` raise the global script signal `key_<name>` (`key_3`,
`key_f1`; scripts `await` them). A left click on an object picks it (its name appears in the
window title) and raises `click_<object name>`; the runtime has no per-object signal delivery.
Picking is pixel-exact for the sample records of one capture frame: a click runs one extra capture frame of the current state (no simulation step, the camera and frame counter of the last presented frame) and picks the object whose sample is visible at that pixel, or the nearest within 3 pixels (so a torus' hole picks the object behind it). Equal masked depths are broken by object index. The capture has a fixed record capacity: a truncated capture is rejected rather than used, and then the viewer falls back to bounding-sphere picking with a warning. The capture is not the visibility buffer of the displayed frame: facing resolution, accumulation and post-fill pixels need not belong to a single sample. One pick costs one extra capture frame.
Left-dragging a picked object moves it in the camera-facing plane: while the button is down the
dragged position wins over scripts. Rotation and scale scripts keep running and a running position
tween continues from the dropped position; an object whose script *binds* position snaps back on
release. Dropping a 3D file on the window imports it on the background pool and adds it in front
of the camera; import errors are printed, not fatal. `scenes/interactive.toml` is a small scene
that reacts to these signals.

Live reload: when the scene file given to `pck view`, or a `script_file` it references, changes on
disk (modification times are polled once per second), the scripts of the objects whose text
changed are replaced while the viewer runs; each object keeps its transform, morph state and
assets, and its new timeline starts from time 0. A compile error is printed with its file and
line and the old script keeps running. Changes to anything other than script text (assets,
object list, camera, render settings) are reported as "restart to apply" and ignored. The window title
shows the frame rate and the `logical`, `resident` and `sampled` counts.

## Documentation

- `docs/ARCHITECTURE.md`: the design contract: crates, data model, kernel stages, engine.
- `docs/RUBRIC.md`: the frozen acceptance rubric every benchmark and check is measured against.
- `docs/EXTENDING.md`: adding importers, exporters, generators and script functions.
- `docs/EXAMPLES.md`: worked example scenes and commands.
- `docs/REPRODUCING.md`: how to reproduce every reported number from a clean checkout.
- `tools/run_evidence.py`: runs every `verify` and `bench` step; `tools/make_benchmarks_md.py` generates `docs/BENCHMARKS.md` from its output.
- `docs/NOVELTY.md`: what is new relative to the prior art, and where it lives in the code.
- `docs/BENCHMARKS.md`: how each benchmark is defined, run and reported.
- `docs/SCENES.md`: the scene file format.

Measured numbers (including the speedup of the parallel bake, which is reported with the bake worker threads and the host CPUs as separate rows) are produced by `pck verify` and `pck bench` on the machine at hand; this
README deliberately states none.

## License and commercial use

The project is [source-available for noncommercial use](LICENSE), with attribution required
when sharing it or a modified version. Commercial use requires prior written permission
from Inkwell Finance. To discuss a commercial license, open a [licensing inquiry](https://github.com/inkwell-finance/pointcloud-kernel/issues/new?title=Commercial%20licensing%20inquiry).
Ask for a private contact channel before sharing confidential details.
