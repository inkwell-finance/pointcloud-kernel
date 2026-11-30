# Standalone examples

Each library crate ships one example that uses only that crate's public API plus `pck-core`
(the engine example uses the engine's public API, which re-exports the crates below it; the
command-line example is a `pck` command).
Every example runs from any working directory, takes no arguments, prints what it measured and
ends with assertions on numbers; a failed assertion exits non-zero.

| Crate | Command | Asserts |
|-------|---------|---------|
| `pck-core` | `cargo run -p pck-core --example reference_sampler` | `sample_prim` at `(s, r2) = (4/9, 1/2)` on a unit right triangle lands on the centroid within 1e-5 per component; the mean of 4096 `logical_point`s is within 0.01 of the centroid; `select_logical(level 0, q 8)` yields 256 distinct `j`; the ISA program `const1`, `add`, `mul` leaves 18 in its result register. |
| `pck-io` | `cargo run -p pck-io --example import_export` | A two-triangle coloured quad exported to PLY and imported again has 4 vertices, 2 triangles and bounds equal within 1e-6; every vertex of `proc:sphere` has radius 1 within 1e-5; a custom importer for the made-up `.pckdemo` extension is chosen by sniffing and by extension. |
| `pck-bake` | `cargo run -p pck-bake --example bake_and_transport` | A cube and a UV sphere baked at `atoms_log2 = 6` pass `Atlas::validate`; cube `total_area` is 6.0 (1e-4) and sphere `total_area` is within 1% of 4 pi; the transport is a permutation of 64 leaves with `mean_sq_cost <= identity_mean_sq_cost` (both printed). |
| `pck-script` | `cargo run -p pck-script --example script_timeline` | Two objects stepped 240 times at 1/120 s with an always-ready host: the leader's tweened parameter matches the closed form `1 + 2 * clamp(t - 0.5, 0, 1)` within 1e-5 at step 90 and step 240; the follower stays at 1.0 before the signal and ends at 3.0; the compiled point program run on the CPU VM matches plain f32 arithmetic within 1e-5. |
| `pck-gpu` | `cargo run -p pck-gpu --example gpu_probe` | 1024 addresses evaluated by `Probe` differ from `pck_core::reference::eval_address` by less than 1e-5 in position; one FAST frame at 128x128 has at least 500 pixels with depth. Needs a GPU adapter: without one it prints a clear error and exits with status 1. |
| `pck-engine` | `cargo run --release -p pck-engine --example engine_r_frame` | Builds the rubric's workload R (two imported surfaces, `P = 19`, `q = 22`, per-point morph script) through the public engine API, renders 240 frames with at most two in flight and asserts: logical points are exactly `2^41`, the last frame issued between 85% and 100% of the sample budget `B = width x height`, and geometry depth covers at least 20% of the pixels. Prints the three scale numbers separately and the measured frame rate. |
| `pck-cli` | `pck verify m --quick --out <dir>` (binary from `cargo build --release -p pck-cli`) | Runs the workload M checks through the same pipeline as every other command and exits non-zero unless every row passes: transport bijection and optimality gap against an independent assignment solver, bitwise endpoints against separately rendered source-only and target-only fields, intermediate points against closed-form interpolation within 1e-5. |

The `pck-core` and `pck-gpu` examples both build the same one-triangle atlas by hand (three atoms,
`M = 2`); the code is duplicated on purpose so each example stays standalone.

The extension exercises of `docs/EXTENDING.md` are runnable too: `cargo run -p pck-io --example extend_importer`, `cargo run -p pck-io --example extend_generator`, `cargo run -p pck-script --example extend_op_check -- <op name>` and `cargo run -p pck-gpu --example extend_post_pass`; each asserts the numbers its section states.

## Frozen-workload numbers asserted (RUBRIC section 2)

| Example | Workload numbers |
|---------|------------------|
| `reference_sampler` | R: the point program `l=clamp(1.55t-.55w,0,1)`, `e=l^3(l(6l-15)+10)`, `pos=mix(a,b,e)` hand-encoded in the ISA and run on the CPU VM at fixed `t`, `w`, endpoints, within 1e-5 of the f64 closed form. E2: the vector `2A+1` on `[-2,-.5,0,3]` equals `[-3,0,1,7]` (built from `mul`/`add`; the example cannot add an op). |
| `import_export` | F: the hand-written quad-plus-triangle (5 vertices, 3 triangles, bounds `[0,0,0]..[2,1,3]`, exact positions) imported from OBJ and from ASCII PLY, then exported to binary PLY and re-imported with the same counts. |
| `bake_and_transport` | F: the same mesh baked at `atoms_log2 = 3` has 8 leaves and area 5. M: a 6-point pair assignment from `match_points` equals the brute-force optimum over all 720 permutations. |
| `script_timeline` | R: the compiled R point block (`clamp`, quintic `e`, `mix`, `sin` bump, colour `mix`) run on the CPU VM at fixed inputs within 1e-5 of the closed form, plus the two-object timeline checks. |
| `gpu_probe` | R: the same R program (B = A shifted by 2 in x, t = .5) on the GPU VM and on the JIT at fixed addresses within 1e-5 of `eval_address`. |

Not owned here: the `pck-engine` and CLI examples.
