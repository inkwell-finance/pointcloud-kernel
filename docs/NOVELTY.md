# NOVELTY — contributions, ablations and comparison matrix

Acceptance text: `docs/RUBRIC.md` section 5 (Novelty). A contribution counts only with an on/off
implementation that keeps inputs and outputs, a baseline that is the fastest correct known
alternative, and either a measured benefit in all three paired runs (>= 10% relative on the
primary metric, or >= 1 dB PSNR) or an invariant the baseline violates (>= 1 counterexample on the
baseline, 0 on the candidate). Every ablation is run by one command:

```
pck verify ablation --seed 17     # all eight contributions, 1080p, full case lists
pck verify ablation --seed 29     # the seed-29 repeat (the M target is additionally rotated 13 degrees about Z)
pck verify ablation --quick       # C1 on the sphere, C2 on one pair and C7 on the cube only, at --width/--height
```

The suite is `crates/pck-engine/src/suite/ablation.rs` (+ `ablation/c1.rs` .. `c5.rs`). It writes the
registration of every contribution (primary metric, case, toggle) into the report notes and into
`ablation_registration.txt` **before** the first measurement, then reports per contribution three
candidate values, three baseline values and per pair a row against the rubric threshold. Image
metrics use scramble seeds 0, 1, 2 (`render.seed` with `progressive` on, so the seed reaches
`select_logical`); time metrics use three repeats with the variant order alternated. All eight
switches are independent fields of `RenderDesc` (`crates/pck-engine/src/scene/render.rs:40-86,
138-147` and the later fields `enumeration`, `facing_accumulation`, `coverage_aa`): each can be flipped while the other seven stay enabled, so the eight count separately.

Results below are copied from the measured reports `verify-ablation-17/ablation.json` and
`verify-ablation-29/ablation.json` (`{name, rows, artifacts, notes}`), shipped under `evidence/` and tabulated in
`docs/BENCHMARKS.md`; three runs per cell, four significant digits. Measurement context: evidence run of
2026-11-24, release build, binary SHA-256 b9626a5ba35827814c9798c995e91e3acdc3b9d890471fcbf393cea35327e279,
source SHA-256 7fd05a28c1fe2fd60904ae3398a1f9cf2fd0053a8d91b53cdb9a747b28692202, RTX 4070 Ti, process confined to
6 of 20 logical cores, product default (High) priority class for `pck`, V cases at the regulation framing
(foreground height 0.8 H), commands `pck verify ablation --seed 17` and `--seed 29`. Seed 29 changes the inputs: every object seed is shifted by 12 (point identities and jitter), scramble seeds start at 29 instead of 0, the M target is rotated 13 degrees about Z (C2 cost, C5 transports), R gets the camera perturbation, and the V cases add the yaw 53 view; each contribution lists the input hashes of both seeds. C4 and C6 are GPU frame-time ablations measured under the stated 6-core confinement. Rule: deterministic results (counts, costs, PSNR, hashes) are claims to reproduce exactly; for time-dependent ablations (C4, C6) the claim is the registered threshold and the measured values are a run log in `evidence/RUNLOG.md`. Benefit columns are relative improvements of
lower-is-better metrics (hole fraction, D, GPU time) or dB gains (PSNR); invariant tables list counterexample
counts. The only other quoted numbers are the `pck-gpu` unit ablation
(`crates/pck-gpu/tests/ablation.rs`, a unit square at 256x256, FAST mode, hole fill off, 2 samples per
covered pixel, three `caps[3]` seeds): hole fraction **Owen 0.060 / 0.067 / 0.060** against **hashed
0.132 / 0.138 / 0.137**; that test is not the C1 ablation but the unit-level evidence that motivated it.

## C1 — stratified implicit sample order

| Field | Content |
|---|---|
| Source locus | `crates/pck-core/src/sample.rs:179-200` (`select_logical`: `reverse_bits(lk_permute(k, scramble))`, so every power-of-two prefix of ordinals is stratified over the node's index space), `sample.rs:150-164` (`leaf_uv`: the `q` bits of `j` as a Morton code select a cell of a `2^ceil(q/2) x 2^floor(q/2)` grid, the seed jitters inside it), `crates/pck-core/src/hash.rs:55-63` (`lk_permute`, nested uniform permutation), GPU twin `crates/pck-gpu/src/shaders/point.wgsl:179-181` (`eval_address`) and `:184-205` (`eval_ordinal`), CPU twin `crates/pck-core/src/reference.rs:240-267` |
| Invariant / algorithm that differs | Any set of ordinals `0..2^b` selects indices with distinct leading bits, and distinct leading bits are distinct cells of a jittered 2D grid at every even depth (`crates/pck-core/tests/sampler_uv.rs`: nesting, prefixes of the real order, distinct cells). A truncated sample budget therefore covers each leaf as a jittered grid, not as random draws. |
| Closest alternative | Independent hashed sampling with replacement (`select_hashed`, `sample.rs:205-214`): the usual stochastic subsampling of a point set. It keeps `leaf_uv` and the same budget, so only the ordinal order differs. |
| Falsifiable prediction | At a cap of 2 samples per reference-covered pixel, hole fill off, the raw hole fraction of the Owen order is at least 10% lower (relative) than the hashed order in each of three paired runs on V-sphere and V-torus at yaw 17. Falsified by any run with improvement below 10%. |
| On/off switch | `render.sampler = "owen"` (default, candidate) / `"hashed"` (baseline); flag bit `GLOBAL_HASHED_SAMPLER` in `Globals.counts.w` (`crates/pck-core/src/abi.rs`, set in `crates/pck-engine/src/engine/frame.rs:76-82`). |
| Primary metric / case | Raw hole fraction: reference-covered pixels `G` without raw (pre-fill) depth, over `|G|`; lower is better. Workload V sphere and torus, yaw 17, pitch 19, opaque HQ, `hole_fill = false`, `sample_budget = 2|G|`. Secondary (not gated): shaded PSNR with shipped defaults. |
| Reproduce | `pck verify ablation --seed 17` and `--seed 29` |

| Seed | Case | Metric | Candidate runs 0/1/2 | Baseline runs 0/1/2 | Benefit runs 0/1/2 | Threshold |
|---|---|---|---|---|---|---|
| 17 | C1 V-sphere yaw 17 | raw hole fraction | 0.1709 / 0.1714 / 0.1703 | 0.2199 / 0.2195 / 0.2192 | 0.2225 / 0.219 / 0.2228 | >= 0.1 (gated) |
| 17 | C1 V-sphere yaw 17 | shaded PSNR dB | 41.47 / 41.49 / 41.52 | 41.54 / 41.48 / 41.56 |  |  |
| 17 | C1 V-torus yaw 17 | raw hole fraction | 0.2304 / 0.2305 / 0.2306 | 0.2735 / 0.2731 / 0.2732 | 0.1577 / 0.1561 / 0.156 | >= 0.1 (gated) |
| 17 | C1 V-torus yaw 17 | shaded PSNR dB | 43.6 / 43.61 / 43.64 | 43.39 / 43.34 / 43.34 |  |  |
| 29 | C1 V-sphere yaw 17 | raw hole fraction | 0.1711 / 0.1713 / 0.1712 | 0.2198 / 0.2196 / 0.2193 | 0.2216 / 0.2198 / 0.2194 | >= 0.1 (gated) |
| 29 | C1 V-sphere yaw 17 | shaded PSNR dB | 41.53 / 41.62 / 41.52 | 41.59 / 41.58 / 41.6 |  |  |
| 29 | C1 V-torus yaw 17 | raw hole fraction | 0.2301 / 0.2303 / 0.2299 | 0.2736 / 0.2733 / 0.2732 | 0.1588 / 0.1571 / 0.1585 | >= 0.1 (gated) |
| 29 | C1 V-torus yaw 17 | shaded PSNR dB | 43.61 / 43.63 / 43.61 | 43.4 / 43.4 / 43.44 |  |  |

Input hashes (FNV-1a 64 of fixture files, serialized scene and rotation; seed 17 versus seed 29):

- seed 17, C1 V-sphere yaw 17: `f2b8cab425dba2b7`
- seed 17, C1 V-torus yaw 17: `b5c7e292a080036c`
- seed 29, C1 V-sphere yaw 17: `80a66b3708250a27`
- seed 29, C1 V-torus yaw 17: `a2b549903bd1c50a`

## C2 — equal-mass atom transport by assignment

| Field | Content |
|---|---|
| Source locus | `crates/pck-bake/src/transport.rs:29-59` (`compute_transport`), `:62-91` (`match_points`; `Optimal` solves the dense assignment up to `exact_max = 2048` leaves, a multiscale exact-block matching above it: `multiscale_match` at `:99-104`, falling back to `bisection_match` for non-power-of-two sizes), `crates/pck-bake/src/exact.rs:8-72` (`solve_assignment`, Hungarian with potentials in f64), atoms are equal-mass by construction in `crates/pck-bake/src/atoms.rs` |
| Invariant / algorithm that differs | The leaf permutation minimises the mean squared displacement `D` of leaf centres, so a morph point travels the least total squared distance for any pair of shapes, independent of vertex counts or shape class. |
| Closest alternative | Identity coupling of the two Hilbert orders (`TransportMode::Hilbert`) and the identity permutation (`TransportMode::Index`); in the product both are the identity on the Hilbert-ordered leaves (`transport.rs:75`), so the baseline per pair is the better of the two, which here is the same number. The height-band-then-angle sort key of the prior-art pages (`prior-art/cube_diamond.html:91-92`, `generative.html:188`) is **not** implemented as a baseline; Hilbert order is the implemented stand-in. |
| Falsifiable prediction | On every non-identical ordered pair of the five M inputs at `P = 8`, `D(optimal)` is at least 10% below `D(better of Hilbert, index)` in each of three paired runs. By construction `D(optimal) <= D(any permutation)`; the prediction that the margin is at least 10% on all 20 pairs is falsified by any pair below it. |
| On/off switch | `render.transport = "optimal"` (default) / `"hilbert"` / `"index"`; `TransportOptions.mode` (`crates/pck-engine/src/engine/setup.rs:100-105`). |
| Primary metric / case | Transport cost `D = sum_i |A_i - B_perm(i)|^2 / M` from world leaf centres in double precision, recomputed independently of `Transport::mean_sq_cost`; lower is better. Workload M, `P = 8`, fit 1.0; seed 29 rotates the target 13 degrees about Z. |
| Reproduce | `pck verify ablation --seed 17` and `--seed 29` |

| Seed | Case | Metric | Candidate runs 0/1/2 | Baseline runs 0/1/2 | Benefit runs 0/1/2 | Threshold |
|---|---|---|---|---|---|---|
| 17 | C2 M-cube-torus P=8 | transport cost D | 0.1283 / 0.1283 / 0.1283 | 0.2124 / 0.2124 / 0.2124 | 0.3959 / 0.3959 / 0.3959 | >= 0.1 (gated) |
| 17 | C2 M-cube-cloud P=8 | transport cost D | 0.06462 / 0.06462 / 0.06462 | 0.182 / 0.182 / 0.182 | 0.6449 / 0.6449 / 0.6449 | >= 0.1 (gated) |
| 17 | C2 M-cube-cloud2 P=8 | transport cost D | 0.0477 / 0.0477 / 0.0477 | 0.2093 / 0.2093 / 0.2093 | 0.7721 / 0.7721 / 0.7721 | >= 0.1 (gated) |
| 17 | C2 M-cube-scene P=8 | transport cost D | 0.09201 / 0.09201 / 0.09201 | 0.2059 / 0.2059 / 0.2059 | 0.5531 / 0.5531 / 0.5531 | >= 0.1 (gated) |
| 17 | C2 M-torus-cube P=8 | transport cost D | 0.1283 / 0.1283 / 0.1283 | 0.2124 / 0.2124 / 0.2124 | 0.3959 / 0.3959 / 0.3959 | >= 0.1 (gated) |
| 17 | C2 M-torus-cloud P=8 | transport cost D | 0.1679 / 0.1679 / 0.1679 | 0.2479 / 0.2479 / 0.2479 | 0.3227 / 0.3227 / 0.3227 | >= 0.1 (gated) |
| 17 | C2 M-torus-cloud2 P=8 | transport cost D | 0.1616 / 0.1616 / 0.1616 | 0.2934 / 0.2934 / 0.2934 | 0.4491 / 0.4491 / 0.4491 | >= 0.1 (gated) |
| 17 | C2 M-torus-scene P=8 | transport cost D | 0.1525 / 0.1525 / 0.1525 | 0.2599 / 0.2599 / 0.2599 | 0.4132 / 0.4132 / 0.4132 | >= 0.1 (gated) |
| 17 | C2 M-cloud-cube P=8 | transport cost D | 0.06462 / 0.06462 / 0.06462 | 0.182 / 0.182 / 0.182 | 0.6449 / 0.6449 / 0.6449 | >= 0.1 (gated) |
| 17 | C2 M-cloud-torus P=8 | transport cost D | 0.1679 / 0.1679 / 0.1679 | 0.2479 / 0.2479 / 0.2479 | 0.3227 / 0.3227 / 0.3227 | >= 0.1 (gated) |
| 17 | C2 M-cloud-cloud2 P=8 | transport cost D | 0.03834 / 0.03834 / 0.03834 | 0.2496 / 0.2496 / 0.2496 | 0.8464 / 0.8464 / 0.8464 | >= 0.1 (gated) |
| 17 | C2 M-cloud-scene P=8 | transport cost D | 0.1952 / 0.1952 / 0.1952 | 0.3297 / 0.3297 / 0.3297 | 0.4079 / 0.4079 / 0.4079 | >= 0.1 (gated) |
| 17 | C2 M-cloud2-cube P=8 | transport cost D | 0.0477 / 0.0477 / 0.0477 | 0.2093 / 0.2093 / 0.2093 | 0.7721 / 0.7721 / 0.7721 | >= 0.1 (gated) |
| 17 | C2 M-cloud2-torus P=8 | transport cost D | 0.1616 / 0.1616 / 0.1616 | 0.2934 / 0.2934 / 0.2934 | 0.4491 / 0.4491 / 0.4491 | >= 0.1 (gated) |
| 17 | C2 M-cloud2-cloud P=8 | transport cost D | 0.03834 / 0.03834 / 0.03834 | 0.2496 / 0.2496 / 0.2496 | 0.8464 / 0.8464 / 0.8464 | >= 0.1 (gated) |
| 17 | C2 M-cloud2-scene P=8 | transport cost D | 0.1503 / 0.1503 / 0.1503 | 0.2993 / 0.2993 / 0.2993 | 0.4979 / 0.4979 / 0.4979 | >= 0.1 (gated) |
| 17 | C2 M-scene-cube P=8 | transport cost D | 0.09201 / 0.09201 / 0.09201 | 0.2059 / 0.2059 / 0.2059 | 0.5531 / 0.5531 / 0.5531 | >= 0.1 (gated) |
| 17 | C2 M-scene-torus P=8 | transport cost D | 0.1525 / 0.1525 / 0.1525 | 0.2599 / 0.2599 / 0.2599 | 0.4132 / 0.4132 / 0.4132 | >= 0.1 (gated) |
| 17 | C2 M-scene-cloud P=8 | transport cost D | 0.1952 / 0.1952 / 0.1952 | 0.3297 / 0.3297 / 0.3297 | 0.4079 / 0.4079 / 0.4079 | >= 0.1 (gated) |
| 17 | C2 M-scene-cloud2 P=8 | transport cost D | 0.1503 / 0.1503 / 0.1503 | 0.2993 / 0.2993 / 0.2993 | 0.4979 / 0.4979 / 0.4979 | >= 0.1 (gated) |
| 29 | C2 M-cube-torus P=8 | transport cost D | 0.1323 / 0.1323 / 0.1323 | 0.2256 / 0.2256 / 0.2256 | 0.4135 / 0.4135 / 0.4135 | >= 0.1 (gated) |
| 29 | C2 M-cube-cloud P=8 | transport cost D | 0.06673 / 0.06673 / 0.06673 | 0.2012 / 0.2012 / 0.2012 | 0.6683 / 0.6683 / 0.6683 | >= 0.1 (gated) |
| 29 | C2 M-cube-cloud2 P=8 | transport cost D | 0.04605 / 0.04605 / 0.04605 | 0.21 / 0.21 / 0.21 | 0.7807 / 0.7807 / 0.7807 | >= 0.1 (gated) |
| 29 | C2 M-cube-scene P=8 | transport cost D | 0.09101 / 0.09101 / 0.09101 | 0.2184 / 0.2184 / 0.2184 | 0.5832 / 0.5832 / 0.5832 | >= 0.1 (gated) |
| 29 | C2 M-torus-cube P=8 | transport cost D | 0.1319 / 0.1319 / 0.1319 | 0.2261 / 0.2261 / 0.2261 | 0.4165 / 0.4165 / 0.4165 | >= 0.1 (gated) |
| 29 | C2 M-torus-cloud P=8 | transport cost D | 0.1697 / 0.1697 / 0.1697 | 0.2648 / 0.2648 / 0.2648 | 0.3591 / 0.3591 / 0.3591 | >= 0.1 (gated) |
| 29 | C2 M-torus-cloud2 P=8 | transport cost D | 0.1374 / 0.1374 / 0.1374 | 0.2795 / 0.2795 / 0.2795 | 0.5082 / 0.5082 / 0.5082 | >= 0.1 (gated) |
| 29 | C2 M-torus-scene P=8 | transport cost D | 0.1568 / 0.1568 / 0.1568 | 0.2741 / 0.2741 / 0.2741 | 0.4279 / 0.4279 / 0.4279 | >= 0.1 (gated) |
| 29 | C2 M-cloud-cube P=8 | transport cost D | 0.06648 / 0.06648 / 0.06648 | 0.2027 / 0.2027 / 0.2027 | 0.672 / 0.672 / 0.672 | >= 0.1 (gated) |
| 29 | C2 M-cloud-torus P=8 | transport cost D | 0.1692 / 0.1692 / 0.1692 | 0.2657 / 0.2657 / 0.2657 | 0.3633 / 0.3633 / 0.3633 | >= 0.1 (gated) |
| 29 | C2 M-cloud-cloud2 P=8 | transport cost D | 0.03789 / 0.03789 / 0.03789 | 0.2464 / 0.2464 / 0.2464 | 0.8462 / 0.8462 / 0.8462 | >= 0.1 (gated) |
| 29 | C2 M-cloud-scene P=8 | transport cost D | 0.196 / 0.196 / 0.196 | 0.347 / 0.347 / 0.347 | 0.4351 / 0.4351 / 0.4351 | >= 0.1 (gated) |
| 29 | C2 M-cloud2-cube P=8 | transport cost D | 0.04912 / 0.04912 / 0.04912 | 0.2412 / 0.2412 / 0.2412 | 0.7963 / 0.7963 / 0.7963 | >= 0.1 (gated) |
| 29 | C2 M-cloud2-torus P=8 | transport cost D | 0.1841 / 0.1841 / 0.1841 | 0.3342 / 0.3342 / 0.3342 | 0.4491 / 0.4491 / 0.4491 | >= 0.1 (gated) |
| 29 | C2 M-cloud2-cloud P=8 | transport cost D | 0.03895 / 0.03895 / 0.03895 | 0.2944 / 0.2944 / 0.2944 | 0.8677 / 0.8677 / 0.8677 | >= 0.1 (gated) |
| 29 | C2 M-cloud2-scene P=8 | transport cost D | 0.1577 / 0.1577 / 0.1577 | 0.3306 / 0.3306 / 0.3306 | 0.5229 / 0.5229 / 0.5229 | >= 0.1 (gated) |
| 29 | C2 M-scene-cube P=8 | transport cost D | 0.0909 / 0.0909 / 0.0909 | 0.2154 / 0.2154 / 0.2154 | 0.5781 / 0.5781 / 0.5781 | >= 0.1 (gated) |
| 29 | C2 M-scene-torus P=8 | transport cost D | 0.1573 / 0.1573 / 0.1573 | 0.2671 / 0.2671 / 0.2671 | 0.4112 / 0.4112 / 0.4112 | >= 0.1 (gated) |
| 29 | C2 M-scene-cloud P=8 | transport cost D | 0.196 / 0.196 / 0.196 | 0.341 / 0.341 / 0.341 | 0.4251 / 0.4251 / 0.4251 | >= 0.1 (gated) |
| 29 | C2 M-scene-cloud2 P=8 | transport cost D | 0.1416 / 0.1416 / 0.1416 | 0.2908 / 0.2908 / 0.2908 | 0.5132 / 0.5132 / 0.5132 | >= 0.1 (gated) |

Input hashes (FNV-1a 64 of fixture files, serialized scene and rotation; seed 17 versus seed 29):

- seed 17, C2 M inputs: `ca5058687b9929c0`
- seed 29, C2 M inputs: `a97f71c7638d3c11`

## C3 — exact error-diffused sample budget

| Field | Content |
|---|---|
| Source locus | `crates/pck-gpu/src/shaders/budget.wgsl:137-169` (`scan`: block totals, scale, carried fractional remainder), `:173-176` (`diffuse`), `:210-243` (`count`: per-instance count as the difference of two diffused prefix sums); stage design in `docs/ARCHITECTURE.md` section 7.5 |
| Invariant / algorithm that differs | Instance counts telescope to `floor(prefix)` differences, so `sum m_i` is the budget to within one sample (never above `B`) and no non-zero request is lost to rounding. |
| Closest alternative | Per-node rounding of the scaled request `m = round(req * scale)` (`budget.wgsl:164`, `:226`), everything else (scan, layout, emit) unchanged. |
| Falsifiable prediction | Per-node rounding violates "issued in `[B - nodes, B]`" or "no visible object with zero issued samples" in at least one captured frame of each run; the exact budget never does. Documented counterexample in `crates/pck-gpu/tests/budget_rounded.rs`: 4032 instances requesting 0.4 sample each issue 0 under rounding and about 1600 exactly; requesting 0.6 each issue 4032 (over budget by two thirds) under rounding. |
| On/off switch | `render.budget = "exact"` (default) / `"rounded"`; flag bit `GLOBAL_ROUNDED_BUDGET` in `Globals.counts.w` (`frame.rs:80-82`); in rounded mode `count` accumulates the true issued total into `STAT_ISSUED`. |
| Primary metric / case | Counterexamples over 8 evenly spaced captures per run: frames with issued samples outside `[B - nodes, B]` plus objects with no captured sample (all 1000 are in view by the D recipe). Workload D(1000), 1080p, hierarchy level 2 (the finest level whose `1000 * 2^(9 - level)` node instances fit the default work-item capacity twice over), `B = W*H` and the stress budget `B / 512`, both preregistered. |
| Reproduce | `pck verify ablation --seed 17` and `--seed 29` |

| Seed | Case | Metric | Candidate runs 0/1/2 | Baseline runs 0/1/2 | Benefit runs 0/1/2 | Threshold |
|---|---|---|---|---|---|---|
| 17 | C3 D1000 1080p level 2 | counterexamples | 0 / 0 / 0 | 8001 / 8000 / 8000 |  | candidate == 0, baseline >= 1 |
| 29 | C3 D1000 1080p level 2 | counterexamples | 0 / 0 / 0 | 8001 / 8000 / 8000 |  | candidate == 0, baseline >= 1 |

Guard and information rows:

- seed 17, C3 D1000 1080p level 2 B = W*H: candidate exact frames outside [B-nodes,B] = 0 / 0 / 0
- seed 17, C3 D1000 1080p level 2 B = W*H: candidate exact objects with zero samples (sum over 8 captures) = 0 / 0 / 0
- seed 17, C3 D1000 1080p level 2 B = W*H: candidate exact mean issued / B = 0.9998 / 0.9998 / 0.9998
- seed 17, C3 D1000 1080p level 2 B = W*H: candidate exact mean covered pixel fraction = 0.5225 / 0.5244 / 0.5238
- seed 17, C3 D1000 1080p level 2 B = W*H: baseline rounded frames outside [B-nodes,B] = 1 / 0 / 0
- seed 17, C3 D1000 1080p level 2 B = W*H: baseline rounded objects with zero samples (sum over 8 captures) = 0 / 0 / 0
- seed 17, C3 D1000 1080p level 2 B = W*H: baseline rounded mean issued / B = 0.9888 / 0.9843 / 0.9808
- seed 17, C3 D1000 1080p level 2 B = W*H: baseline rounded mean covered pixel fraction = 0.5195 / 0.5204 / 0.5188
- seed 17, C3 D1000 1080p level 2 B = W*H/512 (stress): candidate exact frames outside [B-nodes,B] = 0 / 0 / 0
- seed 17, C3 D1000 1080p level 2 B = W*H/512 (stress): candidate exact objects with zero samples (sum over 8 captures) = 0 / 0 / 0
- seed 17, C3 D1000 1080p level 2 B = W*H/512 (stress): candidate exact mean issued / B = 0.9998 / 0.9998 / 0.9998
- seed 17, C3 D1000 1080p level 2 B = W*H/512 (stress): candidate exact mean covered pixel fraction = 0.001952 / 0.001952 / 0.001951
- seed 17, C3 D1000 1080p level 2 B = W*H/512 (stress): baseline rounded frames outside [B-nodes,B] = 0 / 0 / 0
- seed 17, C3 D1000 1080p level 2 B = W*H/512 (stress): baseline rounded objects with zero samples (sum over 8 captures) = 8000 / 8000 / 8000
- seed 17, C3 D1000 1080p level 2 B = W*H/512 (stress): baseline rounded mean issued / B = 0 / 0 / 0
- seed 17, C3 D1000 1080p level 2 B = W*H/512 (stress): baseline rounded mean covered pixel fraction = 0 / 0 / 0
- seed 29, C3 D1000 1080p level 2 B = W*H: candidate exact frames outside [B-nodes,B] = 0 / 0 / 0
- seed 29, C3 D1000 1080p level 2 B = W*H: candidate exact objects with zero samples (sum over 8 captures) = 0 / 0 / 0
- seed 29, C3 D1000 1080p level 2 B = W*H: candidate exact mean issued / B = 0.9998 / 0.9998 / 0.9998
- seed 29, C3 D1000 1080p level 2 B = W*H: candidate exact mean covered pixel fraction = 0.5224 / 0.5244 / 0.5238
- seed 29, C3 D1000 1080p level 2 B = W*H: baseline rounded frames outside [B-nodes,B] = 1 / 0 / 0
- seed 29, C3 D1000 1080p level 2 B = W*H: baseline rounded objects with zero samples (sum over 8 captures) = 0 / 0 / 0
- seed 29, C3 D1000 1080p level 2 B = W*H: baseline rounded mean issued / B = 0.9888 / 0.9843 / 0.9808
- seed 29, C3 D1000 1080p level 2 B = W*H: baseline rounded mean covered pixel fraction = 0.5195 / 0.5203 / 0.5188
- seed 29, C3 D1000 1080p level 2 B = W*H/512 (stress): candidate exact frames outside [B-nodes,B] = 0 / 0 / 0
- seed 29, C3 D1000 1080p level 2 B = W*H/512 (stress): candidate exact objects with zero samples (sum over 8 captures) = 0 / 0 / 0
- seed 29, C3 D1000 1080p level 2 B = W*H/512 (stress): candidate exact mean issued / B = 0.9998 / 0.9998 / 0.9998
- seed 29, C3 D1000 1080p level 2 B = W*H/512 (stress): candidate exact mean covered pixel fraction = 0.001952 / 0.001952 / 0.001951
- seed 29, C3 D1000 1080p level 2 B = W*H/512 (stress): baseline rounded frames outside [B-nodes,B] = 0 / 0 / 0
- seed 29, C3 D1000 1080p level 2 B = W*H/512 (stress): baseline rounded objects with zero samples (sum over 8 captures) = 8000 / 8000 / 8000
- seed 29, C3 D1000 1080p level 2 B = W*H/512 (stress): baseline rounded mean issued / B = 0 / 0 / 0
- seed 29, C3 D1000 1080p level 2 B = W*H/512 (stress): baseline rounded mean covered pixel fraction = 0 / 0 / 0

Input hashes (FNV-1a 64 of fixture files, serialized scene and rotation; seed 17 versus seed 29):

- seed 17, C3 D1000 1080p level 2: `65146abd0393e92c`
- seed 29, C3 D1000 1080p level 2: `86900075b6b33708`

## C4 — constant-pool program specialization

| Field | Content |
|---|---|
| Source locus | `crates/pck-core/src/isa/shape.rs:9-44` (`split_constants`) and `:48-58` (`shape_hash`: FNV-1a over the shape program only, constants excluded), `crates/pck-engine/src/objects/shapes.rs:58-100` (code deduplicated by `shape_hash` at `:61-80`, constant pool per distinct pool contents at `:84-100`), `crates/pck-engine/src/engine/jit.rs:28-71` (`service_programs`: one pipeline per shape hash) |
| Invariant / algorithm that differs | Scripts that differ only in literals share one specialized pipeline; the literals travel as a per-object constant pool, so 1000 distinct source texts compile to the number of distinct shapes, not to 1000 pipelines. |
| Closest alternative | The generic GPU VM (`ExecDesc::Vm`): the same scripts and the same per-object constant pools executed by the interpreter. |
| Falsifiable prediction | GPU frame time p50 over 240 frames is at least 10% lower with specialization in each of three repeats; pipelines compiled do not exceed the distinct shapes; captured samples are identical and depth agrees within 1e-5. |
| On/off switch | `render.exec = "jit"` (candidate) / `"vm"` (baseline). |
| Primary metric / case | GPU frame time p50 over 240 frames (`bench::timing::time_runs`, `gpu_frame_ms.p50`, one 240-frame cycle after a 240-frame warm-up), workload D(1000), 1080p, level 2. Guards: candidate image PSNR against the baseline image >= 48 dB (the rendered images must be the same; no independent oracle exists for scripted morph frames, so the rubric's "PSNR loss <= 0.25 dB" is bounded by this identity check, not measured against triangles), captured addresses (object, leaf, j) differing = 0, depth differing by more than 1e-5 relative (joined by address) = 0, fraction of samples in a different pixel <= 1e-5 (the backends contract multiply-adds differently, so a projected position may differ in the last ulp; the pixel is derived from a float projection, not a point value). |
| Reproduce | `pck verify ablation --seed 17` and `--seed 29` |

GPU frame-time ablation measured under the stated 6-core confinement.

| Seed | Case | Registered threshold | Result |
|---|---|---|---|
| 17 | C4 D1000 1080p level 2 | benefit >= 10% (relative GPU frame time p50) in each of three paired runs | meets threshold in all three runs |
| 29 | C4 D1000 1080p level 2 | benefit >= 10% (relative GPU frame time p50) in each of three paired runs | meets threshold in all three runs |

Measured values are a run log, not claims: see `evidence/RUNLOG.md` and the two ablation reports (`evidence/verify-ablation-17/`, `-29/`).

Guard and information rows:

- seed 17, C4 D1000 1080p level 2: candidate specialized groups (must be > 0) = 1 (threshold AtLeast 1)
- seed 17, C4 D1000 1080p level 2: distinct script source texts = 1000
- seed 17, C4 D1000 1080p level 2: distinct shape programs = 1
- seed 17, C4 D1000 1080p level 2: pipelines compiled (specialized groups) = 1 (threshold AtMost 1)
- seed 17, C4 D1000 1080p level 2: PSNR of candidate image against baseline image dB = 93.35 (threshold AtLeast 48)
- seed 17, C4 D1000 1080p level 2: captured samples candidate = 2.073e+06
- seed 17, C4 D1000 1080p level 2: captured samples baseline = 2.073e+06
- seed 17, C4 D1000 1080p level 2: captured samples whose address (object, leaf, j) differs = 0 (threshold Exactly 0)
- seed 17, C4 D1000 1080p level 2: captured samples whose depth differs by more than 1e-5 relative = 0 (threshold Exactly 0)
- seed 17, C4 D1000 1080p level 2: captured samples landing in a different pixel (count) = 2
- seed 17, C4 D1000 1080p level 2: captured samples landing in a different pixel (fraction) = 9.647e-07 (threshold AtMost 1e-05)
- seed 29, C4 D1000 1080p level 2: candidate specialized groups (must be > 0) = 1 (threshold AtLeast 1)
- seed 29, C4 D1000 1080p level 2: distinct script source texts = 1000
- seed 29, C4 D1000 1080p level 2: distinct shape programs = 1
- seed 29, C4 D1000 1080p level 2: pipelines compiled (specialized groups) = 1 (threshold AtMost 1)
- seed 29, C4 D1000 1080p level 2: PSNR of candidate image against baseline image dB = 93.8 (threshold AtLeast 48)
- seed 29, C4 D1000 1080p level 2: captured samples candidate = 2.073e+06
- seed 29, C4 D1000 1080p level 2: captured samples baseline = 2.073e+06
- seed 29, C4 D1000 1080p level 2: captured samples whose address (object, leaf, j) differs = 0 (threshold Exactly 0)
- seed 29, C4 D1000 1080p level 2: captured samples whose depth differs by more than 1e-5 relative = 0 (threshold Exactly 0)
- seed 29, C4 D1000 1080p level 2: captured samples landing in a different pixel (count) = 1
- seed 29, C4 D1000 1080p level 2: captured samples landing in a different pixel (fraction) = 4.824e-07 (threshold AtMost 1e-05)

Input hashes (FNV-1a 64 of fixture files, serialized scene and rotation; seed 17 versus seed 29):

- seed 17, C4 D1000 1080p level 2: `7a93e34f7fd03d9a`
- seed 29, C4 D1000 1080p level 2: `d5f72c34dbe8f08a`

## C5 — identity-preserving chained morphs

| Field | Content |
|---|---|
| Source locus | `crates/pck-engine/src/objects.rs:241-277` (`MorphCompleted`: compose the identity map), `crates/pck-core/src/transport.rs:52-64` (`compose_ident`: `ident'[perm[a]] = ident[a]`), upload of the map into the object record (`crates/pck-engine/src/objects/build.rs:280`) |
| Invariant / algorithm that differs | After A -> B -> C each point keeps the identity seed it had on A: the point at leaf `c` of C carries the identity `a` with `perm_bc[perm_ab[a]] = c`, so its seed-driven displacement and timing are continuous across the handoff. |
| Closest alternative | Re-seeding at each handoff: the completed target is installed with identity `leaf -> leaf`. |
| Falsifiable prediction | With `identity_maps` on, zero leaves of cube -> torus -> cloud carry a wrong identity; with it off at least one does. |
| On/off switch | `render.identity_maps = true` (default) / `false` (`objects.rs:245`). |
| Primary metric / case | Leaves (of 256) whose probed `ident_leaf` differs from the independently composed expectation, workload M cube -> torus -> cloud, `P = 8`. This is an invariant check on the address oracle (`Engine::probe`), not a timing claim. |
| Reproduce | `pck verify ablation --seed 17` and `--seed 29` |

| Seed | Case | Metric | Candidate runs 0/1/2 | Baseline runs 0/1/2 | Benefit runs 0/1/2 | Threshold |
|---|---|---|---|---|---|---|
| 17 | C5 M cube->torus->cloud P=8 | leaves with wrong identity | 0 / 0 / 0 | 238 / 238 / 238 |  | candidate == 0, baseline >= 1 |
| 29 | C5 M cube->torus->cloud P=8 | leaves with wrong identity | 0 / 0 / 0 | 246 / 246 / 246 |  | candidate == 0, baseline >= 1 |

Input hashes (FNV-1a 64 of fixture files, serialized scene and rotation; seed 17 versus seed 29):

- seed 17, C5 M cube->torus->cloud P=8: `4c5558ce3f61a7d1`
- seed 29, C5 M cube->torus->cloud P=8: `a86a11c5a202d353`

## C6 — leaf-coherent tile enumeration

| Field | Content |
|---|---|
| Source locus | `crates/pck-gpu/src/shaders/budget.wgsl:182-207` (`tile_grid`, `item_count`: items are tiles of the (residue, iteration) grid of the ordinals `k = c + (i << level)`), `crates/pck-gpu/src/shaders/raster.wgsl:65-82` (`tile_grid`, mirror) and `:105-150` (per-lane leaf context fetched once per residue; the ordinal baseline fetches per sample) |
| Invariant / algorithm that differs | `select_logical` takes the leaf of ordinal `k` from its low `level` bits, so the leaf is constant along a residue class of `k`. A work item can therefore be a tile in which every lane stays inside one leaf: each leaf of a node is visited once per frame and its atom, fragment and correspondence data are fetched once per visit instead of once per sample. The sample set is the same ordinals `k < m`; images are identical. |
| Closest alternative | Consecutive ordinals per work item with the leaf context fetched for every sample (`EnumerationDesc::Ordinal`, flag `GLOBAL_ORDINAL_ITEMS`). |
| Falsifiable prediction | On workload R at the recipe (P = 19, q = 22, level 8, B = W x H, JIT) at **3840x2160** (16 samples per leaf) the GPU frame time p50 is at least 10% lower with leaf tiles in each of three alternated repeats; resolved depth and colour are byte-identical and issued samples equal. The benefit grows with samples per leaf: at 1920x1080 the recipe gives a leaf 4 samples, the gain is small and is not claimed. Falsified by any 2160p run below 10%. |
| On/off switch | `render.enumeration = "leaf"` (default) / `"ordinal"` (`frame.rs:83-85`). |
| Primary metric / case | GPU frame p50 (`bench::timing::time_runs`, 240 warm-up frames, 1440 timed frames per run, three alternated repeats in one process). **Registered primary case: 3840x2160, gated** (>= 10% in all three runs); 1920x1080 is not claimed. Workload R, `q = 22`. Guards (1080p): resolved depth and colour values differing over three frames = 0, issued samples difference = 0 (same backend and identical per-sample arithmetic, so bit-identity is legitimate). Seed 29: render seed 29 and the camera shifted by x offset `0.1 sin(2 pi f / 120)` (R has no seeded input). |
| Development note | The enumeration change was the largest single frame-time improvement during development (together with a coarser bake; no figures are claimed). |
| Reproduce | `pck verify ablation --seed 17` and `--seed 29` |

GPU frame-time ablation measured under the stated 6-core confinement.

| Seed | Case | Registered threshold | Result |
|---|---|---|---|
| 17 | C6 R 3840x2160 JIT | benefit >= 10% (relative GPU frame time p50) in each of three paired runs | meets threshold in all three runs |
| 29 | C6 R 3840x2160 JIT | benefit >= 10% (relative GPU frame time p50) in each of three paired runs | meets threshold in all three runs |

Measured values are a run log, not claims: see `evidence/RUNLOG.md` and the two ablation reports (`evidence/verify-ablation-17/`, `-29/`).

The 1920x1080 case is information only and not claimed.

Guard and information rows:

- seed 17, C6 R 1920x1080 JIT: guard resolved depth/colour values differing (3 frames) = 0 (threshold Exactly 0)
- seed 17, C6 R 1920x1080 JIT: guard issued samples difference (3 frames) = 0 (threshold Exactly 0)
- seed 29, C6 R 1920x1080 JIT: guard resolved depth/colour values differing (3 frames) = 0 (threshold Exactly 0)
- seed 29, C6 R 1920x1080 JIT: guard issued samples difference (3 frames) = 0 (threshold Exactly 0)

Input hashes (FNV-1a 64 of fixture files, serialized scene and rotation; seed 17 versus seed 29):

- seed 17, C6 R: `fa0aad7e42e44711`
- seed 29, C6 R: `fd6f699b5d3780ab`

## C7 — facing-consistent tolerance accumulation

| Field | Content |
|---|---|
| Source locus | `crates/pck-gpu/src/shaders/raster.wgsl:13-15` (`facing_bit`), `:231` (HQ depth key = 31 bits of inverted depth plus the facing bit of the nearest sample), `:234-238` (colour pass accumulates only samples facing the same way), resolve masking of the key bit `crates/pck-gpu/src/shaders/resolve.wgsl:83,96` |
| Invariant / algorithm that differs | A hidden back-facing surface lying within the depth tolerance next to a crease no longer bleeds into the visible face; no culling, so open and two-sided surfaces keep working. |
| Closest alternative | The depth-then-colour averaging of Schütz et al. 2021 (passage: high-quality shading variant, a depth pass followed by averaging every point within a depth tolerance of the nearest): C7 refines exactly that baseline by one more key bit. Implemented as `facing_accumulation = false` (flag `GLOBAL_PLAIN_TOLERANCE`, `raster.wgsl:236-238`). |
| Falsifiable prediction | Shaded PSNR Q against the CPU triangle oracle rises by at least 1 dB on V cube and V occluder at yaw 17 in each of three runs; hole fraction and silhouette IoU are not worse. |
| On/off switch | `render.facing_accumulation = true` (default) / `false` (`frame.rs:86-88`). |
| Primary metric / case | Q against `pck_engine::verify`, workloads V cube and V occluder at yaw 17, shipped HQ settings with the other mechanisms on; scramble seeds 0, 1, 2 (seed 29: 29, 30, 31 and the additional yaw 53). Guards: hole fraction and IoU worsening <= 0.002. |
| Historical combined effect with C8's coverage pass (the isolated measurement is in the table below) | Cube 30.7 to 42.3 dB, occluder 29.5 to 43.5 dB. |
| Reproduce | `pck verify ablation --seed 17` and `--seed 29`; `--quick` runs the cube only |

| Seed | Case | Metric | Candidate runs 0/1/2 | Baseline runs 0/1/2 | Benefit runs 0/1/2 | Threshold |
|---|---|---|---|---|---|---|
| 17 | C7 V-cube yaw 17 | shaded PSNR dB | 40.78 / 40.79 / 40.8 | 30.22 / 30.21 / 30.21 | 10.56 / 10.57 / 10.59 | >= 1 (gated) |
| 17 | C7 V-occluder yaw 17 | shaded PSNR dB | 38.69 / 38.69 / 38.71 | 30.31 / 30.31 / 30.31 | 8.373 / 8.374 / 8.4 | >= 1 (gated) |
| 29 | C7 V-cube yaw 17 | shaded PSNR dB | 40.72 / 40.8 / 40.66 | 30.22 / 30.22 / 30.21 | 10.5 / 10.58 / 10.45 | >= 1 (gated) |
| 29 | C7 V-cube yaw 53 | shaded PSNR dB | 42.3 / 42.3 / 42.3 | 36.64 / 36.63 / 36.64 | 5.666 / 5.663 / 5.661 | >= 1 (gated) |
| 29 | C7 V-occluder yaw 17 | shaded PSNR dB | 38.71 / 38.71 / 38.7 | 30.31 / 30.31 / 30.31 | 8.392 / 8.402 / 8.387 | >= 1 (gated) |
| 29 | C7 V-occluder yaw 53 | shaded PSNR dB | 42.3 / 42.3 / 42.3 | 36.64 / 36.63 / 36.64 | 5.666 / 5.663 / 5.661 | >= 1 (gated) |

Guard and information rows:

- seed 17, C7 V-cube yaw 17: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 17, C7 V-cube yaw 17: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 17, C7 V-occluder yaw 17: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 17, C7 V-occluder yaw 17: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 29, C7 V-cube yaw 17: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 29, C7 V-cube yaw 17: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 29, C7 V-cube yaw 53: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 29, C7 V-cube yaw 53: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 29, C7 V-occluder yaw 17: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 29, C7 V-occluder yaw 17: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 29, C7 V-occluder yaw 53: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 29, C7 V-occluder yaw 53: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)

Input hashes (FNV-1a 64 of fixture files, serialized scene and rotation; seed 17 versus seed 29):

- seed 17, C7 V-cube yaw 17: `d38f30d3794decfb`
- seed 17, C7 V-occluder yaw 17: `7b33c646790d9c26`
- seed 29, C7 V-cube yaw 17: `a2fc01a9f563a2ab`
- seed 29, C7 V-cube yaw 53: `78913f0ed2be3953`
- seed 29, C7 V-occluder yaw 17: `41c21cf432f5bf43`
- seed 29, C7 V-occluder yaw 53: `c28d5639a13a470c`

## C8 — coverage resolve

| Field | Content |
|---|---|
| Source locus | `crates/pck-gpu/src/shaders/post_coverage.wgsl:48-115` (`main`: edge-pixel test, interior reference count, blend towards the colour behind; never writes depth), rule in `docs/ARCHITECTURE.md:673-683` |
| Invariant / algorithm that differs | Silhouette pixels are blended by `alpha = clamp(n / n_ref, 0, 1)`, the pixel's raw sample count over the mean count of interior neighbours of the same surface; depth is untouched. |
| Closest alternative | The unblended resolve (`coverage_aa = false`): a silhouette pixel takes the colour of its samples at full weight. |
| Falsifiable prediction | Q rises by at least 1 dB on V sphere and V torus at yaw 17 in each of three runs; resolved depth is bit-identical with the pass on and off; hole fraction and IoU unchanged. |
| On/off switch | `render.coverage_aa = true` (default) / `false` (post chain toggle `coverage`). |
| Primary metric / case | Q against the CPU triangle oracle, V sphere and V torus at yaw 17, scramble seeds 0, 1, 2 (seed 29: 29, 30, 31 and yaw 53). Guards: depth values differing = 0, hole fraction and IoU change <= 0.002. |
| Historical combined effect | Combined with C7 (see C7); the isolated measurement is in the table below. |
| Reproduce | `pck verify ablation --seed 17` and `--seed 29` |

| Seed | Case | Metric | Candidate runs 0/1/2 | Baseline runs 0/1/2 | Benefit runs 0/1/2 | Threshold |
|---|---|---|---|---|---|---|
| 17 | C8 V-sphere yaw 17 | shaded PSNR dB | 41.47 / 41.49 / 41.52 | 38.96 / 38.99 / 38.98 | 2.507 / 2.492 / 2.538 | >= 1 (gated) |
| 17 | C8 V-torus yaw 17 | shaded PSNR dB | 43.6 / 43.61 / 43.64 | 41.67 / 41.67 / 41.69 | 1.93 / 1.936 / 1.952 | >= 1 (gated) |
| 29 | C8 V-sphere yaw 17 | shaded PSNR dB | 41.53 / 41.62 / 41.52 | 39.01 / 39.01 / 38.99 | 2.517 / 2.612 / 2.53 | >= 1 (gated) |
| 29 | C8 V-sphere yaw 53 | shaded PSNR dB | 42.44 / 42.46 / 42.46 | 39.91 / 39.9 / 39.91 | 2.529 / 2.56 / 2.542 | >= 1 (gated) |
| 29 | C8 V-torus yaw 17 | shaded PSNR dB | 43.61 / 43.63 / 43.61 | 41.67 / 41.69 / 41.68 | 1.935 / 1.945 / 1.923 | >= 1 (gated) |
| 29 | C8 V-torus yaw 53 | shaded PSNR dB | 44.44 / 44.45 / 44.38 | 42.49 / 42.47 / 42.43 | 1.944 / 1.982 / 1.951 | >= 1 (gated) |

Guard and information rows:

- seed 17, C8 V-sphere yaw 17: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 17, C8 V-sphere yaw 17: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 17, C8 V-sphere yaw 17: guard depth values differing = 0 / 0 / 0 (threshold Exactly 0)
- seed 17, C8 V-torus yaw 17: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 17, C8 V-torus yaw 17: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 17, C8 V-torus yaw 17: guard depth values differing = 0 / 0 / 0 (threshold Exactly 0)
- seed 29, C8 V-sphere yaw 17: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 29, C8 V-sphere yaw 17: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 29, C8 V-sphere yaw 17: guard depth values differing = 0 / 0 / 0 (threshold Exactly 0)
- seed 29, C8 V-sphere yaw 53: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 29, C8 V-sphere yaw 53: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 29, C8 V-sphere yaw 53: guard depth values differing = 0 / 0 / 0 (threshold Exactly 0)
- seed 29, C8 V-torus yaw 17: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 29, C8 V-torus yaw 17: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 29, C8 V-torus yaw 17: guard depth values differing = 0 / 0 / 0 (threshold Exactly 0)
- seed 29, C8 V-torus yaw 53: guard hole fraction h worsening = 0 / 0 / 0 (threshold AtMost 0.002)
- seed 29, C8 V-torus yaw 53: guard silhouette IoU worsening = -0 / -0 / -0 (threshold AtMost 0.002)
- seed 29, C8 V-torus yaw 53: guard depth values differing = 0 / 0 / 0 (threshold Exactly 0)

Input hashes (FNV-1a 64 of fixture files, serialized scene and rotation; seed 17 versus seed 29):

- seed 17, C8 V-sphere yaw 17: `436a6f638c1949aa`
- seed 17, C8 V-torus yaw 17: `bc7ef0bd250912cd`
- seed 29, C8 V-sphere yaw 17: `df8fd5d539fab862`
- seed 29, C8 V-sphere yaw 53: `8d804db3b1e41ca3`
- seed 29, C8 V-torus yaw 17: `f756c3f47337ed4f`
- seed 29, C8 V-torus yaw 53: `6c1c5e4388c0c201`

## Comparison matrix

Local prior works are cited by file and line. Papers are cited by title and by the passage that
defines the algorithm; section numbers of the external papers were not verified offline in this
repository and are left for the reviewer to confirm. "This kernel" paths are in this repository.

| Comparator | Representation | LOD / sampling | Rasterization | Morph / correspondence | Scripting | What this kernel reuses | Specific delta |
|---|---|---|---|---|---|---|---|
| Potree octree / LOD (Schütz, *Potree: Rendering Large Point Clouds in Web Browsers*, 2016; nested octree of Schütz, Ohrhallinger, Wimmer, CGF 2020) | Stored points in an octree; each node holds a subsample of its region | Node selection by projected size and a point budget (passage: multi-resolution octree rendering) | GL point sprites, adaptive point size | None | None | Hierarchical node selection by projected size against a sample budget: `budget.wgsl:70-116` (`measure`) | The leaves are equal-mass atoms of baked prims and a point is an address `(object, leaf, j)` evaluated on demand; storage is the atlas, not `N` points (`N`, resident prims and samples drawn are reported as three numbers). Exactness of the budget split is C3; Potree enumerates stored points, C6 enumerates implicit sample ordinals by leaf. |
| Schütz, Kerbl, Wimmer, *Rendering Point Clouds with Compute Shaders and Vertex Order Optimization*, CGF 2021 | Stored vertex buffers of billions of points | Rendering every stored point; vertex order optimization | Compute shader, one thread per point, 64-bit `atomicMin/Max` packing depth (high bits) and colour (low bits) into a visibility buffer; a second blended variant for quality: a depth pass, then averaging every point within a depth tolerance of the nearest | None | None | The 64-bit atomic depth+colour visibility buffer: `crates/pck-gpu/src/shaders/raster.wgsl:211,225`, `targets.wgsl:12-20` follow it; reused as is | The input points are generated in the same dispatch by evaluating addresses (`point.wgsl`), so there is no vertex buffer and no vertex-order optimization (not implemented, not claimed). The rasterization algorithm is not a contribution here; C7 refines their tolerance averaging by a facing bit (their averaging is the C7 baseline) and C6 concerns the enumeration of implicit samples, which stored vertex buffers do not have. |
| Nanite-style cluster LOD (Karis, Stubbe, Wihlidal, *A Deep Dive into Nanite Virtualized Geometry*, SIGGRAPH 2021 Advances in Real-Time Rendering; passages: cluster hierarchy with error-driven cuts, software rasterization of small triangles into a 64-bit visibility buffer) | Triangle clusters in a DAG with simplification error | Per-cluster error-driven LOD cut, crack-free across levels | Hardware and software raster into a visibility buffer with 64-bit atomics | None | Material graph (not compared) | Cull-and-select per hierarchy node, 64-bit visibility atomics | Our hierarchy is an equal-mass atom tree over baked surface prims with a per-object level and a proxy surfel per node (`docs/ARCHITECTURE.md:241-252`); there is no error-driven cluster DAG, no crack handling and no claim to match Nanite's geometry quality. |
| 3D Gaussian splatting (Kerbl, Kopanas, Leimkühler, Drettakis, SIGGRAPH 2023; passages: differentiable 3D Gaussians, adaptive density control, fast differentiable rasterizer) | Explicit anisotropic Gaussians optimized from images | Density control by cloning and splitting during optimization | Tile-based depth-sorted alpha blending | None | None | Point-based splatting concept; HQ additive/weighted accumulation is a separate path | No learned or optimized representation, no view-dependent radiance; surfaces come from imported meshes and point clouds. Not a quality or speed competitor. |
| `prior-art/cube_diamond.html` | `N` random points per shape, area-weighted triangles plus edge share (`:73-93`, `Math.random` at `:78,:104`) | Fixed `N`; no LOD | WebGL points with additive blend (`:128`, `:139`, `:167`, `:208`) | Pairing by sorted key: height band then angle (`:91-92`); `mix(aCube, aDia, e)` in the vertex shader (`:117`) with per-point delay seed `aSeed.w` and burst along `aSeed.xyz` (`:104`, `:112-124`) | Fixed shader, timeline `morphAt` (`:191-197`) | The easing and delay law `l = clamp(t(1+d) - w d)`, `e = l^3(l(6l-15)+10)`, burst `seed.xyz sin(pi e)` is reused literally in the R point program (`crates/pck-engine/src/workloads/common.rs:85-92`) | Arbitrary pairs through assignment-based transport (C2) instead of a sort key; point program is a per-object script compiled to bytecode, VM or specialized shader; implicit evaluation instead of `N` stored points. |
| `prior-art/generative.html` | Procedural generators `GEN[kind]` sampled with `Math.random` (`:51`, `:70`, `:169`) | Fixed `N` | WebGL points, additive (`:226`, `:262`, `:309`) | Centre and fit (`:169-180`), sorted key (`:188`), `mix(aFrom, aTo, e)` (`:206`) | Fixed shader; shapes swapped on a timer (`:296-308`) | The same morph law as above (not its random generators: the look tests feed their generated surfaces in as inputs) | As for `cube_diamond.html`; generated shapes become baked atlases with equal-mass atoms. |
| `prior-art/pointcloud-morph` (`pc_morph`) | ~220k stored unit directions; each shape is a radial function of direction (`geometry.py:41-54`: `cube_radius`, `octa_radius`) | Fixed count | Additive 1 px splat plus a 5x5 glow via `index_add_` and `conv2d` (`render.py:92-98`) then tone map | Shared direction index; per-point stagger by height plus jitter (`geometry.py:56-66`), eased `morph_s` (`:73-85`), overshoot (`:87-94`) | Fixed timeline in `driver.py` | The idea of a staggered, eased, overshooting per-point schedule (expressible in the point program) | Works for any source/target pair, not only star-shaped radial shapes; transport is solved, not implied by a shared parameterization; scripts per object; GPU evaluation of implicit points. |

## Not claimed

- Porting a point renderer to the GPU, wgpu or WGSL; the compute-shader point rasterization and its
  64-bit atomic visibility buffer (Schütz et al. 2021, Nanite) are reused, not invented here.
- Larger `N`: `N = 2^P x 2^q` counts addressable logical points; it is never the number of stored
  points, drawn samples or distinct visible pixels.
- The number of import or export formats, procedural generators or ISA ops.
- Splitting the budget or the frame into passes (measure, blocksum, scan, count, layout, emit):
  the same prefix-sum allocation split into stages. Only the exactness invariant of C3 is claimed.
- Owen scrambling, Laine-Karras hash permutations and van der Corput sequences as such (Owen 1997;
  Laine and Karras 2011; Burley, *Practical Hash-based Owen Scrambling*, JCGT 2020); C1 claims their
  use as an address-to-sample order for implicit point sets with Morton leaf coordinates.
- The Hungarian algorithm and the multiscale exact-block matching (an engineering speed-up of C2's solver for large `M`) as algorithms; C2 claims the
  equal-mass atom formulation and its measured cost against index and Hilbert pairing.
- Error diffusion as a technique (Floyd and Steinberg 1976); constant-pool specialization as a
  technique (partial evaluation); composing permutations. C3-C5 claim the stated invariants and
  measured benefits only.
- A coarser bake rule (`prims_per_leaf = 1`) is a tuning, not a contribution; the multiscale exact-block transport is an engineering speed-up of C2's solver for large `M` and is part of C2, not a separate contribution.
- Streaming of sources larger than memory.
- Semantic part correspondences: correspondences are optimal-transport assignments of equal-mass atoms, not semantic parts.
- Visual quality equal to triangle rasterization outside the measured V and M metrics, and any
  absolute speed claim not measured by `pck bench`.
