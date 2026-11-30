#!/usr/bin/env python3
"""Generate docs/BENCHMARKS.md and the run log from an evidence directory.

Usage:
    python tools/make_benchmarks_md.py --evidence <dir> --out docs/BENCHMARKS.md [--runlog <path>]

Every row of every report is classified, by an explicit reviewed table in this file, as

* DETERMINISTIC: bit-reproducible given the build and the seed (counts, hashes, exact comparisons,
  errors against an oracle, image metrics, storage bytes, valid-sample counts, pass/fail of exact
  checks). These rows are printed with value, threshold, comparison and result and are claims.
* TIMING: anything derived from wall or GPU time, the scheduler, clocks, other processes or the
  hardware configuration. A gated TIMING row is printed WITHOUT its measured value, only as
  "meets threshold" / "DOES NOT MEET threshold" of the evidence run; a TIMING information row is
  not printed in the document at all. The full values go to the run log (`--runlog`, default
  `<evidence>/RUNLOG.md`), which is explicitly not a set of claims.

A row whose metric matches no rule is a hard error, so a new metric cannot slip in unclassified.
The document is a pure function of `environment.json`, `summary.json` and the report JSON files.
Standard library only.
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_evidence  # noqa: E402  (step table and command builder)

DET = "DETERMINISTIC"
TIME = "TIMING"

COMPARE_TEXT = {"AtLeast": ">=", "AtMost": "<=", "Exactly": "==", "Info": "info"}
SCALE_RE = re.compile(r"logical points|resident prims|sample budget|cap B|samples / frame", re.I)


# ---------------------------------------------------------------------------------------------
# Classification table. Per step: ordered (regular expression on the metric name, class). The
# first match wins. Lists are shared between steps only where the steps print the same rows.
# ---------------------------------------------------------------------------------------------

# Workload R / D / sweep rows (frame-loop benchmarks).
FRAME_TIMING = [
    (r"\bfps\b", TIME),
    (r"completion p\d+", TIME),
    (r"[Gg][Pp][Uu] frame p\d+", TIME),
    (r"[Cc][Pp][Uu] (step|render|frame) p\d+", TIME),
    (r"^J = ", TIME),
    (r"^J over runs", TIME),
    (r"pacing", TIME),
    (r"^paced sleep", TIME),
    (r"^frames later than", TIME),
    (r"^GPU (graphics clock|performance state)", TIME),
    (r"^other-process GPU load", TIME),
    (r"^(disturbed|runs disturbed)", TIME),
    (r"^idle before warm-up", TIME),
    (r"^warm-up", TIME),
    (r"^process priority class", TIME),
    (r"^unpaced ", TIME),
    (r"^profiler dropped frames", TIME),
    (r"^GPU raster timings recorded", TIME),
    (r"samples/s", TIME),
    (r"raster-dispatch GPU seconds", TIME),
    (r"^run script seconds", TIME),
    (r"^chosen (hierarchy level|backend)", TIME),
    (r"^(groups|jit_groups|distinct programs)", TIME),
    (r"^ledger peak bytes$", DET),
]
FRAME_DET = [
    (r"^selection level \d+ (satisfies constraints|objects missing a hit|hit mask fraction)$", DET),
    (r"^selection (level \d+|backend \w+) completion", TIME),
    (r"^(min issued / B|max issued / B|min visible / pixels)$", DET),
    (r"^total (overflow|proxy samples)$", DET),
    (r"^objects missing a depth hit", DET),
    (r"^combined hit mask fraction", DET),
    (r"^device errors during validity cycle$", DET),
    (r"^(logical points|resident prims|sample budget B|cap B)", DET),
    (r"^changed pixels", DET),
    (r"^distinct (\(morph, multiplier\) states|script source texts)", DET),
    (r"^objects whose captured sample count differs", DET),
    (r"^issued samples difference$", DET),
    (r"^samples checked$", DET),
    (r"^max relative view-depth error vs CPU$", DET),
    (r"^pixel mismatches", DET),
    (r"^addresses rejected by the CPU reference$", DET),
    (r"^exact pixel fraction$", DET),
    (r"^phases captured$", DET),
    (r"^duplicates \(records - distinct\)", DET),
    (r"^distinct / B", DET),
    (r"^distinct <= issued", DET),
    (r"^T numerator: sum of valid distinct samples", DET),
    (r"^mean distinct samples / frame$", DET),
    (r"^requested backend actually ran$", DET),
    (r"^mean \|image\(", DET),
    (r"^\|mean_[RB]\(", DET),
    (r"^mean \|image\(normal\)", DET),
    (r"^(source|target) mesh coverage \(CPU projection\)", DET),
]
SWEEP_RULES = [
    (r"^wall completion", TIME),
    (r"^points measured on a different pacing grid$", TIME),
    (r"^GPU frame (max\(|p\d+)", TIME),
    (r"^mean (issued|valid distinct) samples / frame", DET),
    (r"^ledger live bytes", DET),
    (r"^integer mismatches$", DET),
    (r"^max abs error ", DET),
    (r"^order dependence$", DET),
    (r"^largest index probed", DET),
    (r"^addresses probed$", DET),
    (r"^relative spread of mean (issued|valid distinct)", DET),
]
CEILING_RULES = [
    (r"^valid distinct samples$", DET),
    (r"^samples issued by the budget pass$", DET),
    (r"^work items$", DET),
    (r"^capture records minus distinct samples$", DET),
    (r"^descriptor samples minus capture samples", DET),
    (r"^direct kernel samples (whose|landing in a different pixel)", DET),
    (r"^product samples missing from the direct kernel$", DET),
    (r"^pixels with a depth-key tie", DET),
    (r"^atomic kernel pixels differing from the direct kernel$", DET),
    (r"^direct kernel pixels", DET),
    (r"samples/s", TIME),
    (r"^T_[jv]", TIME),
    (r"^C(_direct)? ", TIME),
    (r"^C source", TIME),
    (r"^prior ceiling", TIME),
]
L_RULES = [
    (r"seconds", TIME),
    (r"^peak working set", TIME),
    (r"^bake worker threads", TIME),
    (r"^process CPU time / wall time", TIME),
    (r"^system-wide logical CPUs", TIME),
    (r"^bake CPU samples", TIME),
    (r"^(triangles|vertices|points) imported$", DET),
    (r"^(imported|baked) bounds max abs diff$", DET),
    (r"^baked area relative diff$", DET),
    (r"^input area$", DET),
    (r"^prims per leaf$", DET),
    (r"^baked (geometry prims|prims|bounds margin)", DET),
    (r"^input ids not represented$", DET),
    (r"^strip primitives$", DET),
    (r"^reference covered pixels$", DET),
    (r"^resolved depth on covered pixels$", DET),
    (r"^ledger peak GiB$", DET),
    (r"^pixels with depth$", DET),
]
SPEEDUP_RULES = [
    (r"^median (bake|import) seconds", TIME),
    (r"^bake speedup", TIME),
    (r"worker threads", TIME),
    (r"^logical CPUs", TIME),
]
MEMORY_RULES = [
    (r"^adapter dedicated memory", TIME),
    (r"^frames rendered$", DET),
    (r"^pixels with depth$", DET),
    (r"^ledger (peak GiB|live GiB)", DET),
    (r"^refusal budget GiB$", DET),
    (r"^typed budget error returned$", DET),
]
OVERFLOW_RULES = [
    (r"^(clean|forced|reduced|restored) ", DET),
    (r"^(sample budget B|max issued / B)$", DET),
    (r"^dropped work items", DET),
    (r"^device errors", DET),
    (r"^guard words", DET),
    (r"^bytes differing from the clean run", DET),
]
ABLATION_RULES = [
    (r"GPU frame time", TIME),
    (r"^input hash", DET),
    (r"^reference-covered pixels G$", DET),
    (r"^sample cap", DET),
    (r"^(candidate|baseline) ", DET),
    (r"^benefit (raw hole fraction|transport cost D|shaded PSNR dB)", DET),
    (r"^index pairing D", DET),
    (r"^(guard|invariant) ", DET),
    (r"^distinct (script source texts|shape programs)$", DET),
    (r"^pipelines compiled", DET),
    (r"^PSNR (of candidate|>=)", DET),
    (r"^captured samples", DET),
]
CONVERGENCE_RULES = [
    (r"^mean MSE at f=", DET),
    (r"^PSNR at f=", DET),
    (r"^doublings where mean MSE increased$", DET),
    (r"^PSNR\(f=", DET),
    (r"^accumulated frames identical", DET),
    (r"^frames whose sample address set repeats", DET),
    (r"^distinct addresses in the frame-", DET),
]
G5_RULES = [
    (r"^pacing interval ms$", TIME),
    (r"^(unloaded|loaded) completion", TIME),
    (r"^upload MiB per frame$", TIME),
    (r"^slowest", TIME),
    (r"^load window", TIME),
    (r"^intervals inside the window$", TIME),
    (r"interval during load", TIME),
    (r"^frames rendered while the job was running$", TIME),
    (r"^probes skipped on a stage boundary$", TIME),
    (r"^worst deviation$", TIME),
    (r"^objects (\d+\.\.\d+ )?deviating from own schedule", DET),
    (r"^object probes made", DET),
    (r"^paused object", DET),
    (r"^post-release probes", DET),
    (r"^distinct deviating objects recorded$", DET),
    (r"^asset attached and drawn$", DET),
    (r"^steps ", DET),
    (r"^logged deliveries and signals$", DET),
]
M_RULES = [
    (r"^(raw depth key|resolved depth|resolved colour|final pixel) bytes differing$", DET),
    (r"^duplicate or missing targets$", DET),
    (r"^(cost D|optimal cost D\*)", DET),
    (r"^local index / target leaf mismatches$", DET),
    (r"^t=", DET),
    (r"^gap D / D\*", DET),
    (r"^completed[: ]", DET),
    (r"^first settled ", DET),
    (r"^settled ", DET),
    (r"^leaves moved by the shuffle$", DET),
    (r"^seed words changed", DET),
    (r"^max \|pos\(t=", DET),
    (r"^ident_leaf != composed transports$", DET),
    (r"^captured samples in ", DET),
    (r"^sample bounds vs recipe", DET),
    (r"^probed (captured samples|addresses)$", DET),
    (r"^pre-completion ", DET),
    (r"^union height", DET),
]
PATCHES_RULES = [
    (r"^centre output red", DET),
    (r"^max channel code error", DET),
]
V_RULES = [
    (r"^(reference G pixels|product S pixels|S pixels outside G|G pixels outside S)$", DET),
    (r"^Q over interior only", DET),
    (r"^(hole fraction h|silhouette IoU I|shaded PSNR Q|raw pre-fill coverage)", DET),
    (r"^issued samples", DET),
    (r"^logical points log", DET),
    (r"^silhouette columns outside the frame", DET),
    (r"^foreground height", DET),
    (r"^motion worst-frame", DET),
    (r"^motion temporal error", DET),
    (r"^duplicated consecutive frames$", DET),
    (r"^depth agreement", DET),
    (r"^(front-exclusive|back-exclusive|overlap) region pixels$", DET),
    (r"^back-layer leakage pixels$", DET),
    (r"^reference mask height", DET),
    (r"^EDL (step-band pixels|darkening)", DET),
    (r"^step-band", DET),
    (r"^bytes differing after toggling EDL back$", DET),
]

STEP_RULES = {
    "verify-v": V_RULES,
    "verify-v-noint64": V_RULES,
    "verify-patches": PATCHES_RULES,
    "verify-convergence": CONVERGENCE_RULES,
    "verify-m": M_RULES,
    "verify-g5": G5_RULES,
    "verify-ablation-17": ABLATION_RULES,
    "verify-ablation-29": ABLATION_RULES,
    "bench-ceiling": CEILING_RULES,
    "bench-sweep": SWEEP_RULES + FRAME_TIMING + FRAME_DET,
    "bench-overflow": OVERFLOW_RULES,
    "bench-l-2-10": L_RULES,
    "bench-l-10-50": L_RULES,
    "bench-l-speedup": SPEEDUP_RULES,
    "bench-memory-6": MEMORY_RULES,
    "bench-memory-9": MEMORY_RULES,
}
for _s in ("bench-r-jit-1080", "bench-r-vm-1080", "bench-r-jit-2160",
           "bench-d-64", "bench-d-256", "bench-d-1000", "bench-d-10000"):
    STEP_RULES[_s] = FRAME_TIMING + FRAME_DET

# A deterministic rule that matches a name containing one of these words is a rule error: the
# row would be a time-derived number printed as a claim. Exempt names are listed explicitly.
DET_GUARD = re.compile(r"\b(ms|fps|MHz|clock|wall|GPU frame|CPU frame|samples/s|seconds)\b|completion p\d+")
DET_GUARD_EXEMPT = {"loop seconds"}

_COMPILED = {s: [(re.compile(p), c) for p, c in rules] for s, rules in STEP_RULES.items()}


class ClassifyError(Exception):
    """A row matched no classification rule, or a rule contradicts the guard."""


def classify(step, metric):
    """DET or TIME for a metric of a step; raises ClassifyError when no rule matches."""
    rules = _COMPILED.get(step)
    if rules is None:
        raise ClassifyError("step %r has no classification rules" % step)
    for rx, cls in rules:
        if rx.search(metric):
            if cls == DET and DET_GUARD.search(metric) and metric not in DET_GUARD_EXEMPT:
                raise ClassifyError("step %s: deterministic rule matches time-like metric %r" % (step, metric))
            return cls
    raise ClassifyError("step %s: no classification rule for metric %r" % (step, metric))


# ---------------------------------------------------------------------------------------------


def fmt(v):
    """Value with 6 significant digits."""
    if v is None:
        return "n/a"
    if isinstance(v, float) and v != v:
        return "NaN"
    if isinstance(v, str):
        return v
    return format(v, ".6g")


def esc(s):
    """Escape text for a markdown table cell."""
    return str(s).replace("|", "\\|").replace("\n", " ")


def result(row):
    """pass / FAIL / info exactly as the rubric comparison decides."""
    if row.get("compare") == "Info":
        return "info"
    return "pass" if run_evidence.row_passes(row) else "FAIL"


def timing_result(row):
    """Result text of a gated TIMING row of the evidence run."""
    return "meets threshold" if run_evidence.row_passes(row) else "DOES NOT MEET threshold"


def load_json(path):
    """Parsed JSON or None."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


class Evidence:
    """Everything read from one evidence directory, with every row classified."""

    def __init__(self, root):
        self.root = root
        self.env = load_json(os.path.join(root, "environment.json"))
        summ = load_json(os.path.join(root, "summary.json")) or {}
        self.quick = summ.get("quick")
        self.steps = {s["step"]: s for s in summ.get("steps", [])}
        self._reports = {}
        for step in self.steps:
            reps = []
            for rel, data in run_evidence.collect_reports(os.path.join(root, step)):
                rows = []
                for r in data["rows"]:
                    rows.append(dict(r, cls=classify(step, r["metric"]), report=data["name"], step=step))
                reps.append((rel, dict(data, rows=rows)))
            self._reports[step] = reps

    def reports(self, step):
        """[(relative file, report dict)] for a step, empty when not run."""
        return self._reports.get(step, [])

    def rows(self, step):
        """Every classified row of a step."""
        return [r for _f, rep in self.reports(step) for r in rep["rows"]]

    def counts(self, step):
        """(deterministic rows, gated timing rows, timing information rows)."""
        d = g = i = 0
        for r in self.rows(step):
            if r["cls"] == DET:
                d += 1
            elif r["compare"] == "Info":
                i += 1
            else:
                g += 1
        return d, g, i


def doc_rows(rows):
    """Rows that appear in the claims document: every DETERMINISTIC row and every gated TIMING row."""
    return [r for r in rows if r["cls"] == DET or r["compare"] != "Info"]


def table(rows):
    """Markdown table of document rows (value only for DETERMINISTIC rows)."""
    out = ["| Report | Case | Metric | Class | Value | Threshold | Compare | Result |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        det = r["cls"] == DET
        out.append("| " + " | ".join([
            esc(r.get("report", "")), esc(r["case"]), esc(r["metric"]),
            "deterministic" if det else "timing",
            fmt(r["value"]) if det else "not stated",
            fmt(r["threshold"]), COMPARE_TEXT.get(r["compare"], esc(r["compare"])),
            result(r) if det else timing_result(r)]) + " |")
    return "\n".join(out) + "\n"


def step_block(ev, step, title=None, filt=None):
    """Heading, run status and the document rows of one step (or `not run`)."""
    head = "### %s%s\n" % (step, " (%s)" % title if title else "")
    if step not in ev.steps:
        return head + "\n`not run`\n"
    s = ev.steps[step]
    d, g, i = ev.counts(step)
    out = [head, "Exit code %s; report files: %s. Rows: %d deterministic, %d gated timing, "
           "%d timing information (run log only).\n" % (
               s["exit_code"], ", ".join("`%s`" % f for f in s["report_files"]) or "none", d, g, i)]
    rows = [r for r in doc_rows(ev.rows(step)) if filt is None or filt(r)]
    out.append(table(rows) if rows else "No rows to print.\n")
    return "\n".join(out)


def section_claims():
    """What this document claims."""
    return """## What this document claims

- **Deterministic results are claims to reproduce exactly.** A deterministic row (a count, a hash,
  an exact comparison, an error against an oracle, a PSNR / IoU / coverage figure, a storage size, a
  valid-sample count, the pass or fail of an exact check) is bit-reproducible given the build and the
  seed. Its value, threshold, comparison and result are printed below, and a re-run must reproduce
  the value.
- **For time-dependent metrics the claim is only that the stated threshold is met** at the shipping
  defaults on the stated hardware. A time-dependent metric is anything derived from wall or GPU time,
  the scheduler, clocks or other processes: frame rates, milliseconds, percentiles and their ratios
  (J), CPU shares, spreads, throughputs, ratios to a ceiling, speedups, seconds, late-frame
  fractions, load, clock and performance-state readings, peak working set, idle gaps, warm-up
  durations and the choices made from them. Such rows appear below with their threshold and with
  `meets threshold` or `DOES NOT MEET threshold` for the evidence run, and without the measured
  value. Time-dependent information rows (no threshold) are not printed at all.
- **The measured values of the evidence run are a run log, not claims.** They are in
  `evidence/RUNLOG.md`. They vary with the scheduler and the device clock state by more than any
  reproduction tolerance: in re-runs of the same benchmarks on the same configuration a published
  CPU frame share of 0.1506 was observed as 0.1982 (+31.7%), a GPU frame p50 of 1.0056 ms as 1.2800
  ms (a lightly loaded card lowers its clock), an N-sweep GPU spread of 0.1141 as 0.0515, and a
  late-frame fraction of 0 as 0.00093. No implementation can reproduce such quantities within 15
  percent run to run, so they are not advertised as numbers.
- A row that `DOES NOT MEET threshold` is listed in the final table; failures are never filtered.
- `not run` marks a step that the evidence directory has no record of.
"""


def section_environment(ev):
    """Environment and provenance section."""
    out = ["## Environment and provenance\n"]
    if not ev.env:
        return out[0] + "\n`not run` (no `environment.json`).\n"
    out.append("| Field | Value |\n|---|---|")
    for k, v in ev.env.items():
        out.append("| %s | %s |" % (esc(k), esc(fmt(v) if isinstance(v, float) else v)))
    if ev.quick:
        out.append("\nThis evidence came from a `--quick` smoke run; it is not acceptance evidence.")
    return "\n".join(out) + "\n"


def section_reproduce(ev):
    """Exact command per step."""
    out = ["## How to reproduce\n",
           "Run `python tools/run_evidence.py --out evidence` after `cargo build --release --workspace`, "
           "then `python tools/make_benchmarks_md.py --evidence evidence --out docs/BENCHMARKS.md`. "
           "Commands below are the full-length runs (`--out` is `evidence/<step>`).\n",
           "| Step | Command | Status |", "|---|---|---|"]
    for e in run_evidence.step_table():
        cmd = " ".join(run_evidence.build_command("pck", "evidence", e, False))
        out.append("| `%s` | `%s` | %s |" % (e[0], cmd, "run" if e[0] in ev.steps else "not run"))
    return "\n".join(out) + "\n"


def section_classification(ev):
    """Row counts per class per step."""
    out = ["## Row classification\n",
           "Every row of every report is classified by the table in `tools/make_benchmarks_md.py`; a row "
           "without a rule stops the generator.\n",
           "| Step | Deterministic rows | Timing rows, gated | Timing rows, information (run log only) |",
           "|---|---|---|---|"]
    for e in run_evidence.step_table():
        if e[0] in ev.steps:
            d, g, i = ev.counts(e[0])
            out.append("| `%s` | %d | %d | %d |" % (e[0], d, g, i))
        else:
            out.append("| `%s` | not run | not run | not run |" % e[0])
    return "\n".join(out) + "\n"


def section_scale(ev):
    """Logical / resident / sampled counts, three separately labelled numbers per workload."""
    out = ["## Scale statement\n",
           "Three different quantities, never merged: **logical points** are addressable addresses "
           "`(object, leaf atom, j)`; **resident prims** are what is stored on the device; "
           "**samples per frame** are bounded by the per-frame cap B (B is a cap; the issued count is "
           "what the budget pass scheduled and the valid distinct count is reported separately). Rows "
           "below are copied from the reports that carry them.\n"]
    for step in ["bench-r-jit-1080", "bench-r-vm-1080", "bench-r-jit-2160", "bench-sweep",
                 "bench-d-64", "bench-d-256", "bench-d-1000", "bench-d-10000"]:
        out.append(step_block(ev, step, filt=lambda r: bool(SCALE_RE.search(r["metric"]))))
    return "\n".join(out)


def section_performance(ev):
    """Performance thresholds and deterministic validity rows."""
    out = ["## Performance\n",
           "Time-dependent rows show only whether the threshold was met in the evidence run; "
           "deterministic validity rows are claims.\n",
           "### Throughput ceilings\n",
           step_block(ev, "bench-ceiling").replace("### bench-ceiling\n", "", 1),
           "### R: interactive rendering\n"]
    for step, title in [("bench-r-jit-1080", "1080p JIT"), ("bench-r-vm-1080", "1080p VM"),
                        ("bench-r-jit-2160", "2160p JIT")]:
        out.append(step_block(ev, step, title))
    out.append("### D: scripted dynamics ladder\n")
    for step in ["bench-d-64", "bench-d-256", "bench-d-1000", "bench-d-10000"]:
        out.append(step_block(ev, step))
    out.append("### N sweep\n")
    out.append(step_block(ev, "bench-sweep"))
    return "\n".join(out)


def section_scalability(ev):
    """L, memory, overflow."""
    out = ["## Scalability\n", "### L: import and bake\n"]
    for step in ["bench-l-2-10", "bench-l-10-50", "bench-l-speedup"]:
        out.append(step_block(ev, step))
    out.append("### Memory budgets\n")
    for step in ["bench-memory-6", "bench-memory-9"]:
        out.append(step_block(ev, step))
    out.append("### Work-item overflow\n")
    out.append(step_block(ev, "bench-overflow"))
    return "\n".join(out)


def section_fidelity(ev):
    """V, patches, convergence, M, portable path."""
    out = ["## Fidelity\n"]
    for step, title in [("verify-v", "V rows per case"),
                        ("verify-v-noint64", "V on the portable (no 64-bit atomics) path"),
                        ("verify-patches", "patches"), ("verify-convergence", "convergence"),
                        ("verify-m", "M: morph")]:
        out.append(step_block(ev, step, title))
    return "\n".join(out)


def section_async(ev):
    """G5."""
    return "## Async (G5)\n\n" + step_block(ev, "verify-g5")


def section_ablation(ev):
    """Seeds 17 and 29 side by side."""
    out = ["## Ablations\n", "Seed 17 and seed 29 side by side, one row per (case, metric). "
           "Time-dependent rows show the result only.\n"]
    data, order, missing = {}, [], []
    for seed in ("17", "29"):
        step = "verify-ablation-" + seed
        if step not in ev.steps:
            missing.append(step)
            continue
        for r in doc_rows(ev.rows(step)):
            key = (r["case"], r["metric"])
            if key not in data:
                data[key] = {}
                order.append(key)
            data[key][seed] = r
    for m in missing:
        out.append("`%s`: `not run`\n" % m)
    if not order:
        return "\n".join(out)
    out.append("| Case | Metric | Class | Threshold | Compare | Seed 17 value | Seed 17 | Seed 29 value | Seed 29 |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for key in order:
        d = data[key]
        ref = d.get("17") or d.get("29")
        det = ref["cls"] == DET
        cells = [esc(key[0]), esc(key[1]), "deterministic" if det else "timing", fmt(ref["threshold"]),
                 COMPARE_TEXT.get(ref["compare"], esc(ref["compare"]))]
        for seed in ("17", "29"):
            r = d.get(seed)
            if r is None:
                cells += ["not run", "not run"]
            else:
                cells += [fmt(r["value"]), result(r)] if det else ["not stated", timing_result(r)]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def section_failing(ev):
    """Every failing row across all steps (values only for deterministic rows)."""
    out = ["## Failing rows\n"]
    rows = []
    for step in ev.steps:
        rows += [r for r in ev.rows(step) if not run_evidence.row_passes(r)]
    failed_to_run = [s["step"] for s in ev.steps.values() if s["exit_code"] not in (0, 1)
                     or (s["exit_code"] != 0 and not s["report_files"])]
    if failed_to_run:
        out.append("Steps that failed to run: %s.\n" % ", ".join("`%s`" % s for s in failed_to_run))
    if not ev.steps:
        out.append("No step was run, so no row has been measured.\n")
    elif not rows:
        out.append("There are no failing rows in the steps that were run.\n")
    else:
        out.append(table([dict(r, report="%s / %s" % (r["step"], r["report"])) for r in rows]))
    not_run = [e[0] for e in run_evidence.step_table() if e[0] not in ev.steps]
    if not_run:
        out.append("Steps not run: %s.\n" % ", ".join("`%s`" % s for s in not_run))
    return "\n".join(out)


def build(ev):
    """The claims document."""
    parts = [
        "<!-- Generated by tools/make_benchmarks_md.py from a run of tools/run_evidence.py. Do not edit by hand. -->\n",
        "# Benchmarks\n",
        "This file is generated by `tools/make_benchmarks_md.py` from a run of `tools/run_evidence.py` "
        "and must not be edited by hand. Values are printed with 6 significant digits.\n",
        section_claims(), section_environment(ev), section_reproduce(ev), section_classification(ev),
        section_scale(ev), section_performance(ev), section_scalability(ev), section_fidelity(ev),
        section_async(ev), section_ablation(ev), section_failing(ev),
    ]
    return "\n".join(parts)


def build_runlog(ev):
    """The run log: every row with its value. Not claims."""
    out = ["Measurements of one run on one machine. Not claims.\n",
           "# Run log\n",
           "Generated by `tools/make_benchmarks_md.py` from the evidence directory. Every row of every "
           "report is listed with its measured value, class and result. The claims are in "
           "`docs/BENCHMARKS.md`.\n"]
    if ev.env:
        out.append("## Environment\n\n| Field | Value |\n|---|---|")
        for k, v in ev.env.items():
            out.append("| %s | %s |" % (esc(k), esc(fmt(v) if isinstance(v, float) else v)))
        out.append("")
    for e in run_evidence.step_table():
        step = e[0]
        out.append("## %s\n" % step)
        if step not in ev.steps:
            out.append("`not run`\n")
            continue
        s = ev.steps[step]
        out.append("Command: `%s`\n\nExit code %s, %s s wall.\n" % (" ".join(s["command"]), s["exit_code"], fmt(s["seconds"])))
        for rel, rep in ev.reports(step):
            out.append("### %s (`%s`)\n" % (rep["name"], rel))
            out.append("| Case | Metric | Class | Value | Threshold | Compare | Result |\n|---|---|---|---|---|---|---|")
            for r in rep["rows"]:
                out.append("| " + " | ".join([
                    esc(r["case"]), esc(r["metric"]), "deterministic" if r["cls"] == DET else "timing",
                    fmt(r["value"]), fmt(r["threshold"]),
                    COMPARE_TEXT.get(r["compare"], esc(r["compare"])), result(r)]) + " |")
            out.append("")
            if rep.get("notes"):
                out.append("Notes:\n\n" + "\n".join("- " + esc(n) for n in rep["notes"]) + "\n")
    return "\n".join(out)


def write(path, text):
    """Write text with LF endings, creating the parent directory."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def main():
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evidence", required=True, help="evidence directory from run_evidence.py")
    ap.add_argument("--out", required=True, help="claims markdown file to write")
    ap.add_argument("--runlog", default=None, help="run log markdown file (default <evidence>/RUNLOG.md)")
    args = ap.parse_args()
    try:
        ev = Evidence(args.evidence)
    except ClassifyError as e:
        sys.exit("classification error: %s" % e)
    write(args.out, build(ev))
    write(args.runlog or os.path.join(args.evidence, "RUNLOG.md"), build_runlog(ev))
    return 0


if __name__ == "__main__":
    sys.exit(main())
