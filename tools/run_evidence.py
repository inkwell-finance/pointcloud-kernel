#!/usr/bin/env python3
"""Run the complete PCK measurement set with the release binary and collect the evidence.

Every step runs sequentially (timing needs an idle GPU) with its own output directory
`<out>/<step>`, a tee'd `log.txt`, exit code and wall seconds. `environment.json` is written
before the first step and `summary.json` after the last. The exit code is non-zero when any
step failed to run (a failing row is recorded, not hidden, and does not stop later steps).

Standard library only.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

# Short timing flags used by --quick for commands that have them.
QUICK_TIMING = ["--frames", "30", "--seconds", "1", "--runs", "1", "--warmup", "10"]


def step_table():
    """Return [(name, args_after_pck, takes_timing_flags, extra_quick_flags)] in run order."""
    t = True
    f = False
    return [
        ("verify-v", ["verify", "v"], f, []),
        ("verify-patches", ["verify", "patches"], f, []),
        ("verify-convergence", ["verify", "convergence"], f, []),
        ("verify-m", ["verify", "m"], f, []),
        ("verify-ablation-17", ["verify", "ablation", "--seed", "17"], f, []),
        ("verify-ablation-29", ["verify", "ablation", "--seed", "29"], f, []),
        ("verify-v-noint64", ["verify", "v", "--no-int64"], f, []),
        # RUBRIC line 67: C includes the prior same-device same-workload reviewer ceiling
        # (round 1: direct kernel 4.29489e9 samples/s at 128 x 1).
        ("bench-ceiling", ["bench", "ceiling", "--prior-ceiling", "4.29489e9"], f, ["--repeats", "1"]),
        ("bench-r-jit-1080", ["bench", "r", "--exec", "jit"], t, []),
        ("bench-r-vm-1080", ["bench", "r", "--exec", "vm"], t, []),
        ("bench-r-jit-2160", ["bench", "r", "--exec", "jit", "--width", "3840", "--height", "2160"], t, []),
        ("bench-sweep", ["bench", "sweep"], t, []),
        ("bench-d-64", ["bench", "d", "--k", "64"], t, []),
        # G5 must use the level and backend that the D(64) benchmark selected and saved.
        ("verify-g5", ["verify", "g5", "--settings", "{out}/bench-d-64/d64_settings.json"], f, []),
        ("bench-d-256", ["bench", "d", "--k", "256"], t, []),
        ("bench-d-1000", ["bench", "d", "--k", "1000"], t, []),
        ("bench-d-10000", ["bench", "d", "--k", "10000"], t, []),
        ("bench-overflow", ["bench", "overflow"], f, []),
        ("bench-l-2-10", ["bench", "l", "--triangles-m", "2", "--points-m", "10"], f, []),
        ("bench-l-10-50", ["bench", "l", "--triangles-m", "10", "--points-m", "50"], f, []),
        ("bench-l-speedup", ["bench", "l", "--triangles-m", "10", "--points-m", "50", "--speedup"], f, []),
        ("bench-memory-6", ["bench", "memory", "--budget-gib", "6"], f, []),
        ("bench-memory-9", ["bench", "memory", "--budget-gib", "9"], f, []),
    ]


def build_command(pck, out, entry, quick, priority=None):
    """Full argv for one step."""
    name, args, timing, quick_extra = entry
    root = out.rstrip("/\\")
    cmd = [pck] + [a.replace("{out}", root) for a in args] + ["--out", root + "/" + name]
    if priority:
        cmd += ["--priority", priority]
    if quick:
        cmd.append("--quick")
        if timing:
            cmd += QUICK_TIMING
        cmd += quick_extra
    return cmd


def run_text(argv):
    """Stdout of a command, or None when it cannot run or fails."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def cpu_and_ram():
    """Best-effort CPU name and total RAM in bytes."""
    cpu = platform.processor() or None
    ram = None
    if sys.platform == "win32":
        out = run_text(["powershell", "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name; "
                        "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
        if out:
            lines = [x.strip() for x in out.splitlines() if x.strip()]
            if lines:
                cpu = lines[0]
            if len(lines) > 1 and lines[1].isdigit():
                ram = int(lines[1])
    else:
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        cpu = line.split(":", 1)[1].strip()
                        break
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal"):
                        ram = int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
    return cpu, ram


def sha256_file(path):
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def confinement():
    """Affinity and priority class this run (and the pck processes it starts) inherited."""
    rec = {"affinity_mask": None, "affinity_logical_cores": None, "priority_class": None}
    if os.name != "nt":
        if hasattr(os, "sched_getaffinity"):
            rec["affinity_logical_cores"] = len(os.sched_getaffinity(0))
        return rec
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                               ctypes.POINTER(ctypes.c_size_t)]
        k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k32.GetPriorityClass.restype = wintypes.DWORD
        me = k32.GetCurrentProcess()
        proc, system = ctypes.c_size_t(0), ctypes.c_size_t(0)
        if k32.GetProcessAffinityMask(me, ctypes.byref(proc), ctypes.byref(system)):
            rec["affinity_mask"] = hex(proc.value)
            rec["affinity_logical_cores"] = bin(proc.value).count("1")
        names = {0x40: "Idle", 0x4000: "BelowNormal", 0x20: "Normal", 0x8000: "AboveNormal",
                 0x80: "High", 0x100: "Realtime"}
        rec["priority_class"] = names.get(k32.GetPriorityClass(me))
    except (OSError, AttributeError, ValueError):
        pass
    return rec


def source_tree_sha256():
    """SHA-256 over the sorted (relative path, file SHA-256) list of the product source.

    Covers the manifests, lockfile, `crates/`, `tools/`, `scenes/` and `docs/RUBRIC.md` next to
    this script; build output and evidence are not part of it.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = []
    for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", os.path.join("docs", "RUBRIC.md")):
        if os.path.isfile(os.path.join(root, name)):
            files.append(name)
    for top in ("crates", "tools", "scenes"):
        for base, dirs, names in os.walk(os.path.join(root, top)):
            dirs[:] = sorted(d for d in dirs if d not in ("target", "__pycache__"))
            for n in sorted(names):
                files.append(os.path.relpath(os.path.join(base, n), root))
    digest = hashlib.sha256()
    for rel in sorted(f.replace("\\", "/") for f in files):
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(os.path.join(root, rel)).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def environment(pck, priority=None):
    """Collect the environment record."""
    cpu, ram = cpu_and_ram()
    env = {
        "utc_time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "os": platform.platform(),
        "cpu_name": cpu,
        "logical_cores": os.cpu_count(),
        "ram_bytes": ram,
        "gpu": run_text(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                         "--format=csv,noheader"]),
        "pck_path": os.path.abspath(pck),
        "pck_size_bytes": os.path.getsize(pck),
        "pck_sha256": sha256_file(pck),
        "rustc": run_text(["rustc", "-V"]),
        "git_head": None,
        "git_dirty_files": None,
        "confinement": confinement(),
        "pck_priority_flag": priority or "product default (high)",
        "source_sha256": source_tree_sha256(),
    }
    head = run_text(["git", "rev-parse", "HEAD"])
    if head:
        env["git_head"] = head
        status = run_text(["git", "status", "--porcelain"])
        env["git_dirty_files"] = len([x for x in status.splitlines() if x.strip()]) if status is not None else None
    return env


def run_step(cmd, step_dir):
    """Run one command, tee output to log.txt; return (exit_code, seconds)."""
    os.makedirs(step_dir, exist_ok=True)
    start = time.monotonic()
    code = -1
    with open(os.path.join(step_dir, "log.txt"), "w", encoding="utf-8", errors="replace") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
            code = proc.wait()
        except OSError as e:
            msg = "failed to start: %s\n" % e
            sys.stdout.write(msg)
            log.write(msg)
    return code, time.monotonic() - start


def collect_reports(step_dir):
    """Parse every SuiteReport JSON under a step directory."""
    reports = []
    for root, _dirs, files in os.walk(step_dir):
        for fn in sorted(files):
            if not fn.endswith(".json"):
                continue
            path = os.path.join(root, fn)
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and isinstance(data.get("rows"), list) and "name" in data:
                reports.append((os.path.relpath(path, step_dir).replace("\\", "/"), data))
    return reports


def row_passes(row):
    """Mirror of pck_engine::suite::Row::passed."""
    v, t, c = row.get("value"), row.get("threshold"), row.get("compare")
    if c == "Info":
        return True
    if v is None or v != v:
        return False
    if c == "AtLeast":
        return v >= t
    if c == "AtMost":
        return v <= t
    if c == "Exactly":
        return v == t
    return True


def summarize_step(entry_name, cmd, code, secs, step_dir, provenance=None):
    """Summary record for one step; `provenance` pins the binary and source it ran with."""
    files, passing, failing = [], 0, []
    for rel, data in collect_reports(step_dir):
        files.append(rel)
        for row in data["rows"]:
            if row_passes(row):
                passing += 1
            else:
                failing.append(dict(row, report=data["name"], file=rel))
    rec = {
        "step": entry_name, "command": cmd, "exit_code": code, "seconds": secs,
        "report_files": files, "rows_passing": passing, "rows_failing": len(failing),
        "failing_rows": failing,
    }
    if provenance:
        rec["provenance"] = dict(provenance,
                                 utc_time=datetime.datetime.now(datetime.timezone.utc).isoformat())
    return rec


def pick(csv, known, what):
    """Parse a comma list of step names and reject unknown ones."""
    if not csv:
        return None
    names = [x.strip() for x in csv.split(",") if x.strip()]
    bad = [n for n in names if n not in known]
    if bad:
        sys.exit("unknown step(s) in %s: %s" % (what, ", ".join(bad)))
    return set(names)


def main():
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pck", default=None, help="pck executable (default target/release/pck.exe or pck)")
    ap.add_argument("--out", default="evidence", help="output directory")
    ap.add_argument("--only", default=None, help="comma list of step names to run")
    ap.add_argument("--skip", default=None, help="comma list of step names to skip")
    ap.add_argument("--quick", action="store_true", help="smoke run: --quick and short timing flags")
    ap.add_argument("--list", action="store_true", help="print every step with its command and exit")
    ap.add_argument("--priority", default=None, choices=["normal", "high"],
                    help="passed to every pck command (default: the product's own default, high)")
    args = ap.parse_args()

    pck = args.pck
    if pck is None:
        pck = "target/release/pck.exe"
        if not os.path.exists(pck):
            pck = "target/release/pck"
    table = step_table()
    known = [e[0] for e in table]
    only, skip = pick(args.only, known, "--only"), pick(args.skip, known, "--skip")
    chosen = [e for e in table if (only is None or e[0] in only) and (skip is None or e[0] not in skip)]

    if args.list:
        for e in table:
            mark = "" if e in chosen else "  [deselected]"
            print("%-20s %s%s" % (e[0], " ".join(build_command(pck, args.out, e, args.quick, args.priority)), mark))
        return 0

    if not os.path.isfile(pck):
        sys.exit("pck executable not found: %s (run cargo build --release --workspace)" % pck)
    os.makedirs(args.out, exist_ok=True)
    env = environment(pck, args.priority)
    with open(os.path.join(args.out, "environment.json"), "w", encoding="utf-8") as fh:
        json.dump(env, fh, indent=2)
    # Each step record carries what it ran with, so a merged summary cannot mix revisions unseen.
    provenance = {"pck_sha256": env["pck_sha256"], "source_sha256": env["source_sha256"],
                  "confinement": env["confinement"], "pck_priority_flag": env["pck_priority_flag"]}

    summary, ran_ok = [], True
    for e in chosen:
        cmd = build_command(pck, args.out, e, args.quick, args.priority)
        step_dir = os.path.join(args.out, e[0])
        if os.path.isdir(step_dir):
            shutil.rmtree(step_dir)
        print("\n=== %s ===\n$ %s" % (e[0], " ".join(cmd)), flush=True)
        code, secs = run_step(cmd, step_dir)
        rec = summarize_step(e[0], cmd, code, secs, step_dir, provenance)
        summary.append(rec)
        # Exit 1 with parsed reports means rows failed (recorded); anything else is a failure to run.
        if code != 0 and not rec["report_files"]:
            ran_ok = False
            print("step %s failed to run (exit %d)" % (e[0], code), flush=True)
        elif code not in (0, 1):
            ran_ok = False
    # A partial run (--only / --skip) keeps the records of the steps it did not re-run.
    summary_path = os.path.join(args.out, "summary.json")
    kept = {}
    if len(chosen) < len(table) and os.path.isfile(summary_path):
        try:
            with open(summary_path, encoding="utf-8") as fh:
                kept = {r["step"]: r for r in json.load(fh).get("steps", [])}
        except (OSError, ValueError, KeyError, TypeError):
            kept = {}
    kept.update({r["step"]: r for r in summary})
    merged = [kept[name] for name in known if name in kept]
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump({"quick": args.quick, "steps": merged}, fh, indent=2)
    return 0 if ran_ok else 1


if __name__ == "__main__":
    sys.exit(main())
