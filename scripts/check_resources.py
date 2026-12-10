#!/usr/bin/env python3
"""Lightweight machine-resource guard for the DAIC-WOZ swarm (stdlib only).

Other agents / the orchestrator call this before launching any heavier
stage. It prints a JSON report and encodes the verdict in the exit code:

    exit 0  GO       launch as budgeted
    exit 2  CAUTION  launch only reduced pools (see analysis_v3/parallel_plan.md)
    exit 3  STOP     do not launch; py_compile / static checks only

ONE tier rule (this checker is the source of truth; plan §2/§3 and
resource_budget.json mirror it exactly):
    RAM available  < --min-available-gb (default 2 GiB)      -> STOP,    pool_tier "none"
    RAM available  < max(6 GiB, --min-available-gb)          -> CAUTION, pool_tier "half"
    otherwise (and no other CAUTION/STOP dimension fires)   -> GO,      pool_tier "full"
"half" = half budgets (download 4, features 4, seeds 2, draws 2, prefetch 1);
"full" = the GO-state budgets in analysis_v3/parallel_plan.md §3.
Any non-RAM CAUTION (disk band, load, unknown GPU) also drops pool_tier to
"half"; any STOP dimension drops it to "none".

GPU refusal and its allowances (IMPORTANT 2 fix):
    GPU used > 6 GiB (6144 MiB)                              -> STOP (refuse), always unless --cpu-only
    another compute process present, strict mode (default)  -> STOP (refuse)
    --ignore-pid PID (repeatable): that pid (e.g. our own embeddings stream,
      recorded at launch) does not count as "another" process on re-poll.
      USE THIS for the planned features∥embeddings overlap: launch the single
      GPU process, then re-poll RAM/disk/load with --ignore-pid <gpu_pid>.
      A *different* pid still STOPs.
    --allow-gpu-process: blanket-ignore compute-process presence (the >6 GiB
      used rule still applies). Only when the caller owns the GPU stream.
    --cpu-only: ignore the GPU dimension entirely (process, used, unknown).
      For pure-CPU stage gates; do NOT combine with --require-gpu.
    GPU query unavailable / partial (some of total/used/free missing)
                                                           -> CAUTION (STOP with --require-gpu)
    Disk free      < --min-disk-free-gb (default 10 GiB)     -> STOP
    Disk free      < 2 * --min-disk-free-gb                  -> CAUTION
    Load average   1-min load >= number of CPUs              -> CAUTION

"GB" here means GiB (2**30 bytes), matching `free -h` / `nvidia-smi` MiB.
Note: argparse usage errors also exit 2 (same code as CAUTION) — read the
JSON `verdict` field, not the exit code alone, when scripting. (Deferred
minor, documented here.)

Live RAM is read from /proc/meminfo (MemAvailable) with a `free -h`
fallback; GPU facts come from `nvidia-smi`. The pure parsers
(parse_free_h, parse_gpu_memory, parse_compute_apps) and build_report()
take strings/plain values so tests can run on fixtures with no live
machine dependence.

Usage:
    python scripts/check_resources.py [--json]
        [--min-available-gb 2.0] [--min-disk-free-gb 10.0] [--path .]
        [--require-gpu | --cpu-only] [--allow-gpu-process]
        [--ignore-pid PID ...]

--json prints the compact JSON report (without it, pretty JSON).
--require-gpu upgrades "GPU query unavailable" from CAUTION to STOP.
--ignore-pid/--allow-gpu-process/--cpu-only: see GPU allowance rules above.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

GIB = 1024 ** 3
GPU_USED_STOP_MIB = 6 * 1024  # >6 GiB used -> refuse a new GPU process
RAM_CAUTION_GIB = 6.0  # GO (full pools) requires >= max(6 GiB, --min-available-gb)
EXIT_CODES = {"GO": 0, "CAUTION": 2, "STOP": 3}
POOL_TIERS = {"STOP": "none", "CAUTION": "half", "GO": "full"}


# --------------------------------------------------------------------------
# Pure parsers (fixture-testable)
# --------------------------------------------------------------------------
def _human_to_gib(token: str) -> float:
    """Convert a `free -h` token to GiB.

    `free -h` (IEC) emits Gi/Mi/Ki/B — binary factors. `free -h --si`
    emits GB/MB/KB — *decimal* factors, converted via 10**9/2**30 etc.
    A bare single letter (G/M/K, legacy short form) is read as binary,
    matching pre-IEC `free -h`. Suffix-less numbers only occur with
    `free -m/-g`; callers use -h, so treat a bare number as KiB (the
    plain `free` default unit).
    """
    token = token.strip()
    if not token or token in {"-", "0"}:
        return 0.0
    suffix = ""
    number = token
    # Longest/most-specific suffixes first: "Gi" before "G", "GB" before "B".
    for cand in ("Gi", "Mi", "Ki", "GB", "MB", "KB", "G", "M", "K", "B"):
        if token.endswith(cand):
            suffix = cand
            number = token[: -len(cand)]
            break
    value = float(number)
    if suffix == "Gi" or suffix == "G":          # binary GiB
        return value
    if suffix == "Mi" or suffix == "M":
        return value / 1024.0
    if suffix == "Ki" or suffix == "K":
        return value / (1024.0 * 1024.0)
    if suffix == "GB":                            # decimal GB -> GiB
        return value * (1000.0 ** 3) / GIB
    if suffix == "MB":
        return value * (1000.0 ** 2) / GIB
    if suffix == "KB":
        return value * 1000.0 / GIB
    if suffix == "B":
        return value / GIB
    return value / (1024.0 * 1024.0)              # bare number: KiB


def parse_free_h(text: str) -> dict:
    """Parse `free -h` output -> {'total_gb', 'available_gb', ...} in GiB."""
    for line in text.splitlines():
        if line.strip().startswith("Mem:"):
            fields = line.split()[1:]
            if len(fields) < 6:
                raise ValueError(f"unexpected free -h Mem line: {line!r}")
            keys = ("total_gb", "used_gb", "free_gb", "shared_gb",
                    "buff_cache_gb", "available_gb")
            return {k: _human_to_gib(v) for k, v in zip(keys, fields[:6])}
    raise ValueError("no 'Mem:' line in free output")


def _to_mib(token: str):
    token = token.strip()
    if token in ("", "[N/A]", "N/A"):
        return None
    token = token.replace("MiB", "").replace("MB", "").strip()
    try:
        return int(float(token))
    except ValueError:
        return None


def parse_gpu_memory(text: str):
    """Parse nvidia-smi memory query -> (total_mib, used_mib, free_mib).

    Accepts both the `--format=csv` form ('8188 MiB, 905 MiB, 6878 MiB')
    and the nounits form ('8188, 905, 6878'). Header lines (when the
    caller omits `noheader`) and any other non-numeric lines are skipped;
    the first line with >=3 numeric fields wins. No such line -> Nones.
    """
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [_to_mib(p) for p in line.split(",")]
        if len(parts) >= 3 and all(p is not None for p in parts[:3]):
            return parts[0], parts[1], parts[2]
    return None, None, None


def parse_compute_apps(text: str) -> list:
    """Parse `nvidia-smi --query-compute-apps=pid,process_name,used_memory`.

    Returns [{'pid': int|None, 'process_name': str, 'used_mib': int|None}].
    Blank / 'No running processes found' output -> [].
    """
    apps = []
    for line in text.splitlines():
        line = line.strip()
        if not line or "No running processes" in line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            pid = None
        apps.append({
            "pid": pid,
            "process_name": ", ".join(parts[1:-1]),
            "used_mib": _to_mib(parts[-1]),
        })
    return apps


# --------------------------------------------------------------------------
# Verdict logic (pure)
# --------------------------------------------------------------------------
def _safe_float(value):
    """float(value) or None — keeps report rounding from crashing on junk."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_round(value, ndigits: int = 3):
    f = _safe_float(value)
    return None if f is None else round(f, ndigits)


def build_report(snapshot: dict, min_available_gb: float = 2.0,
                 min_disk_free_gb: float = 10.0, require_gpu: bool = False,
                 ignore_pids=(), allow_gpu_process: bool = False,
                 cpu_only: bool = False) -> dict:
    """Combine a snapshot dict into the JSON report with a GO/CAUTION/STOP verdict.

    Snapshot keys: ram_available_gb, cpus, gpu_total_mib, gpu_used_mib,
    gpu_free_mib, gpu_process_count, disk_free_gb, loadavg (list of 3), and
    optionally gpu_processes ([{pid, process_name, used_mib}] from
    parse_compute_apps; when present it supersedes gpu_process_count so
    --ignore-pid can match our own GPU stream on re-poll).

    Tier rule (single source of truth): STOP if RAM < min_available_gb;
    CAUTION if RAM < max(6 GiB, min_available_gb); else GO unless another
    dimension downgrades. `pool_tier` in the report maps the final verdict
    STOP->"none", CAUTION->"half", GO->"full" (plan §3 budgets).

    GPU allowances: ignore_pids lists pids that do not count as "another
    process"; allow_gpu_process ignores process presence entirely (the
    >6 GiB-used STOP still applies); cpu_only ignores the whole GPU
    dimension. require_gpu + cpu_only together: cpu_only wins (documented;
    the CLI makes them mutually exclusive).
    """
    ram = snapshot.get("ram_available_gb")
    cpus = snapshot.get("cpus")
    gpu_used = snapshot.get("gpu_used_mib")
    gpu_free = snapshot.get("gpu_free_mib")
    gpu_total = snapshot.get("gpu_total_mib")
    gpu_procs_raw = snapshot.get("gpu_process_count")
    gpu_processes = snapshot.get("gpu_processes")
    disk = snapshot.get("disk_free_gb")
    loadavg = snapshot.get("loadavg") or []
    ignored = {int(p) for p in (ignore_pids or ())}
    if cpu_only:
        gpu_mode = "cpu-only"
    elif allow_gpu_process:
        gpu_mode = "allow-gpu-process"
    elif ignored:
        gpu_mode = "ignore-pids"
    else:
        gpu_mode = "strict"
    # Effective "other process" count after allowances.
    if gpu_processes is not None:
        if cpu_only or allow_gpu_process:
            gpu_other = 0
        else:
            gpu_other = sum(1 for a in gpu_processes
                            if a.get("pid") not in ignored)
        gpu_procs = len(gpu_processes)
    elif gpu_procs_raw is not None:
        # Count-only snapshot (no pid list): --ignore-pid cannot subtract
        # what it cannot identify; only blanket modes zero the count.
        gpu_other = 0 if (cpu_only or allow_gpu_process) else gpu_procs_raw
        gpu_procs = gpu_procs_raw
    else:
        gpu_other = None
        gpu_procs = None

    reasons = []
    verdict = "GO"

    def downgrade(level: str, why: str) -> None:
        nonlocal verdict
        reasons.append(why)
        rank = {"GO": 0, "CAUTION": 1, "STOP": 2}
        if rank[level] > rank[verdict]:
            verdict = level

    caution_ram = max(RAM_CAUTION_GIB, float(min_available_gb))
    ram_f = _safe_float(ram)
    if ram_f is None:
        downgrade("CAUTION", "ram_available_gb unknown; could not read MemAvailable/free")
    elif ram_f < min_available_gb:
        downgrade("STOP", f"RAM available {ram_f:.2f} GiB < {min_available_gb:.2f} GiB floor")
    elif ram_f < caution_ram:
        downgrade("CAUTION", f"RAM available {ram_f:.2f} GiB < {caution_ram:.2f} GiB GO level; half pools only")

    if not cpu_only:
        if gpu_procs is None and (gpu_used is not None or require_gpu):
            downgrade("CAUTION", "GPU compute-process list unknown")
        if gpu_other:
            downgrade("STOP", f"refusing GPU launch: {gpu_other} other compute process(es) on GPU "
                              f"(mode={gpu_mode}; pass --ignore-pid for our own stream)")
        if gpu_used is not None and _safe_float(gpu_used) is not None \
                and float(gpu_used) > GPU_USED_STOP_MIB:
            downgrade("STOP", f"refusing GPU launch: GPU used {gpu_used} MiB > 6144 MiB (6 GiB)")
        if gpu_used is None and require_gpu:
            downgrade("STOP", "GPU required (--require-gpu) but nvidia-smi query unavailable")
        elif gpu_used is None and gpu_free is None and gpu_procs is None:
            downgrade("CAUTION", "GPU status unknown (no nvidia-smi data); CPU-only work may proceed")

    disk_f = _safe_float(disk)
    if disk_f is None:
        downgrade("CAUTION", "disk_free_gb unknown")
    elif disk_f < min_disk_free_gb:
        downgrade("STOP", f"disk free {disk_f:.2f} GiB < {min_disk_free_gb:.2f} GiB floor (10 GiB extraction cap)")
    elif disk_f < 2 * min_disk_free_gb:
        downgrade("CAUTION", f"disk free {disk_f:.2f} GiB < {2 * min_disk_free_gb:.2f} GiB; watch extraction cap")

    load0 = _safe_float(loadavg[0]) if loadavg else None
    cpus_f = _safe_float(cpus)
    if load0 is not None and cpus_f is not None and load0 >= cpus_f:
        downgrade("CAUTION", f"1-min load {load0:.2f} >= CPUs {cpus}; machine saturated")

    ram_tier = "STOP" if (ram_f is not None and ram_f < min_available_gb) else \
        "CAUTION" if (ram_f is None or ram_f < caution_ram) else "GO"
    return {
        "ram_available_gb": _safe_round(ram),
        "cpus": cpus,
        "gpu_free_mib": gpu_free,
        "gpu_used_mib": gpu_used,
        "gpu_total_mib": gpu_total,
        "gpu_process_count": gpu_procs,
        "gpu_other_process_count": gpu_other,
        "gpu_mode": gpu_mode,
        "ignored_gpu_pids": sorted(ignored),
        "disk_free_gb": _safe_round(disk),
        "loadavg": [_safe_round(x) for x in list(loadavg)[:3]],
        "verdict": verdict,
        "ram_tier": ram_tier,
        "pool_tier": POOL_TIERS[verdict],
        "reasons": reasons,
        "thresholds": {
            "min_available_gb": float(min_available_gb),
            "caution_available_gb": caution_ram,  # GO/full-pool level (GiB)
            "gpu_used_stop_mib": GPU_USED_STOP_MIB,
            "min_disk_free_gb": float(min_disk_free_gb),
        },
    }


# --------------------------------------------------------------------------
# Live collection
# --------------------------------------------------------------------------
def _ram_available_gib() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kib = float(line.split()[1])
                    return kib * 1024 / GIB
    except (OSError, ValueError, IndexError):
        pass
    free_bin = shutil.which("free")
    if free_bin:
        try:
            out = subprocess.run([free_bin, "-h"], capture_output=True,
                                 text=True, timeout=5, check=False)
            if out.returncode == 0 and out.stdout:
                return parse_free_h(out.stdout)["available_gb"]
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return None


def _run_nvidia_smi(args: list) -> str | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi, *args], capture_output=True, text=True,
                             timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def collect_snapshot(path: str = ".") -> dict:
    gpu_total = gpu_used = gpu_free = None
    gpu_procs = None
    gpu_processes = None
    mem_text = _run_nvidia_smi([
        "--query-gpu=memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ])
    if mem_text:
        gpu_total, gpu_used, gpu_free = parse_gpu_memory(mem_text)
    apps_text = _run_nvidia_smi([
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    if apps_text is not None:
        gpu_processes = parse_compute_apps(apps_text)
        gpu_procs = len(gpu_processes)

    try:
        disk_free = shutil.disk_usage(path).free / GIB
    except OSError:
        disk_free = None

    try:
        load = list(os.getloadavg())
    except (AttributeError, OSError):
        load = []

    return {
        "ram_available_gb": _ram_available_gib(),
        "cpus": os.cpu_count(),
        "gpu_total_mib": gpu_total,
        "gpu_used_mib": gpu_used,
        "gpu_free_mib": gpu_free,
        "gpu_process_count": gpu_procs,
        "gpu_processes": gpu_processes,
        "disk_free_gb": disk_free,
        "loadavg": load,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None, snapshot=None) -> int:
    parser = argparse.ArgumentParser(
        description="Resource guard: print JSON snapshot + GO/CAUTION/STOP verdict. "
                    "Exit codes: GO=0, CAUTION=2, STOP=3.")
    parser.add_argument("--json", action="store_true",
                        help="compact JSON output (default is pretty JSON)")
    parser.add_argument("--min-available-gb", type=float, default=2.0,
                        help="STOP if RAM available below this many GiB (default 2.0)")
    parser.add_argument("--min-disk-free-gb", type=float, default=10.0,
                        help="STOP if disk free below this many GiB (default 10.0)")
    parser.add_argument("--path", default=".",
                        help="directory whose free disk space to report (default '.')")
    gpu_group = parser.add_mutually_exclusive_group()
    gpu_group.add_argument("--require-gpu", action="store_true",
                           help="STOP if GPU status cannot be determined")
    gpu_group.add_argument("--cpu-only", action="store_true",
                           help="ignore the GPU dimension entirely (pure-CPU stage gate)")
    parser.add_argument("--allow-gpu-process", action="store_true",
                        help="ignore GPU compute-process presence (caller owns the GPU "
                             "stream; >6 GiB used still STOPs)")
    parser.add_argument("--ignore-pid", type=int, action="append", default=[],
                        metavar="PID",
                        help="pid(s) that do not count as 'another' GPU process — e.g. our "
                             "own embeddings pid when re-polling during the planned overlap")
    args = parser.parse_args(argv)

    snap = snapshot if snapshot is not None else collect_snapshot(args.path)
    report = build_report(snap, min_available_gb=args.min_available_gb,
                          min_disk_free_gb=args.min_disk_free_gb,
                          require_gpu=args.require_gpu,
                          ignore_pids=args.ignore_pid,
                          allow_gpu_process=args.allow_gpu_process,
                          cpu_only=args.cpu_only)
    if args.json:
        print(json.dumps(report))
    else:
        print(json.dumps(report, indent=2))
    return EXIT_CODES[report["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
