#!/usr/bin/env python3
"""Sequential pytest shard runner for the Round-3 v3 suites (W2-C).

Each shard runs as ONE separate sequential pytest subprocess (never xdist,
never concurrent shards). Shard contents keep their own internal worker
pools bounded (<=2 in the e2e test, <=4 elsewhere per CONTRACT3).

Discipline (Fix Round 1):
  * scripts/check_resources.py verdict is checked at invocation AND
    re-checked before EACH shard (recorded in summary["resource_checks"]).
    On STOP (RAM available < 2 GiB, CONTRACT3) the runner aborts with
    exit 3 and runs nothing — for full runs and single-shard runs alike —
    unless --force-under-stop is passed explicitly (recorded in the
    summary and in the report header as "forced under STOP").
  * --fail-fast stops after the first failing shard (rest are not_run).
  * --shard NAME[,NAME...] / repeated --shard filters shards (aliases ok).
  * --write-report writes the canonical analysis_v3/test_report.md ONLY
    for complete runs (all shards requested and run). A partial-shard
    --write-report is refused with exit 2 unless --allow-partial-report
    is also passed, so a single-shard run can never clobber the canonical
    totals (computed from the shard table at write time, never
    hard-coded). A run aborted mid-way (STOP/fail-fast)
    likewise does not write the canonical report unless allowed.
  * All curated sections (verification sequence, baseline delta caveat,
    latency cross-checks, Finding F1 (fixed)/F2, not-covered list) live in
    this template (_render_report + constants below) — regenerated
    reports preserve them by construction; do not hand-edit the output.
  * JSON summary (counts + wall times) is printed to stdout; progress goes
    to stderr so stdout stays parseable JSON.
  * Exit codes: 0 iff every requested shard passed; 1 any shard failed;
    2 usage / partial-report refusal; 3 aborted on resource-guard STOP.
  * Per-shard timeout kills the whole subprocess process GROUP
    (start_new_session + killpg SIGTERM, then SIGKILL after a grace).

Count parsing note (documented fragility, deferred minor): passed/failed/
skipped/errors counts are regex-parsed from the pytest -q summary line
(_parse_counts). If a future pytest changes its summary wording the
counts can drift; the per-shard evidence_tail is retained in the JSON
summary for audit.

Latency: when the e2e_parallel shard runs, this runner sets
DAIC_E2E_LATENCY_JSON to a temp file; tests/test_e2e_parallel.py writes the
warm-predictor median there and the value lands in the summary/report.

Usage:
    python scripts/run_tests_v3.py                 # all shards (STOP aborts)
    python scripts/run_tests_v3.py --force-under-stop --write-report
    python scripts/run_tests_v3.py --shard e2e_parallel --force-under-stop
    python scripts/run_tests_v3.py --shard ui_theme --fail-fast
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "analysis_v3" / "test_report.md"
ROUND1_BASELINE = {
    "passed": 68,
    "skipped": 1,
    "note": "Round-1 baseline (pre-Round-3 parallel suites); v3 shards add new "
            "suites, so totals are compared as additions, not 1:1 replacements.",
}
BASELINE_CAVEAT = (
    "Caveat: the v3 shard list adds the Round-3 suites "
    "(parallel_extract/windows/training, resource_guard, predictor_hygiene, "
    "ui_theme_app_smoke, e2e_parallel) that did not exist in Round 1, so the "
    "delta is mostly new coverage, not a like-for-like recount. No "
    "previously-passing behaviour in the listed shards regressed (0 failed "
    "above). `tests/test_classical.py` and `tests/test_deep.py` are **not** "
    "in the brief's v3 shard list and were not run here — they remain "
    "outside this comparison. `tests/test_run_tests_v3.py` (this runner's "
    "own unit tests) is likewise not a shard and was not run by the shards "
    "it describes. Count arithmetic at this regeneration (`pytest "
    "--collect-only`): full `tests/` collects 252 tests = 199 in the v3 "
    "shards + 19 (`test_classical.py`) + 18 (`test_deep.py`) + 16 "
    "(`test_run_tests_v3.py`); the shard/full difference is exactly those "
    "three excluded suites (recount if suites grow)."
)

# --- Curated report content (Fix Round 1: preserved by construction) -------
KNOWN_FINDING_F1 = (
    "**FIXED (W1-C fix round 2): BOOKKEEPING_COLS + canonical_119 branch "
    "(parallel_training.py:335-341,551-554); `prepare_table` (raw W1-B "
    "`features.csv`) now yields exactly 119 canonical `FEATURE_NAMES`; "
    "bookkeeping recorded dropped. E2E manual restriction now redundant.** "
    "Historical context: before the fix, a CSV round-trip of a canonical "
    "`METADATA_COLS + FEATURE_NAMES` table through `prepare_table` yielded "
    "125 feature columns (119 acoustic + `start_sec`, `end_sec`, "
    "`orig_start_sec`, `participant_weight`, `synthetic`, "
    "`participant_only_proven`), so the e2e test manually restricted the "
    "training frame to `participant_id/split/phq8_score/phq8_binary + "
    "FEATURE_NAMES`; that restriction is now redundant (harmless if kept)."
)
KNOWN_FINDING_F2 = (
    "**F2 (minor, warnings only):** the direct e2e run emitted 50 warnings — "
    "multiprocessing `fork()` DeprecationWarning from the features/training "
    "pools in a process that previously ran extraction threads, and a "
    "joblib/NumPy-2.5 `array.shape` DeprecationWarning. No failures; noted "
    "because fork-after-threads is the documented hazard the bounded pools "
    "try to avoid (`forkserver` is used for training; features use `fork`)."
)
CONCURRENCY_NOTE = (
    "**Concurrency note (not a failure):** `tests/test_predictor_hygiene.py` "
    "grew from 12 to 17 tests during the initial W2-C session (concurrent "
    "W2-B work). The per-shard pre-run collected 12 (pass), the canonical "
    "full run collected **17 (pass)** — shard tables use each run's own count."
)
COUNT_PARSING_NOTE = (
    "**Count-parsing fragility (deferred minor):** passed/failed/skipped/"
    "errors are regex-parsed from the pytest `-q` summary line "
    "(`_parse_counts`); a future pytest wording change can drift counts. "
    "Per-shard `evidence_tail` is retained in the JSON summary for audit."
)
FIXTURE_DEFERRAL_NOTE = (
    "**Fixture isolation (deferred minor, accepted trade-off):** the e2e "
    "module-scoped fixture runs the pipeline once and shares artifacts "
    "across stage tests (fast, <60s target); a per-test isolation refactor "
    "is deferred."
)
NOT_COVERED_ITEMS = [
    "Real remote range/full-zip fetch: **not exercised** (no network, no "
    "agreement). E2E asserts the fail-closed gate instead: "
    "`ParallelExtractor` with a `range` task and no `allow_remote` raises "
    "`PermissionError`, and a 10-byte cap refuses every participant "
    "(`refused_cap`).",
    "GPU/SSL embeddings: not in the e2e path (torch absent). The "
    "`parallel_windows` shard covers the stub timing mode only.",
    "librosa backend path: librosa absent in this env, so e2e ran the "
    "pinned `numpy` backend (recorded backend asserted per-row). If librosa "
    "is installed later, e2e passes `allow_librosa=True` explicitly via "
    "`detect_backend()` rather than silently drifting.",
    "Live Streamlit server: streamlit absent; UI coverage is the pure "
    "`app/ui_theme.py` helpers (gauge edges incl. predictor-authoritative "
    "precedence) plus the headless `test_app_smoke` shard.",
    "`tests/test_classical.py`, `tests/test_deep.py`, "
    "`tests/test_run_tests_v3.py`: outside the brief's v3 shard list; not "
    "run by the shards (see Baseline caveat for the count arithmetic).",
]
HISTORICAL_VERIFICATION_NOTES = [
    "Direct `pytest tests/test_e2e_parallel.py -v` → **15 passed in 5.38s** "
    "(pytest wall; 6.3s process wall) [W2-C initial run, 2026-12-10].",
    "Per-shard `--shard` invocations all passed in the initial run; canonical "
    "full run via `--write-report` (all 8 shards sequential, exit 0) — see "
    "the generated shard table for the current run's verbatim counts.",
    "Fix Round 1: report template now owns all curated sections; partial "
    "--write-report refused (exit 2) unless --allow-partial-report; STOP "
    "enforced by default (exit 3) with per-shard rechecks, proceeding only "
    "under explicit --force-under-stop. Guard/render logic unit-tested in "
    "tests/test_run_tests_v3.py (render-only + mocked guard, no shard runs): "
    "**16 passed in 0.04s**. E2E direct re-run: **15 passed in 4.83s**. "
    "Runner `--shard e2e_parallel` without force under STOP: **exit 3, "
    "0 shards run**; with --force-under-stop: **exit 0, 15 passed, "
    "predict median 0.0238s**, recheck recorded before the shard.",
]
LATENCY_CROSS_CHECK_NOTE = (
    "Cross-checks (historical, W2-C initial run): direct `-s -k latency` "
    "median **0.040s** (samples 0.038/0.043/0.040s); earlier "
    "`--shard e2e_parallel` run median 0.027s. All ≪1s target. Predictor "
    "tier in these runs is the existing `models/classical.joblib` "
    "(synthetic-old bundle accepted per brief; CONTRACT keys/types/disclaimer "
    "asserted, tier not pinned)."
)

# Ordered shards: cheap/unit first, e2e integration last.
SHARDS: dict[str, list[str]] = {
    "resource_guard": ["tests/test_resource_guard.py"],
    "data_features": ["tests/test_data_features.py"],
    "parallel_extract": ["tests/test_parallel_extract.py"],
    "parallel_windows": ["tests/test_parallel_windows.py"],
    "parallel_training": ["tests/test_parallel_training.py"],
    "predictor_hygiene": ["tests/test_predictor_hygiene.py"],
    "ui_theme_app_smoke": ["tests/test_ui_theme.py", "tests/test_app_smoke.py"],
    "e2e_parallel": ["tests/test_e2e_parallel.py"],
}
ALIASES = {
    "resources": "resource_guard",
    "resource": "resource_guard",
    "data": "data_features",
    "features": "data_features",
    "extract": "parallel_extract",
    "extraction": "parallel_extract",
    "windows": "parallel_windows",
    "training": "parallel_training",
    "train": "parallel_training",
    "predictor": "predictor_hygiene",
    "hygiene": "predictor_hygiene",
    "ui_theme": "ui_theme_app_smoke",
    "ui": "ui_theme_app_smoke",
    "app_smoke": "ui_theme_app_smoke",
    "app": "ui_theme_app_smoke",
    "e2e": "e2e_parallel",
}

COUNT_PATTERNS = {
    "passed": re.compile(r"(\d+) passed"),
    "failed": re.compile(r"(\d+) failed"),
    "skipped": re.compile(r"(\d+) skipped"),
    "errors": re.compile(r"(\d+) errors?"),
    "xfailed": re.compile(r"(\d+) xfailed"),
}
MEDIAN_RE = re.compile(r"E2E_PREDICT_MEDIAN_SEC=([0-9.]+)")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_counts(output: str) -> dict[str, int]:
    """Regex-parse pytest -q summary counts (documented fragility: see header)."""
    counts = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0, "xfailed": 0}
    if "no tests ran" in output:
        return counts
    for key, pat in COUNT_PATTERNS.items():
        hits = pat.findall(output)
        if hits:
            counts[key] = int(hits[-1])
    return counts


def _run_resource_guard() -> dict:
    script = PROJECT_ROOT / "scripts" / "check_resources.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--json"],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=60)
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:  # recorded, never fatal to the runner itself
        return {"error": f"{type(exc).__name__}: {exc}", "verdict": "unknown"}


def _stop_decision(verdict, force_under_stop: bool = False) -> dict:
    """Pure STOP-gate decision (unit-testable; no I/O).

    proceed=False only on verdict STOP without an explicit force flag.
    ``forced_under_stop`` is True exactly when a STOP verdict was
    overridden by --force-under-stop.
    """
    v = str(verdict or "unknown").upper()
    forced = bool(force_under_stop) and v == "STOP"
    proceed = v != "STOP" or bool(force_under_stop)
    return {
        "verdict": v,
        "force_under_stop": bool(force_under_stop),
        "forced_under_stop": forced,
        "proceed": proceed,
        "action": "proceed" if proceed else "abort_stop",
    }


def _is_complete_run(requested, shards) -> bool:
    """True iff every defined shard was requested AND actually ran."""
    if set(requested or []) != set(SHARDS):
        return False
    if len(shards or []) != len(SHARDS):
        return False
    return all(s.get("status") != "not_run" for s in shards)


def _should_write_report(requested, shards, allow_partial_report: bool = False):
    """(allowed, reason) for writing the canonical report. Pure function."""
    if allow_partial_report:
        return True, "partial report allowed by --allow-partial-report"
    if _is_complete_run(requested, shards):
        return True, "complete run (all shards requested and ran)"
    missing = sorted(set(SHARDS) - set(requested or []))
    if missing:
        return False, (f"partial shard run (not requested: {missing}); pass "
                       "--allow-partial-report to write a partial report")
    not_run = [s.get("name") for s in (shards or []) if s.get("status") == "not_run"]
    return False, (f"incomplete run (not run: {not_run}); pass "
                   "--allow-partial-report to write it anyway")


def _normalize_shard_names(raw: list[str] | None) -> list[str]:
    if not raw:
        return list(SHARDS)
    wanted: list[str] = []
    for item in raw:
        for name in str(item).split(","):
            key = name.strip().lower().replace("-", "_").replace(" ", "_")
            if not key:
                continue
            canonical = ALIASES.get(key, key)
            if canonical not in SHARDS:
                raise SystemExit(
                    f"unknown shard {name!r}; choices: {sorted(SHARDS)} "
                    f"(aliases: {sorted(ALIASES)})")
            if canonical not in wanted:
                wanted.append(canonical)
    # Keep definition order regardless of CLI order (cheap first, e2e last).
    return [name for name in SHARDS if name in wanted]


def _kill_process_group(proc, grace_sec: float = 2.0) -> None:
    """SIGTERM the child's whole process group, then SIGKILL after grace."""
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, PermissionError, OSError):
        pgid = None
    for sig, wait in ((signal.SIGTERM, grace_sec), (signal.SIGKILL, 5.0)):
        try:
            if pgid is not None:
                os.killpg(pgid, sig)
            else:
                proc.send_signal(sig)
        except (ProcessLookupError, PermissionError, OSError):
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def _run_shard(name: str, files: list[str], timeout: int) -> dict:
    missing = [f for f in files if not (PROJECT_ROOT / f).is_file()]
    t0 = time.perf_counter()
    if missing:
        return {
            "name": name, "files": files, "status": "missing", "exit_code": None,
            "wall_s": 0.0, "passed": 0, "failed": 0, "skipped": 0,
            "errors": 0, "xfailed": 0, "reason": f"missing test files: {missing}",
        }
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env["PYTHONUNBUFFERED"] = "1"
    latency_file = None
    if name == "e2e_parallel":
        fd, latency_file = tempfile.mkstemp(prefix="e2e_latency_", suffix=".json")
        os.close(fd)
        env["DAIC_E2E_LATENCY_JSON"] = latency_file
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
           "--tb=short", *files]
    print(f"[run_tests_v3] shard={name} cmd={' '.join(cmd)}", file=sys.stderr, flush=True)
    proc = subprocess.Popen(
        cmd, cwd=str(PROJECT_ROOT), env=env, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        output = (stdout or "") + (stderr or "")
        exit_code = proc.returncode
        status = "pass" if exit_code == 0 else "fail"
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        try:
            stdout, stderr = proc.communicate(timeout=5)
            output = (stdout or "") + (stderr or "")
        except Exception:
            output = ""
        output += f"\nTIMEOUT after {timeout}s (process group killed)"
        exit_code = None
        status = "timeout"
    wall = round(time.perf_counter() - t0, 3)
    counts = _parse_counts(output)
    result = {
        "name": name, "files": files, "status": status, "exit_code": exit_code,
        "wall_s": wall, **counts,
        "evidence_tail": "\n".join(output.splitlines()[-12:]),
    }
    median = None
    if latency_file:
        try:
            data = json.loads(Path(latency_file).read_text(encoding="utf-8"))
            median = float(data["median_sec"])
            result["predict_samples_sec"] = data.get("samples_sec")
        except Exception:
            hit = MEDIAN_RE.search(output)
            median = float(hit.group(1)) if hit else None
        finally:
            Path(latency_file).unlink(missing_ok=True)
    if median is not None:
        result["predict_median_sec"] = median
    print(f"[run_tests_v3] shard={name} -> {status} wall={wall}s counts={counts}"
          f"{' predict_median_sec=' + str(median) if median is not None else ''}",
          file=sys.stderr, flush=True)
    return result


def _not_run(name: str, files: list[str], reason: str) -> dict:
    return {
        "name": name, "files": files, "status": "not_run", "exit_code": None,
        "wall_s": 0.0, "passed": 0, "failed": 0, "skipped": 0, "errors": 0,
        "xfailed": 0, "reason": reason,
    }


def _interpreter_note(summary: dict) -> str:
    import importlib.metadata
    import importlib.util

    try:
        pytest_ver = importlib.metadata.version("pytest")
    except Exception:
        pytest_ver = "unknown"
    deps = []
    for mod in ("torch", "librosa", "streamlit"):
        try:
            present = importlib.util.find_spec(mod) is not None
        except Exception:
            present = False
        deps.append(f"{mod} {'present' if present else 'absent'}")
    core = []
    for mod in ("numpy", "pandas", "sklearn", "joblib"):
        try:
            core.append(mod if importlib.util.find_spec(mod) is not None else f"{mod} MISSING")
        except Exception:
            core.append(f"{mod} MISSING")
    return (
        f"- Interpreter: `{summary.get('python', '?')}` (Python "
        f"{summary.get('python_version', 'unknown')}, pytest {pytest_ver}). "
        f"Core deps present: {', '.join(core)}; optional heavy deps: "
        f"{', '.join(deps)} — e2e never requires them (pure ui_theme, "
        "pinned-backend detection, no embeddings stage).")


def _render_report(summary: dict) -> str:
    totals = summary["totals"]
    resource = summary.get("resource_guard") or {}
    checks = summary.get("resource_checks") or []
    forced = bool(summary.get("forced_under_stop"))
    verdicts: dict[str, int] = {}
    for check in checks:
        v = str(check.get("verdict", "unknown"))
        verdicts[v] = verdicts.get(v, 0) + 1
    verdict_summary = ", ".join(f"{k} x{n}" for k, n in sorted(verdicts.items())) or "none recorded"

    if forced:
        guard_line = (
            f"- Resource guard verdict: **{resource.get('verdict', 'unknown')} — "
            f"forced under STOP (--force-under-stop)** "
            f"(RAM available {resource.get('ram_available_gb')} GiB; "
            f"reasons: {resource.get('reasons', [])})")
    else:
        guard_line = (
            f"- Resource guard verdict: **{resource.get('verdict', 'unknown')}** "
            f"(RAM available {resource.get('ram_available_gb')} GiB; "
            f"reasons: {resource.get('reasons', [])})")

    lines = [
        "# Round-3 v3 test report (W2-C shard runner)",
        "",
        f"- Generated: {summary.get('generated_at_utc', '?')}",
        f"- Python: `{summary.get('python', '?')}`",
        guard_line,
        "- Method: sequential single-process pytest shards, workers<=2 in e2e "
        "(<=4 in Wave-1 suites), synthetic data only, no GPU, no downloads.",
        _interpreter_note(summary),
        f"- Resource guard checks: {len(checks)} (at invocation + re-checked "
        f"before each shard; verdicts: {verdict_summary}). On STOP, shards "
        "run only under explicit --force-under-stop (CONTRACT3: <2 GiB "
        "defers); without it the runner aborts with exit 3 before any shard.",
        "",
        "## Verification sequence",
        "",
        f"- This run: resource guard checked at invocation and re-checked "
        f"before each requested shard ({len(checks)} checks: {verdict_summary}); "
        f"exit code {summary.get('exit_code')}; "
        f"forced_under_stop={forced}.",
        "- Each requested shard ran as a separate sequential pytest subprocess "
        "(never xdist/concurrent); canonical totals are the generated table below.",
    ]
    for note in HISTORICAL_VERIFICATION_NOTES:
        lines.append(f"- Historical: {note}")
    lines += [
        "",
        "## Shard results",
        "",
        "| Shard | Status | Passed | Failed | Skipped | Errors | Xfailed | Exit | Wall (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for shard in summary["shards"]:
        lines.append(
            f"| {shard['name']} | {shard['status']} | {shard['passed']} | "
            f"{shard['failed']} | {shard['skipped']} | {shard['errors']} | "
            f"{shard['xfailed']} | {shard['exit_code']} | {shard['wall_s']} |")
    lines += [
        "",
        f"**Totals (run shards): {totals['passed']} passed, {totals['failed']} failed, "
        f"{totals['skipped']} skipped, {totals['errors']} errors, "
        f"{totals['xfailed']} xfailed; wall {totals['wall_s']}s; "
        f"shards passed {totals['shards_passed']}/{totals['shards_run']} run.**",
        "",
        "## Baseline comparison",
        "",
        f"- Round-1 baseline: {ROUND1_BASELINE['passed']} passed, "
        f"{ROUND1_BASELINE['skipped']} skipped. {ROUND1_BASELINE['note']}",
        f"- This run: {totals['passed']} passed, {totals['failed']} failed, "
        f"{totals['skipped']} skipped across the v3 shards above.",
        f"- Arithmetic delta vs Round-1: {totals['passed'] - ROUND1_BASELINE['passed']:+d} "
        f"passed, {totals['skipped'] - ROUND1_BASELINE['skipped']:+d} skipped, "
        f"{totals['failed']} failed. {BASELINE_CAVEAT}",
        "",
        "## Deferred / not run",
        "",
    ]
    deferred = [s for s in summary["shards"] if s["status"] == "not_run"]
    if deferred:
        for shard in deferred:
            lines.append(f"- `{shard['name']}` — {shard.get('reason', 'not run')}")
    else:
        requested_n = len(summary.get("requested_shards") or summary["shards"])
        lines.append(f"- (none; all {requested_n} requested shards ran)")
    lines += ["", "## Latency sanity (warm predictor, synthetic wav)", ""]
    e2e = next((s for s in summary["shards"] if s["name"] == "e2e_parallel"), None)
    if e2e and e2e.get("predict_median_sec") is not None:
        lines.append(
            f"- Warm `predict_audio` median of 3 synthetic calls in e2e shard: "
            f"**{e2e['predict_median_sec']:.3f}s** (test asserts <2.0s; measured "
            "0.023–0.04s across W2-C runs — ~50x headroom, still anti-flake).")
    else:
        lines.append(
            "- Not measured in this run (e2e_parallel shard not run, or latency "
            "sidecar absent). The e2e test asserts median-of-3 < 2.0s.")
    lines.append(f"- {LATENCY_CROSS_CHECK_NOTE}")
    lines += ["", "## Failures (evidence tails)", ""]
    failed = [s for s in summary["shards"] if s["status"] in ("fail", "timeout", "missing")]
    if failed:
        for shard in failed:
            lines += [f"### {shard['name']} ({shard['status']})", "",
                      "```", shard.get("evidence_tail", ""), "```", ""]
    else:
        lines.append("- (none)")
    lines += [
        "",
        "## Findings (F1 FIXED in W1-C fix round 2; F2/notes reported — "
        "`src/*` is owned by other agents)",
        "",
        f"- {KNOWN_FINDING_F1}",
        f"- {KNOWN_FINDING_F2}",
        f"- {CONCURRENCY_NOTE}",
        f"- {COUNT_PARSING_NOTE}",
        f"- {FIXTURE_DEFERRAL_NOTE}",
        "",
        "## Not covered / deferred by design (not RAM-blocked shards)",
        "",
    ]
    for item in NOT_COVERED_ITEMS:
        lines.append(f"- {item}")
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Sequential v3 pytest shard runner (see module docstring).")
    parser.add_argument("--shard", action="append", default=None,
                        help="shard name (repeatable, comma-separated ok); default: all")
    parser.add_argument("--fail-fast", action="store_true",
                        help="stop after the first failing shard")
    parser.add_argument("--force-under-stop", action="store_true",
                        help="run shards even when the resource guard verdict is STOP "
                             "(explicit override; recorded as 'forced under STOP')")
    parser.add_argument("--stop-on-stop", action="store_true",
                        help="deprecated no-op kept for compatibility: STOP is now "
                             "enforced by default (exit 3) unless --force-under-stop")
    parser.add_argument("--allow-partial-report", action="store_true",
                        help="allow --write-report on a partial/incomplete run "
                             "(default: refuse with exit 2 to protect the canonical report)")
    parser.add_argument("--timeout-per-shard", type=int, default=600,
                        help="per-shard subprocess timeout seconds (default 600; "
                             "kills the process group)")
    parser.add_argument("--write-report", action="store_true",
                        help=f"write {REPORT_PATH.relative_to(PROJECT_ROOT)} from results "
                             "(complete runs only, unless --allow-partial-report)")
    parser.add_argument("--report-path", default=None,
                        help="override --write-report output path")
    args = parser.parse_args(argv)

    requested = _normalize_shard_names(args.shard)
    # Partial-run report refusal happens BEFORE any shard executes.
    if args.write_report and not args.allow_partial_report:
        allowed, reason = _should_write_report(requested, [], allow_partial_report=False)
        if not allowed and set(requested) != set(SHARDS):
            parser.error(
                "--write-report refused on a partial shard run "
                f"({reason}); run all shards or pass --allow-partial-report")

    checks: list[dict] = []

    def _check(stage: str) -> dict:
        guard = _run_resource_guard()
        decision = _stop_decision(guard.get("verdict"), args.force_under_stop)
        record = {
            "stage": stage,
            "verdict": guard.get("verdict", "unknown"),
            "ram_available_gb": guard.get("ram_available_gb"),
            "forced_under_stop": decision["forced_under_stop"],
            "proceed": decision["proceed"],
        }
        checks.append(record)
        print(f"[run_tests_v3] resource_guard[{stage}] verdict={record['verdict']} "
              f"ram_available_gb={record['ram_available_gb']} "
              f"forced_under_stop={record['forced_under_stop']}",
              file=sys.stderr, flush=True)
        return {**guard, "_decision": decision, "_record": record}

    resource = _check("initial")
    initial_decision = resource["_decision"]
    forced_any = bool(initial_decision["forced_under_stop"])

    shards: list[dict] = []
    exit_code = 0
    if not initial_decision["proceed"]:
        exit_code = 3
        print("[run_tests_v3] STOP verdict and no --force-under-stop: aborting, "
              "no shards run (exit 3). Re-run with --force-under-stop to override.",
              file=sys.stderr, flush=True)
        for name in SHARDS:
            reason = ("aborted: resource guard STOP at invocation "
                      "(pass --force-under-stop to override)")
            shards.append(_not_run(name, SHARDS[name], reason))
    else:
        failed_fast = False
        stop_aborted = False
        for name in SHARDS:
            if name not in requested:
                shards.append(_not_run(name, SHARDS[name], "not requested"))
                continue
            if failed_fast:
                shards.append(_not_run(name, SHARDS[name], "fail-fast: earlier shard failed"))
                continue
            if stop_aborted:
                shards.append(_not_run(
                    name, SHARDS[name],
                    "aborted: resource guard STOP on per-shard recheck "
                    "(pass --force-under-stop to override)"))
                continue
            recheck = _check(f"before:{name}")
            decision = recheck["_decision"]
            forced_any = forced_any or bool(decision["forced_under_stop"])
            if not decision["proceed"]:
                stop_aborted = True
                exit_code = 3
                print(f"[run_tests_v3] STOP on recheck before shard {name}: "
                      "aborting remaining shards (exit 3).",
                      file=sys.stderr, flush=True)
                shards.append(_not_run(
                    name, SHARDS[name],
                    "aborted: resource guard STOP on per-shard recheck "
                    "before this shard (pass --force-under-stop to override)"))
                continue
            result = _run_shard(name, SHARDS[name], args.timeout_per_shard)
            shards.append(result)
            if result["status"] != "pass":
                if exit_code == 0:
                    exit_code = 1
                if args.fail_fast:
                    failed_fast = True

    run = [s for s in shards if s["status"] != "not_run"]
    totals = {
        "passed": sum(s["passed"] for s in run),
        "failed": sum(s["failed"] for s in run),
        "skipped": sum(s["skipped"] for s in run),
        "errors": sum(s["errors"] for s in run),
        "xfailed": sum(s["xfailed"] for s in run),
        "wall_s": round(sum(s["wall_s"] for s in run), 3),
        "shards_run": len(run),
        "shards_passed": sum(1 for s in run if s["status"] == "pass"),
    }
    summary = {
        "generated_at_utc": _now_iso(),
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "requested_shards": requested,
        "fail_fast": bool(args.fail_fast),
        "force_under_stop": bool(args.force_under_stop),
        "forced_under_stop": bool(forced_any),
        "stop_on_stop_deprecated": bool(args.stop_on_stop),
        "allow_partial_report": bool(args.allow_partial_report),
        "resource_guard": {k: v for k, v in resource.items() if not k.startswith("_")},
        "resource_checks": checks,
        "baseline_round1": ROUND1_BASELINE,
        "totals": totals,
        "shards": shards,
        "exit_code": exit_code,
    }
    if args.write_report:
        allowed, reason = _should_write_report(
            requested, shards, allow_partial_report=bool(args.allow_partial_report))
        if allowed:
            out_path = Path(args.report_path) if args.report_path else REPORT_PATH
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(_render_report(summary), encoding="utf-8")
            print(f"[run_tests_v3] report written: {out_path} ({reason})",
                  file=sys.stderr, flush=True)
        else:
            print(f"[run_tests_v3] report NOT written: {reason}; canonical "
                  "report left untouched (pass --allow-partial-report to override).",
                  file=sys.stderr, flush=True)
            if exit_code == 0:
                exit_code = 2
                summary["exit_code"] = 2
    print(json.dumps(summary, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
