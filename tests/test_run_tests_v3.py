"""Fix-Round-1 unit tests for scripts/run_tests_v3.py (W2-C owned scope).

Render-only + pure-logic + mocked-guard tests: no real shards execute.
The resource guard and shard runner are monkeypatched with fakes, except
the process-group kill test which spawns (and kills) one tiny sleep
process. Run:  python -m pytest tests/test_run_tests_v3.py -v
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_tests_v3_under_test", PROJECT_ROOT / "scripts" / "run_tests_v3.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


runner = _load_runner()

STOP_GUARD = {"verdict": "STOP", "ram_available_gb": 1.4, "reasons": ["test fake STOP"]}
GO_GUARD = {"verdict": "GO", "ram_available_gb": 9.0, "reasons": []}


def _fake_summary(*, forced: bool = False, verdict: str = "GO") -> dict:
    shards = [{
        "name": name, "files": files, "status": "pass", "exit_code": 0,
        "passed": 10, "failed": 0, "skipped": 0, "errors": 0, "xfailed": 0,
        "wall_s": 1.0,
    } for name, files in runner.SHARDS.items()]
    return {
        "generated_at_utc": "2026-12-10T00:00:00+00:00",
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "requested_shards": list(runner.SHARDS),
        "forced_under_stop": forced,
        "exit_code": 0,
        "resource_guard": {"verdict": verdict, "ram_available_gb": 1.4, "reasons": []},
        "resource_checks": [
            {"stage": "initial", "verdict": verdict, "ram_available_gb": 1.4,
             "forced_under_stop": forced, "proceed": True},
            {"stage": "before:e2e_parallel", "verdict": verdict,
             "ram_available_gb": 1.4, "forced_under_stop": forced, "proceed": True},
        ],
        "totals": {"passed": 191, "failed": 0, "skipped": 0, "errors": 0,
                   "xfailed": 0, "wall_s": 21.31, "shards_run": 8,
                   "shards_passed": 8},
        "shards": shards,
    }


# --------------------------------------------------------------------------
# IMPORTANT 1: template preserves every hand-added section by construction
# --------------------------------------------------------------------------
def test_render_report_preserves_curated_sections():
    text = runner._render_report(_fake_summary())
    # Findings with F1 FIXED routing intact (W1-C fix round 2).
    assert "## Findings (F1 FIXED in W1-C fix round 2" in text
    assert "FIXED (W1-C fix round 2): BOOKKEEPING_COLS + canonical_119 branch" in text
    assert "exactly 119 canonical `FEATURE_NAMES`" in text
    assert "E2E manual restriction now redundant" in text
    assert "F2 (minor, warnings only)" in text
    # Baseline delta arithmetic + classical/deep caveat.
    assert "Arithmetic delta vs Round-1: +123 passed, -1 skipped, 0 failed" in text
    assert "`tests/test_classical.py` and `tests/test_deep.py` are **not**" in text
    assert "`tests/test_run_tests_v3.py` (this runner's" in text
    assert "252 tests = 199 in the v3" in text
    # Verification sequence + latency cross-checks.
    assert "## Verification sequence" in text
    assert "15 passed in 5.38s" in text
    assert "## Latency sanity (warm predictor, synthetic wav)" in text
    assert "0.040s" in text
    # Not-covered section.
    assert "## Not covered / deferred by design (not RAM-blocked shards)" in text
    assert "Real remote range/full-zip fetch: **not exercised**" in text
    # Per-shard recheck wording (no stale "checked once" claim).
    assert "re-checked before each requested shard" in text
    # Unforced GO render must not claim a forced override.
    assert "forced under STOP" not in text


def test_render_report_forced_under_stop_header():
    text = runner._render_report(_fake_summary(forced=True, verdict="STOP"))
    assert "forced under STOP (--force-under-stop)" in text


def test_should_write_report_and_complete_run_pure():
    all_names = list(runner.SHARDS)
    ran = [{"name": n, "status": "pass"} for n in all_names]
    assert runner._is_complete_run(all_names, ran) is True
    assert runner._should_write_report(all_names, ran)[0] is True

    assert runner._is_complete_run(["e2e_parallel"],
                                   [{"name": "e2e_parallel", "status": "pass"}]) is False
    allowed, reason = runner._should_write_report(["e2e_parallel"], ran[:1])
    assert allowed is False and "partial" in reason
    allowed, _ = runner._should_write_report(["e2e_parallel"], ran[:1],
                                             allow_partial_report=True)
    assert allowed is True

    incomplete = ran[:-1] + [{"name": "e2e_parallel", "status": "not_run"}]
    assert runner._is_complete_run(all_names, incomplete) is False
    allowed, reason = runner._should_write_report(all_names, incomplete)
    assert allowed is False and "incomplete" in reason


# --------------------------------------------------------------------------
# IMPORTANT 2: STOP enforced by default; --force-under-stop overrides
# --------------------------------------------------------------------------
@pytest.mark.parametrize("verdict,force,proceed,forced", [
    ("STOP", False, False, False),
    ("STOP", True, True, True),
    ("CAUTION", False, True, False),
    ("GO", False, True, False),
    ("GO", True, True, False),
    ("unknown", False, True, False),
])
def test_stop_decision_pure(verdict, force, proceed, forced):
    decision = runner._stop_decision(verdict, force)
    assert decision["proceed"] is proceed
    assert decision["forced_under_stop"] is forced
    assert decision["action"] == ("proceed" if proceed else "abort_stop")


def _fake_run_shard(calls):
    def fake(name, files, timeout):
        calls.append(name)
        return {"name": name, "files": files, "status": "pass", "exit_code": 0,
                "wall_s": 0.01, "passed": 1, "failed": 0, "skipped": 0,
                "errors": 0, "xfailed": 0}
    return fake


def _summary_from(capsys):
    # Runner progress goes to stderr; stdout is exactly one JSON document.
    return json.loads(capsys.readouterr().out)


def test_main_aborts_on_stop_without_force(monkeypatch, capsys):
    calls: list[str] = []
    monkeypatch.setattr(runner, "_run_resource_guard", lambda: dict(STOP_GUARD))

    def _boom(name, files, timeout):  # pragma: no cover - must never run
        calls.append(name)
        raise AssertionError("shard executed under STOP without --force-under-stop")

    monkeypatch.setattr(runner, "_run_shard", _boom)
    code = runner.main(["--shard", "e2e_parallel"])
    summary = _summary_from(capsys)
    assert code == 3
    assert calls == []
    assert summary["exit_code"] == 3
    assert summary["forced_under_stop"] is False
    assert all(s["status"] == "not_run" for s in summary["shards"])
    assert summary["totals"]["shards_run"] == 0


def test_main_forced_under_stop_runs_single_shard(monkeypatch, capsys):
    calls: list[str] = []
    monkeypatch.setattr(runner, "_run_resource_guard", lambda: dict(STOP_GUARD))
    monkeypatch.setattr(runner, "_run_shard", _fake_run_shard(calls))
    code = runner.main(["--shard", "e2e_parallel", "--force-under-stop"])
    summary = _summary_from(capsys)
    assert code == 0
    assert calls == ["e2e_parallel"]
    assert summary["forced_under_stop"] is True
    stages = [c["stage"] for c in summary["resource_checks"]]
    assert stages == ["initial", "before:e2e_parallel"]  # per-shard recheck recorded


def test_main_recheck_aborts_remaining_shards(monkeypatch, capsys):
    calls: list[str] = []
    guard_seq = [dict(GO_GUARD), dict(GO_GUARD), dict(STOP_GUARD), dict(STOP_GUARD)]

    def fake_guard():
        return guard_seq.pop(0) if guard_seq else dict(STOP_GUARD)

    monkeypatch.setattr(runner, "_run_resource_guard", fake_guard)
    monkeypatch.setattr(runner, "_run_shard", _fake_run_shard(calls))
    code = runner.main(["--shard", "resource_guard,data_features"])
    summary = _summary_from(capsys)
    assert code == 3
    assert calls == ["resource_guard"]  # second shard never executed
    by_name = {s["name"]: s for s in summary["shards"]}
    assert by_name["resource_guard"]["status"] == "pass"
    assert by_name["data_features"]["status"] == "not_run"
    assert "recheck" in by_name["data_features"]["reason"]


# --------------------------------------------------------------------------
# IMPORTANT 1 (cont.): partial --write-report refused with exit 2
# --------------------------------------------------------------------------
def test_main_partial_write_report_refused_exit2(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(runner, "_run_resource_guard", lambda: dict(GO_GUARD))
    monkeypatch.setattr(runner, "_run_shard", _fake_run_shard([]))
    report = tmp_path / "partial.md"
    with pytest.raises(SystemExit) as excinfo:
        runner.main(["--shard", "e2e_parallel", "--write-report",
                     "--report-path", str(report)])
    assert excinfo.value.code == 2
    assert "--allow-partial-report" in capsys.readouterr().err
    assert not report.exists()  # never clobbers anything on refusal


def test_main_partial_write_report_allowed_with_flag(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(runner, "_run_resource_guard", lambda: dict(GO_GUARD))
    monkeypatch.setattr(runner, "_run_shard", _fake_run_shard([]))
    report = tmp_path / "partial.md"
    code = runner.main(["--shard", "e2e_parallel", "--write-report",
                        "--allow-partial-report", "--report-path", str(report)])
    assert code == 0
    text = report.read_text(encoding="utf-8")
    assert "FIXED (W1-C fix round 2)" in text


# --------------------------------------------------------------------------
# Minors: process-group kill + count parsing
# --------------------------------------------------------------------------
def test_kill_process_group_terminates_sleep_process():
    proc = runner.subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=runner.subprocess.DEVNULL, stderr=runner.subprocess.DEVNULL,
        start_new_session=True)
    try:
        t0 = time.perf_counter()
        runner._kill_process_group(proc)
        assert proc.wait(timeout=5) is not None
        assert time.perf_counter() - t0 < 10.0
    finally:
        if proc.poll() is None:  # pragma: no cover - kill helper already ran
            runner._kill_process_group(proc)


def test_parse_counts_basic():
    counts = runner._parse_counts("== 3 passed, 1 skipped, 2 errors in 0.5s ==")
    assert counts == {"passed": 3, "failed": 0, "skipped": 1, "errors": 2,
                      "xfailed": 0}
    assert runner._parse_counts("no tests ran")["passed"] == 0
