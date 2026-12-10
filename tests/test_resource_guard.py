"""Tests for scripts/check_resources.py — fixture strings only, no live machine.

Covers: `free -h` / nvidia-smi parsing from mocked captured output,
the ONE tier rule (STOP <2 GiB, CAUTION 2–<6 GiB = half pools, GO ≥6 GiB
= full pools; report carries pool_tier/ram_tier), GPU refusal rules plus
the --ignore-pid/--allow-gpu-process/--cpu-only allowances (planned
features∥embeddings overlap must not false-STOP on its own GPU pid, a
true usurper still STOPs), disk floor, --min-available-gb override, and
CLI exit codes (0/2/3) via an injected snapshot (collect_snapshot is
never called here). (Fix Round 1/5.)
"""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_resources.py"
spec = importlib.util.spec_from_file_location("check_resources", SCRIPT)
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)


# --- Fixtures: captured-shape strings (this machine class, 2026-12-09) ----
FREE_H_LOW = """\
              total        used        free      shared  buff/cache   available
Mem:            15Gi        13Gi       431Mi       253Mi       2.3Gi       1.5Gi
Swap:           26Gi        18Gi       8.4Gi
"""

FREE_H_ROOMY = """\
              total        used        free      shared  buff/cache   available
Mem:            15Gi        10Gi       3.0Gi       100Mi       2.0Gi       5.0Gi
Swap:           26Gi         0B          26Gi
"""

FREE_H_MIB = """\
              total        used        free      shared  buff/cache   available
Mem:           15360Mi     10240Mi      3072Mi       100Mi      2048Mi      5120Mi
Swap:          26624Mi          0Mi
"""

GPU_MEM_UNITS = "8188 MiB, 905 MiB, 6878 MiB, NVIDIA GeForce RTX 4070 Laptop GPU\n"
GPU_MEM_NOUNITS = "8188, 905, 6878\n"
GPU_MEM_BUSY = "8188, 7000, 1188\n"
GPU_APPS_EMPTY = ""
GPU_APPS_ONE = "12345, python3, 1200\n"
GPU_APPS_TWO = "12345, python3, 1200\n6789, train.py, 2400 MiB\n"
GPU_MEM_HEADER = ("name, memory.total [MiB], memory.used [MiB], "
                  "memory.free [MiB]\n8188, 905, 6878\n")
# Snapshot with a pid list (what collect_snapshot now returns live):
OUR_GPU_PID = {"pid": 4242, "process_name": "embeddings", "used_mib": 1863}
USURPER_PID = {"pid": 9999, "process_name": "someone-else", "used_mib": 2000}


def snap(**over):
    base = {
        "ram_available_gb": 8.0,
        "cpus": 22,
        "gpu_total_mib": 8188,
        "gpu_used_mib": 905,
        "gpu_free_mib": 7283,
        "gpu_process_count": 0,
        "disk_free_gb": 127.0,
        "loadavg": [2.0, 2.0, 2.0],
    }
    base.update(over)
    return base


# --- Parsers ---------------------------------------------------------------
def test_parse_free_h_low_available():
    parsed = cr.parse_free_h(FREE_H_LOW)
    assert parsed["available_gb"] == pytest.approx(1.5)
    assert parsed["total_gb"] == pytest.approx(15.0)
    assert parsed["free_gb"] == pytest.approx(431 / 1024)


def test_parse_free_h_roomy_and_mib_units():
    assert cr.parse_free_h(FREE_H_ROOMY)["available_gb"] == pytest.approx(5.0)
    assert cr.parse_free_h(FREE_H_MIB)["available_gb"] == pytest.approx(5.0)
    assert cr.parse_free_h(FREE_H_MIB)["total_gb"] == pytest.approx(15.0)


def test_parse_free_h_no_mem_line_raises():
    with pytest.raises(ValueError):
        cr.parse_free_h("Swap: 26Gi 18Gi 8.4Gi\n")


def test_parse_gpu_memory_units_and_nounits():
    assert cr.parse_gpu_memory(GPU_MEM_UNITS) == (8188, 905, 6878)
    assert cr.parse_gpu_memory(GPU_MEM_NOUNITS) == (8188, 905, 6878)
    assert cr.parse_gpu_memory(GPU_MEM_BUSY) == (8188, 7000, 1188)
    assert cr.parse_gpu_memory("") == (None, None, None)


def test_parse_gpu_memory_skips_header_line():
    assert cr.parse_gpu_memory(GPU_MEM_HEADER) == (8188, 905, 6878)
    assert cr.parse_gpu_memory("junk line\n\n8188, 905, 6878\n") == (8188, 905, 6878)


def test_human_to_gib_binary_vs_decimal_suffixes():
    assert cr._human_to_gib("1.5Gi") == pytest.approx(1.5)
    assert cr._human_to_gib("512Mi") == pytest.approx(0.5)
    assert cr._human_to_gib("1.5GB") == pytest.approx(1.5 * 1000 ** 3 / 1024 ** 3)
    assert cr._human_to_gib("500MB") == pytest.approx(500 * 1000 ** 2 / 1024 ** 3)
    assert cr._human_to_gib("1024B") == pytest.approx(1024 / 1024 ** 3)
    assert cr._human_to_gib("2G") == pytest.approx(2.0)  # legacy short = binary


def test_parse_compute_apps():
    assert cr.parse_compute_apps(GPU_APPS_EMPTY) == []
    assert cr.parse_compute_apps("No running processes found\n") == []
    one = cr.parse_compute_apps(GPU_APPS_ONE)
    assert one == [{"pid": 12345, "process_name": "python3", "used_mib": 1200}]
    assert len(cr.parse_compute_apps(GPU_APPS_TWO)) == 2
    assert cr.parse_compute_apps(GPU_APPS_TWO)[1]["used_mib"] == 2400


# --- Verdict thresholds: ONE tier rule (STOP<2, CAUTION 2-<6 half, GO>=6) ---
@pytest.mark.parametrize("ram,expected", [
    (1.0, "STOP"), (1.99, "STOP"),
    (2.0, "CAUTION"), (3.0, "CAUTION"), (5.0, "CAUTION"), (5.99, "CAUTION"),
    (6.0, "GO"), (8.0, "GO"), (14.0, "GO"),
])
def test_ram_thresholds(ram, expected):
    assert cr.build_report(snap(ram_available_gb=ram))["verdict"] == expected


def test_pool_tier_field_at_5gib_is_half_not_full():
    # The Round-1 contradiction case: at 5 GiB the answer is unambiguous.
    report = cr.build_report(snap(ram_available_gb=5.0))
    assert report["verdict"] == "CAUTION"
    assert report["ram_tier"] == "CAUTION"
    assert report["pool_tier"] == "half"          # features=4, never 8
    assert cr.build_report(snap(ram_available_gb=6.0))["pool_tier"] == "full"
    assert cr.build_report(snap(ram_available_gb=1.0))["pool_tier"] == "none"
    # Non-RAM caution (saturated load) also drops a RAM-GO box to half pools.
    loaded = cr.build_report(snap(loadavg=[99.0, 1.0, 1.0]))
    assert loaded["ram_tier"] == "GO" and loaded["pool_tier"] == "half"


def test_min_available_override_raises_stop_floor():
    assert cr.build_report(snap(ram_available_gb=5.0),
                           min_available_gb=6.0)["verdict"] == "STOP"
    assert cr.build_report(snap(ram_available_gb=6.0),
                           min_available_gb=6.0)["verdict"] == "GO"
    # Lowering the floor to 1 GiB keeps the 6 GiB CAUTION/GO boundary.
    assert cr.build_report(snap(ram_available_gb=1.5),
                           min_available_gb=1.0)["verdict"] == "CAUTION"
    assert cr.build_report(snap(ram_available_gb=5.0),
                           min_available_gb=1.0)["verdict"] == "CAUTION"
    assert cr.build_report(snap(ram_available_gb=5.0),
                           min_available_gb=1.0)["thresholds"]["caution_available_gb"] == 6.0


def test_gpu_refusal_other_process():
    report = cr.build_report(snap(gpu_process_count=1))
    assert report["verdict"] == "STOP"
    assert any("other compute process" in r for r in report["reasons"])


def test_gpu_ignore_own_pid_allows_planned_overlap():
    # Re-poll during features∥embeddings: our own GPU stream is ignored,
    # a usurper pid still STOPs (Important 2).
    own = snap(gpu_processes=[OUR_GPU_PID], gpu_process_count=1)
    strict = cr.build_report(own)
    assert strict["verdict"] == "STOP" and strict["gpu_mode"] == "strict"
    allowed = cr.build_report(own, ignore_pids=[OUR_GPU_PID["pid"]])
    assert allowed["verdict"] == "GO"
    assert allowed["gpu_other_process_count"] == 0
    assert allowed["ignored_gpu_pids"] == [OUR_GPU_PID["pid"]]
    both = snap(gpu_processes=[OUR_GPU_PID, USURPER_PID], gpu_process_count=2)
    assert cr.build_report(both, ignore_pids=[4242])["verdict"] == "STOP"


def test_gpu_allow_process_and_cpu_only_modes():
    busy = snap(gpu_processes=[USURPER_PID], gpu_process_count=1)
    assert cr.build_report(busy, allow_gpu_process=True)["verdict"] == "GO"
    # ...but the >6 GiB used rule still protects an allow-mode launch:
    over = snap(gpu_processes=[USURPER_PID], gpu_used_mib=7000)
    assert cr.build_report(over, allow_gpu_process=True)["verdict"] == "STOP"
    # cpu-only ignores the whole GPU dimension (process + used + unknown):
    assert cr.build_report(snap(gpu_processes=[USURPER_PID],
                                gpu_used_mib=7000), cpu_only=True)["verdict"] == "GO"
    unknown = snap(gpu_total_mib=None, gpu_used_mib=None, gpu_free_mib=None,
                   gpu_process_count=None, gpu_processes=None)
    assert cr.build_report(unknown, cpu_only=True)["verdict"] == "GO"
    assert cr.build_report(unknown)["verdict"] == "CAUTION"


def test_junk_loadavg_does_not_crash_report():
    report = cr.build_report(snap(loadavg=["bogus", None, 2.0]))
    assert report["loadavg"][0] is None and report["loadavg"][2] == 2.0
    json.dumps(report)


def test_gpu_refusal_over_6gib_used_boundary():
    assert cr.build_report(snap(gpu_used_mib=6145))["verdict"] == "STOP"
    assert cr.build_report(snap(gpu_used_mib=6144))["verdict"] == "GO"
    assert cr.build_report(snap(gpu_used_mib=905))["verdict"] == "GO"


def test_gpu_unknown_is_caution_unless_required():
    unknown = snap(gpu_total_mib=None, gpu_used_mib=None,
                   gpu_free_mib=None, gpu_process_count=None)
    assert cr.build_report(unknown)["verdict"] == "CAUTION"
    assert cr.build_report(unknown, require_gpu=True)["verdict"] == "STOP"


def test_disk_floor_and_band():
    assert cr.build_report(snap(disk_free_gb=9.9))["verdict"] == "STOP"
    assert cr.build_report(snap(disk_free_gb=10.0))["verdict"] == "CAUTION"
    assert cr.build_report(snap(disk_free_gb=20.0))["verdict"] == "GO"
    assert cr.build_report(snap(disk_free_gb=15.0),
                           min_disk_free_gb=20.0)["verdict"] == "STOP"


def test_load_saturation_is_caution_only():
    assert cr.build_report(snap(loadavg=[22.0, 3.0, 3.0]))["verdict"] == "CAUTION"
    assert cr.build_report(snap(loadavg=[21.9, 3.0, 3.0]))["verdict"] == "GO"


def test_report_shape_and_json_serialisable():
    report = cr.build_report(snap())
    for key in ("ram_available_gb", "cpus", "gpu_free_mib", "disk_free_gb",
                "loadavg", "verdict", "ram_tier", "pool_tier",
                "gpu_other_process_count", "gpu_mode", "ignored_gpu_pids"):
        assert key in report
    assert report["pool_tier"] == "full" and report["gpu_mode"] == "strict"
    json.dumps(report)  # must not raise


# --- CLI exit codes (injected snapshot, no live calls) -----------------------
def test_main_exit_codes_and_json(capsys):
    assert cr.main(["--json"], snapshot=snap()) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "GO"
    assert out["ram_available_gb"] == 8.0
    assert out["gpu_free_mib"] == 7283

    assert cr.main(["--json"], snapshot=snap(ram_available_gb=3.0)) == 2
    assert json.loads(capsys.readouterr().out)["verdict"] == "CAUTION"

    assert cr.main(["--json"], snapshot=snap(ram_available_gb=1.0)) == 3
    assert json.loads(capsys.readouterr().out)["verdict"] == "STOP"

    assert cr.main([], snapshot=snap(gpu_process_count=2)) == 3
    assert json.loads(capsys.readouterr().out)["verdict"] == "STOP"


def test_main_min_available_option(capsys):
    code = cr.main(["--json", "--min-available-gb", "9"],
                   snapshot=snap(ram_available_gb=8.0))
    assert code == 3
    assert json.loads(capsys.readouterr().out)["thresholds"]["min_available_gb"] == 9.0


def test_main_gpu_allowance_flags(capsys):
    own = snap(gpu_processes=[OUR_GPU_PID], gpu_process_count=1)
    assert cr.main(["--json"], snapshot=own) == 3                     # strict
    capsys.readouterr()
    assert cr.main(["--json", "--ignore-pid", "4242"], snapshot=own) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gpu_mode"] == "ignore-pids" and out["pool_tier"] == "full"
    usurped = snap(gpu_processes=[OUR_GPU_PID, USURPER_PID], gpu_process_count=2)
    assert cr.main(["--json", "--ignore-pid", "4242"], snapshot=usurped) == 3
    capsys.readouterr()
    assert cr.main(["--json", "--allow-gpu-process"], snapshot=usurped) == 0
    capsys.readouterr()
    assert cr.main(["--json", "--cpu-only"], snapshot=usurped) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gpu_mode"] == "cpu-only"
    # --cpu-only and --require-gpu are mutually exclusive (argparse exit):
    with pytest.raises(SystemExit):
        cr.main(["--json", "--cpu-only", "--require-gpu"], snapshot=own)
    capsys.readouterr()
