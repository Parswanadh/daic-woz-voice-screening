"""Synthetic tests for Round-3 W1-A parallel extraction + pen-drive packaging.

No network, no real participant data: local zip fixtures and an
in-process fake range fetcher only. Worker pools <= 4 (loaded-machine
rule). Run:  pytest tests/test_parallel_extract.py -v
"""

import importlib.util
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.parallel_extract import (  # noqa: E402
    EntrySpec,
    ParallelExtractor,
    ParticipantTask,
    build_local_tasks,
    crc32_hex,
    decompress_entry_data,
    discover_local_copy,
    iter_completed,
    load_manifest,
    parse_central_directory,
    parse_local_header,
    sha256_hex,
)

EXPECTED_RECORD_KEYS = {
    "schema_version", "participant_id", "status", "mode", "source",
    "extracted", "total_extracted_bytes", "cumulative_extracted_bytes",
    "deleted_wav", "deleted_zip", "callback_ok", "error",
    "started_at", "finished_at",
}


def _load_script(module_name: str, filename: str):
    path = PROJECT_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _wav_bytes(pid: int, repeat: int = 20) -> bytes:
    return f"FAKEWAV-{pid}-".encode() * repeat


def _transcript_bytes(pid: int) -> bytes:
    return (
        "start\tstop\tspeaker\tvalue\n"
        f"0.0\t1.0\tParticipant\thello from {pid}\n"
    ).encode()


def _make_zip(path: Path, pid: int, wav: bytes | None = None,
              transcript: bytes | None = None) -> tuple[Path, bytes, bytes]:
    wav = _wav_bytes(pid) if wav is None else wav
    transcript = _transcript_bytes(pid) if transcript is None else transcript
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{pid}_AUDIO.wav", wav)
        zf.writestr(f"{pid}_TRANSCRIPT.csv", transcript)
        zf.writestr(f"{pid}_COVAREP.csv", b"hog-decoy" * 100)      # not whitelist
        zf.writestr(f"{pid}_CLNF_hog.txt", b"hog-decoy" * 100)     # not whitelist
    return path, wav, transcript


def _spec(pid: int, name: str, content: bytes, crc=None, sha=None) -> EntrySpec:
    return EntrySpec(
        name=name, file_size=len(content),
        crc32=crc32_hex(content) if crc is None else crc,
        sha256=sha256_hex(content) if sha is None else sha,
    )


class FakeRangeFetcher:
    """In-process range fetcher: {(pid, entry): bytes}. No network."""

    def __init__(self, mapping, sleep_sec: float = 0.0):
        self.mapping = dict(mapping)
        self.sleep_sec = sleep_sec
        self.calls: list[tuple[int, str]] = []

    def __call__(self, task, spec):
        self.calls.append((task.participant_id, spec.name))
        if self.sleep_sec:
            time.sleep(self.sleep_sec)
        return self.mapping[(task.participant_id, spec.name)]


def _range_task(pid: int, wav: bytes, transcript: bytes, *,
                wav_overrides=None, tr_overrides=None) -> ParticipantTask:
    # Overrides are keyword-only: a plain **kw named "wav" would collide
    # with the positional wav-content argument at call sites.
    return ParticipantTask(
        participant_id=pid, mode="range", zip_bytes=999999,
        entries=[
            _spec(pid, f"{pid}_AUDIO.wav", wav, **(wav_overrides or {})),
            _spec(pid, f"{pid}_TRANSCRIPT.csv", transcript, **(tr_overrides or {})),
        ],
    )


def _manifest_lines(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# --------------------------------------------------------------------------
# Whitelist extraction: local zip + fake range fetcher
# --------------------------------------------------------------------------
def test_whitelist_extraction_from_local_zip(tmp_path):
    src = tmp_path / "zips"
    _make_zip(src / "300_P.zip", 300)
    _make_zip(src / "301_P.zip", 301)
    out = tmp_path / "out"
    tasks = build_local_tasks(src)
    assert [t.participant_id for t in tasks] == [300, 301]

    summary = ParallelExtractor(out, workers=2).run(tasks)

    assert summary.done_ids == [300, 301]
    assert summary.error_ids == [] and summary.refused_ids == []
    for pid, wav, transcript in (
        (300, _wav_bytes(300), _transcript_bytes(300)),
        (301, _wav_bytes(301), _transcript_bytes(301)),
    ):
        assert (out / f"{pid}_P" / f"{pid}_AUDIO.wav").read_bytes() == wav
        assert (out / f"{pid}_P" / f"{pid}_TRANSCRIPT.csv").read_bytes() == transcript
        # Decoys were never materialised.
        assert not (out / f"{pid}_P" / f"{pid}_COVAREP.csv").exists()
        assert not (out / f"{pid}_P" / f"{pid}_CLNF_hog.txt").exists()

    records = load_manifest(out / "extraction_manifest.jsonl")
    rec = records[300]
    assert EXPECTED_RECORD_KEYS <= set(rec)
    by_entry = {e["entry"]: e for e in rec["extracted"]}
    assert set(by_entry) == {"300_AUDIO.wav", "300_TRANSCRIPT.csv"}
    assert by_entry["300_AUDIO.wav"]["path"] == "300_P/300_AUDIO.wav"
    assert by_entry["300_AUDIO.wav"]["crc32"] == crc32_hex(_wav_bytes(300))
    assert by_entry["300_AUDIO.wav"]["sha256"] == sha256_hex(_wav_bytes(300))
    assert by_entry["300_AUDIO.wav"]["bytes"] == len(_wav_bytes(300))
    assert rec["total_extracted_bytes"] == len(_wav_bytes(300)) + len(_transcript_bytes(300))


def test_whitelist_extraction_fake_range_fetcher(tmp_path):
    wav, tr = _wav_bytes(300), _transcript_bytes(300)
    fetcher = FakeRangeFetcher({(300, "300_AUDIO.wav"): wav,
                                (300, "300_TRANSCRIPT.csv"): tr})
    out = tmp_path / "out"
    ex = ParallelExtractor(out, workers=2, entry_fetcher=fetcher)
    summary = ex.run([_range_task(300, wav, tr)])
    assert summary.done_ids == [300]
    assert (out / "300_P" / "300_AUDIO.wav").read_bytes() == wav
    rec = load_manifest(ex.manifest_path)[300]
    for e in rec["extracted"]:
        assert e["crc32"] == e["crc32_expected"]
        assert e["sha256"] == e["sha256_expected"]


def test_iter_completed_interface_for_window_builder(tmp_path):
    """Exact interface W1-B consumes: iter_completed(manifest, out_root)."""
    wav, tr = _wav_bytes(302), _transcript_bytes(302)
    fetcher = FakeRangeFetcher({(302, "302_AUDIO.wav"): wav,
                                (302, "302_TRANSCRIPT.csv"): tr})
    out = tmp_path / "out"
    ex = ParallelExtractor(out, workers=1, entry_fetcher=fetcher)
    ex.run([_range_task(302, wav, tr)])
    done = iter_completed(ex.manifest_path, out)
    assert len(done) == 1
    assert done[0].participant_id == 302
    assert done[0].wav_path == out / "302_P" / "302_AUDIO.wav"
    assert done[0].transcript_path == out / "302_P" / "302_TRANSCRIPT.csv"
    assert done[0].wav_path.is_file() and done[0].transcript_path.is_file()
    assert done[0].wav_deleted is False


# --------------------------------------------------------------------------
# Verification failures
# --------------------------------------------------------------------------
def test_crc_and_sha_mismatch_detected_no_files_written(tmp_path):
    wav, tr = _wav_bytes(300), _transcript_bytes(300)
    corrupt_wav = b"X" * len(wav)  # same size, wrong CRC
    fetcher = FakeRangeFetcher({
        (300, "300_AUDIO.wav"): corrupt_wav, (300, "300_TRANSCRIPT.csv"): tr,
        (301, "301_AUDIO.wav"): _wav_bytes(301), (301, "301_TRANSCRIPT.csv"): _transcript_bytes(301),
    })
    out = tmp_path / "out"
    ex = ParallelExtractor(out, workers=1, entry_fetcher=fetcher)
    tasks = [
        _range_task(300, wav, tr),  # spec hashes describe the *good* wav
        _range_task(301, _wav_bytes(301), _transcript_bytes(301),
                    wav_overrides={"sha": "0" * 64}),  # correct CRC, wrong SHA256
    ]
    summary = ex.run(tasks)
    assert summary.done_ids == []
    assert summary.error_ids == [300, 301]
    assert "CRC32 mismatch" in summary.results[0].error
    assert "SHA256 mismatch" in summary.results[1].error
    for pid in (300, 301):
        assert not (out / f"{pid}_P" / f"{pid}_AUDIO.wav").exists()
        assert not (out / f"{pid}_P" / f"{pid}_TRANSCRIPT.csv").exists()
    records = load_manifest(ex.manifest_path)
    assert records[300]["status"] == "error" and records[301]["status"] == "error"


# --------------------------------------------------------------------------
# Cap, resume, append-only manifest
# --------------------------------------------------------------------------
def test_cap_refusal(tmp_path):
    mapping, tasks = {}, []
    for pid in (300, 301, 302):
        wav = b"A" * 100
        tr = b"T" * 50  # 150 B per participant
        mapping[(pid, f"{pid}_AUDIO.wav")] = wav
        mapping[(pid, f"{pid}_TRANSCRIPT.csv")] = tr
        tasks.append(_range_task(pid, wav, tr))
    fetcher = FakeRangeFetcher(mapping)
    out = tmp_path / "out"
    ex = ParallelExtractor(out, workers=1, cap_bytes=200, entry_fetcher=fetcher)
    summary = ex.run(tasks)  # sequential: deterministic refusal set
    assert summary.done_ids == [300]
    assert summary.refused_ids == [301, 302]
    assert summary.total_extracted_bytes == 150 <= 200
    assert not (out / "301_P" / "301_AUDIO.wav").exists()
    records = load_manifest(ex.manifest_path)
    assert records[300]["cumulative_extracted_bytes"] == 150
    assert records[301]["status"] == "refused_cap"


def test_resume_skips_done_keys_without_refetch(tmp_path):
    mapping, tasks = {}, []
    for pid in (300, 301):
        mapping[(pid, f"{pid}_AUDIO.wav")] = _wav_bytes(pid)
        mapping[(pid, f"{pid}_TRANSCRIPT.csv")] = _transcript_bytes(pid)
        tasks.append(_range_task(pid, _wav_bytes(pid), _transcript_bytes(pid)))
    out = tmp_path / "out"
    ex1 = ParallelExtractor(out, workers=2, entry_fetcher=FakeRangeFetcher(mapping))
    assert ex1.run(tasks).done_ids == [300, 301]
    manifest_before = ex1.manifest_path.read_bytes()

    class ExplodingFetcher:
        def __call__(self, task, spec):  # pragma: no cover - must not run
            raise AssertionError("resume must skip done participants")

    ex2 = ParallelExtractor(out, workers=2, entry_fetcher=ExplodingFetcher())
    summary2 = ex2.run(tasks)
    assert summary2.skipped_ids == [300, 301]
    assert summary2.done_ids == []
    assert ex2.manifest_path.read_bytes() == manifest_before  # nothing appended


def test_manifest_is_append_only(tmp_path):
    out = tmp_path / "out"
    wav300, tr300 = _wav_bytes(300), _transcript_bytes(300)
    f1 = FakeRangeFetcher({(300, "300_AUDIO.wav"): wav300,
                           (300, "300_TRANSCRIPT.csv"): tr300})
    ex1 = ParallelExtractor(out, workers=1, entry_fetcher=f1)
    ex1.run([_range_task(300, wav300, tr300)])
    before = ex1.manifest_path.read_bytes()

    wav301, tr301 = _wav_bytes(301), _transcript_bytes(301)
    f2 = FakeRangeFetcher({(301, "301_AUDIO.wav"): wav301,
                           (301, "301_TRANSCRIPT.csv"): tr301})
    ex2 = ParallelExtractor(out, workers=1, entry_fetcher=f2)
    ex2.run([_range_task(301, wav301, tr301)])  # resume: only the new pid runs

    after = ex2.manifest_path.read_bytes()
    assert after[: len(before)] == before  # original bytes are a strict prefix
    assert len(after) > len(before)
    assert [r["participant_id"] for r in _manifest_lines(ex2.manifest_path)] == [300, 301]


# --------------------------------------------------------------------------
# Local discovery + local extracted tree
# --------------------------------------------------------------------------
def test_discovery_finds_fixture_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("DAIC_WOZ_PATH", raising=False)
    home = tmp_path / "home"
    fixture = home / "Downloads" / "DAIC-WOZ"
    (fixture / "300_P").mkdir(parents=True)
    (fixture / "train_split.csv").write_text("Participant_ID,PHQ_8Score\n300,12\n")
    (fixture / "300_P" / "300_AUDIO.wav").write_bytes(_wav_bytes(300))
    (fixture / "300_P" / "300_TRANSCRIPT.csv").write_bytes(_transcript_bytes(300))
    empty_cwd = tmp_path / "cwd"
    empty_cwd.mkdir()

    found = discover_local_copy(home=home, cwd=empty_cwd, include_project_root=False)
    assert found == fixture.resolve()

    # $DAIC_WOZ_PATH wins over the home search.
    env_root = home / "Documents" / "elsewhere"
    env_root.mkdir(parents=True)
    monkeypatch.setenv("DAIC_WOZ_PATH", str(env_root))
    assert discover_local_copy(home=home, cwd=empty_cwd,
                               include_project_root=False) == env_root.resolve()
    monkeypatch.delenv("DAIC_WOZ_PATH", raising=False)

    # Absent everywhere -> None cleanly, no downloads attempted.
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    assert discover_local_copy(home=empty_home, cwd=empty_cwd,
                               include_project_root=False) is None


def test_local_extracted_tree_copy_and_adopt(tmp_path):
    src = tmp_path / "src"
    (src / "301_P").mkdir(parents=True)
    (src / "301_P" / "301_AUDIO.wav").write_bytes(_wav_bytes(301))
    (src / "301_P" / "301_TRANSCRIPT.csv").write_bytes(_transcript_bytes(301))
    (src / "301_P" / "301_COVAREP.csv").write_bytes(b"decoy")
    tasks = build_local_tasks(src)
    assert [t.participant_id for t in tasks] == [301]

    out = tmp_path / "out"
    summary = ParallelExtractor(out, workers=1).run(tasks)
    assert summary.done_ids == [301]
    assert (out / "301_P" / "301_AUDIO.wav").read_bytes() == _wav_bytes(301)
    assert not (out / "301_P" / "301_COVAREP.csv").exists()

    # Adopt-in-place: output root == source root re-verifies, no copy churn.
    ex2 = ParallelExtractor(src, manifest_path=tmp_path / "adopt.jsonl", workers=1)
    summary2 = ex2.run(build_local_tasks(src))
    assert summary2.done_ids == [301]
    assert (src / "301_P" / "301_AUDIO.wav").read_bytes() == _wav_bytes(301)


# --------------------------------------------------------------------------
# Bounds, callback+delete, zip CD parsing, speedup
# --------------------------------------------------------------------------
def test_workers_hard_max(tmp_path):
    with pytest.raises(ValueError, match="workers"):
        ParallelExtractor(tmp_path / "out", workers=17)
    with pytest.raises(ValueError, match="workers"):
        ParallelExtractor(tmp_path / "out", workers=0)


def test_delete_wav_and_zip_after_callback(tmp_path):
    zip_path, wav, _tr = _make_zip(tmp_path / "fetched_300.zip", 300)
    seen = {}

    def callback(record, paths):
        seen["record_pid"] = record["participant_id"]
        seen["wav_existed"] = paths["wav"].is_file()
        seen["zip_existed"] = zip_path.is_file()

    out = tmp_path / "out"
    ex = ParallelExtractor(
        out, workers=1, mode="fullzip",
        zip_fetcher=lambda task: zip_path,
        on_complete=callback,
        delete_wav_after_callback=True,
        delete_zip_after_callback=True,
    )
    summary = ex.run([ParticipantTask(participant_id=300, mode="fullzip")])
    assert summary.done_ids == [300]
    assert seen == {"record_pid": 300, "wav_existed": True, "zip_existed": True}
    assert not (out / "300_P" / "300_AUDIO.wav").exists()          # wav deleted
    assert (out / "300_P" / "300_TRANSCRIPT.csv").is_file()        # transcript kept
    assert not zip_path.exists()                                   # temp zip deleted
    rec = load_manifest(ex.manifest_path)[300]
    assert rec["deleted_wav"] is True and rec["deleted_zip"] is True
    assert rec["callback_ok"] is True
    done = iter_completed(ex.manifest_path, out)
    assert [d.participant_id for d in done] == [300] and done[0].wav_deleted is True


def test_central_directory_parser_on_synthetic_zip():
    buf = io.BytesIO()
    contents = {"300_AUDIO.wav": _wav_bytes(300), "300_TRANSCRIPT.csv": _transcript_bytes(300)}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in contents.items():
            zf.writestr(name, data)
    blob = buf.getvalue()
    specs = {s.name: s for s in parse_central_directory(blob, len(blob))}
    assert set(specs) == set(contents)
    for name, data in contents.items():
        spec = specs[name]
        assert spec.crc32 == crc32_hex(data) and spec.file_size == len(data)
        assert spec.local_header_offset is not None
        method, fnlen, extralen = parse_local_header(
            blob[spec.local_header_offset: spec.local_header_offset + 30])
        start = spec.local_header_offset + 30 + fnlen + extralen
        raw = blob[start: start + (spec.compressed_size or 0)]
        assert decompress_entry_data(raw, method, spec.file_size, spec.crc32) == data


def test_parallel_faster_than_sequential_on_fixture(tmp_path):
    pids = list(range(300, 308))
    mapping, tasks = {}, []
    for pid in pids:
        mapping[(pid, f"{pid}_AUDIO.wav")] = _wav_bytes(pid)
        mapping[(pid, f"{pid}_TRANSCRIPT.csv")] = _transcript_bytes(pid)
        tasks.append(_range_task(pid, _wav_bytes(pid), _transcript_bytes(pid)))

    def timed(label):
        fetcher = FakeRangeFetcher(mapping, sleep_sec=0.05)
        ex = ParallelExtractor(tmp_path / label, workers=4, entry_fetcher=fetcher)
        t0 = time.perf_counter()
        summary = ex.run(tasks, workers=1 if label == "seq" else 4)
        return time.perf_counter() - t0, summary

    seq_elapsed, seq = timed("seq")
    par_elapsed, par = timed("par")
    assert seq.done_ids == pids and par.done_ids == pids
    # 16 sleeps of 50 ms: sequential ~0.8 s, 4 workers ~0.2 s. Generous
    # margin so loaded machines do not flake the ratio.
    assert par_elapsed < seq_elapsed * 0.75, (seq_elapsed, par_elapsed)


# --------------------------------------------------------------------------
# CLI: scripts/download_parallel.py
# --------------------------------------------------------------------------
def test_cli_local_dry_run_default_safe_and_remote_gate(tmp_path):
    cli = _load_script("download_parallel_cli", "download_parallel.py")
    src = tmp_path / "zips"
    _make_zip(src / "300_P.zip", 300)
    out = tmp_path / "cli_out"

    # Explicit dry-run AND bare default (no --execute) both extract nothing.
    for extra in (["--dry-run"], []):
        rc = cli.main(["--mode", "local", "--source-root", str(src),
                       "--out-root", str(out), "--workers", "2", *extra])
        assert rc == 0
        assert not (out / "300_P").exists()

    # Remote --execute without agreement refuses (tiny synthetic manifest, no network).
    sizes = tmp_path / "dataset_sizes.json"
    sizes.write_text(json.dumps({"participant_zip_bytes_exact_head": {"300": 12345}}))
    rc = cli.main(["--mode", "range", "--manifest", str(sizes),
                   "--out-root", str(out), "--workers", "2", "--execute"])
    assert rc == 2
    assert not (out / "300_P").exists()

    # Validation refusals.
    assert cli.main(["--mode", "local", "--source-root", str(src),
                     "--workers", "99", "--dry-run"]) == 2
    assert cli.main(["--mode", "local", "--source-root", str(src),
                     "--cap-gb", "11", "--dry-run"]) == 2


def test_cli_local_execute_extracts(tmp_path):
    cli = _load_script("download_parallel_cli_exec", "download_parallel.py")
    src = tmp_path / "zips"
    _make_zip(src / "300_P.zip", 300)
    out = tmp_path / "cli_out"
    rc = cli.main(["--mode", "local", "--source-root", str(src),
                   "--out-root", str(out), "--workers", "2", "--execute"])
    assert rc == 0
    assert (out / "300_P" / "300_AUDIO.wav").read_bytes() == _wav_bytes(300)
    assert (out / "extraction_manifest.jsonl").is_file()


# --------------------------------------------------------------------------
# Pen-drive packaging: scripts/package_pendrive.py
# --------------------------------------------------------------------------
def _package_sources(tmp_path: Path) -> dict[str, Path]:
    feats = tmp_path / "src_features"
    feats.mkdir(parents=True, exist_ok=True)
    (feats / "features.csv").write_text("participant_id,f0\n300,110.0\n")
    models = tmp_path / "src_models"
    models.mkdir(parents=True, exist_ok=True)
    (models / "model.bin").write_bytes(b"model-bytes")
    manifests = tmp_path / "src_manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    (manifests / "extraction_manifest.jsonl").write_text('{"participant_id": 300}\n')
    report = tmp_path / "src_report"
    report.mkdir(parents=True, exist_ok=True)
    (report / "report.md").write_text("# synthetic report\n")
    return {"features": feats, "models": models, "manifests": manifests, "report": report}


def test_package_builds_verifies_and_detects_tamper(tmp_path):
    pkg = _load_script("package_pendrive", "package_pendrive.py")
    out = tmp_path / "pendrive"
    summary = pkg.build_package(_package_sources(tmp_path), out, cap_bytes=1_000_000)
    assert summary["verified"] is True
    assert summary["total_bytes"] <= 1_000_000
    for sub in ("features", "embeddings", "models", "manifests", "metrics", "report"):
        assert (out / sub).is_dir()
    assert (out / "SHA256SUMS").is_file() and (out / "PACKAGE_MANIFEST.json").is_file()
    result = pkg.verify_package(out)
    assert result["ok"] is True and result["checked"] == summary["file_count"] + 1

    # sha256sum -c logic: one flipped byte must fail verification.
    victim = out / "features" / "features.csv"
    victim.write_bytes(victim.read_bytes() + b"x")
    bad = pkg.verify_package(out)
    assert bad["ok"] is False
    assert any("features/features.csv" in f for f in bad["failures"])
    assert pkg.main(["--verify-dir", str(out)]) == 1


def test_package_refuses_over_cap_and_cli_dry_run(tmp_path):
    pkg = _load_script("package_pendrive_cap", "package_pendrive.py")
    out = tmp_path / "pendrive"
    with pytest.raises(pkg.PackageCapError):
        pkg.build_package(_package_sources(tmp_path), out, cap_bytes=10)
    assert not out.exists()  # refused before creating anything

    rc = pkg.main(["--out-dir", str(out), "--input-root", str(tmp_path),
                   "--features-dir", str(_package_sources(tmp_path)["features"])])
    assert rc == 0  # dry-run default
    assert not out.exists()
    assert pkg.main(["--out-dir", str(out), "--cap-gb", "11", "--dry-run"]) == 2
