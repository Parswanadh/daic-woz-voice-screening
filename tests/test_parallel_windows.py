"""W1-B parallel windows/features/embeddings tests (synthetic only).

6 participants via ``make_synthetic_wav``, 2 feature workers.  No real
DAIC-WOZ audio, no librosa, no torch, no network required: the embedding
stage is exercised in stub timing mode only (outputs meaningless).
Run:  pytest tests/test_parallel_windows.py -q
"""

import csv
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import TranscriptSegment  # noqa: E402
from src.features.audio_features import FEATURE_NAMES, make_synthetic_wav  # noqa: E402
from src.features.parallel_windows import (  # noqa: E402
    METADATA_COLS,
    REFUSAL_EXCLUDED,
    REFUSAL_NO_TRANSCRIPT,
    BackendDriftError,
    ParticipantSource,
    ResumeConfigMismatchError,
    amdahl_estimate,
    assert_pinned_backend,
    build_all_windows,
    build_windows_for_participant,
    detect_backend,
    discover_sources,
    extract_features_parallel,
    make_synthetic_sources,
    run_embedding_worker,
    window_config,
    write_windows_jsonl,
)

PIDS = [9001, 9002, 9003, 9004, 9005, 9006]
DURATIONS = [12.0, 17.0, 22.0, 12.0, 17.0, 22.0]  # joined lengths 10/15/20...
SPLITS = {9001: "train", 9002: "train", 9003: "dev",
          9004: "dev", 9005: "test", 9006: "test"}


def _make_participant(root: Path, pid: int, duration: float) -> ParticipantSource:
    wav = make_synthetic_wav(root / f"{pid}_AUDIO.wav",
                             frequency_hz=180.0 + (pid % 5) * 30.0,
                             duration_sec=duration,
                             tone_sec=1.2, pause_sec=0.4)
    transcript = root / f"{pid}_TRANSCRIPT.csv"
    # Participant [0, d-3], Ellie [d-3, d-1] (must be excluded), Participant [d-1, d].
    transcript.write_text(
        "start\tstop\tspeaker\tvalue\n"
        f"0.0\t{duration - 3:.3f}\tParticipant\ta participant answer with several words\n"
        f"{duration - 3:.3f}\t{duration - 1:.3f}\tEllie\tan interviewer question here\n"
        f"{duration - 1:.3f}\t{duration:.3f}\tParticipant\tclosing participant words\n",
        encoding="utf-8")
    return ParticipantSource(pid, wav, transcript, split=SPLITS[pid],
                             phq8_score=12.0, phq8_binary=1)


@pytest.fixture(scope="module")
def six_sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("w1b_src")
    return [_make_participant(root, pid, dur)
            for pid, dur in zip(PIDS, DURATIONS)]


@pytest.fixture(scope="module")
def extracted(six_sources, tmp_path_factory):
    out = tmp_path_factory.mktemp("w1b_out")
    windows = build_all_windows(six_sources, seed=42)
    summary = extract_features_parallel(
        six_sources, out, windows_by_pid=windows, workers=2, seed=42)
    return out, windows, summary


# --------------------------------------------------------------------------
# Window provenance: participant-only, no split overlap
# --------------------------------------------------------------------------
def test_window_provenance_participant_only_no_split_overlap(six_sources):
    windows = build_all_windows(six_sources, seed=42)
    pid_to_splits = {}
    for src in six_sources:
        pid, dur = src.participant_id, DURATIONS[PIDS.index(src.participant_id)]
        ellie = (dur - 3.0, dur - 1.0)
        for w in windows[pid]:
            # Every covered piece lies in participant audio, never Ellie.
            for a, b in w.pieces:
                assert not (a < ellie[1] and b > ellie[0]) or \
                    (b <= ellie[0] + 0.051 or a >= ellie[1] - 0.051), (w, a, b)
                assert b <= ellie[0] + 0.051 or a >= ellie[1] - 0.051
            # Joined-timeline window fits the participant-only total (dur-2 + pads).
            assert w.end_sec <= dur - 2.0 + 0.11
            assert w.end_sec - w.start_sec == pytest.approx(
                10.0 if w.kind == "10s" else 5.0, abs=1e-6)
            pid_to_splits.setdefault(pid, set()).add(SPLITS[pid])
    # One participant -> exactly one split, always (group key).
    assert all(len(s) == 1 for s in pid_to_splits.values())
    # Expected primaries on joined lengths 10/15/20 s: 1/2/3 (+1 subcrop each).
    counts = [len(windows[p]) for p in PIDS]
    assert counts == [2, 4, 6, 2, 4, 6]


def test_build_windows_filters_ellie_segments_directly():
    segs = [
        TranscriptSegment(speaker="participant", start_sec=0.0, end_sec=12.0,
                          text="a long participant answer here"),
        TranscriptSegment(speaker="ellie", start_sec=12.0, end_sec=20.0,
                          text="interviewer question follows now"),
        TranscriptSegment(speaker="participant", start_sec=20.0, end_sec=23.0,
                          text="short participant closing words"),
    ]
    wins = build_windows_for_participant(9001, duration_sec=23.0, segments=segs,
                                         seed=7)
    # Joined participant audio ~= 15.2 s -> 2 primaries on the joined timeline.
    assert [w.window_id for w in wins if w.kind == "10s"] == ["W0000", "W0001"]
    for w in wins:
        for a, b in w.pieces:
            assert b <= 12.051 or a >= 19.949  # never inside Ellie [12, 20]


# --------------------------------------------------------------------------
# Feature rows: names/order, backend recorded, balanced weights
# --------------------------------------------------------------------------
def test_feature_rows_names_order_and_backend(extracted):
    out, _windows, summary = extracted
    assert len(FEATURE_NAMES) == 119
    assert summary["backend"] == detect_backend()
    assert summary["workers"] == 2
    assert summary["n_written"] == summary["n_windows_total"] == 24

    with (out / "features.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == METADATA_COLS + FEATURE_NAMES
        rows = list(reader)
    assert len(rows) == 24
    for row in rows:
        assert row["backend"] == detect_backend()
        assert row["participant_id"] in {str(p) for p in PIDS}
        for name in FEATURE_NAMES:
            value = float(row[name])
            assert value == value and abs(value) != float("inf"), name

    jsonl = [json.loads(line) for line in
             (out / "features.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(jsonl) == 24
    for row in jsonl:  # feature dict order is exactly FEATURE_NAMES
        assert list(row["features"].keys()) == FEATURE_NAMES
        assert row["backend"] == detect_backend()


def test_participant_balanced_weights(extracted):
    out, windows, _summary = extracted
    totals = {}
    for line in (out / "features.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        pid = row["participant_id"]
        assert row["participant_weight"] == pytest.approx(1.0 / len(windows[pid]))
        totals[pid] = totals.get(pid, 0.0) + row["participant_weight"]
    assert totals == {pid: pytest.approx(1.0) for pid in PIDS}


# --------------------------------------------------------------------------
# Resume + determinism
# --------------------------------------------------------------------------
def test_resume_skips_done_keys(extracted, six_sources):
    out, windows, _summary = extracted
    before = (out / "features.jsonl").read_text(encoding="utf-8")
    csv_before = (out / "features.csv").read_text(encoding="utf-8")
    again = extract_features_parallel(six_sources, out, windows_by_pid=windows,
                                      workers=2, seed=42)
    assert again["n_written"] == 0
    assert again["n_skipped_existing"] == 24
    assert (out / "features.jsonl").read_text(encoding="utf-8") == before
    assert (out / "features.csv").read_text(encoding="utf-8") == csv_before


def test_deterministic_seed_reproducibility(six_sources):
    a = build_all_windows(six_sources, seed=42)
    b = build_all_windows(six_sources, seed=42)
    assert {p: [(w.window_id, w.start_sec, w.end_sec) for w in ws]
            for p, ws in a.items()} == \
           {p: [(w.window_id, w.start_sec, w.end_sec) for w in ws]
            for p, ws in b.items()}
    # Identical across a simulated different sharding order too.
    rev = build_all_windows(list(reversed(six_sources)), seed=42)
    assert [(w.window_id, w.start_sec) for w in rev[9003]] == \
           [(w.window_id, w.start_sec) for w in a[9003]]
    # Subcrops stay inside their parent 10 s window.
    for ws in a.values():
        primaries = {w.window_id: w for w in ws if w.kind == "10s"}
        for w in ws:
            if w.kind == "5s":
                parent = primaries[w.window_id.split("_")[0]]
                assert parent.start_sec - 1e-9 <= w.start_sec
                assert w.end_sec <= parent.end_sec + 1e-9


# --------------------------------------------------------------------------
# Backend pin
# --------------------------------------------------------------------------
def test_backend_recorded_and_librosa_drift_refused(monkeypatch):
    import src.features.parallel_windows as pw
    monkeypatch.setattr(pw, "LIBROSA_AVAILABLE", True)
    with pytest.raises(BackendDriftError, match="librosa"):
        assert_pinned_backend(allow_librosa=False)
    with pytest.warns(UserWarning, match="re-extract"):
        assert assert_pinned_backend(allow_librosa=True) == "librosa"


def test_existing_backend_mismatch_refused(extracted, six_sources):
    out, windows, _summary = extracted
    import src.features.parallel_windows as pw
    real = pw.detect_backend()
    other = "librosa" if real == "numpy" else "numpy"
    monkeypatch_target = pw
    orig = monkeypatch_target.detect_backend
    monkeypatch_target.detect_backend = lambda: other
    try:
        with pytest.raises(BackendDriftError, match="existing checkpoint"):
            extract_features_parallel(six_sources, out, windows_by_pid=windows,
                                      workers=1, seed=42,
                                      allow_librosa=(other == "librosa"))
    finally:
        monkeypatch_target.detect_backend = orig


# --------------------------------------------------------------------------
# Embedding stub layout (W1-C interface; timing-only, meaningless outputs)
# --------------------------------------------------------------------------
def test_embedding_stub_layout(six_sources, tmp_path, monkeypatch):
    # Force the numpy stub path even in torch envs (no GPU model build in tests).
    import src.features.parallel_windows as pw
    monkeypatch.setattr(pw, "_torch_available", lambda: False)
    windows = build_all_windows(six_sources[:2], seed=42)
    spec = {
        "out_dir": str(tmp_path),
        "sources": [s.to_dict() for s in six_sources[:2]],
        "windows_by_pid": {str(p): [w.to_dict() for w in ws]
                           for p, ws in windows.items()},
        "mode": "timing-only", "dim": 768, "batch_size": 16,
        "model_id": "facebook/wav2vec2-base", "seed": 42, "resume": True,
    }
    result = run_embedding_worker(spec)
    assert result["n_windows"] == 6  # 2 + 4 windows for pids 9001/9002
    assert result["mode_actual"] == "stub-numpy-timing"  # torch forced off
    assert result["config"]["mode_requested"] == "timing-only"
    np = pytest.importorskip("numpy")
    for pid in (9001, 9002):
        arr = np.load(tmp_path / "embeddings" / f"{pid}.npy")
        meta = json.loads((tmp_path / "embeddings" / f"{pid}.meta.json")
                          .read_text(encoding="utf-8"))
        assert arr.dtype == np.float16
        assert arr.shape == (len(windows[pid]), 768)
        assert meta["window_ids"] == [w.window_id for w in windows[pid]]
        assert meta["starts"] == [w.start_sec for w in windows[pid]]
        assert meta["timing_only"] is True
        assert "MEANINGLESS" in meta["label"]
    # Resume: second run computes nothing new.
    again = run_embedding_worker(spec)
    assert again["n_participants_computed"] == 0
    assert again["n_participants_skipped_resume"] == 2
    # Config-bound resume: changed seed recomputes instead of skipping.
    changed = run_embedding_worker({**spec, "seed": 999})
    assert changed["n_participants_computed"] == 2
    assert changed["config"]["seed"] == 999


def test_cli_synthetic_smoke(tmp_path):
    """CLI end-to-end (stub embeddings): features + walltime + repo-style log."""
    import importlib.util
    import subprocess
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch present: --embeddings timing-only would build a "
                    "random-weight GPU model; stub CLI path tested elsewhere")
    out = tmp_path / "cli_out"
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "extract_parallel.py"),
         "--synthetic", "2", "--duration-sec", "12", "--workers", "2",
         "--embeddings", "timing-only", "--out-dir", str(out),
         "--bench-sequential",
         "--log-dir", str(tmp_path / "logs"), "--seed", "42"],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (out / "features.csv").is_file()
    report = json.loads((out / "walltime_report.json").read_text(encoding="utf-8"))
    assert report["embeddings_actual"] == "stub-numpy-timing"
    assert report["gpu_sec_is_estimate"] is True
    assert report["speedup_basis"].startswith("MEASURED --bench-sequential")
    assert report["measured_feature_stage_speedup"] is not None
    assert report["synthetic_generation_in_amdahl_serial"] is False
    assert "synthetic_generation_sec" in report and "discover_io_sec" in report
    assert (tmp_path / "logs" / "extract_parallel.log").is_file()
    with (out / "features.csv").open(newline="", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 4


# --------------------------------------------------------------------------
# Fix-round tests: provenance refusal, W1-A discovery, config-bound resume
# --------------------------------------------------------------------------
def _no_transcript_source(six_sources):
    src = six_sources[0]
    return ParticipantSource(src.participant_id, src.wav_path, None,
                             split=src.split, phq8_score=src.phq8_score,
                             phq8_binary=src.phq8_binary)


def test_transcript_less_source_refused_zero_rows(six_sources, tmp_path):
    """CRITICAL: wav-only source can never prove participant-only audio."""
    src = _no_transcript_source(six_sources)
    out = tmp_path / "refused"
    summary = extract_features_parallel([src], out, workers=1, seed=42)
    assert summary["n_written"] == 0
    assert summary["n_windows_total"] == 0
    assert summary["n_refused_participants"] == 1
    assert summary["refusals"][0]["reason_code"] == REFUSAL_NO_TRANSCRIPT
    assert summary["refusals"][0]["participant_only_proven"] is False
    rows = list(csv.DictReader((out / "features.csv").open(newline="")))
    assert rows == []
    # Direct builder refuses too (segments=None without opt-in).
    with pytest.raises(ValueError, match="unproven"):
        build_windows_for_participant(src.participant_id, duration_sec=12.0,
                                      seed=42)


def test_transcript_less_opt_in_rows_flagged_unproven(six_sources, tmp_path):
    src = _no_transcript_source(six_sources)
    out = tmp_path / "optin"
    summary = extract_features_parallel(
        [src], out, workers=1, seed=42, allow_unproven_windows=True)
    assert summary["n_written"] == 2
    for line in (out / "features.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["participant_only_proven"] is False
        assert row["synthetic"] is True  # pid>=9000 convention


def _w1a_layout(root: Path):
    """Minimal W1-A tree: 300 done, 342 done-but-excluded, 301 error,
    302 done but wav_deleted."""
    root.mkdir(parents=True, exist_ok=True)
    manifest = []
    for pid, status, deleted in [(300, "done", False), (342, "done", False),
                                 (301, "error", False), (302, "done", True)]:
        pdir = root / f"{pid}_P"
        pdir.mkdir(exist_ok=True)
        wav = pdir / f"{pid}_AUDIO.wav"
        transcript = pdir / f"{pid}_TRANSCRIPT.csv"
        transcript.write_text("start\tstop\tspeaker\tvalue\n0\t1\tParticipant\thi\n")
        if not deleted:
            make_synthetic_wav(wav, duration_sec=1.0)
        manifest.append({
            "participant_id": pid, "status": status, "deleted_wav": deleted,
            "extracted": [
                {"entry": f"{pid}_AUDIO.wav", "path": f"{pid}_P/{pid}_AUDIO.wav"},
                {"entry": f"{pid}_TRANSCRIPT.csv",
                 "path": f"{pid}_P/{pid}_TRANSCRIPT.csv"},
            ],
        })
    (root / "extraction_manifest.jsonl").write_text(
        "\n".join(json.dumps(m) for m in manifest) + "\n")


def test_discover_sources_consumes_w1a_manifest(tmp_path):
    root = tmp_path / "extracted"
    _w1a_layout(root)
    sources = discover_sources(root)
    # 300 found; 342 excluded; 301 not-done skipped; 302 wav_deleted skipped.
    assert [s.participant_id for s in sources] == [300]
    assert sources[0].wav_path.name == "300_AUDIO.wav"
    assert sources[0].transcript_path is not None \
        and sources[0].transcript_path.is_file()


def test_discover_sources_excluded_on_fallback_path(tmp_path):
    root = tmp_path / "flat"
    root.mkdir()
    for pid in (342, 303):
        make_synthetic_wav(root / f"{pid}_AUDIO.wav", duration_sec=1.0)
        (root / f"{pid}_TRANSCRIPT.csv").write_text(
            "start\tstop\tspeaker\tvalue\n0\t1\tParticipant\thi\n")
    assert [s.participant_id for s in discover_sources(root)] == [303]
    # And build_all_windows refuses excluded ids even if handed one directly.
    refusals = []
    pred = [s for s in discover_sources(root)]
    from src.data.loader import EXCLUDED_PARTICIPANT_IDS
    bad = ParticipantSource(342, root / "342_AUDIO.wav",
                            root / "342_TRANSCRIPT.csv")
    assert 342 in EXCLUDED_PARTICIPANT_IDS
    out = build_all_windows([bad, *pred], seed=1, refusals=refusals)
    assert out[342] == []
    assert any(r["reason_code"] == REFUSAL_EXCLUDED for r in refusals)


def test_amdahl_estimate_edges_and_basis():
    # workers=1: parallel == sequential (no spurious /0.85 inflation).
    one = amdahl_estimate(serial_sec=1.0, io_sec=2.0, cpu_compute_sec=10.0,
                          gpu_sec=3.0, workers=1, n_participants=6)
    assert one["speedup_est"] == pytest.approx(1.0)
    assert one["parallel_est_sec"] == pytest.approx(one["seq_est_sec"])
    # Single participant with a wide pool: effective workers = 1, same guard.
    single = amdahl_estimate(serial_sec=1.0, io_sec=2.0, cpu_compute_sec=10.0,
                             gpu_sec=3.0, workers=8, n_participants=1)
    assert single["effective_workers"] == 1
    assert single["speedup_est"] == pytest.approx(1.0)
    # Default basis honestly labelled ASSUMED; measured basis passes through.
    assert single["speedup_basis"].startswith("ASSUMED")
    assert single["parallel_efficiency_basis"].startswith("ASSUMED")
    measured = amdahl_estimate(serial_sec=1.0, io_sec=2.0, cpu_compute_sec=10.0,
                               gpu_sec=3.0, workers=2, n_participants=6,
                               speedup_basis="MEASURED --bench-sequential: x")
    assert measured["speedup_basis"].startswith("MEASURED")
    assert sum(measured["fractions_of_seq"].values()) == pytest.approx(1.0)
    assert measured["amdahl_serial_fraction"] == pytest.approx(
        (1.0 + 3.0) / 16.0)


def test_truncated_last_line_resume_tolerance(six_sources, tmp_path):
    src = six_sources[0]
    out = tmp_path / "trunc"
    wins = build_all_windows([src], seed=42)
    extract_features_parallel([src], out, windows_by_pid=wins, workers=1, seed=42)
    with (out / "features.jsonl").open("a") as fh:  # crash mid-append
        fh.write('{"key": "9001|W9999|0.0", "partia')
    again = extract_features_parallel([src], out, windows_by_pid=wins,
                                      workers=1, seed=42)
    assert again["n_written"] == 0
    assert again["n_skipped_existing"] == 2


def test_mixed_backend_rows_refused_on_resume(six_sources, tmp_path):
    src = six_sources[0]
    out = tmp_path / "mixed"
    wins = build_all_windows([src], seed=42)
    extract_features_parallel([src], out, windows_by_pid=wins, workers=1, seed=42)
    lines = (out / "features.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    row["backend"] = "librosa"  # flip ONE row: all-rows check must catch it
    lines[0] = json.dumps(row)
    (out / "features.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(BackendDriftError):
        extract_features_parallel([src], out, windows_by_pid=wins,
                                  workers=1, seed=42)


def test_seed_change_refused_then_force_reextract(six_sources, tmp_path):
    src = six_sources[0]
    out = tmp_path / "seedcfg"
    w42 = build_all_windows([src], seed=42)
    w43 = build_all_windows([src], seed=43)
    assert [(w.window_id, w.start_sec) for w in w42[9001]] != \
           [(w.window_id, w.start_sec) for w in w43[9001]]
    extract_features_parallel([src], out, windows_by_pid=w42, workers=1, seed=42)
    before = (out / "features.jsonl").read_text()
    with pytest.raises(ResumeConfigMismatchError, match="config"):
        extract_features_parallel([src], out, windows_by_pid=w43,
                                  workers=1, seed=43)
    assert (out / "features.jsonl").read_text() == before  # nothing appended
    forced = extract_features_parallel([src], out, windows_by_pid=w43,
                                       workers=1, seed=43, force_reextract=True)
    assert forced["n_written"] == 2
    assert forced["config"]["seed"] == 43
    rows = [json.loads(x) for x in
            (out / "features.jsonl").read_text().splitlines()]
    assert {r["run_config"]["seed"] for r in rows} == {43}
    # windows.jsonl config-aware overwrite guard.
    cfg42 = window_config(seed=42, backend=detect_backend())
    wpath = tmp_path / "windows.jsonl"
    write_windows_jsonl(w42, wpath, config=cfg42)
    with pytest.raises(ResumeConfigMismatchError):
        write_windows_jsonl(w43, wpath, config=window_config(seed=43,
                                                            backend=detect_backend()))
    assert write_windows_jsonl(w43, wpath, config=window_config(
        seed=43, backend=detect_backend()), force=True) == 2


def test_window_geometry_validation_and_worker_cap(six_sources, tmp_path):
    with pytest.raises(ValueError, match="stride_sec"):
        build_windows_for_participant(9001, duration_sec=20.0,
                                      segments=[(0.0, 20.0)], stride_sec=0.0)
    with pytest.raises(ValueError, match="stride_sec"):
        build_windows_for_participant(9001, duration_sec=20.0,
                                      segments=[(0.0, 20.0)], stride_sec=15.0)
    with pytest.raises(ValueError, match="subcrop_sec"):
        build_windows_for_participant(9001, duration_sec=20.0,
                                      segments=[(0.0, 20.0)], subcrop_sec=11.0)
    with pytest.raises(ValueError, match="workers"):
        extract_features_parallel(six_sources[:1], tmp_path / "cap",
                                  workers=9, seed=42)


def test_make_synthetic_sources_seed_honoured(tmp_path):
    a = make_synthetic_sources(2, tmp_path / "s1", duration_sec=6.0, seed=1)
    b = make_synthetic_sources(2, tmp_path / "s2", duration_sec=6.0, seed=2)
    c = make_synthetic_sources(2, tmp_path / "s3", duration_sec=6.0, seed=1)
    assert a[0].wav_path.read_bytes() == c[0].wav_path.read_bytes()
    assert a[0].wav_path.read_bytes() != b[0].wav_path.read_bytes()
    assert all(s.synthetic is True for s in a)
