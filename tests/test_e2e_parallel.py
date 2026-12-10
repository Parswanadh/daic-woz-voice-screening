"""W2-C synthetic end-to-end test for the Round-3 parallel pipeline.

Flow (all synthetic, tmp_path only, workers<=2, no GPU/downloads/network):

    local participant zips -> parallel_extract (local, workers=2)
    -> discover_sources (W1-A manifest) -> windows/features (workers=2)
    -> prepare_table (default split_filter='train') -> train_seed_ensemble (2 seeds)
    -> evaluate_budget_curve (probs_provenance='train_cv_oof') -> adoption gate
    -> evaluation.predictor.predict_audio CONTRACT + SeedEnsemblePredictor.from_artifacts
    -> app.ui_theme gauge helpers (pure import, no streamlit)

8 participants (9001..9008, 12 s synthetic wavs, 6 train + 2 dev) via a
module-scoped fixture so the heavy stages run once; individual tests assert
one stage each. A transcript-less wav-only source (9009) must be refused at
the windows/features stage with zero rows.

Optional heavy deps (torch/librosa/streamlit) are never required: librosa,
when importable, is passed through explicitly (allow_librosa) and the
recorded backend is asserted rather than assumed; torch/streamlit are not
imported at all. Core deps (numpy/pandas/sklearn) skip the whole module
cleanly via importorskip when absent.

Deferred minor (accepted trade-off, Fix Round 1): the module-scoped
fixture runs the pipeline once and shares artifacts across stage tests;
a per-test isolation refactor is deferred (see test_report.md Findings).

Run directly:  python -m pytest tests/test_e2e_parallel.py -v
Latency detail: python -m pytest tests/test_e2e_parallel.py -s -k latency
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import inspect
import json
import os
import statistics
import sys
import time
import warnings
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

np = pytest.importorskip("numpy", reason="numpy required for e2e pipeline")
pd = pytest.importorskip("pandas", reason="pandas required for e2e pipeline")
pytest.importorskip("sklearn", reason="sklearn required for training stage")

from src.data.parallel_extract import (  # noqa: E402
    DEFAULT_CAP_BYTES,
    ParallelExtractor,
    ParticipantTask,
    build_local_tasks,
    iter_completed,
    load_manifest,
)
from src.evaluation import predictor as eval_predictor  # noqa: E402
from src.features.audio_features import FEATURE_NAMES, make_synthetic_wav  # noqa: E402
from src.features.parallel_windows import (  # noqa: E402
    METADATA_COLS,
    REFUSAL_NO_TRANSCRIPT,
    ParticipantSource,
    build_all_windows,
    detect_backend,
    discover_sources,
    extract_features_parallel,
)
from src.models.parallel_training import (  # noqa: E402
    BUDGET_ORDER,
    UNCERTAIN_BANDS,
    SeedEnsemblePredictor,
    adoption_gate,
    ensemble_manifest_dict,
    evaluate_budget_curve,
    prepare_table,
    train_seed_ensemble,
)

PIDS = [9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008]
# pid -> (split, PHQ8) ; y recomputed as PHQ>=10 downstream.
LABELS = {
    9001: ("train", 5.0),
    9002: ("train", 12.0),
    9003: ("train", 5.0),
    9004: ("train", 12.0),
    9005: ("train", 5.0),
    9006: ("train", 12.0),
    9007: ("dev", 12.0),
    9008: ("dev", 5.0),
}
DURATION_SEC = 12.0
CONTRACT_KEYS = {
    "depression_prob", "depression_label", "phq8_regression", "sentiment",
    "confidence", "model_name", "disclaimer",
}
# Exact key sets per docs/CONTRACT.md (7 keys) + predictor's documented
# additive extras (src/evaluation/predictor.py: status, features,
# attempt_errors, fusion on the fused tier; message on no-model tier;
# sentiment_source when text sentiment is fused in).
CONTRACT_OK_KEYS = CONTRACT_KEYS | {"status", "features"}
CONTRACT_OK_FUSED_KEYS = CONTRACT_OK_KEYS | {"fusion"}
CONTRACT_NO_MODEL_KEYS = CONTRACT_KEYS | {"status", "message", "features",
                                          "attempt_errors"}
LABELS_SET = {"likely_depressed", "likely_not_depressed", "uncertain"}


def _is_number(value) -> bool:
    """True for real numeric values (bool is an int subclass — excluded)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _write_latency_sidecar(path, median_sec: float, samples) -> bool:
    """Best-effort latency sidecar write; False (never raises) on failure."""
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(
            {"median_sec": median_sec, "samples_sec": samples}), encoding="utf-8")
        return True
    except OSError as exc:
        print(f"latency sidecar write skipped ({path}): {exc}")
        return False


def _transcript_text(duration: float) -> str:
    return (
        "start\tstop\tspeaker\tvalue\n"
        f"0.0\t{duration - 3:.3f}\tParticipant\ta synthetic participant answer with several words\n"
        f"{duration - 3:.3f}\t{duration - 1:.3f}\tEllie\tan interviewer question here\n"
        f"{duration - 1:.3f}\t{duration:.3f}\tParticipant\tclosing participant words\n"
    )


def _write_split_csvs(extracted_root: Path) -> None:
    for split in ("train", "dev"):
        rows = [(pid, phq) for pid, (s, phq) in sorted(LABELS.items()) if s == split]
        lines = ["Participant_ID,PHQ_8Score,Gender"]
        lines += [f"{pid},{phq:.0f},F" for pid, phq in rows]
        (extracted_root / f"{split}_split.csv").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def flow(tmp_path_factory):
    """Run the whole synthetic pipeline once; return every artifact handle."""
    root = tmp_path_factory.mktemp("e2e_parallel")
    fx: dict = {"root": root, "pids": list(PIDS)}

    # -- (a) local participant zips -> parallel_extract -------------------
    zips_dir = root / "zips"
    zips_dir.mkdir(parents=True)
    wav_stage = root / "stage_wavs"
    wav_stage.mkdir()
    for pid in PIDS:
        wav = make_synthetic_wav(
            wav_stage / f"{pid}_AUDIO.wav",
            frequency_hz=150.0 + (pid % 5) * 40.0,
            duration_sec=DURATION_SEC, tone_sec=1.2, pause_sec=0.4)
        with zipfile.ZipFile(zips_dir / f"{pid}_P.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(wav, arcname=f"{pid}_AUDIO.wav")
            zf.writestr(f"{pid}_TRANSCRIPT.csv", _transcript_text(DURATION_SEC))
            zf.writestr(f"{pid}_COVAREP.csv", b"decoy-not-whitelisted" * 20)
    fx["zips_dir"] = zips_dir

    extracted = root / "extracted"
    tasks = build_local_tasks(zips_dir)
    fx["tasks"] = tasks
    extractor = ParallelExtractor(extracted, workers=2)  # default 10 GB cap
    fx["extract_summary"] = extractor.run(tasks)
    fx["extracted"] = extracted
    fx["manifest_path"] = extractor.manifest_path
    fx["cap_bytes"] = extractor.cap_bytes
    _write_split_csvs(extracted)  # labels for discover_sources to merge

    # -- (b) discover -> windows -> features ------------------------------
    sources = discover_sources(extracted)
    fx["sources"] = sources
    wav_only_wav = make_synthetic_wav(
        root / "wav_only" / "9009_AUDIO.wav", frequency_hz=220.0,
        duration_sec=DURATION_SEC, tone_sec=1.2, pause_sec=0.4)
    wav_only = ParticipantSource(9009, wav_only_wav, None, split="train",
                                   phq8_score=12.0, phq8_binary=1, synthetic=True)
    fx["wav_only"] = wav_only
    refusals: list[dict] = []
    windows = build_all_windows(sources + [wav_only], seed=42, refusals=refusals)
    fx["windows"] = windows
    fx["window_refusals"] = refusals

    features_out = root / "features"
    backend = detect_backend()
    feat_summary = extract_features_parallel(
        sources + [wav_only], features_out, windows_by_pid=windows,
        workers=2, seed=42, allow_librosa=(backend == "librosa"))
    fx["features_out"] = features_out
    fx["feat_summary"] = feat_summary
    fx["backend"] = backend

    # -- (c) train (2 explicit seeds) -> budget curve -> gate -------------
    df = pd.read_csv(features_out / "features.csv")
    fx["features_df"] = df
    # Restrict to canonical columns: participant/split/labels + the 119
    # acoustic FEATURE_NAMES. (Feeding raw features.csv to prepare_table
    # would let numeric bookkeeping cols such as start_sec become features;
    # see analysis_v3/test_report.md finding F1.)
    train_cols = ["participant_id", "split", "phq8_score", "phq8_binary", *FEATURE_NAMES]
    fx["train_df"] = df[train_cols].copy()
    prep = prepare_table(fx["train_df"], dataset_kind="SYNTHETIC")  # default split_filter
    fx["prep"] = prep

    train_out = root / "training"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # <5 seeds warning expected
        result = train_seed_ensemble(
            prep, out_dir=train_out, models=("logistic",), seeds=(42, 43),
            workers=2, n_splits=2, dataset_kind="SYNTHETIC")
    fx["train_out"] = train_out
    fx["train_result"] = result
    row_prob, row_phq = result.ensemble_oof()
    fx["row_prob"] = row_prob
    fx["row_phq"] = row_phq

    curve = evaluate_budget_curve(
        prep, row_prob, row_phq_pred=row_phq,
        probs_provenance="train_cv_oof",  # required; threshold derived from train-CV OOF
        draws=3, workers=2, bootstrap_n=50, seed=42, dataset_kind="SYNTHETIC")
    fx["curve"] = curve
    fx["gate"] = adoption_gate(0.60, 0.99, dataset_kind="SYNTHETIC")  # default: fail closed

    manifest = ensemble_manifest_dict(result)
    (train_out / "ensemble_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    fx["ensemble_manifest"] = manifest

    # -- (d) predictors ----------------------------------------------------
    ens_pred = SeedEnsemblePredictor.from_artifacts(train_out)
    fx["ens_pred"] = ens_pred
    fx["ens_result_tier"] = ens_pred.predict_participant(
        prep.X.iloc[:1], tier="1x5s", window_sec=5.0)
    fx["ens_result_window_sec"] = ens_pred.predict_participant(
        prep.X.iloc[:1], window_sec=5.0)

    pred_wav = eval_predictor.make_synthetic_wav(
        root / "predict.wav", seconds=5.0, seed=3)
    warm = eval_predictor.predict_audio(pred_wav)  # warm-up (may load joblib)
    samples = []
    for _ in range(3):
        t0 = time.perf_counter()
        eval_predictor.predict_audio(pred_wav)
        samples.append(time.perf_counter() - t0)
    fx["eval_warm_result"] = warm
    fx["predict_samples_sec"] = samples
    fx["predict_median_sec"] = float(statistics.median(samples))
    return fx


# --------------------------------------------------------------------------
# (a) Extraction: manifest done + whitelist + cap, remote gate refused
# --------------------------------------------------------------------------
def test_a_extract_local_manifest_whitelist_and_cap(flow):
    summary = flow["extract_summary"]
    assert summary.done_ids == PIDS
    assert summary.error_ids == [] and summary.refused_ids == []
    assert summary.workers == 2
    assert summary.total_extracted_bytes <= flow["cap_bytes"] == DEFAULT_CAP_BYTES

    records = load_manifest(flow["manifest_path"])
    assert sorted(records) == PIDS
    for pid in PIDS:
        rec = records[pid]
        assert rec["status"] == "done" and rec["schema_version"] == 1
        assert rec["cumulative_extracted_bytes"] <= flow["cap_bytes"]
        entries = {e["entry"] for e in rec["extracted"]}
        assert entries == {f"{pid}_AUDIO.wav", f"{pid}_TRANSCRIPT.csv"}  # whitelist only
        assert not (flow["extracted"] / f"{pid}_P" / f"{pid}_COVAREP.csv").exists()
        assert (flow["extracted"] / f"{pid}_P" / f"{pid}_AUDIO.wav").is_file()
        assert (flow["extracted"] / f"{pid}_P" / f"{pid}_TRANSCRIPT.csv").is_file()

    done = iter_completed(flow["manifest_path"], flow["extracted"])
    assert [d.participant_id for d in done] == PIDS
    assert all(d.wav_path.is_file() and d.transcript_path.is_file() for d in done)


def test_a_remote_gate_refused_without_allow_remote(flow):
    ex = ParallelExtractor(flow["root"] / "remote_gate_out", workers=1)
    task = ParticipantTask(participant_id=9001, mode="range")
    with pytest.raises(PermissionError, match="allow_remote|agreement"):
        ex.run([task])
    assert not (flow["root"] / "remote_gate_out" / "9001_P").exists()


def test_a_tiny_cap_refuses_all(flow):
    ex = ParallelExtractor(flow["root"] / "cap_out", workers=1, cap_bytes=10)
    summary = ex.run(flow["tasks"])
    assert summary.done_ids == []
    assert summary.refused_ids == PIDS
    assert not (flow["root"] / "cap_out" / "9001_P" / "9001_AUDIO.wav").exists()


# --------------------------------------------------------------------------
# (b) discover_sources + windows + features schema; wav-only refused
# --------------------------------------------------------------------------
def test_b_discover_sources_consumes_manifest_and_labels(flow):
    sources = flow["sources"]
    assert [s.participant_id for s in sources] == PIDS
    for src in sources:
        assert src.wav_path.is_file()
        assert src.transcript_path is not None and src.transcript_path.is_file()
        split, phq = LABELS[src.participant_id]
        assert src.split == split
        assert src.phq8_score == pytest.approx(phq)


def test_b_windows_proven_and_wav_only_refused(flow):
    windows = flow["windows"]
    for pid in PIDS:
        assert len(windows[pid]) >= 2  # 10s primary + 5s subcrop (12s clip)
        assert all(w.participant_only_proven for w in windows[pid])
    assert windows[9009] == []
    assert any(r["participant_id"] == 9009
               and r["reason_code"] == REFUSAL_NO_TRANSCRIPT
               and r["participant_only_proven"] is False
               for r in flow["window_refusals"])


def test_b_features_csv_schema_synthetic_backend_run_config(flow):
    out = flow["features_out"]
    summary = flow["feat_summary"]
    assert summary["backend"] == flow["backend"] in ("numpy", "librosa")
    assert summary["workers"] == 2
    assert any(r["participant_id"] == 9009 for r in summary["refusals"])

    with (out / "features.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == METADATA_COLS + FEATURE_NAMES
        assert len(reader.fieldnames) == len(METADATA_COLS) + 119
        rows = list(reader)
    expected_rows = sum(len(flow["windows"][pid]) for pid in PIDS)
    assert len(rows) == expected_rows == summary["n_written"]
    assert {r["participant_id"] for r in rows} == {str(p) for p in PIDS}  # no 9009
    for row in rows:
        assert row["synthetic"] == "True"  # pid>=9000 convention
        assert row["participant_only_proven"] == "True"
        assert row["backend"] == flow["backend"]
        for name in FEATURE_NAMES:
            value = float(row[name])
            assert value == value and abs(value) != float("inf"), name

    jsonl = [json.loads(line) for line in
             (out / "features.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(jsonl) == len(rows)
    for rec in jsonl:
        assert list(rec["features"].keys()) == FEATURE_NAMES
        assert rec["run_config"] is not None
        assert rec["run_config"]["seed"] == 42
        assert rec["run_config"]["backend"] == flow["backend"]
        assert rec["synthetic"] is True and rec["participant_only_proven"] is True


# --------------------------------------------------------------------------
# (c) Training defaults, budget curve, gate fail-closed
# --------------------------------------------------------------------------
def test_c_seed_and_split_defaults_in_code(flow):
    seed_default = inspect.signature(train_seed_ensemble).parameters["seeds"].default
    assert len(seed_default) >= 5  # CONTRACT3 >=5-seed ensembles (smaller used explicitly)
    split_default = inspect.signature(prepare_table).parameters["split_filter"].default
    assert split_default == "train"

    prep = flow["prep"]
    assert prep.split_filter_applied == "train"
    assert prep.n_participants == 6  # dev participants filtered out by default
    assert prep.n_rows_dropped_by_split == 4  # 2 dev participants x 2 rows
    assert prep.feature_cols == FEATURE_NAMES
    assert "gender" not in prep.feature_cols


def test_c_train_seed_ensemble_artifacts(flow):
    result = flow["train_result"]
    assert result.failed == []
    assert result.trained_count == 2 and len(result.records) == 2  # seeds (42, 43)
    assert {rec["seed"] for rec in result.records} == {42, 43}
    assert {cell["seed"] for cell in flow["ensemble_manifest"]["cells"]} == {42, 43}
    for rec in result.records:
        assert Path(rec["artifact"]).is_file()
        assert Path(rec["oof_artifact"]).is_file()
    row_prob = flow["row_prob"]
    assert row_prob is not None and len(row_prob) == flow["prep"].n_rows
    assert np.all((row_prob >= 0.0) & (row_prob <= 1.0))


def test_c_budget_curve_1x5s_effective_seconds_and_bands(flow):
    curve = flow["curve"]
    assert curve["probs_provenance"] == "train_cv_oof"
    assert [r["budget"] for r in curve["rows"]] == list(BUDGET_ORDER)
    by_budget = {r["budget"]: r for r in curve["rows"]}
    row5 = by_budget["1x5s"]
    assert row5["mean_unique_windows"] == pytest.approx(1.0)
    assert row5["effective_seconds_mean"] == pytest.approx(5.0)  # 1 unique x 5s
    assert row5["nominal_seconds"] == pytest.approx(5.0)
    assert row5["nominal_seconds_is_measured"] is False
    assert row5["uncertain_band"] == [0.28, 0.72]
    for row in curve["rows"]:
        assert row["uncertain_band"] == UNCERTAIN_BANDS[row["budget"]]
    # Fixed API: provenance is required, never silently assumed.
    with pytest.raises(ValueError, match="probs_provenance"):
        evaluate_budget_curve(flow["prep"], flow["row_prob"], draws=1, workers=1,
                              bootstrap_n=5, dataset_kind="SYNTHETIC")


def test_c_adoption_gate_fail_closed_classical_only(flow):
    gate = flow["gate"]  # deep AUC better but identical_splits defaults False
    assert gate["decision"] == "classical_only"
    assert gate["ship_deep"] is False
    assert gate["selected_head"] == "classical"
    assert gate["identical_splits"] is False
    assert adoption_gate(0.60, None)["decision"] == "classical_only"


# --------------------------------------------------------------------------
# (d) Serving: CONTRACT predictor + SeedEnsemblePredictor.from_artifacts
# --------------------------------------------------------------------------
def test_d_evaluation_predictor_contract_keys_and_types(flow):
    result = flow["eval_warm_result"]  # any tier acceptable (incl. no_model)
    # Exact key sets: the 7 CONTRACT keys (docs/CONTRACT.md) plus only the
    # documented additive extras for the tier actually taken.
    assert CONTRACT_KEYS <= set(result)
    assert "status" in result
    if result["status"] == "no_model":
        assert set(result) in (CONTRACT_NO_MODEL_KEYS,
                               CONTRACT_NO_MODEL_KEYS | {"sentiment_source"})
    else:
        assert result["status"] == "ok"
        assert set(result) in (
            CONTRACT_OK_KEYS,
            CONTRACT_OK_FUSED_KEYS,
            CONTRACT_OK_KEYS | {"sentiment_source"},
            CONTRACT_OK_FUSED_KEYS | {"sentiment_source"},
        )
    assert result["disclaimer"] == eval_predictor.DISCLAIMER
    assert "not medical diagnosis" in result["disclaimer"]
    assert result["depression_label"] in LABELS_SET
    assert isinstance(result["model_name"], str) and result["model_name"]
    assert isinstance(result["confidence"], float)
    prob = result["depression_prob"]
    if prob is not None:  # None only on the honest no-model tier
        assert isinstance(prob, float) and 0.0 <= prob <= 1.0
    sent = result["sentiment"]
    assert isinstance(sent, dict)
    assert _is_number(sent["valence"]) and _is_number(sent["arousal"])
    assert isinstance(sent["label"], str)


def test_d_seed_ensemble_predictor_from_artifacts_tier_explicit(flow):
    pred = flow["ens_pred"]
    assert len(pred.models) == 2
    out = flow["ens_result_tier"]
    assert out["budget_tier"] == "1x5s"  # explicit tier, never count-inferred
    assert out["uncertain_band"] == [0.28, 0.72]
    assert isinstance(out["depression_prob"], float)
    assert 0.0 <= out["depression_prob"] <= 1.0
    assert out["depression_label"] in LABELS_SET
    assert out["disclaimer"]
    # Threshold-None handling per fixed API: explicit uncertain, never silent 0.5.
    assert out["threshold_available"] is (pred.threshold is not None)
    if pred.threshold is None:
        assert out["threshold"] is None and out["depression_label"] == "uncertain"
    # window_sec disambiguates 1x5s vs 1x10s; count alone must refuse.
    assert flow["ens_result_window_sec"]["budget_tier"] == "1x5s"
    with pytest.raises(ValueError, match="tier"):
        pred.predict_participant(flow["prep"].X.iloc[:1])  # no tier, no window_sec
    with pytest.raises(ValueError, match="tier|window"):
        pred.predict_participant(flow["prep"].X.iloc[:1], tier="3x10s")  # 1 row != 3x10s


def test_e_warm_predictor_latency_loose(flow):
    median = flow["predict_median_sec"]
    samples = flow["predict_samples_sec"]
    print(f"E2E_PREDICT_MEDIAN_SEC={median:.3f} samples={samples}")
    latency_path = os.environ.get("DAIC_E2E_LATENCY_JSON")
    if latency_path:
        assert _write_latency_sidecar(latency_path, median, samples) is True
    # Bogus sidecar path (a regular file used as a directory) must degrade
    # gracefully: returns False, never raises.
    bogus_parent = flow["root"] / "latency_bogus_file"
    bogus_parent.write_text("not a directory", encoding="utf-8")
    assert _write_latency_sidecar(bogus_parent / "sidecar.json", median, samples) is False
    # Tightened bound (Fix Round 1): warm predictor measured 0.023–0.04s in
    # W2-C runs, so <2.0s keeps ~50x headroom against contention flakes
    # while still catching a real regression. Actual value is reported in
    # analysis_v3/test_report.md.
    assert median < 2.0


# --------------------------------------------------------------------------
# (e) UI helpers: pure app.ui_theme gauge band edges
# --------------------------------------------------------------------------
def _load_ui_theme():
    spec = importlib.util.spec_from_file_location(
        "e2e_ui_theme", APP_DIR / "ui_theme.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_f_ui_theme_gauge_edges_and_predictor_precedence(flow):
    ui = _load_ui_theme()
    # Band edges inclusive-uncertain (1x5s [0.28, 0.72]).
    assert ui.uncertain_band("1x5s") == (0.28, 0.72)
    assert ui.band_label(0.28, "1x5s") == "uncertain"
    assert ui.band_label(0.72, "1x5s") == "uncertain"
    assert ui.band_label(0.27, "1x5s") == "likely_not_depressed"
    assert ui.band_label(0.73, "1x5s") == "likely_depressed"
    assert ui.gauge_for_prob(0.72, "1x5s")["label"] == "uncertain"
    assert ui.gauge_for_prob(None, "1x5s")["prob_display"] == "—"

    # Ensemble result carries its own band/tier -> predictor-authoritative gauge.
    gauge = ui.gauge_for_result(flow["ens_result_tier"], display_tier="1x10s")
    assert gauge["band"] == (0.28, 0.72)
    assert gauge["band_source"] == "predictor_band"
    assert gauge["prob"] == pytest.approx(flow["ens_result_tier"]["depression_prob"])

    # CONTRACT result feeds the gauge without inventing a probability.
    cgauge = ui.gauge_for_result(flow["eval_warm_result"], display_tier="1x5s")
    prob = flow["eval_warm_result"]["depression_prob"]
    if prob is None:
        assert cgauge["prob"] is None and cgauge["label"] == "unknown"
    else:
        assert cgauge["prob"] == pytest.approx(prob)


def test_g_ui_theme_import_is_pure_no_streamlit():
    # AST-level import check (not a substring match): no streamlit import
    # anywhere in app/ui_theme.py, so the module imports headlessly.
    tree = ast.parse((APP_DIR / "ui_theme.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "streamlit" not in imported
