"""Agent 5 smoke tests: metrics, participant splits, predictor contract,
predict.py CLI on a synthetic wav, headless streamlit-app import, README.

No real DAIC-WOZ data, no streamlit, no librosa, no torch required.
Run:  python -m pytest tests/test_app_smoke.py -v
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.evaluation.metrics import (  # noqa: E402
    audit_participant_splits,
    calibration_summary,
    classification_metrics,
    fairness_by_gender,
    leakage_warning,
    mean_predictor_baseline,
    participant_level_splits,
    participant_level_train_test_split,
    regression_metrics,
)
from src.evaluation.predictor import (  # noqa: E402
    DISCLAIMER,
    label_for_prob,
    make_synthetic_wav,
    predict_audio,
)

CONTRACT_KEYS = {
    "depression_prob",
    "depression_label",
    "phq8_regression",
    "sentiment",
    "confidence",
    "model_name",
    "disclaimer",
}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def test_classification_metrics_known_values():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(0.8)  # TP=2, FP=1, FN=0 -> P=2/3, R=1
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]
    assert m["n"] == 4


def test_regression_and_mean_baseline():
    r = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
    assert r["mae"] == pytest.approx(1 / 3)
    assert r["rmse"] == pytest.approx((1 / 3) ** 0.5)
    base = mean_predictor_baseline([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert base["r2"] == pytest.approx(0.0, abs=1e-9)  # train mean == test values here
    assert base["mae"] == pytest.approx(2 / 3)


def test_calibration_perfect_is_zero_ece():
    cal = calibration_summary([0, 0, 1, 1], [0.0, 0.0, 1.0, 1.0])
    assert cal["ece"] == pytest.approx(0.0, abs=1e-9)


def test_fairness_by_gender_slices():
    out = fairness_by_gender(
        [0, 1, 0, 1], [0, 1, 1, 1], ["F", "F", "M", "M"], [0.1, 0.9, 0.6, 0.8]
    )
    assert set(out["groups"]) == {"F", "M"}
    assert out["groups"]["F"]["n"] == 2
    assert out["gaps"]["accuracy"] == pytest.approx(0.5)


def test_leakage_warning_mentions_segment_ellie_gender():
    w = leakage_warning().lower()
    assert "segment" in w and "ellie" in w and "gender" in w


# --------------------------------------------------------------------------
# Participant-level splits + audit (Agent 1: split audit, no overlap)
# --------------------------------------------------------------------------
def test_participant_split_no_overlap_and_audit():
    groups = np.array([10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1])
    train_idx, test_idx = participant_level_train_test_split(groups, y, test_size=0.33, random_state=0)
    assert not (set(groups[train_idx].tolist()) & set(groups[test_idx].tolist()))

    splits = list(participant_level_splits(groups, y, n_splits=3))
    assert len(splits) == 3
    audit = audit_participant_splits(splits, groups, y=y, gender=["F", "M"] * 6)
    assert audit["overlap_free"] is True and audit["any_overlap"] is False
    for fold in audit["folds"]:
        assert fold["train"]["n_positive"] + fold["train"]["n_negative"] == fold["train"]["n_rows"]
        assert "participant_ids" in fold["test"]


def test_audit_detects_forced_overlap():
    groups = np.array([1, 1, 2, 2])
    bad = [(np.array([0, 1, 2]), np.array([1, 3]))]  # train {1,2}, test {1,2}: both leak
    audit = audit_participant_splits(bad, groups)
    assert audit["any_overlap"] is True
    assert audit["folds"][0]["overlap_participant_ids"] == [1, 2]


# --------------------------------------------------------------------------
# Predictor contract (tiers degrade; uncertain band; disclaimer always)
# --------------------------------------------------------------------------
def test_uncertain_band():
    assert label_for_prob(0.5) == "uncertain"
    assert label_for_prob(0.35) == "uncertain"  # [0.35, 0.65] band, boundaries included
    assert label_for_prob(0.65) == "uncertain"
    assert label_for_prob(0.64) == "uncertain"
    assert label_for_prob(0.9) == "likely_depressed"
    assert label_for_prob(0.1) == "likely_not_depressed"


def _assert_contract(result):
    assert CONTRACT_KEYS <= set(result), f"missing contract keys: {CONTRACT_KEYS - set(result)}"
    assert result["disclaimer"] == DISCLAIMER
    assert result["depression_label"] in ("likely_depressed", "likely_not_depressed", "uncertain")
    sent = result["sentiment"]
    assert set(sent) >= {"valence", "arousal", "label"}
    if result["status"] == "ok":
        assert 0.0 <= float(result["depression_prob"]) <= 1.0
        assert -1.0 <= float(sent["valence"]) <= 1.0
        assert 0.0 <= float(sent["arousal"]) <= 1.0
    else:  # honest no-model tier: never invent a probability
        assert result["status"] == "no_model"
        assert result["depression_prob"] is None


def test_predict_audio_synthetic_wav_contract(tmp_path):
    wav = make_synthetic_wav(tmp_path / "smoke.wav", depressed_like=False, seed=7)
    result = predict_audio(wav)
    _assert_contract(result)


def test_predict_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        predict_audio(tmp_path / "does_not_exist.wav")


def test_normalize_prediction_marks_no_untrained_heuristic(tmp_path):
    """Agent 4's untrained heuristic must never pass as a trained model."""
    from src.evaluation.predictor import _is_untrained_heuristic, normalize_prediction

    raw = {
        "depression_prob": 0.5,
        "depression_label": "uncertain",
        "phq8_regression": None,
        "sentiment": {"valence": 0.0, "arousal": 0.5, "label": "neutral"},
        "confidence": 0.35,
        "model_name": "deep_audio/heuristic-untrained-fallback",
        "disclaimer": DISCLAIMER,
    }
    out = normalize_prediction(raw, model_name="x")
    assert _is_untrained_heuristic(out) is True


# --------------------------------------------------------------------------
# CLI: scripts/predict.py on a synthetic wav prints CONTRACT JSON
# --------------------------------------------------------------------------
def test_predict_cli_on_synthetic_wav(tmp_path):
    wav = make_synthetic_wav(tmp_path / "cli_smoke.wav", depressed_like=True, seed=11)
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "predict.py"), str(wav)],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    _assert_contract(result)


def test_predict_cli_missing_file_exit_2(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "predict.py"), str(tmp_path / "nope.wav")],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=60,
    )
    assert proc.returncode == 2


# --------------------------------------------------------------------------
# Streamlit app module imports headlessly (no streamlit installed needed)
# --------------------------------------------------------------------------
def _load_app_module():
    spec = importlib.util.spec_from_file_location(
        "streamlit_app_under_test", PROJECT_ROOT / "app" / "streamlit_app.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_app_imports_without_streamlit_and_formats_no_model():
    mod = _load_app_module()
    assert hasattr(mod, "format_result_for_display")
    view = mod.format_result_for_display(
        {
            "status": "no_model",
            "depression_prob": None,
            "depression_label": "uncertain",
            "confidence": 0.0,
            "phq8_regression": None,
            "model_name": "none_trained_model_loaded",
            "sentiment": {"valence": 0.0, "arousal": 0.0, "label": "unknown"},
            "features": {"rms": 0.1},
            "disclaimer": DISCLAIMER,
        }
    )
    assert view["has_model"] is False
    assert view["depression_prob_display"] == "—"
    assert view["_sentiment_unknown"] is True


def test_app_py_compiles():
    import py_compile

    py_compile.compile(str(PROJECT_ROOT / "app" / "streamlit_app.py"), doraise=True)


# --------------------------------------------------------------------------
# README + .gitignore (orchestrator-relayed Agent 1/3/4 facts)
# --------------------------------------------------------------------------
def test_readme_exists_with_verified_facts_and_synthetic_label():
    readme = PROJECT_ROOT / "README.md"
    assert readme.is_file()
    text = readme.read_text(encoding="utf-8")
    for needle in [
        "Research screening only",
        "107/35/47",
        "ID 409",
        "0.578",
        "SYNTHETIC",
        "$DAIC_WOZ_PATH",
        "Ellie",
    ]:
        assert needle in text, f"README missing: {needle!r}"
    assert "no labels" in text.lower() or "NO PHQ labels" in text or "no PHQ labels" in text


def test_gitignore_does_not_ignore_src_models():
    proc = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "check-ignore", "src/models/classical.py", "src/models/__init__.py"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    # check-ignore exits 1 (no match) when nothing is ignored -- that is the pass condition.
    assert proc.returncode == 1 and proc.stdout.strip() == "", proc.stdout
    proc2 = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "check-ignore", "models/classical.joblib"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc2.returncode == 0 and "models/classical.joblib" in proc2.stdout
