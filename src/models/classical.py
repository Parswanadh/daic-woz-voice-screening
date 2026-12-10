"""Classical ML baseline: handcrafted acoustic features -> depression screening.

Agent 3 domain. Implements the shared contract in ``docs/CONTRACT.md``:

* ``DepressionClassifier`` -- sklearn ``Pipeline`` (median imputer ->
  standard scaler -> model).  Model choices: logistic regression, SVM-RBF,
  random forest, histogram gradient boosting; XGBoost / LightGBM only if
  importable (otherwise a warning is issued and histogram gradient boosting
  is used instead).  All classifiers use balanced class weights where the
  estimator supports them.
* Binary target is ``PHQ-8 >= 10``; PHQ-8 regression is trained too when
  continuous PHQ scores are supplied.
* Participant-level cross-validation helpers based on ``GroupKFold`` keyed
  by ``Participant_ID`` (no speaker leakage across folds).
* ``SentimentProxyHead`` -- a *proxy*, not speech emotion recognition: an
  interpretable mapping from energy / F0-variability / speech-rate features
  to a valence/arousal proxy.  Acoustics alone cannot recover true emotion
  polarity; this head mainly captures expressiveness/arousal (flat affect,
  slow speech and pauses are also depression-relevant cues).
* ``predict_audio(wav_path)`` -- tries Agent 2's feature extractor
  (``src.features.audio_features``) first and falls back to a minimal
  built-in numpy-only MFCC/energy/F0 extractor, then returns the exact
  contract dict.  This module also works standalone on a synthetic feature
  CSV (see ``make_synthetic_features``).

This is a research screening aid only -- not a medical diagnosis.
"""
from __future__ import annotations

import os
import pickle
import sys
import warnings
import wave
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

try:  # pandas is core for CSV loading, but the fallback extractor must not need it
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None  # type: ignore[assignment]

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None  # type: ignore[assignment]

try:
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        r2_score,
        roc_auc_score,
    )
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC, SVR

    _SKLEARN_OK = True
except Exception as exc:  # pragma: no cover
    _SKLEARN_OK = False
    _SKLEARN_IMPORT_ERROR = exc

DISCLAIMER = "Research screening only — not medical diagnosis."
PHQ_THRESHOLD = 10.0

__all__ = [
    "DISCLAIMER",
    "DepressionClassifier",
    "SentimentProxyHead",
    "assert_no_group_leakage",
    "cross_validate_participant",
    "encode_binary_labels",
    "extract_fallback_features",
    "has_group_overlap",
    "make_participant_cv_splits",
    "make_synthetic_features",
    "make_synthetic_wav",
    "predict_audio",
    "resolve_feature_columns",
]

# ---------------------------------------------------------------------------
# Column-name conventions (defensive against Agent 2's feature CSV naming)
# ---------------------------------------------------------------------------
_PARTICIPANT_COLS = [
    "Participant_ID", "participant_id", "ParticipantID", "participant",
    "Participant", "subject_id", "Subject_ID", "ID", "id", "speaker_id",
]
_BINARY_COLS = [
    "depression_label", "depression_binary", "PHQ_binary", "phq_binary",
    "phq8_binary", "PHQ8_binary", "phq_8_binary", "phq8_binary_label",
    "label_depression", "is_depressed", "depressed", "depression",
    "label", "Label", "y", "target",
]
# Agent 2's table uses phq8_score / phq8_binary; Agent 1 notes some copies have
# a wrong binary for ID 409, so trainers must recompute y=(PHQ8>=10) from the
# score whenever a PHQ column exists (see scripts/train_classical.py).
_PHQ_COLS = [
    "PHQ_8Score", "PHQ8Score", "phq8_score", "PHQ_8", "PHQ8", "phq8",
    "phq_8score", "PHQ", "phq", "phq_score", "depression_score",
]
# Known non-acoustic bookkeeping / demographic columns never used as features.
_NON_FEATURE_COLS = {
    "ptsd_score", "ptsd", "PTSD", "ptsd_total", "Gender", "gender", "Sex", "sex",
    "Age", "age", "split", "Split", "dataset_split", "interview_id",
    "Interview_ID", "filename", "file_name", "wav_path", "audio_path",
    "transcript_path", "Unnamed: 0", "index",
    # Agent2 canonical metadata columns (features.csv) -- NEVER features:
    # gender/ptsd/quality are Hard DON'Ts (Agent 1), channel/label_source are
    # bookkeeping.  X for real tables is further restricted to Agent2's
    # FEATURE_NAMES in scripts/train_classical.py.
    "participant_id", "quality_flag", "quality", "channel", "label_source",
    "source", "recording_id", "file_id",
}
_BINARY_TRUE = {"1", "true", "t", "yes", "y", "depressed", "likely_depressed",
                "depression", "positive", "pos"}
_BINARY_FALSE = {"0", "false", "f", "no", "n", "not_depressed",
                 "likely_not_depressed", "negative", "neg", "healthy", "control"}


def _first_present(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    col_set = set(columns)
    for c in candidates:
        if c in col_set:
            return c
    # case-insensitive fallback
    lower = {c.lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def resolve_feature_columns(df) -> dict[str, Any]:
    """Identify id / label / PHQ / feature columns in a features DataFrame.

    Returns ``{"participant_col": str|None, "binary_col": str|None,
    "phq_col": str|None, "feature_cols": list[str]}``.  Feature columns are
    the remaining numeric columns (demographics such as Age/Gender and
    bookkeeping columns are excluded -- this model is acoustic-features-only).
    """
    if pd is None or not hasattr(df, "columns"):
        raise TypeError("resolve_feature_columns expects a pandas DataFrame")
    columns = list(df.columns)
    participant_col = _first_present(columns, _PARTICIPANT_COLS)
    binary_col = _first_present(columns, _BINARY_COLS)
    phq_col = _first_present(columns, _PHQ_COLS)
    excluded = {c for c in [participant_col, binary_col, phq_col] if c} | _NON_FEATURE_COLS
    feature_cols = [
        c for c in columns
        if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
    ]
    return {
        "participant_col": participant_col,
        "binary_col": binary_col,
        "phq_col": phq_col,
        "feature_cols": feature_cols,
    }


def encode_binary_labels(values) -> np.ndarray:
    """Encode a binary label series (0/1, bool, or string) to int 0/1 array."""
    arr = np.asarray(values)
    if arr.dtype.kind == "b":
        return arr.astype(int)
    if arr.dtype.kind in "iuf":
        return (arr.astype(float) >= 0.5).astype(int)
    out = []
    for v in arr:
        key = str(v).strip().lower()
        if key in _BINARY_TRUE:
            out.append(1)
        elif key in _BINARY_FALSE:
            out.append(0)
        else:
            raise ValueError(f"Unrecognised binary label value: {v!r}")
    return np.asarray(out, dtype=int)


# ---------------------------------------------------------------------------
# Participant-level CV helpers
# ---------------------------------------------------------------------------
def _effective_n_splits(groups, n_splits: int) -> int:
    unique = np.unique(np.asarray(groups))
    if unique.size < 2:
        raise ValueError("Participant-level CV needs at least 2 distinct participants/groups")
    return int(min(n_splits, unique.size))


def make_participant_cv_splits(X, y, groups, n_splits: int = 5,
                               shuffle: bool = False, random_state: Optional[int] = None):
    """Yield ``(train_idx, test_idx)`` participant-level CV splits.

    Default is plain ``GroupKFold`` keyed by participant.  With
    ``shuffle=True`` (and labels ``y`` available) uses
    ``StratifiedGroupKFold`` so repeated seeds give different stratified
    participant folds.  Either way no participant appears in both sides
    of a fold; scaler/imputer/model are fit inside each fold by callers.
    """
    if not _SKLEARN_OK:
        raise ImportError("scikit-learn is required for participant-level CV")
    groups = np.asarray(groups)
    eff = _effective_n_splits(groups, n_splits)
    if shuffle and y is not None:
        cv = StratifiedGroupKFold(n_splits=eff, shuffle=True, random_state=random_state)
    else:
        cv = GroupKFold(n_splits=eff)
    yield from cv.split(X, y, groups)


def has_group_overlap(train_idx, test_idx, groups) -> bool:
    groups = np.asarray(groups)
    return len(set(groups[np.asarray(train_idx)].tolist())
               & set(groups[np.asarray(test_idx)].tolist())) > 0


def assert_no_group_leakage(train_idx, test_idx, groups) -> bool:
    """Raise AssertionError if any group (participant) is in both splits."""
    if has_group_overlap(train_idx, test_idx, groups):
        groups = np.asarray(groups)
        overlap = set(groups[np.asarray(train_idx)].tolist()) & set(
            groups[np.asarray(test_idx)].tolist())
        raise AssertionError(
            f"Participant/group leakage across CV fold: {sorted(map(str, overlap))[:10]}")
    return True


def _classification_metrics(y_true, y_prob, y_pred) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_pos": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "n": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
    }
    # confusion counts (positive class = 1)
    metrics["tn"] = int(np.sum((y_true == 0) & (y_pred == 0)))
    metrics["fp"] = int(np.sum((y_true == 0) & (y_pred == 1)))
    metrics["fn"] = int(np.sum((y_true == 1) & (y_pred == 0)))
    metrics["tp"] = int(np.sum((y_true == 1) & (y_pred == 1)))
    if len(np.unique(y_true)) == 2 and y_prob is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, np.asarray(y_prob)))
        except ValueError:
            metrics["roc_auc"] = None
    else:
        metrics["roc_auc"] = None
    return metrics


def _regression_metrics(y_true, y_pred) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
        "n": int(len(y_true)),
    }


def cross_validate_participant(X, y_binary=None, groups=None, *,
                               phq_scores=None, model_type: str = "logistic_regression",
                               task: str = "both", n_splits: int = 5,
                               random_state: int = 42,
                               cv_seeds: Optional[Sequence[int]] = None) -> dict[str, Any]:
    """Participant-level CV for a fresh :class:`DepressionClassifier`.

    ``y_binary`` may be omitted if ``phq_scores`` is given (binary derived
    as PHQ >= 10).  Returns per-fold metrics, mean +/- std across folds
    (and across seeds when ``cv_seeds`` has >1 entry, using repeated
    stratified-group folds), pooled out-of-fold metrics for the first seed,
    per-seed OOF summaries, and a train-mean PHQ regression baseline
    (``regression_mean_baseline``) so R2/MAE can be judged honestly --
    leakage-free PHQ regression can lose to the mean predictor.
    """
    if pd is not None and hasattr(X, "iloc"):
        X_arr = X
    else:
        X_arr = np.asarray(X, dtype=float)
    n = len(X_arr)
    if groups is None:
        groups = np.arange(n)  # each row its own participant (row-level fallback)
        groups_source = "row_index (no participant column supplied)"
    else:
        groups = np.asarray(groups)
        groups_source = "Participant_ID/groups"
    if phq_scores is not None:
        phq_scores = np.asarray(phq_scores, dtype=float)
    if y_binary is None and phq_scores is not None:
        y_binary = (phq_scores >= PHQ_THRESHOLD).astype(int)
    if y_binary is not None:
        y_binary = np.asarray(y_binary).astype(int)

    seeds = [int(s) for s in cv_seeds] if cv_seeds else [int(random_state)]
    folds: list[dict[str, Any]] = []
    per_seed: list[dict[str, Any]] = []
    first_oof_prob = first_oof_phq = first_oof_base = None
    oof_prob = oof_phq = oof_base = None

    for seed in seeds:
        oof_prob = np.full(n, np.nan) if y_binary is not None else None
        oof_phq = np.full(n, np.nan) if phq_scores is not None else None
        oof_base = np.full(n, np.nan) if phq_scores is not None else None
        splits = make_participant_cv_splits(X_arr, y_binary, groups, n_splits,
                                             shuffle=True, random_state=seed)
        for fold_i, (tr, te) in enumerate(splits):
            assert_no_group_leakage(tr, te, groups)
            clf = DepressionClassifier(model_type=model_type, task=task,
                                       random_state=seed)
            y_tr = y_binary[tr] if y_binary is not None else None
            phq_tr = phq_scores[tr] if phq_scores is not None else None
            clf.fit(_slice_rows(X_arr, tr), y_tr, phq_scores=phq_tr)
            fold: dict[str, Any] = {"fold": fold_i, "seed": int(seed),
                                    "n_train": int(len(tr)), "n_test": int(len(te))}
            X_te = _slice_rows(X_arr, te)
            if y_binary is not None:
                prob = clf.predict_proba_positive(X_te)
                pred = (prob >= 0.5).astype(int)
                fold["classification"] = _classification_metrics(y_binary[te], prob, pred)
                if oof_prob is not None:
                    oof_prob[te] = prob
            if phq_scores is not None:
                # train-mean baseline: the honest comparator for PHQ regression
                train_mean = float(np.mean(phq_scores[tr]))
                base_pred = np.full(len(te), train_mean)
                fold["regression_mean_baseline"] = _regression_metrics(phq_scores[te], base_pred)
                if oof_base is not None:
                    oof_base[te] = base_pred
                if clf._reg_pipeline is not None:
                    pred_phq = clf.predict_phq8(X_te)
                    fold["regression"] = _regression_metrics(phq_scores[te], pred_phq)
                    if oof_phq is not None:
                        oof_phq[te] = pred_phq
            folds.append(fold)
        seed_entry: dict[str, Any] = {"seed": int(seed), "oof_classification": None,
                                      "oof_regression": None,
                                      "oof_regression_mean_baseline": None}
        if y_binary is not None and oof_prob is not None and not np.all(np.isnan(oof_prob)):
            seed_entry["oof_classification"] = _classification_metrics(
                y_binary, oof_prob, (oof_prob >= 0.5).astype(int))
        if phq_scores is not None and oof_phq is not None and not np.all(np.isnan(oof_phq)):
            seed_entry["oof_regression"] = _regression_metrics(phq_scores, oof_phq)
        if phq_scores is not None and oof_base is not None and not np.all(np.isnan(oof_base)):
            seed_entry["oof_regression_mean_baseline"] = _regression_metrics(phq_scores, oof_base)
        per_seed.append(seed_entry)
        if seed == seeds[0]:
            first_oof_prob, first_oof_phq, first_oof_base = oof_prob, oof_phq, oof_base

    def _summarise(key: str, subkeys: Sequence[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sk in subkeys:
            vals = [f[key][sk] for f in folds
                    if key in f and f[key].get(sk) is not None]
            if vals:
                out[sk] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                           "n_folds": len(vals)}
        return out

    result: dict[str, Any] = {
        "n_splits": len(folds),
        "n_splits_per_seed": int(len(folds) // max(1, len(seeds))),
        "cv_seeds": seeds,
        "groups_source": groups_source,
        "n_participants": int(len(np.unique(groups))),
        "folds": folds,
        "per_seed": per_seed,
        "mean_classification": _summarise("classification",
                                           ["accuracy", "balanced_accuracy", "f1", "f1_pos", "roc_auc"]),
        "mean_regression": _summarise("regression", ["mae", "rmse", "r2"]),
        "mean_regression_baseline": _summarise("regression_mean_baseline", ["mae", "rmse", "r2"]),
        "oof_classification": None,
        "oof_regression": None,
        "oof_regression_mean_baseline": None,
        "oof_is_first_seed_only": len(seeds) > 1,
    }
    if y_binary is not None and first_oof_prob is not None and not np.all(np.isnan(first_oof_prob)):
        result["oof_classification"] = _classification_metrics(
            y_binary, first_oof_prob, (first_oof_prob >= 0.5).astype(int))
    if phq_scores is not None and first_oof_phq is not None and not np.all(np.isnan(first_oof_phq)):
        result["oof_regression"] = _regression_metrics(phq_scores, first_oof_phq)
    if phq_scores is not None and first_oof_base is not None and not np.all(np.isnan(first_oof_base)):
        result["oof_regression_mean_baseline"] = _regression_metrics(phq_scores, first_oof_base)
    return result


def _slice_rows(X, idx):
    if pd is not None and hasattr(X, "iloc"):
        return X.iloc[np.asarray(idx)]
    return np.asarray(X)[np.asarray(idx)]


# ---------------------------------------------------------------------------
# Sentiment proxy head (explicitly NOT speech emotion recognition)
# ---------------------------------------------------------------------------
def _first_finite(features: Mapping[str, Any], specs: Sequence[tuple[str, float, float]]):
    """Return (name, value, lo, hi) for the first spec present with a finite value."""
    for name, lo, hi in specs:
        if name in features:
            try:
                v = float(features[name])  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if np.isfinite(v):
                return name, v, lo, hi
    return None


def _range_score(value: float, lo: float, hi: float) -> float:
    if hi == lo:
        return 0.5
    return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))


class SentimentProxyHead:
    """Interpretable acoustic *proxy* for arousal/valence -- not true SER.

    Mapping (documented, deterministic, no learned weights):

    * **Arousal proxy (0..1)** -- weighted combination of normalised RMS
      energy (louder -> higher), F0 variability (more pitch movement ->
      higher) and speech-rate proxy (faster -> higher).
    * **Valence proxy (-1..1)** -- centred expressiveness score: higher
      F0 variability, energy and fluency (low pause ratio) map positive;
      monotone, quiet, slow, pause-heavy speech maps negative.  This is
      primarily an *expressiveness/flat-affect* axis, not emotion polarity:
      loud angry speech and loud happy speech both score high arousal here.
    * **Label** -- rule-based bucket from the two proxy axes.

    Reference ranges are calibrated to the built-in fallback extractor's
    scales (RMS in ~[0,1], F0 coefficient of variation in ~[0,0.4],
    syllable-ish onsets/sec in ~[0,8]).  Unknown scales from Agent 2's
    extractor are handled via alias specs with their own ranges where known.
    """

    def __init__(self, low_arousal: float = 0.35, high_arousal: float = 0.65,
                 valence_threshold: float = 0.25):
        self.low_arousal = float(low_arousal)
        self.high_arousal = float(high_arousal)
        self.valence_threshold = float(valence_threshold)

    _ENERGY_SPECS = [
        ("rms_energy_mean", 0.02, 0.35), ("rms_mean", 0.02, 0.35),  # Agent2 name
        ("mean_energy", 0.02, 0.35), ("loudness_mean", 0.02, 0.35),
        ("energy_mean", 0.001, 0.12),  # Agent2 energy_mean is mean(rms^2)
        ("log_energy_mean", -8.0, -2.0), ("mean_log_energy", -8.0, -2.0),
    ]
    _F0VAR_SPECS = [  # coefficient-of-variation-like (dimensionless) first
        ("f0_variability", 0.02, 0.30), ("f0_cv", 0.02, 0.30),
        ("pitch_variability", 0.02, 0.30), ("f0_coeff_variation", 0.02, 0.30),
        ("f0_std", 10.0, 70.0), ("pitch_std", 10.0, 70.0),  # Hz-scale fallback
        ("std_f0", 10.0, 70.0),
    ]
    _RATE_SPECS = [
        ("speech_rate", 1.0, 6.0), ("speaking_rate", 1.0, 6.0),
        ("syllable_rate", 1.0, 6.0), ("articulation_rate", 1.0, 6.0),
        ("words_per_sec", 0.5, 3.5),  # Agent2 transcript proxy (words, not syllables)
        ("onset_rate", 0.5, 6.0),
    ]
    _PAUSE_SPECS = [
        ("pause_ratio", 0.05, 0.70), ("pause_fraction", 0.05, 0.70),
        ("silence_ratio", 0.05, 0.70), ("pause_rate", 0.05, 0.70),
    ]

    def predict(self, features: Mapping[str, Any]) -> dict[str, Any]:
        """Map a feature dict to ``{valence, arousal, label}`` proxy scores."""
        if features is None:
            features = {}
        # case-insensitive view
        feats = {str(k): v for k, v in dict(features).items()}
        lower = {k.lower(): v for k, v in feats.items()}
        merged = {**lower, **feats}

        def score(specs, default=0.5):
            hit = _first_finite(merged, specs)
            return default if hit is None else _range_score(hit[1], hit[2], hit[3])

        energy_s = score(self._ENERGY_SPECS)
        f0var_s = score(self._F0VAR_SPECS)
        if "f0_variability" not in merged and "f0_cv" not in merged:
            # derive CV from Agent2-style f0_std/f0_mean when available
            try:
                fm = float(merged.get("f0_mean", 0) or 0)
                fs = float(merged.get("f0_std", 0) or 0)
                if fm > 0 and np.isfinite(fm) and np.isfinite(fs):
                    f0var_s = _range_score(fs / fm, 0.02, 0.30)
            except (TypeError, ValueError):
                pass
        rate_s = score(self._RATE_SPECS)
        pause_s = score(self._PAUSE_SPECS)
        fluency_s = 1.0 - pause_s

        arousal = float(np.clip(0.45 * energy_s + 0.35 * f0var_s + 0.20 * rate_s, 0.0, 1.0))
        valence = float(np.clip(
            0.9 * (f0var_s - 0.5) + 0.5 * (energy_s - 0.5)
            + 0.4 * rate_s - 0.2 + 0.3 * (fluency_s - 0.5), -1.0, 1.0))

        vt = self.valence_threshold
        if arousal >= self.high_arousal and valence >= vt:
            label = "positive_high_arousal"
        elif arousal >= self.high_arousal and valence <= -vt:
            label = "negative_high_arousal"
        elif arousal <= self.low_arousal:
            label = "low_arousal_flat"
        elif valence >= vt:
            label = "positive"
        elif valence <= -vt:
            label = "negative"
        else:
            label = "neutral"
        return {"valence": float(valence), "arousal": float(arousal), "label": label}

    # sklearn-flavoured alias
    __call__ = predict


# ---------------------------------------------------------------------------
# Built-in fallback audio features (numpy + stdlib only, no librosa needed)
# ---------------------------------------------------------------------------
FEATURE_ALIAS_GROUPS: list[list[str]] = [
    ["f0_mean", "f0_mean_hz", "pitch_mean", "mean_f0", "f0"],
    ["f0_std", "f0_std_hz", "pitch_std", "std_f0"],
    ["f0_median", "pitch_median", "median_f0"],
    ["f0_variability", "f0_cv", "pitch_variability", "f0_coeff_variation"],
    ["f0_jitter", "f0_jitter_proxy"],
    # NOTE: Agent2's energy_mean is mean(rms^2), fallback's is rms -- keep it
    # last so rms_mean (same quantity/scale as rms_energy_mean) wins first.
    ["rms_energy_mean", "rms_mean", "mean_energy", "energy_mean"],
    ["rms_energy_std", "rms_std", "energy_std", "std_energy"],
    ["speech_rate", "speaking_rate", "syllable_rate", "articulation_rate", "words_per_sec"],
    ["pause_ratio", "pause_fraction", "silence_ratio"],
    ["mean_pause_duration", "mean_pause_sec", "pause_duration_mean"],
    ["spectral_centroid_mean", "centroid_mean"],
    ["spectral_bandwidth_mean", "bandwidth_mean"],
    ["zcr_mean", "zero_crossing_rate_mean"],
]
for _i in range(1, 21):
    FEATURE_ALIAS_GROUPS.append([f"mfcc{_i}_mean", f"mfcc_{_i}_mean", f"mean_mfcc{_i}"])
    FEATURE_ALIAS_GROUPS.append([f"mfcc{_i}_std", f"mfcc_{_i}_std", f"std_mfcc{_i}"])
_ALIAS_MAP: dict[str, list[str]] = {}
for _grp in FEATURE_ALIAS_GROUPS:
    for _n in _grp:
        _ALIAS_MAP[_n] = [a for a in _grp if a != _n]
# Safe map for Agent2-sourced features: same-quantity/same-scale aliases only.
# MFCC coefficient conventions/scales differ between extractors (0- vs 1-based
# indexing, log vs dB scaling), so MFCC cross-aliasing is excluded there --
# exact-name matches (the normal case when trained on Agent2's CSV) still apply.
_SAFE_ALIAS_MAP: dict[str, list[str]] = {
    k: [a for a in v if "mfcc" not in a]
    for k, v in _ALIAS_MAP.items() if "mfcc" not in k
}


def _read_wav_fallback(wav_path: str) -> tuple[np.ndarray, int]:
    """Read a PCM wav to mono float [-1,1] using stdlib wave (scipy fallback)."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_ch, width, sr, n_frames = (wf.getnchannels(), wf.getsampwidth(),
                                         wf.getframerate(), wf.getnframes())
            raw = wf.readframes(n_frames)
        if width == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        elif width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
        elif width == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            raise ValueError(f"Unsupported wav sampwidth {width}")
        if n_ch > 1:
            data = data[: (len(data) // n_ch) * n_ch].reshape(-1, n_ch).mean(axis=1)
        return np.asarray(data, dtype=np.float64), int(sr)
    except Exception:
        try:
            from scipy.io import wavfile  # type: ignore
            sr, data = wavfile.read(str(wav_path))
            data = np.asarray(data)
            if data.ndim > 1:
                data = data.mean(axis=1)
            if np.issubdtype(data.dtype, np.integer):
                data = data.astype(np.float64) / max(1.0, float(np.iinfo(data.dtype).max))
            else:
                data = data.astype(np.float64)
            return data, int(sr)
        except Exception as exc:
            raise ValueError(f"Could not read wav file {wav_path!r}: {exc}") from exc


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def extract_fallback_features(wav_path: str) -> dict[str, float]:
    """Minimal built-in acoustic features from a wav file (numpy only).

    Frame-based (25 ms window / 10 ms hop): RMS energy, zero-crossing rate,
    spectral centroid/bandwidth, 13 MFCCs (mel filterbank + DCT-II, the
    classic recipe -- labelled MFCC-like approximations), autocorrelation
    F0 on voiced frames, and energy-envelope speech-rate / pause proxies.
    Returns a flat ``{feature_name: float}`` dict with common alias keys.
    """
    y, sr = _read_wav_fallback(wav_path)
    if y.size == 0:
        raise ValueError(f"Wav file {wav_path!r} contains no samples")
    duration = len(y) / float(sr)
    frame_len = max(64, int(round(sr * 0.025)))
    hop = max(32, int(round(sr * 0.010)))
    if len(y) < frame_len:
        y = np.pad(y, (0, frame_len - len(y)))
    try:
        frames = np.lib.stride_tricks.sliding_window_view(y, frame_len)[::hop].copy()
    except Exception:  # very old numpy fallback
        starts = np.arange(0, len(y) - frame_len + 1, hop)
        frames = np.stack([y[s:s + frame_len] for s in starts])
    window = np.hanning(frame_len)
    windowed = frames * window

    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    zcr = np.mean((frames[:, 1:] * frames[:, :-1]) < 0, axis=1)

    n_fft = 1
    while n_fft < frame_len:
        n_fft *= 2
    n_fft = max(n_fft, 512)
    spec = np.fft.rfft(windowed, n=n_fft, axis=1)
    mag = np.abs(spec)
    power = mag ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    eps = 1e-12
    centroid = (mag * freqs).sum(axis=1) / (mag.sum(axis=1) + eps)
    bandwidth = np.sqrt(np.maximum(
        (((freqs[None, :] - centroid[:, None]) ** 2) * mag).sum(axis=1) / (mag.sum(axis=1) + eps), 0.0))

    # Mel filterbank (26 filters, 0..sr/2) + log + DCT-II -> 13 MFCCs
    n_filters, n_mfcc = 26, 13
    mel_pts = np.linspace(_hz_to_mel(np.array([0.0]))[0],
                          _hz_to_mel(np.array([sr / 2.0]))[0], n_filters + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_filters, power.shape[1]))
    for m in range(1, n_filters + 1):
        left, centre, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, centre):
            if centre > left:
                fb[m - 1, k] = (k - left) / (centre - left)
        for k in range(centre, right):
            if right > centre:
                fb[m - 1, k] = (right - k) / (right - centre)
    mel_power = power @ fb.T
    log_mel = np.log10(np.maximum(mel_power, 1e-10))
    dct_mat = np.cos(np.pi * np.outer(np.arange(n_mfcc), np.arange(n_filters) + 0.5) / n_filters)
    mfcc = log_mel @ dct_mat.T

    # --- F0 via autocorrelation on (subsampled) voiced frames ---
    f0_vals: list[float] = []
    voiced_thr = max(1e-4, 0.25 * float(np.percentile(rms, 90)) if rms.size else 0.0)
    voiced_idx = np.where(rms > voiced_thr)[0]
    if voiced_idx.size > 800:
        voiced_idx = voiced_idx[np.linspace(0, voiced_idx.size - 1, 800).astype(int)]
    min_lag = max(2, int(sr / 400))
    max_lag = min(frame_len - 1, int(sr / 50))
    for idx in voiced_idx:
        fr = frames[idx] - np.mean(frames[idx])
        corr = np.correlate(fr, fr, mode="full")[frame_len - 1:]
        if corr[0] <= eps or max_lag <= min_lag:
            continue
        seg = corr[min_lag:max_lag + 1] / corr[0]
        lag = int(np.argmax(seg)) + min_lag
        if seg.max() > 0.3:
            f0_vals.append(sr / lag)
    f0_arr = np.asarray(f0_vals, dtype=float)
    if f0_arr.size:
        f0_mean = float(np.mean(f0_arr)); f0_std = float(np.std(f0_arr))
        f0_median = float(np.median(f0_arr))
        f0_var = float(f0_std / f0_mean) if f0_mean > 0 else 0.0
        jitter = float(np.mean(np.abs(np.diff(f0_arr))) / f0_mean) if f0_arr.size > 1 and f0_mean > 0 else 0.0
    else:
        f0_mean = f0_std = f0_median = f0_var = jitter = 0.0

    # --- energy-envelope speech-rate / pause proxies ---
    pause_thr = max(0.005, 0.15 * float(np.percentile(rms, 95)) if rms.size else 0.0)
    active = rms > pause_thr
    pause_ratio = float(np.mean(~active)) if active.size else 0.0
    onsets = int(np.sum((~active[:-1]) & active[1:])) + (1 if active.size and active[0] else 0)
    speech_rate = float(onsets / duration) if duration > 0 else 0.0
    pause_durs: list[float] = []
    run = 0
    hop_sec = hop / float(sr)
    for a in active:
        if not a:
            run += 1
        else:
            if run:
                pause_durs.append(run * hop_sec)
            run = 0
    if run:
        pause_durs.append(run * hop_sec)

    feats: dict[str, float] = {
        "duration_sec": float(duration),
        "rms_energy_mean": float(np.mean(rms)), "energy_mean": float(np.mean(rms)),
        "rms_energy_std": float(np.std(rms)), "energy_std": float(np.std(rms)),
        "zcr_mean": float(np.mean(zcr)), "zero_crossing_rate_mean": float(np.mean(zcr)),
        "zcr_std": float(np.std(zcr)),
        "spectral_centroid_mean": float(np.mean(centroid)),
        "spectral_centroid_std": float(np.std(centroid)),
        "spectral_bandwidth_mean": float(np.mean(bandwidth)),
        "spectral_bandwidth_std": float(np.std(bandwidth)),
        "f0_mean": f0_mean, "f0_mean_hz": f0_mean, "pitch_mean": f0_mean,
        "f0_std": f0_std, "f0_std_hz": f0_std, "pitch_std": f0_std,
        "f0_median": f0_median,
        "f0_variability": f0_var, "f0_cv": f0_var,
        "f0_jitter": jitter,
        "voiced_ratio": float(len(f0_arr) / max(1, len(voiced_idx))),
        "speech_rate": speech_rate, "syllable_rate": speech_rate,
        "pause_ratio": pause_ratio, "pause_fraction": pause_ratio,
        "mean_pause_duration": float(np.mean(pause_durs)) if pause_durs else 0.0,
        "shimmer_proxy": float(np.std(rms) / (np.mean(rms) + eps)),
    }
    for i in range(n_mfcc):
        feats[f"mfcc{i + 1}_mean"] = float(np.mean(mfcc[:, i]))
        feats[f"mfcc_{i + 1}_mean"] = feats[f"mfcc{i + 1}_mean"]
        feats[f"mfcc{i + 1}_std"] = float(np.std(mfcc[:, i]))
        feats[f"mfcc_{i + 1}_std"] = feats[f"mfcc{i + 1}_std"]
    return {k: (0.0 if not np.isfinite(v) else float(v)) for k, v in feats.items()}


def _coerce_to_feature_dict(result: Any, expected_names: Optional[Sequence[str]] = None):
    """Coerce an Agent-2 extractor result to ``{name: float}`` or ``None``."""
    if result is None:
        return None
    if isinstance(result, Mapping):
        try:
            return {str(k): float(v) for k, v in result.items()}
        except (TypeError, ValueError):
            return None
    if isinstance(result, tuple) and len(result) == 2:  # Agent2: (dict, names)
        vals, names = result
        if isinstance(vals, Mapping):
            try:
                return {str(k): float(v) for k, v in vals.items()}
            except (TypeError, ValueError):
                return None
        try:
            vals = np.asarray(vals, dtype=float).ravel()
            if names is not None and len(names) == len(vals):
                return {str(n): float(v) for n, v in zip(names, vals)}
        except Exception:
            return None
    # pandas DataFrame / Series (duck-typed to avoid hard dependency)
    if hasattr(result, "iloc"):  # DataFrame-like
        try:
            row = result.iloc[0]
            return {str(c): float(row[c]) for c in result.columns}
        except Exception:
            return None
    if hasattr(result, "to_dict") and hasattr(result, "index"):  # Series-like
        try:
            return {str(k): float(v) for k, v in result.to_dict().items()}
        except Exception:
            return None
    # plain vector: only usable if we know the expected feature order
    try:
        vals = np.asarray(result, dtype=float).ravel()
    except Exception:
        return None
    if expected_names is not None and len(expected_names) == len(vals):
        return {str(n): float(v) for n, v in zip(expected_names, vals)}
    return None


def _extract_with_agent2(wav_path: str, expected_names=None):
    """Try Agent 2's ``src.features.audio_features`` extractor; None if absent."""
    root = Path(__file__).resolve().parents[2]
    if (root / "src" / "features").is_dir() and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = None
    for mod_name in ("src.features.audio_features", "features.audio_features",
                     "src.features"):
        try:
            import importlib
            module = importlib.import_module(mod_name)
            break
        except Exception:
            continue
    if module is None:
        return None

    def _try_call(fn, *args):
        try:
            return fn(*args)
        except TypeError:
            return None
        except Exception as exc:
            warnings.warn(f"Agent2 feature extractor {getattr(fn, '__name__', fn)!r} "
                          f"failed ({exc}); falling back to built-in extractor")
            return None

    for fname in ("extract_features", "extract_audio_features",
                  "extract_features_from_wav", "extract_from_wav",
                  "get_features", "extract"):
        fn = getattr(module, fname, None)
        if callable(fn):
            out = _try_call(fn, str(wav_path))
            coerced = _coerce_to_feature_dict(out, expected_names)
            if coerced:
                return coerced
    for cname in ("AudioFeatureExtractor", "FeatureExtractor", "AudioFeatures"):
        cls = getattr(module, cname, None)
        if cls is None:
            continue
        try:
            obj = cls()
        except Exception:
            continue
        for mname in ("extract", "extract_features", "transform", "__call__"):
            meth = getattr(obj, mname, None)
            if callable(meth):
                out = _try_call(meth, str(wav_path))
                coerced = _coerce_to_feature_dict(out, expected_names)
                if coerced:
                    return coerced
    return None


def extract_audio_features_any(wav_path: str, expected_names=None) -> tuple[dict[str, float], str]:
    """Agent 2 extractor if importable, else the built-in fallback."""
    feats = _extract_with_agent2(wav_path, expected_names)
    if feats:
        return feats, "agent2:src.features.audio_features"
    return extract_fallback_features(wav_path), "built-in fallback (numpy MFCC/energy/F0)"


def make_synthetic_wav(path: str, duration_sec: float = 2.0, sr: int = 16000,
                       kind: str = "expressive") -> str:
    """Write a small synthetic PCM wav (test/smoke only, never real speech)."""
    t = np.arange(int(sr * duration_sec)) / sr
    if kind == "flat":
        y = 0.08 * np.sin(2 * np.pi * 120 * t) + 0.01 * np.random.RandomState(0).randn(len(t))
    else:  # expressive: varying pitch + amplitude modulation
        f0_t = 180 + 60 * np.sin(2 * np.pi * 0.7 * t)
        phase = 2 * np.pi * np.cumsum(f0_t) / sr
        amp = 0.25 * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * t) ** 2)
        y = amp * np.sin(phase) + 0.05 * np.sin(2 * phase)
        y = np.where((t % 1.0) < 0.75, y, y * 0.05)  # pauses
    pcm = np.clip(y, -1, 1)
    pcm16 = (pcm * 32767).astype("<i2")
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


# ---------------------------------------------------------------------------
# Synthetic feature table (standalone training / smoke tests)
# ---------------------------------------------------------------------------
def make_synthetic_features(n_participants: int = 180, rows_per_participant: int = 1,
                            seed: int = 42):
    """Synthetic participant-level feature table with a learnable signal.

    PHQ-8 is drawn from a mixture (~45% >= 10); features shift monotonically
    with PHQ severity (lower energy/F0-variability/speech-rate, longer
    pauses, lower spectral centroid for higher PHQ) plus participant and
    row noise.  Columns: ``Participant_ID``, acoustic features,
    ``PHQ_8Score``, ``depression_label``.  Feature names match the built-in
    fallback extractor where possible so ``predict_audio`` works end-to-end.
    """
    if pd is None:
        raise ImportError("pandas is required for make_synthetic_features")
    rng = np.random.default_rng(seed)
    n = n_participants
    depressed_mix = rng.random(n) < 0.45
    phq = np.where(depressed_mix,
                   rng.normal(15.0, 4.5, n), rng.normal(6.0, 4.0, n))
    phq = np.clip(np.round(phq), 0, 24).astype(int)
    sev = (phq - 10.0) / 10.0  # severity axis centred at the PHQ>=10 cut

    rows = []
    for pid in range(1, n + 1):
        s = sev[pid - 1]
        part_effect = rng.normal(0, 0.5)  # shared across this participant's rows
        for _ in range(rows_per_participant):
            def nz(sd=1.0):
                return rng.normal(0, sd) + part_effect * 0.5
            row = {"Participant_ID": pid}
            row["rms_energy_mean"] = float(np.clip(0.16 - 0.05 * s + 0.03 * nz(), 0.01, 0.6))
            row["rms_energy_std"] = float(np.clip(0.07 - 0.02 * s + 0.015 * nz(), 0.005, 0.3))
            row["f0_mean"] = float(np.clip(165 - 18 * s + 22 * nz(), 70, 320))
            row["f0_std"] = float(np.clip(26 - 9 * s + 6 * nz(), 3, 90))
            row["f0_median"] = float(np.clip(160 - 17 * s + 20 * nz(), 70, 310))
            row["f0_variability"] = float(np.clip(0.16 - 0.055 * s + 0.03 * nz(), 0.01, 0.45))
            row["f0_jitter"] = float(np.clip(0.02 + 0.004 * s + 0.006 * nz(), 0.001, 0.1))
            row["voiced_ratio"] = float(np.clip(0.72 - 0.10 * s + 0.08 * nz(), 0.1, 0.98))
            row["speech_rate"] = float(np.clip(3.6 - 1.1 * s + 0.55 * nz(), 0.3, 8.0))
            row["pause_ratio"] = float(np.clip(0.34 + 0.16 * s + 0.07 * nz(), 0.02, 0.9))
            row["mean_pause_duration"] = float(np.clip(0.45 + 0.30 * s + 0.12 * nz(), 0.05, 2.5))
            row["zcr_mean"] = float(np.clip(0.12 - 0.02 * s + 0.03 * nz(), 0.01, 0.5))
            row["zcr_std"] = float(np.clip(0.05 - 0.008 * s + 0.012 * nz(), 0.002, 0.2))
            row["spectral_centroid_mean"] = float(np.clip(2100 - 350 * s + 220 * nz(), 500, 5000))
            row["spectral_bandwidth_mean"] = float(np.clip(1400 - 180 * s + 160 * nz(), 300, 4000))
            for i in range(1, 6):
                base = [-120.0, 18.0, -22.0, 6.0, -4.0][i - 1]
                effect = [-14.0, -3.0, 4.0, -1.5, 1.0][i - 1] * s
                row[f"mfcc{i}_mean"] = float(base + effect + 5.0 * nz())
                row[f"mfcc{i}_std"] = float(np.clip(base_std(i) - 0.8 * s + 1.2 * nz(), 0.3, 30))
            row["PHQ_8Score"] = int(phq[pid - 1])
            row["depression_label"] = int(phq[pid - 1] >= 10)
            rows.append(row)
    return pd.DataFrame(rows)


def base_std(i: int) -> float:
    return [8.0, 6.0, 5.0, 4.0, 3.5][i - 1]


# ---------------------------------------------------------------------------
# DepressionClassifier
# ---------------------------------------------------------------------------
_MODEL_ALIASES = {
    "logistic_regression": "logistic_regression", "logreg": "logistic_regression",
    "lr": "logistic_regression", "logistic": "logistic_regression",
    "svm": "svm", "svc": "svm", "svm_rbf": "svm",
    "random_forest": "random_forest", "rf": "random_forest",
    "hist_gradient_boosting": "hist_gradient_boosting", "hgb": "hist_gradient_boosting",
    "gradient_boosting": "hist_gradient_boosting",
    "xgboost": "xgboost", "xgb": "xgboost",
    "lightgbm": "lightgbm", "lgbm": "lightgbm",
}


def _canonical_model_type(model_type: str) -> str:
    key = str(model_type).strip().lower().replace("-", "_")
    if key not in _MODEL_ALIASES:
        raise ValueError(f"Unknown model_type {model_type!r}; choose from "
                         f"{sorted(set(_MODEL_ALIASES.values()))}")
    return _MODEL_ALIASES[key]


class DepressionClassifier:
    """Classical pipeline(s) for PHQ>=10 classification (+ optional PHQ regression).

    Parameters
    ----------
    model_type: ``logistic_regression`` | ``svm`` | ``random_forest`` |
        ``hist_gradient_boosting`` | ``xgboost`` | ``lightgbm`` (aliases
        accepted).  XGBoost/LightGBM are used only if importable; otherwise
        a warning is recorded and histogram gradient boosting is substituted.
    task: ``classification`` | ``regression`` | ``both``.  With ``both``,
        whichever targets are available at ``fit`` time are trained.
    phq_threshold: PHQ-8 cut for the binary label (default 10).
    uncertainty_band: probabilities in ``(low, high)`` -> ``"uncertain"``
        label from :meth:`predict_audio` (default 0.4--0.6).
    """

    def __init__(self, model_type: str = "logistic_regression", task: str = "both",
                 random_state: int = 42, phq_threshold: float = PHQ_THRESHOLD,
                 uncertainty_band: tuple[float, float] = (0.4, 0.6),
                 model_name: Optional[str] = None):
        if not _SKLEARN_OK:
            raise ImportError(f"scikit-learn is required (import failed: {_SKLEARN_IMPORT_ERROR})")
        self.model_type = _canonical_model_type(model_type)
        task = str(task).strip().lower()
        if task not in ("classification", "regression", "both"):
            raise ValueError("task must be 'classification', 'regression' or 'both'")
        self.task = task
        self.random_state = int(random_state)
        self.phq_threshold = float(phq_threshold)
        self.uncertainty_band = (float(uncertainty_band[0]), float(uncertainty_band[1]))
        self.model_name = model_name or f"classical_{self.model_type}"
        # Provenance marker set by trainers ("SYNTHETIC" / "real"); surfaced in
        # predict_audio model_name so synthetic-trained models can never pass
        # themselves off as real-data models downstream.
        self.trained_on: Optional[str] = None
        self._requested_model_type = self.model_type
        self._fallback_note: Optional[str] = None
        self._clf_pipeline: Optional[Pipeline] = None
        self._reg_pipeline: Optional[Pipeline] = None
        self._single_class_label: Optional[int] = None
        self.feature_names_in_: Optional[list[str]] = None
        self._train_X = None
        self._train_y_binary: Optional[np.ndarray] = None
        self._train_phq: Optional[np.ndarray] = None

    # -- sklearn-style params (enables clone-like recreation in CV helpers) --
    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"model_type": self._requested_model_type, "task": self.task,
                "random_state": self.random_state, "phq_threshold": self.phq_threshold,
                "uncertainty_band": self.uncertainty_band, "model_name": self.model_name}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    @property
    def is_fitted(self) -> bool:
        return self._clf_pipeline is not None or self._reg_pipeline is not None \
            or self._single_class_label is not None

    # -- estimator factories --------------------------------------------------
    def _make_estimator(self, kind: str, y_binary: Optional[np.ndarray] = None):
        mt = self.model_type
        seed = self.random_state
        if mt == "xgboost":
            try:
                import xgboost as xgb
            except Exception:
                warnings.warn("xgboost not importable; falling back to HistGradientBoosting")
                self._fallback_note = "xgboost not importable; used hist_gradient_boosting"
                mt = "hist_gradient_boosting"
            else:
                if kind == "clf":
                    est = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.06,
                                            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                                            eval_metric="logloss", random_state=seed, n_jobs=-1)
                    if y_binary is not None and len(np.unique(y_binary)) == 2:
                        n_pos = int(np.sum(y_binary == 1)); n_neg = int(np.sum(y_binary == 0))
                        if n_pos:
                            est.set_params(scale_pos_weight=n_neg / n_pos)
                    return est
                return xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.06,
                                        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                                        random_state=seed, n_jobs=-1)
        if mt == "lightgbm":
            try:
                import lightgbm as lgb
            except Exception:
                warnings.warn("lightgbm not importable; falling back to HistGradientBoosting")
                self._fallback_note = "lightgbm not importable; used hist_gradient_boosting"
                mt = "hist_gradient_boosting"
            else:
                if kind == "clf":
                    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.06, num_leaves=31,
                                              class_weight="balanced", random_state=seed,
                                              verbose=-1, n_jobs=-1)
                return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.06, num_leaves=31,
                                         random_state=seed, verbose=-1, n_jobs=-1)
        if mt == "logistic_regression":
            return (LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced",
                                       random_state=seed)
                    if kind == "clf" else Ridge(alpha=1.0))
        if mt == "svm":
            return (SVC(C=1.0, gamma="scale", class_weight="balanced",
                        probability=True, random_state=seed)
                    if kind == "clf" else SVR(C=1.0, gamma="scale"))
        if mt == "random_forest":
            return (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                           min_samples_leaf=2, random_state=seed, n_jobs=-1)
                    if kind == "clf" else
                    RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                          random_state=seed, n_jobs=-1))
        # hist_gradient_boosting (default / fallback)
        return (HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                               class_weight="balanced", random_state=seed)
                if kind == "clf" else
                HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                              random_state=seed))

    def _make_pipeline(self, kind: str, y_binary=None) -> Pipeline:
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler()),
                         ("model", self._make_estimator(kind, y_binary))])

    # -- input handling --------------------------------------------------------
    def _as_frame(self, X):
        if pd is not None and hasattr(X, "columns"):
            return X.copy(), [str(c) for c in X.columns]
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        names = [f"f{i}" for i in range(arr.shape[1])]
        if pd is not None:
            return pd.DataFrame(arr, columns=names), names
        return arr, names

    def _align(self, X):
        """Align X to training feature names (DataFrame in -> DataFrame out).

        A DataFrame sharing no column names with training but with the same
        width is treated positionally.  A bare ndarray with the wrong width
        raises ValueError -- silently truncating/padding it (e.g. scoring a
        different feature set through this model) would fabricate a score.
        """
        names = list(self.feature_names_in_ or [])
        if pd is not None and hasattr(X, "columns"):
            if names and not (set(names) & set(X.columns)) and X.shape[1] == len(names):
                Xp = X.copy()
                Xp.columns = names
                return Xp
            X = X.copy()
            for c in names:
                if c not in X.columns:
                    X[c] = np.nan
            return X[names]
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if names and arr.shape[1] != len(names):
            raise ValueError(
                f"Feature width mismatch: model was trained on {len(names)} features "
                f"({names[:5]}...), got array with {arr.shape[1]} columns. Pass a "
                "DataFrame with the training column names instead.")
        if pd is not None and names:
            return pd.DataFrame(arr, columns=names)
        return arr

    # -- fitting ---------------------------------------------------------------
    def fit(self, X, y=None, *, y_binary=None, phq_scores=None, groups=None):
        """Fit classifier and/or regressor.

        Target resolution: explicit ``y_binary`` / ``phq_scores`` win.  Else
        ``y`` is interpreted as binary (values subset of {0,1}) or as PHQ-8
        scores (continuous in [0,24], binary derived at ``phq_threshold``).
        ``groups`` is accepted for API symmetry (CV is done externally via
        :func:`make_participant_cv_splits`); it does not affect fitting.
        """
        X_frame, names = self._as_frame(X)
        self.feature_names_in_ = names
        n = len(X_frame)

        y_bin: Optional[np.ndarray] = None
        phq: Optional[np.ndarray] = None
        if y_binary is not None:
            y_bin = encode_binary_labels(y_binary) if not (
                isinstance(y_binary, np.ndarray) and y_binary.dtype.kind in "iufb") \
                else np.asarray(y_binary).astype(int)
        if phq_scores is not None:
            phq = np.asarray(phq_scores, dtype=float)

        if y is not None:
            y_arr = np.asarray(y)
            if y_arr.dtype.kind not in "biuf":
                y_arr = encode_binary_labels(y_arr)
                if y_bin is None:
                    y_bin = y_arr.astype(int)
            else:
                uniq = np.unique(y_arr.astype(float))
                is_binary = set(uniq.tolist()) <= {0.0, 1.0}
                if is_binary:
                    if y_bin is None:
                        y_bin = y_arr.astype(int)
                else:
                    if phq is None:
                        phq = y_arr.astype(float)
                    if y_bin is None:
                        y_bin = (phq >= self.phq_threshold).astype(int)
        if y_bin is None and phq is not None:
            y_bin = (phq >= self.phq_threshold).astype(int)
        if y_bin is not None and len(y_bin) != n:
            raise ValueError(f"y_binary length {len(y_bin)} != n_rows {n}")
        if phq is not None and len(phq) != n:
            raise ValueError(f"phq_scores length {len(phq)} != n_rows {n}")

        want_clf = self.task in ("classification", "both") and y_bin is not None
        want_reg = self.task in ("regression", "both") and phq is not None
        if self.task == "both" and not (want_clf or want_reg):
            raise ValueError("task='both' needs y_binary and/or phq_scores (or a y with either)")
        if self.task == "classification" and not want_clf:
            raise ValueError("classification task needs binary labels or PHQ scores")
        if self.task == "regression" and not want_reg:
            raise ValueError("regression task needs continuous PHQ scores")

        self._clf_pipeline = None
        self._reg_pipeline = None
        self._single_class_label = None
        if want_clf:
            if len(np.unique(y_bin)) == 1:
                self._single_class_label = int(y_bin[0])
                warnings.warn(f"Only one class present ({self._single_class_label}); "
                              "classifier stored as constant predictor")
            else:
                self._clf_pipeline = self._make_pipeline("clf", y_bin)
                self._clf_pipeline.fit(X_frame, y_bin)
        if want_reg:
            self._reg_pipeline = self._make_pipeline("reg")
            self._reg_pipeline.fit(X_frame, phq)

        self._train_X = X_frame
        self._train_y_binary = y_bin
        self._train_phq = phq
        return self

    # -- prediction --------------------------------------------------------------
    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("DepressionClassifier is not fitted; call fit() first "
                               "(or load a saved model)")

    def predict_proba_positive(self, X) -> np.ndarray:
        """P(depression) for each row of X."""
        self._check_fitted()
        X_aligned = self._align(X)
        if self._clf_pipeline is None:
            if self._single_class_label is None:
                raise RuntimeError("No classifier trained (regression-only model); "
                                   "cannot produce a depression probability")
            return np.full(len(X_aligned), float(self._single_class_label or 0))
        proba = self._clf_pipeline.predict_proba(X_aligned)
        classes = list(self._clf_pipeline.classes_)
        if 1 in classes:
            return np.asarray(proba)[:, classes.index(1)]
        return np.zeros(len(X_aligned))

    def predict_proba(self, X) -> np.ndarray:
        """Sklearn-style 2-column ``[P(not depressed), P(depressed)]``."""
        p = self.predict_proba_positive(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba_positive(X) >= 0.5).astype(int)

    def predict_depression_labels(self, X) -> list[str]:
        lo, hi = self.uncertainty_band
        out = []
        for p in self.predict_proba_positive(X):
            out.append("likely_depressed" if p >= hi else
                       "uncertain" if p > lo else "likely_not_depressed")
        return out

    def predict_phq8(self, X) -> np.ndarray:
        self._check_fitted()
        if self._reg_pipeline is None:
            raise RuntimeError("No PHQ regression model trained "
                               "(fit with phq_scores / task='regression' or 'both')")
        pred = np.asarray(self._reg_pipeline.predict(self._align(X)), dtype=float)
        return np.clip(pred, 0.0, 24.0)

    # regression aliases for Agent5 convenience
    predict_regression = predict_phq8

    # -- contract interface -------------------------------------------------------
    def predict_audio(self, wav_path: str) -> dict[str, Any]:
        """Predict from a wav file.  Returns the CONTRACT dict exactly.

        Uses Agent 2's extractor (``src.features.audio_features``) if
        importable, else :func:`extract_fallback_features`.  Feature values
        are aligned to the training feature names (missing -> NaN -> median
        imputed by the pipeline; common aliases are resolved first).
        Sentiment is the :class:`SentimentProxyHead` *proxy* (see its docs).
        """
        self._check_fitted()
        features, source = extract_audio_features_any(str(wav_path), self.feature_names_in_)
        # Agent2-sourced features: safe aliases only (no cross-scheme MFCC maps)
        alias_map = _SAFE_ALIAS_MAP if source.startswith("agent2") else _ALIAS_MAP
        row: dict[str, float] = {}
        for name in (self.feature_names_in_ or []):
            if name in features:
                row[name] = features[name]
            else:
                val = np.nan
                for alias in alias_map.get(name, []):
                    if alias in features:
                        val = features[alias]
                        break
                row[name] = val
        if pd is not None:
            X_row = pd.DataFrame([row], columns=self.feature_names_in_)
        else:  # pragma: no cover
            X_row = np.array([[row[c] for c in self.feature_names_in_]], dtype=float)
        prob = float(self.predict_proba_positive(X_row)[0])
        prob = float(np.clip(prob, 0.0, 1.0))
        lo, hi = self.uncertainty_band
        label = ("likely_depressed" if prob >= hi else
                 "uncertain" if prob > lo else "likely_not_depressed")
        phq_pred = None
        if self._reg_pipeline is not None:
            phq_pred = float(self.predict_phq8(X_row)[0])
        sentiment = SentimentProxyHead().predict(features)
        if prob >= 0.5:
            confidence = prob
        else:
            confidence = 1.0 - prob
        return {
            "depression_prob": prob,
            "depression_label": label,
            "phq8_regression": phq_pred,
            "sentiment": {
                "valence": float(np.clip(sentiment["valence"], -1.0, 1.0)),
                "arousal": float(np.clip(sentiment["arousal"], 0.0, 1.0)),
                "label": str(sentiment["label"]),
            },
            "confidence": float(np.clip(confidence, 0.0, 1.0)),
            "model_name": (f"{self.model_name}"
                           + (" [trained_on=SYNTHETIC]" if getattr(self, "trained_on", None) == "SYNTHETIC" else "")
                           + f" [features: {source}]"),
            "disclaimer": DISCLAIMER,
        }

    # -- importance -----------------------------------------------------------------
    def feature_importance(self, X=None, y=None, n_repeats: int = 5,
                           random_state: int = 42):
        """Feature importance as a DataFrame sorted by descending importance.

        Uses native importances when available (tree ensembles,
        ``feature_importances_``; linear models, ``|coef|``), otherwise
        permutation importance on the supplied data (default: training
        data stored at ``fit``).  Column name is ``importance`` (prefixed
        ``importance_permutation`` when permutation is used).
        """
        self._check_fitted()
        if pd is None:
            raise ImportError("pandas is required for feature_importance()")
        names = list(self.feature_names_in_ or [])
        pipe = self._clf_pipeline or self._reg_pipeline
        model = pipe.named_steps["model"] if pipe is not None else None
        importances = None
        method = "native"
        if model is not None and hasattr(model, "feature_importances_"):
            importances = np.asarray(model.feature_importances_, dtype=float)
        elif model is not None and hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            importances = np.abs(coef).ravel()
        if importances is not None and len(importances) == len(names):
            return (pd.DataFrame({"feature": names, "importance": importances,
                                   "importance_method": method})
                    .sort_values("importance", ascending=False).reset_index(drop=True))

        # permutation fallback (e.g. SVM-RBF)
        if X is None:
            X_eval, y_eval = self._train_X, self._train_y_binary
            if self._clf_pipeline is None:
                y_eval = self._train_phq
        else:
            X_eval, y_eval = X, y
        if X_eval is None or y_eval is None:
            raise ValueError("Permutation importance needs X/y (none supplied or stored)")
        scoring = "roc_auc" if self._clf_pipeline is not None else "neg_mean_absolute_error"
        try:
            res = permutation_importance(pipe, X_eval, y_eval, n_repeats=n_repeats,
                                         random_state=random_state, scoring=scoring)
        except Exception:
            res = permutation_importance(pipe, X_eval, y_eval, n_repeats=n_repeats,
                                         random_state=random_state)
        return (pd.DataFrame({"feature": names,
                              "importance": res.importances_mean,
                              "importance_method": "permutation"})
                .sort_values("importance", ascending=False).reset_index(drop=True))

    # alias used in the task description wording
    get_feature_importance = feature_importance
    permutation_importance_helper = feature_importance

    # -- persistence ------------------------------------------------------------------
    def save(self, path: str) -> str:
        """Save with joblib (pickle fallback).  Returns the path as string."""
        path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if joblib is not None:
            joblib.dump(self, path)
        else:  # pragma: no cover
            with open(path, "wb") as fh:
                pickle.dump(self, fh)
        return path

    @classmethod
    def load(cls, path: str) -> "DepressionClassifier":
        path = str(path)
        if joblib is not None:
            obj = joblib.load(path)
        else:  # pragma: no cover
            with open(path, "rb") as fh:
                obj = pickle.load(fh)
        if isinstance(obj, dict):  # tolerate {'model': ...} / {'classifier': ...} bundles
            obj = obj.get("model") or obj.get("classifier") or obj.get("estimator")
        if not isinstance(obj, cls):
            raise TypeError(f"Loaded object is not a DepressionClassifier: {type(obj)!r}")
        return obj


_DEFAULT_MODEL_CANDIDATES = [
    Path(__file__).resolve().parents[2] / "models" / "classical.joblib",
]

_MODEL_CACHE: dict[tuple[str, float, int], DepressionClassifier] = {}


def _load_default_classifier() -> DepressionClassifier:
    """Load (and cache by path+mtime+size) the default saved classical model."""
    candidates = list(_DEFAULT_MODEL_CANDIDATES) + [Path.cwd() / "models" / "classical.joblib"]
    for cand in candidates:
        if cand.is_file():
            st = cand.stat()
            key = (str(cand), st.st_mtime, st.st_size)
            if key not in _MODEL_CACHE:
                _MODEL_CACHE[key] = DepressionClassifier.load(str(cand))
            return _MODEL_CACHE[key]
    raise FileNotFoundError(
        "No saved classical model found (looked for models/classical.joblib). "
        "Train one first: python scripts/train_classical.py --synthetic "
        "(or --features data/processed/features.csv).")


def predict_audio(wav_path: str, classifier: Optional[DepressionClassifier] = None,
                  model_path: Optional[str] = None) -> dict[str, Any]:
    """Module-level CONTRACT ``predict_audio(wav_path)``.

    With neither ``classifier`` nor ``model_path`` given, loads the default
    saved model at ``models/classical.joblib`` (project root) -- this is the
    single-argument form CONTRACT.md specifies and Agent 5's resolver calls.
    Raises FileNotFoundError/TypeError honestly when no usable model exists;
    it never invents a probability.
    """
    if classifier is None and model_path is not None:
        classifier = DepressionClassifier.load(model_path)
    if classifier is None:
        classifier = _load_default_classifier()
    return classifier.predict_audio(wav_path)
