"""Parallel seed-ensemble training, budget-curve evaluation and adoption gate.

Round-3 / Wave-1-C expert-trainer module (see ``analysis_v3/CONTRACT3.md`` and
``analysis_v2/short_clip_accuracy.md`` §5/§7).  CPU only, no fine-tuning:

* **Seed-ensemble trainer** -- cells ``(model, seed)`` with
  ``model in {logistic, svm, rf, histgb}`` trained in a *bounded*
  ``ProcessPoolExecutor`` (1..4 workers, default 3).  Every cell is
  participant-GroupKFold-safe: folds come from
  ``classical.make_participant_cv_splits`` and every fold is checked with
  ``classical.assert_no_group_leakage``.  Within a training fold the cell
  trains on a *participant* subsample (80% of participants per class, seeded
  per cell) with participant-balanced rows (median windows per participant)
  -- the bagged-resample diversity A2 §5.2 asks for, without ever
  putting a held-out participant in training.  Results are appended to a
  JSONL checkpoint keyed by ``(model, seed, features_hash, labels_hash,
  groups_hash, n_splits, subsample_frac)``; re-running skips done cells
  whose artifacts still exist (append-only, resume-safe).
* **Budget-curve evaluator** -- budgets ``1x5s / 1x10s / 3x10s / 10x10s /
  full`` via seeded window draws (default 20 draws, parallel over draws with
  the same bounded pool), participant-bootstrap CIs, per-gender slices when
  gender metadata is present (metadata is *never* a feature), the
  train-mean (mean-predictor) PHQ baseline R^2, per-tier uncertain bands,
  and a forced-label threshold taken from train-CV OOF only.
* **Per-tier calibrators** -- Platt (logistic on the logit) or isotonic
  per budget tier (A2 §5.3), always fitted with an explicit provenance
  label (``train_cv_oof`` / ``dev_oof`` / ``external``) recorded in every
  artifact.  The CLI's synthetic path fits them on *train-CV* OOF probs --
  explicitly **not** dev-OOF, because no separate dev split exists there;
  the official protocol path passes genuine dev-OOF probs with
  ``fitted_on="dev_oof"``.  Applied after mean-logit pooling, with the
  forced-label threshold fitted/applied in the same (calibrated) space.
* **Adoption gate** -- a deep/SSL head ships only if its dev AUC beats the
  classical dev AUC on identical splits; otherwise a classical-only decision
  record is written (``gate_decision.json`` schema in :func:`adoption_gate`).

Synthetic runs are labelled ``SYNTHETIC`` in every artifact this module
writes when the caller says so (``dataset_kind``); nothing here touches real
participant audio or downloads.
"""
from __future__ import annotations

import os

# Pin BLAS threads *before* numpy/sklearn load so pool workers cannot
# oversubscribe the (RAM-light) machine. Best-effort only.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import multiprocessing as _mp
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

try:  # pandas is core for table handling (classical has the same dependency)
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None  # type: ignore[assignment]

try:
    from .classical import (
        DepressionClassifier,
        assert_no_group_leakage,
        make_participant_cv_splits,
        resolve_feature_columns,
    )
except Exception:  # pragma: no cover - direct-module import fallback
    from src.models.classical import (  # type: ignore
        DepressionClassifier,
        assert_no_group_leakage,
        make_participant_cv_splits,
        resolve_feature_columns,
    )

DISCLAIMER = "Research screening only — not medical diagnosis."
MAX_WORKERS = 4  # hard bound (CONTRACT3 swarm discipline); default 3
_EPS = 1e-6

__all__ = [
    "BUDGETS", "BUDGET_BY_NAME", "BUDGET_ORDER", "UNCERTAIN_BANDS",
    "Budget", "BudgetCalibrator", "EnsembleResult", "PreparedTable",
    "SeedEnsemblePredictor",
    "adoption_gate", "apply_calibrators", "build_predictor_from_result",
    "choose_threshold", "compute_features_hash", "ensemble_manifest_dict",
    "evaluate_adoption_gate", "evaluate_budget_curve", "features_hash",
    "fit_budget_calibrator", "fit_calibrators_for_tiers",
    "load_checkpoint", "load_embedding_table", "mean_logit_pool",
    "normalize_model", "participant_probs_for_budget",
    "participant_probs_for_budget_detailed", "prepare_table",
    "save_calibrators", "train_seed_ensemble", "embedding_dev_auc",
    "embedding_dev_auc_and_fingerprint", "fit_threshold_calibrated",
    "participant_splits_fingerprint", "BOOKKEEPING_COLS",
]


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _clip_prob(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)


def _logit(p) -> np.ndarray:
    p = _clip_prob(p)
    return np.log(p / (1.0 - p))


def _sigmoid(x) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=float), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x))


def mean_logit_pool(probs):
    """Mean-logit pooling (A2 §5.4): pool probabilities on the logit scale.

    1-D input -> scalar float; 2-D input -> array pooled along axis 0
    (e.g. ``(n_cells, n_rows) -> (n_rows,)``).
    """
    arr = np.asarray(probs, dtype=float)
    if arr.ndim == 1:
        return float(_sigmoid(np.mean(_logit(arr))))  # type: ignore[return-value]
    return _sigmoid(np.mean(_logit(arr), axis=0))


def _pool_row_probs(row_probs: Sequence[float]) -> float:
    if len(row_probs) == 0:
        return 0.5
    return float(_sigmoid(np.mean(_logit(np.asarray(row_probs, dtype=float)))))


def _auc(y, p) -> Optional[float]:
    y = np.asarray(y)
    if len(np.unique(y)) != 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y, np.asarray(p, dtype=float)))
    except Exception:
        return None


def _binary_metrics(y, pred) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "sensitivity": float(sens), "specificity": float(spec),
            "balanced_accuracy": float(0.5 * (sens + spec)), "f1": float(f1),
            "precision": float(prec)}


PROB_PROVENANCES = ("train_cv_oof", "dev_oof", "external")
THRESHOLD_SPACES = ("raw", "calibrated")


def _check_provenance(value: Optional[str], *, arg: str = "probs_provenance") -> str:
    if value is None:
        raise ValueError(
            f"{arg} is required and must be one of {PROB_PROVENANCES} "
            "(provenance is recorded in every output; never silently assumed)")
    v = str(value).strip().lower()
    if v not in PROB_PROVENANCES:
        raise ValueError(f"{arg}={value!r} invalid; choose from {PROB_PROVENANCES}")
    return v


def _finite_or_none(value) -> Optional[float]:
    """Float only when finite; NaN/inf -> None (JSON-safe, gate-safe)."""
    if value is None:
        return None
    try:
        v = float(value)
    except Exception:
        return None
    import math as _math
    return v if _math.isfinite(v) else None


def choose_threshold(y, p) -> Optional[float]:
    """Threshold maximising F1 (tie: balanced accuracy, then closeness to 0.5).

    Returns ``None`` when no threshold can be derived (empty or single-class
    labels): callers must surface an explicit no-threshold/uncertain state,
    never a silent 0.5.  When a value is returned it was fitted on the
    supplied probabilities only -- callers must pass train-CV OOF probs
    (see ``evaluate_budget_curve`` provenance rules), never a dev/test
    optimum.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if len(y) == 0 or len(np.unique(y)) != 2:
        return None
    candidates = sorted(set([float(v) for v in np.unique(p)]) | {0.5})
    best_t, best_key = 0.5, None
    for t in candidates:
        m = _binary_metrics(y, (p >= t).astype(int))
        key = (m["f1"], m["balanced_accuracy"], -abs(t - 0.5))
        if best_key is None or key > best_key:
            best_key, best_t = key, float(t)
    return float(best_t)


def compute_features_hash(values, feature_names: Sequence[str]) -> str:
    """SHA-256 over feature names + float64 values (row order matters)."""
    h = hashlib.sha256()
    h.update("\0".join(str(c) for c in feature_names).encode("utf-8"))
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


features_hash = compute_features_hash


# ---------------------------------------------------------------------------
# Model-name normalisation (short CLI tokens -> classical canonical names)
# ---------------------------------------------------------------------------
_SHORT_TO_CANONICAL = {
    "logistic": "logistic_regression", "logistic_regression": "logistic_regression",
    "logreg": "logistic_regression", "lr": "logistic_regression",
    "svm": "svm", "svc": "svm", "svm_rbf": "svm",
    "rf": "random_forest", "random_forest": "random_forest",
    "histgb": "hist_gradient_boosting", "hist_gradient_boosting": "hist_gradient_boosting",
    "hgb": "hist_gradient_boosting", "gradient_boosting": "hist_gradient_boosting",
}
_CANONICAL_TO_SHORT = {
    "logistic_regression": "logistic", "svm": "svm",
    "random_forest": "rf", "hist_gradient_boosting": "histgb",
}


def normalize_model(token: str) -> tuple[str, str]:
    """Return ``(short_token, canonical_classical_model_type)``."""
    key = str(token).strip().lower().replace("-", "_")
    if key not in _SHORT_TO_CANONICAL:
        raise ValueError(f"Unknown model {token!r}; choose from "
                         f"{sorted(set(_CANONICAL_TO_SHORT.values()))}")
    canonical = _SHORT_TO_CANONICAL[key]
    return _CANONICAL_TO_SHORT[canonical], canonical


def _bounded_pool(workers: int) -> ProcessPoolExecutor:
    """Bounded pool; forkserver where available (no fork-after-threads)."""
    ctx = None
    try:
        if "forkserver" in _mp.get_all_start_methods():
            ctx = _mp.get_context("forkserver")
    except Exception:
        ctx = None
    return ProcessPoolExecutor(max_workers=int(workers), initializer=_init_worker,
                               mp_context=ctx)


def _check_workers(workers: int) -> int:
    w = int(workers)
    if w < 1:
        raise ValueError("workers must be >= 1")
    if w > MAX_WORKERS:
        raise ValueError(f"workers={w} exceeds the hard bound of {MAX_WORKERS} "
                         "(CONTRACT3 swarm discipline)")
    return w


# ---------------------------------------------------------------------------
# Budgets (A2 §5.3/§7.2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Budget:
    name: str
    n_windows: Optional[int]  # None => all rows ("full")
    window_sec: Optional[float]
    nominal_seconds: float
    uncertain_band: tuple[float, float]


BUDGETS: tuple[Budget, ...] = (
    Budget("1x5s", 1, 5.0, 5.0, (0.28, 0.72)),
    Budget("1x10s", 1, 10.0, 10.0, (0.32, 0.68)),
    Budget("3x10s", 3, 10.0, 30.0, (0.35, 0.65)),
    Budget("10x10s", 10, 10.0, 100.0, (0.35, 0.65)),
    Budget("full", None, None, float("inf"), (0.35, 0.65)),
)
BUDGET_ORDER = tuple(b.name for b in BUDGETS)
BUDGET_BY_NAME = {b.name: b for b in BUDGETS}
UNCERTAIN_BANDS = {b.name: [b.uncertain_band[0], b.uncertain_band[1]] for b in BUDGETS}


# ---------------------------------------------------------------------------
# Table preparation (metadata is never a feature; y recomputed from PHQ)
# ---------------------------------------------------------------------------
_GENDER_COLS = ("gender", "Gender", "sex", "Sex")
_SPLIT_COLS = ("split", "Split", "dataset_split")


def _norm_col(name: Any) -> str:
    """Case/space/hyphen-insensitive column key: ``PTSD_Score`` -> ``ptsd_score``."""
    import re as _re
    return _re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


_METADATA_EXACT = {
    "gender", "sex", "ptsd", "age", "split", "dataset_split", "channel",
    "quality", "quality_flag", "label_source", "source", "speaker",
    "speaker_role", "role", "turn_speaker", "participant", "participant_id",
    "participantid", "subject_id", "subjectid", "speaker_id", "pid", "id",
    "interview_id", "recording_id", "file_id", "filename", "file_name",
    "wav_path", "audio_path", "transcript_path", "index",
    "label", "target", "y", "depression_label", "depression_binary",
    "phq_binary", "phq8_binary", "phq_8_binary", "phq8_binary_label",
    "is_depressed", "depressed", "phq", "phq8", "phq_8", "phq_score",
    "phq8_score", "phq_8score", "phq8score", "depression_score",
}
_METADATA_PREFIXES = ("ptsd", "phq", "quality_flag", "label_source")

# W1-B window-table bookkeeping (normalized matching, see _norm_col).  These
# columns ride along in raw features.csv but are never acoustic features;
# including them caused a 125-vs-119 train/serve skew (controller-verified F1).
BOOKKEEPING_COLS = {
    "window_id", "window_kind", "start_sec", "end_sec", "orig_start_sec",
    "participant_weight", "synthetic", "participant_only_proven",
    "run_config", "backend", "split", "channel", "quality_flag",
    "label_source",
}
_BOOKKEEPING_NORMS = {_norm_col(c) for c in BOOKKEEPING_COLS}


def _is_bookkeeping_col(name: Any) -> bool:
    return _norm_col(name) in _BOOKKEEPING_NORMS


def _is_metadata_col(name: Any) -> bool:
    """True for any gender/sex/ptsd*/demographic/bookkeeping column variant."""
    n = _norm_col(name)
    if n in _METADATA_EXACT or n in _BOOKKEEPING_NORMS:
        return True
    return any(n.startswith(p) for p in _METADATA_PREFIXES)


def _canonical_feature_names() -> list[str]:
    """Canonical 119 FEATURE_NAMES (lazy import; [] if features unavailable)."""
    try:
        from ..features.audio_features import FEATURE_NAMES
        return list(FEATURE_NAMES)
    except Exception:
        try:
            from src.features.audio_features import FEATURE_NAMES
            return list(FEATURE_NAMES)
        except Exception:
            return []


def _canonical_split(value: Any) -> str:
    n = _norm_col(value)
    return {"training": "train", "development": "dev", "validation": "dev",
            "val": "dev"}.get(n, n)


def _find_col(columns, norms: set[str]) -> Optional[str]:
    for c in columns:
        if _norm_col(c) in norms:
            return str(c)
    return None


@dataclass
class PreparedTable:
    X: Any  # pandas DataFrame, feature columns only, reset index
    y_binary: Optional[np.ndarray]
    phq: Optional[np.ndarray]
    groups: np.ndarray  # participant id per row
    feature_cols: list[str]
    participant_col: Optional[str]
    gender: Optional[np.ndarray]  # per-row metadata (never a feature)
    split: Optional[np.ndarray]
    features_hash: str
    dataset_kind: str = "unknown"
    dropped_metadata_cols: list[str] = field(default_factory=list)
    canonical_features_applied: bool = False
    feature_selection_branch: str = "resolver_fallback"
    split_counts_before_filter: dict[str, int] = field(default_factory=dict)
    n_rows_dropped_by_split: int = 0
    split_col: Optional[str] = None
    split_filter_applied: Optional[str] = None

    @property
    def n_rows(self) -> int:
        return int(len(self.X))

    @property
    def n_participants(self) -> int:
        return int(len(np.unique(self.groups)))

    def participant_index(self):
        """(participant_ids_in_appearance_order, [row_idx per participant], codes)."""
        order: list[Any] = []
        pos: dict[Any, int] = {}
        codes = np.empty(len(self.groups), dtype=int)
        for i, g in enumerate(self.groups.tolist()):
            if g not in pos:
                pos[g] = len(order)
                order.append(g)
            codes[i] = pos[g]
        indices = [np.where(codes == j)[0] for j in range(len(order))]
        return order, indices, codes

    def _per_participant(self, per_row) -> Optional[np.ndarray]:
        if per_row is None:
            return None
        per_row = np.asarray(per_row)
        _, indices, _ = self.participant_index()
        return np.array([per_row[idx[0]] for idx in indices])

    def participant_y(self) -> Optional[np.ndarray]:
        return self._per_participant(self.y_binary)

    def participant_phq(self) -> Optional[np.ndarray]:
        return self._per_participant(self.phq)

    def participant_gender(self) -> Optional[np.ndarray]:
        if self.gender is None:
            return None
        return self._per_participant(self.gender)


def prepare_table(df, dataset_kind: str = "unknown",
                  split_filter: Optional[str] = "train") -> PreparedTable:
    """Resolve columns and split metadata; never let metadata become features.

    Rules (Round-3 fix):

    * A participant column is **required** (case-insensitive detection of
      participant/subject/speaker/pid variants); missing -> ``ValueError``
      (no silent row-index GroupKFold fallback).
    * Metadata/bookkeeping blocklist is case-insensitive and normalized
      (gender/sex/ptsd*/age/labels/split/channel/quality/... and W1-B
      bookkeeping such as ``start_sec``/``participant_weight`` variants
      like ``GENDER`` or ``PTSD_Score`` are dropped from X, on top of
      ``classical`` resolution).  ``dropped_metadata_cols`` honestly records
      **every** column not selected as a feature (participant/label/PHQ,
      gender, split, bookkeeping, bait, extra numeric, non-canonical).
    * Feature selection has two branches: (1) **canonical** -- if all 119
      ``FEATURE_NAMES`` are present, X is exactly those 119 in canonical
      order regardless of extra numeric columns (this is the raw
      W1-B ``features.csv`` path; extra bookkeeping must never enter X,
      eliminating the 125-vs-119 train/serve skew); (2) **resolver
      fallback** -- if the canonical set is incomplete (e.g. the 25-col
      ``classical.make_synthetic_features`` schema), X is the classical
      resolver's numeric features minus the metadata/bookkeeping blocklist.
    * ``y`` recomputed as ``PHQ >= 10`` when a PHQ column exists; unlabelled
      rows dropped.
    * If a split column is present, only ``split_filter`` rows are kept by
      default (``"train"`` -- dev/test rows never enter a fit; counts in
      ``split_counts_before_filter`` / ``n_rows_dropped_by_split``).  Pass
      ``split_filter="dev"``/``"test"`` to prepare an evaluation table, or
      ``None`` to keep all rows explicitly.
    * If a speaker/channel column is present, rows must be participant-only:
      any Ellie/interviewer/other-speaker value (or an unrecognized value)
      raises ``ValueError`` -- a training table must never contain Ellie.
    """
    if pd is None:
        raise ImportError("pandas is required for prepare_table")
    cols = resolve_feature_columns(df)
    work = df.copy()

    # --- speaker / Ellie guard (before any filtering) ------------------------
    speaker_col = _find_col(list(work.columns),
                            {"speaker", "speaker_role", "role", "turn_speaker", "channel"})
    if speaker_col is not None:
        _PARTICIPANT_TOKENS = {"participant", "p", "subject", "patient", "participant_only"}
        _OTHER_TOKENS = {"ellie", "interviewer", "researcher", "agent", "system", "e", "other"}
        vals = work[speaker_col].astype(str).str.strip().str.lower()
        n_other = int(vals.isin(_OTHER_TOKENS).sum())
        n_unknown = int((~vals.isin(_PARTICIPANT_TOKENS | _OTHER_TOKENS)).sum())
        if n_other or n_unknown:
            raise ValueError(
                f"speaker column {speaker_col!r} is not participant-only "
                f"({n_other} Ellie/non-participant rows, {n_unknown} unrecognized "
                "values); prepare_table requires participant-only rows -- "
                "filter Ellie turns before calling")

    # --- split filter (default: train only) ----------------------------------
    split_col = _find_col(list(work.columns), {"split", "dataset_split"})
    split_counts: dict[str, int] = {}
    n_dropped_split = 0
    applied_filter: Optional[str] = None
    if split_col is not None:
        canon = work[split_col].map(_canonical_split)
        split_counts = {str(k): int(v) for k, v in canon.value_counts().to_dict().items()}
        if split_filter is not None:
            want = _canonical_split(split_filter)
            applied_filter = want
            keep = (canon == want).to_numpy()
            n_dropped_split = int((~keep).sum())
            work = work.loc[keep].reset_index(drop=True)
            if len(work) == 0:
                raise ValueError(f"split_filter={split_filter!r} kept 0 rows "
                                 f"(counts before filter: {split_counts})")

    # label mask: drop unlabelled rows
    if cols["phq_col"]:
        mask = work[cols["phq_col"]].notna().to_numpy()
    elif cols["binary_col"]:
        mask = work[cols["binary_col"]].notna().to_numpy()
    else:
        mask = np.ones(len(work), dtype=bool)
    if not mask.all():
        work = work.loc[mask].reset_index(drop=True)

    if cols["phq_col"]:
        phq = work[cols["phq_col"]].to_numpy(dtype=float)
        y_binary = (phq >= 10.0).astype(int)
    elif cols["binary_col"]:
        from .classical import encode_binary_labels
        phq = None
        y_binary = encode_binary_labels(work[cols["binary_col"]].to_numpy())
    else:
        phq, y_binary = None, None

    # participant column: required (own case-insensitive detection first)
    participant_col = _find_col(
        list(work.columns),
        {"participant_id", "participantid", "participant", "subject_id",
         "subjectid", "speaker_id", "pid", "id"}) or cols["participant_col"]
    if participant_col is None:
        raise ValueError(
            "no participant column found (looked for participant/subject/"
            "speaker/pid variants case-insensitively); refusing row-index "
            "fallback -- add a Participant_ID column")
    groups = work[participant_col].to_numpy()

    # --- feature selection: canonical-119 branch vs resolver fallback -------
    canonical = _canonical_feature_names()
    work_colset = set(str(c) for c in work.columns)
    if canonical and all(name in work_colset for name in canonical):
        feature_cols = list(canonical)
        canonical_applied = True
        branch = "canonical_119"
    else:
        feature_cols = [c for c in cols["feature_cols"]
                        if c != participant_col and not _is_metadata_col(c)]
        canonical_applied = False
        branch = "resolver_fallback"
        for c in feature_cols:
            assert not _is_metadata_col(c), f"metadata column {c!r} leaked into features"
    # Honest record: EVERY original column not selected as a feature.
    _feat_set = set(str(c) for c in feature_cols)
    dropped_meta = [str(c) for c in df.columns if str(c) not in _feat_set]

    gender_col = _find_col(list(work.columns), {"gender", "sex"})
    X = work[feature_cols].copy().reset_index(drop=True)
    fhash = compute_features_hash(X.to_numpy(dtype=float), feature_cols)
    return PreparedTable(
        X=X, y_binary=y_binary, phq=phq, groups=np.asarray(groups),
        feature_cols=feature_cols, participant_col=participant_col,
        gender=(work[gender_col].astype(str).to_numpy() if gender_col else None),
        split=(work[split_col].astype(str).to_numpy() if split_col else None),
        dropped_metadata_cols=dropped_meta,
        canonical_features_applied=canonical_applied,
        feature_selection_branch=branch,
        split_counts_before_filter=split_counts,
        n_rows_dropped_by_split=n_dropped_split,
        split_col=split_col, split_filter_applied=applied_filter,
        features_hash=fhash, dataset_kind=str(dataset_kind),
    )


def _ensure_prepared(data, dataset_kind: str) -> PreparedTable:
    if isinstance(data, PreparedTable):
        return data
    return prepare_table(data, dataset_kind=dataset_kind)


# ---------------------------------------------------------------------------
# Checkpoint (append-only JSONL).  Key components: (model, seed,
# features_hash, labels_hash, groups_hash, n_splits, subsample_frac) --
# changing labels/groups/fold structure invalidates a cached cell.
# ---------------------------------------------------------------------------
def _labels_hash(y, phq) -> str:
    h = hashlib.sha256()
    for arr in (y, phq):
        if arr is None:
            h.update(b"none;")
        else:
            a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def _groups_hash(groups) -> str:
    h = hashlib.sha256()
    h.update("\0".join(str(g) for g in np.asarray(groups).tolist()).encode("utf-8"))
    return h.hexdigest()


def _cell_key(model_short: str, seed: int, fhash: str,
              labels_hash: str = "", groups_hash: str = "",
              n_splits: int = 0, subsample_frac: float = 0.0) -> tuple:
    return (str(model_short), int(seed), str(fhash), str(labels_hash),
            str(groups_hash), int(n_splits), float(subsample_frac))


def _cell_key_from_record(rec: Mapping[str, Any]) -> tuple:
    return _cell_key(rec.get("model", ""), rec.get("seed", 0),
                     rec.get("features_hash", ""), rec.get("labels_hash", ""),
                     rec.get("groups_hash", ""), rec.get("n_splits", 0),
                     rec.get("subsample_frac", 0.0))


def load_checkpoint(path) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Load done-cell records; the last line per key wins (append-only log)."""
    done: dict[tuple[str, int, str], dict[str, Any]] = {}
    p = Path(path)
    if not p.exists():
        return done
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue  # tolerate a torn final line from an interrupted run
        if rec.get("status") != "done":
            continue
        key = _cell_key_from_record(rec)
        done[key] = rec
    return done


def _append_checkpoint(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(record)
    rec["key"] = list(_cell_key_from_record(rec))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ---------------------------------------------------------------------------
# Participant subsampling inside a training fold (seed diversity, A2 §5.2)
# ---------------------------------------------------------------------------
def _subsample_participant_rows(row_idx, groups, y, seed: int, frac: float = 0.8) -> np.ndarray:
    row_idx = np.asarray(row_idx)
    groups = np.asarray(groups)
    uniq = list(dict.fromkeys(groups[row_idx].tolist()))
    if len(uniq) < 10 or frac >= 1.0:
        return row_idx
    label_of = {}
    for g in uniq:
        rows_g = row_idx[groups[row_idx] == g]
        label_of[g] = int(y[rows_g[0]]) if y is not None else 0
    rng = np.random.default_rng(int(seed))
    keep: list[Any] = []
    for cls in sorted(set(label_of.values())):
        members = [g for g in uniq if label_of[g] == cls]
        rng.shuffle(members)
        n_keep = max(1, int(round(frac * len(members))))
        keep.extend(members[:n_keep])
    keep_set = set(keep)
    return row_idx[np.array([groups[i] in keep_set for i in row_idx])]


def _participant_pool(row_probs, groups, y_part_source) -> tuple[list[Any], np.ndarray, np.ndarray]:
    """Pool per-row probs to per-participant (appearance order) + labels."""
    order: list[Any] = []
    pos: dict[Any, int] = {}
    codes = np.empty(len(groups), dtype=int)
    for i, g in enumerate(np.asarray(groups).tolist()):
        if g not in pos:
            pos[g] = len(order)
            order.append(g)
        codes[i] = pos[g]
    pooled = np.array([
        _pool_row_probs(np.asarray(row_probs)[codes == j]) for j in range(len(order))
    ])
    labels = np.array([np.asarray(y_part_source)[codes == j][0] for j in range(len(order))])
    return order, pooled, labels


# ---------------------------------------------------------------------------
# Cell worker (top-level => picklable for ProcessPool)
# ---------------------------------------------------------------------------
def _init_worker() -> None:
    """Force single-threaded BLAS/OpenMP in pool workers (not setdefault)."""
    warnings.filterwarnings("ignore")
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    try:
        from threadpoolctl import threadpool_limits
        _limiter = threadpool_limits(limits=1, user_api="blas,openmp")
        _limiter.__enter__()
        globals()["_WORKER_THREAD_LIMITER"] = _limiter
    except Exception:
        pass


class _PinnedDepressionClassifier(DepressionClassifier):
    """DepressionClassifier with estimator ``n_jobs=1`` forced at build time.

    Top-level (picklable) subclass: ``classical`` builds its pipeline
    inside ``fit`` (RF/XGB/LGBM estimators there use ``n_jobs=-1``), so the
    pin must happen in ``_make_pipeline`` -- a closure wrapper would make
    the fitted model unpicklable.  Saved artifacts load through
    ``DepressionClassifier.load`` (subclass isinstance passes).
    """

    def _make_pipeline(self, kind, y_binary=None):
        pipe = super()._make_pipeline(kind, y_binary)
        try:
            model = pipe.named_steps.get("model")
            if model is not None and "n_jobs" in model.get_params():
                model.set_params(n_jobs=1)
        except Exception:
            pass
        return pipe


def _fitted_estimator_n_jobs(clf) -> Optional[int]:
    for pipe in (getattr(clf, "_clf_pipeline", None), getattr(clf, "_reg_pipeline", None)):
        if pipe is not None:
            try:
                model = pipe.named_steps.get("model")
                if model is not None and hasattr(model, "n_jobs"):
                    return int(model.n_jobs)
            except Exception:
                continue
    return None


def _participant_balance_rows(row_idx, groups, seed: int) -> np.ndarray:
    """Equalize rows-per-participant (median count) for a training fit.

    Participant-balanced weighting (A2 §5.1) realized at row level:
    participants above the median count are subsampled, below are
    bootstrapped up, so no verbose participant dominates a cell fit.
    Participant *sets* are unchanged (leakage-safe within a train fold).
    """
    row_idx = np.asarray(row_idx)
    groups = np.asarray(groups)
    uniq = list(dict.fromkeys(groups[row_idx].tolist()))
    if len(uniq) < 3:
        return row_idx
    by_group = {g: row_idx[groups[row_idx] == g] for g in uniq}
    target = int(max(1, round(float(np.median([len(v) for v in by_group.values()])))))
    rng = np.random.default_rng(int(seed))
    out = []
    for g in uniq:
        rows_g = by_group[g]
        if len(rows_g) > target:
            chosen = rng.choice(rows_g, size=target, replace=False)
        elif len(rows_g) < target:
            chosen = rng.choice(rows_g, size=target, replace=True)
        else:
            chosen = rows_g
        out.append(np.asarray(chosen))
    return np.concatenate(out) if out else row_idx


def _train_cell(task: dict) -> dict[str, Any]:
    """Train one ``(model, seed)`` cell: participant-CV OOF + final fit."""
    t0 = time.perf_counter()
    _init_worker()
    if pd is None:
        raise ImportError("pandas is required")
    model_short, canonical = task["model"], task["model_type"]
    seed = int(task["seed"])
    X = pd.DataFrame(np.asarray(task["X"], dtype=float), columns=task["feature_names"])
    y = np.asarray(task["y"]).astype(int) if task["y"] is not None else None
    phq = np.asarray(task["phq"], dtype=float) if task["phq"] is not None else None
    groups = np.asarray(task["groups"])
    n = len(X)
    task_kind = "both" if phq is not None else "classification"

    oof_prob = np.full(n, np.nan)
    oof_phq = np.full(n, np.nan) if phq is not None else None
    splits = list(make_participant_cv_splits(
        X, y, groups, task["n_splits"], shuffle=True, random_state=seed))
    fold_metrics = []
    for fold_i, (tr, te) in enumerate(splits):
        assert_no_group_leakage(tr, te, groups)
        tr_sub = _subsample_participant_rows(tr, groups, y, seed * 1000 + fold_i,
                                             frac=float(task.get("subsample_frac", 0.8)))
        tr_sub = _participant_balance_rows(tr_sub, groups, seed * 7919 + fold_i)
        X_te = X.iloc[te]
        if y is not None and len(np.unique(y[tr_sub])) == 1:
            oof_prob[te] = float(y[tr_sub][0])
        else:
            clf = _PinnedDepressionClassifier(
                model_type=canonical, task=task_kind, random_state=seed)
            clf.fit(X.iloc[tr_sub],
                    y_binary=y[tr_sub] if y is not None else None,
                    phq_scores=phq[tr_sub] if phq is not None else None)
            oof_prob[te] = clf.predict_proba_positive(X_te)
            if phq is not None and oof_phq is not None and clf._reg_pipeline is not None:
                oof_phq[te] = clf.predict_phq8(X_te)
        fm: dict[str, Any] = {"fold": fold_i, "n_train_rows": int(len(tr_sub)),
                              "n_test_rows": int(len(te))}
        if y is not None:
            fm["n_test_participants"] = int(len(np.unique(groups[te])))
            fm["roc_auc_rows"] = _auc(y[te], oof_prob[te])
        fold_metrics.append(fm)

    # Fill any (should-not-happen) gaps with the class prior.
    prior = float(np.mean(y)) if y is not None else 0.5
    oof_prob = np.where(np.isnan(oof_prob), prior, oof_prob)
    if oof_phq is not None:
        fill = float(np.nanmean(phq)) if phq is not None else 0.0
        oof_phq = np.where(np.isnan(oof_phq), fill, oof_phq)

    # Participant-aggregated OOF metrics + train-CV-only threshold (raw space).
    part_auc = part_bacc = part_f1 = None
    threshold: Optional[float] = None
    if y is not None:
        _, p_part, y_part = _participant_pool(oof_prob, groups, y)
        threshold = choose_threshold(y_part, p_part)
        if threshold is not None:
            m = _binary_metrics(y_part, (p_part >= threshold).astype(int))
            part_auc, part_bacc, part_f1 = _auc(y_part, p_part), m["balanced_accuracy"], m["f1"]

    # Final fit on a seeded participant subsample of ALL rows (bagging),
    # participant-balanced to equal rows per participant.
    all_idx = np.arange(n)
    final_idx = _subsample_participant_rows(all_idx, groups, y, seed + 10000,
                                            frac=float(task.get("subsample_frac", 0.8)))
    final_idx = _participant_balance_rows(final_idx, groups, seed + 55555)
    final = _PinnedDepressionClassifier(
        model_type=canonical, task=task_kind, random_state=seed)
    if y is not None and len(np.unique(y[final_idx])) == 1:
        final.fit(X, y_binary=y, phq_scores=phq)  # constant-predictor fallback path
    else:
        final.fit(X.iloc[final_idx],
                  y_binary=y[final_idx] if y is not None else None,
                  phq_scores=phq[final_idx] if phq is not None else None)
    final.trained_on = str(task.get("dataset_kind", "unknown"))
    model_path = Path(task["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(str(model_path))
    oof_path = Path(task["oof_path"])
    np.savez_compressed(
        str(oof_path), prob=np.asarray(oof_prob, dtype=float),
        phq_pred=(np.empty(0) if oof_phq is None else np.asarray(oof_phq, dtype=float)),
        participant_ids=np.array([str(g) for g in groups]),
    )

    wall = time.perf_counter() - t0
    return {
        "model": model_short, "model_type": canonical, "seed": seed,
        "features_hash": task["features_hash"], "status": "done",
        "labels_hash": task.get("labels_hash", ""), "groups_hash": task.get("groups_hash", ""),
        "n_splits": int(task.get("n_splits", 0)),
        "subsample_frac": float(task.get("subsample_frac", 0.8)),
        "artifact": str(model_path), "oof_artifact": str(oof_path),
        "estimator_n_jobs": _fitted_estimator_n_jobs(final),
        "threshold": (None if threshold is None else float(threshold)),
        "threshold_available": threshold is not None,
        "threshold_space": "raw",
        "threshold_source": ("train-CV OOF participant-aggregated (raw space)"
                             if threshold is not None else
                             "unavailable: degenerate OOF (no forced label)"),
        "metrics": {
            "oof_participant_roc_auc": part_auc,
            "oof_participant_balanced_accuracy_at_threshold": part_bacc,
            "oof_participant_f1_at_threshold": part_f1,
            "oof_row_roc_auc": _auc(y, oof_prob) if y is not None else None,
            "n_folds": len(fold_metrics), "folds": fold_metrics,
            "n_rows_final_fit": int(len(final_idx)),
        },
        "n_rows": int(n), "n_participants": int(len(np.unique(groups))),
        "wall_time_s": float(wall),
        "dataset_kind": str(task.get("dataset_kind", "unknown")),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Seed-ensemble trainer
# ---------------------------------------------------------------------------
@dataclass
class EnsembleResult:
    prepared: PreparedTable
    records: list[dict[str, Any]]          # one per cell, requested order
    oof_probs: list[Optional[np.ndarray]]  # aligned with records (or None)
    oof_phq_preds: list[Optional[np.ndarray]]
    trained_count: int
    resumed_count: int
    failed: list[dict[str, Any]]
    wall_time_s: float
    # Sum of wall times of cells trained in THIS run only (fresh cells);
    # resumed historic cell times are reported separately, never in speedup.
    sequential_cell_time_s: float
    checkpoint_path: str
    threshold: Optional[float] = None
    threshold_source: str = "unavailable (no OOF)"
    threshold_space: str = "raw"
    resumed_cell_time_s: float = 0.0

    @property
    def threshold_available(self) -> bool:
        return self.threshold is not None

    @property
    def speedup(self) -> Optional[float]:
        if self.trained_count == 0 or self.wall_time_s <= 0:
            return None
        return float(self.sequential_cell_time_s / self.wall_time_s)

    def ensemble_oof(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Mean-logit row probs (and mean PHQ preds) across cells with OOF."""
        probs = [p for p in self.oof_probs if p is not None]
        if not probs:
            return None, None
        row_prob = _sigmoid(np.mean(_logit(np.stack(probs)), axis=0))
        phqs = [p for p in self.oof_phq_preds if p is not None and len(p) == len(row_prob)]
        row_phq = np.mean(np.stack(phqs), axis=0) if phqs else None
        return row_prob, row_phq

    def cell_models(self) -> list[Any]:
        return [DepressionClassifier.load(r["artifact"]) for r in self.records
                if Path(r["artifact"]).exists()]


def _load_oof(sidecar: Path) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if not sidecar.exists():
        return None, None
    z = np.load(str(sidecar), allow_pickle=False)
    prob = np.asarray(z["prob"], dtype=float)
    phq_raw = np.asarray(z["phq_pred"], dtype=float) if "phq_pred" in z else np.empty(0)
    return prob, (phq_raw if phq_raw.size else None)


def train_seed_ensemble(data, *, out_dir, models: Sequence[str] = ("logistic",),
                        seeds: Sequence[int] = (42, 43, 44, 45, 46), workers: int = 3,
                        n_splits: int = 5, dataset_kind: str = "unknown",
                        checkpoint_name: str = "checkpoint.jsonl",
                        subsample_frac: float = 0.8, sequential: bool = False,
                        ) -> EnsembleResult:
    """Train ``(model, seed)`` cells in a bounded pool; resume-safe.

    ``data`` is a DataFrame or a :class:`PreparedTable`.  Models use the
    short tokens ``logistic/svm/rf/histgb`` (canonical names accepted too).
    Checkpoint lines are appended as each cell finishes; a second run with
    the same expanded keys (model, seed, features/labels/groups hashes,
    n_splits, subsample_frac) and intact artifacts trains nothing
    (``resumed_count == n_cells``).  Fewer than 5 seeds emits a loud
    ``UserWarning`` (A2 §5.2: >=5-seed ensembles).
    """
    workers = _check_workers(workers)
    if len(list(seeds)) < 5:
        warnings.warn(f"seed ensemble has only {len(list(seeds))} seed(s); "
                      "A2/§5.2 recommends >=5 seeds to counter collapse",
                      UserWarning, stacklevel=2)
    prepared = _ensure_prepared(data, dataset_kind)
    if prepared.y_binary is None and prepared.phq is None:
        raise ValueError("train_seed_ensemble needs a binary label or PHQ scores")
    out = Path(out_dir)
    models_dir = out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out / checkpoint_name
    done = load_checkpoint(checkpoint)

    combos: list[tuple[str, str]] = []
    for tok in models:
        combos.append(normalize_model(tok))
    seed_list = [int(s) for s in seeds]
    if not combos or not seed_list:
        raise ValueError("need at least one model and one seed")

    X_values = prepared.X.to_numpy(dtype=float)
    labels_hash = _labels_hash(prepared.y_binary, prepared.phq)
    groups_hash = _groups_hash(prepared.groups)
    pending: list[dict[str, Any]] = []
    records_by_key: dict[tuple, dict[str, Any]] = {}
    resumed = 0
    for short, canonical in combos:
        for seed in seed_list:
            key = _cell_key(short, seed, prepared.features_hash, labels_hash,
                            groups_hash, int(n_splits), float(subsample_frac))
            stem = f"{short}_seed{seed}_{prepared.features_hash[:8]}"
            model_path = models_dir / f"{stem}.joblib"
            oof_path = models_dir / f"{stem}.oof.npz"
            rec = done.get(key)
            if (rec is not None and Path(rec.get("artifact", "")).exists()
                    and Path(rec.get("oof_artifact", "")).exists()):
                records_by_key[key] = rec
                resumed += 1
                continue
            pending.append({
                "model": short, "model_type": canonical, "seed": seed,
                "X": X_values, "feature_names": list(prepared.feature_cols),
                "y": prepared.y_binary, "phq": prepared.phq,
                "groups": prepared.groups, "n_splits": int(n_splits),
                "labels_hash": labels_hash, "groups_hash": groups_hash,
                "features_hash": prepared.features_hash,
                "model_path": str(model_path), "oof_path": str(oof_path),
                "dataset_kind": dataset_kind, "subsample_frac": float(subsample_frac),
            })

    trained = 0
    failed: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    new_records: list[dict[str, Any]] = []

    def _consume(rec: dict[str, Any]) -> None:
        nonlocal trained
        _append_checkpoint(checkpoint, rec)
        new_records.append(rec)
        trained += 1

    if pending:
        use_pool = workers > 1 and not sequential and len(pending) > 1
        if use_pool:
            with _bounded_pool(workers) as ex:
                futs = {ex.submit(_train_cell, task): task for task in pending}
                for fut in as_completed(futs):
                    task = futs[fut]
                    try:
                        _consume(fut.result())
                    except Exception as exc:  # cell failure: record, keep others
                        failed.append({"model": task["model"], "seed": task["seed"],
                                       "error": f"{type(exc).__name__}: {exc}"})
        else:
            for task in pending:
                try:
                    _consume(_train_cell(task))
                except Exception as exc:
                    failed.append({"model": task["model"], "seed": task["seed"],
                                   "error": f"{type(exc).__name__}: {exc}"})
    wall = time.perf_counter() - t0
    for rec in new_records:
        records_by_key[_cell_key_from_record(rec)] = rec

    ordered_records: list[dict[str, Any]] = []
    oof_probs: list[Optional[np.ndarray]] = []
    oof_phqs: list[Optional[np.ndarray]] = []
    resumed_time = 0.0
    # resumed records are those not trained this run
    fresh_keys = {_cell_key_from_record(r) for r in new_records}
    for short, _canonical in combos:
        for seed in seed_list:
            rec = records_by_key.get(_cell_key(
                short, seed, prepared.features_hash, labels_hash, groups_hash,
                int(n_splits), float(subsample_frac)))
            if rec is None:
                continue
            ordered_records.append(rec)
            if _cell_key_from_record(rec) not in fresh_keys:
                resumed_time += float(rec.get("wall_time_s", 0.0))
            prob, phq_pred = _load_oof(Path(rec["oof_artifact"]))
            oof_probs.append(prob)
            oof_phqs.append(phq_pred)

    # Fresh-cell sequential time ONLY (this run's cells); speedup excludes
    # resumed historic times.
    sequential_time = float(sum(float(r.get("wall_time_s", 0.0)) for r in new_records))

    result = EnsembleResult(
        prepared=prepared, records=ordered_records, oof_probs=oof_probs,
        oof_phq_preds=oof_phqs, trained_count=trained, resumed_count=resumed,
        failed=failed, wall_time_s=float(wall),
        sequential_cell_time_s=sequential_time, checkpoint_path=str(checkpoint),
        resumed_cell_time_s=float(resumed_time),
    )
    # Frozen threshold from train-CV OOF at full budget (participant pooled, raw space).
    row_prob, _ = result.ensemble_oof()
    if row_prob is not None and prepared.y_binary is not None:
        _, p_part, y_part = _participant_pool(row_prob, prepared.groups, prepared.y_binary)
        result.threshold = choose_threshold(y_part, p_part)
        result.threshold_space = "raw"
        result.threshold_source = (
            "train-CV OOF participant-aggregated (full budget, seed-ensemble cells, raw space)"
            if result.threshold is not None else
            "unavailable: degenerate train-CV OOF (no forced label; uncertain only)")
    return result


# ---------------------------------------------------------------------------
# Per-tier calibrators (fitted on caller-labelled OOF probs at that exact
# budget, A2 §5.3; provenance is mandatory and recorded -- see Critical-1 fix)
# ---------------------------------------------------------------------------
@dataclass
class BudgetCalibrator:
    tier: str
    method_requested: str
    method_used: str  # platt | isotonic | identity_fallback
    band: tuple[float, float]
    calibrator: Any = None  # fitted sklearn object (picklable)
    n_fit: int = 0
    fitted_on: str = "train_cv_oof"  # train_cv_oof | dev_oof | external

    def predict(self, p) -> np.ndarray:
        orig = np.asarray(p, dtype=float)
        arr = np.clip(orig, _EPS, 1.0 - _EPS).reshape(-1)
        if self.calibrator is None:
            return arr.reshape(orig.shape)
        if self.method_used == "isotonic":
            out = np.asarray(self.calibrator.predict(arr), dtype=float)
            return np.clip(out, 0.0, 1.0).reshape(orig.shape)
        # platt: logistic regression on logit(p)
        feats = _logit(arr).reshape(-1, 1)
        proba = self.calibrator.predict_proba(feats)
        classes = list(getattr(self.calibrator, "classes_", [0, 1]))
        out = proba[:, classes.index(1)] if 1 in classes else np.zeros(len(arr))
        return np.clip(np.asarray(out, dtype=float), 0.0, 1.0).reshape(orig.shape)

    def to_dict(self) -> dict[str, Any]:
        out = {"tier": self.tier, "method_requested": self.method_requested,
               "method_used": self.method_used, "uncertain_band": list(self.band),
               "n_fit": int(self.n_fit), "fitted_on": self.fitted_on,
               "output_space": "calibrated"}
        if self.fitted_on == "train_cv_oof":
            out["warning"] = ("fitted on TRAIN-CV OOF probs -- NOT dev-OOF; "
                              "metrics on the same OOF are optimistic w.r.t. calibration")
        return out


def fit_budget_calibrator(y, p, tier: str, method: str = "platt",
                          fitted_on: str = "train_cv_oof") -> BudgetCalibrator:
    """Fit one tier's calibrator on OOF participant probs ``p``/labels ``y``.

    ``fitted_on`` provenance is mandatory-labelled: ``train_cv_oof`` (CLI
    synthetic path), ``dev_oof`` (official protocol: genuine dev probs from
    train-fitted models), or ``external``.  Never relabel train-CV fits as
    dev-OOF.
    """
    fitted_on = _check_provenance(fitted_on, arg="fitted_on")
    budget = BUDGET_BY_NAME.get(tier)
    band = budget.uncertain_band if budget else (0.35, 0.65)
    y_arr = np.asarray(y).astype(int)
    p_arr = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    fallback = BudgetCalibrator(tier=tier, method_requested=str(method),
                                method_used="identity_fallback", band=band,
                                calibrator=None, n_fit=int(len(y_arr)),
                                fitted_on=fitted_on)
    if len(y_arr) < 10 or len(np.unique(y_arr)) != 2 or len(np.unique(p_arr)) < 2:
        return fallback
    m = str(method).strip().lower()
    try:
        if m == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            cal.fit(p_arr, y_arr)
            return BudgetCalibrator(tier, method, "isotonic", band, cal,
                                    int(len(y_arr)), fitted_on)
        if m == "platt":
            from sklearn.linear_model import LogisticRegression
            cal = LogisticRegression(max_iter=1000, C=1.0)
            cal.fit(_logit(p_arr).reshape(-1, 1), y_arr)
            return BudgetCalibrator(tier, method, "platt", band, cal,
                                    int(len(y_arr)), fitted_on)
        raise ValueError(f"unknown calibrator method {method!r} (use platt|isotonic)")
    except Exception:
        return fallback


def fit_calibrators_for_tiers(tier_participant_probs: Mapping[str, tuple[Any, Any]],
                              method: str = "platt",
                              fitted_on: str = "train_cv_oof") -> dict[str, BudgetCalibrator]:
    """``{tier: (y_participant, p_participant_oof)}`` -> ``{tier: calibrator}``."""
    fitted_on = _check_provenance(fitted_on, arg="fitted_on")
    return {tier: fit_budget_calibrator(y, p, tier, method=method, fitted_on=fitted_on)
            for tier, (y, p) in tier_participant_probs.items()}


def save_calibrators(calibrators: Mapping[str, BudgetCalibrator], path) -> str:
    import joblib
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(calibrators), str(p))
    return str(p)


def apply_calibrators(calibrators: Optional[Mapping[str, BudgetCalibrator]], tier: str, p):
    if not calibrators or tier not in calibrators:
        return np.asarray(p, dtype=float)
    return calibrators[tier].predict(p)


# ---------------------------------------------------------------------------
# Predict aggregation (mean-logit pooling + per-tier calibration)
# ---------------------------------------------------------------------------
@dataclass
class SeedEnsemblePredictor:
    """Serving-side aggregator for Wave-2 (warm, in-memory models).

    ``predict_participant`` pools window probabilities by mean logit across
    cells and windows, applies the tier calibrator, then labels with the
    tier's uncertain band over a threshold fitted/applied in the *same*
    space (calibrated when calibrators are present -- enforced here).
    The budget tier must be explicit, or derivable from explicit
    ``window_sec`` metadata; it is never guessed from window count alone
    (1 window at 5s is ``1x5s``, not ``1x10s``).
    """
    models: list[Any]
    calibrators: dict[str, BudgetCalibrator] = field(default_factory=dict)
    threshold: Optional[float] = None
    dataset_kind: str = "unknown"
    feature_cols: Optional[list[str]] = None
    threshold_space: str = "raw"

    def __post_init__(self):
        if self.threshold_space not in THRESHOLD_SPACES:
            raise ValueError(f"threshold_space={self.threshold_space!r} invalid; "
                             f"choose from {THRESHOLD_SPACES}")
        if self.calibrators and self.threshold_space != "calibrated":
            raise ValueError(
                "predictor has calibrators but threshold_space='raw': threshold must "
                "be fitted/applied in calibrated space (use "
                "build_predictor_from_result or fit_threshold_calibrated)")

    @staticmethod
    def resolve_tier(n_windows: int, tier: Optional[str] = None,
                     window_sec: Optional[float] = None) -> str:
        """Resolve/validate a budget tier; raises on ambiguity or mismatch."""
        n = int(n_windows)
        if tier is not None:
            if tier not in BUDGET_BY_NAME:
                raise ValueError(f"unknown budget tier {tier!r}; choose from {BUDGET_ORDER}")
            budget = BUDGET_BY_NAME[tier]
            if window_sec is not None and budget.window_sec is not None \
                    and float(window_sec) != float(budget.window_sec):
                raise ValueError(
                    f"tier {tier!r} expects {budget.window_sec}s windows, "
                    f"got window_sec={window_sec}")
            if budget.n_windows is not None and n != int(budget.n_windows):
                raise ValueError(
                    f"tier {tier!r} expects exactly {budget.n_windows} window(s), "
                    f"got {n}; pass the right tier or tier='full'")
            return tier
        if window_sec is None:
            raise ValueError(
                "budget tier is required: pass tier= explicitly, or window_sec= "
                "so it can be derived (window count alone cannot distinguish "
                "1x5s from 1x10s)")
        for budget in BUDGETS:
            if budget.n_windows == n and budget.window_sec is not None \
                    and float(window_sec) == float(budget.window_sec):
                return budget.name
        raise ValueError(
            f"cannot derive tier from n_windows={n}, window_sec={window_sec}; "
            "pass tier= explicitly (use 'full' for non-standard pooling)")

    def predict_rows_raw(self, X) -> np.ndarray:
        """Per-row mean-logit probability across ensemble cells."""
        if not self.models:
            raise RuntimeError("SeedEnsemblePredictor has no cell models")
        per_cell = np.stack([np.asarray(m.predict_proba_positive(X), dtype=float)
                             for m in self.models])
        return _sigmoid(np.mean(_logit(per_cell), axis=0))

    def predict_participant(self, X_windows, tier: Optional[str] = None,
                            window_sec: Optional[float] = None) -> dict[str, Any]:
        """Pool one participant's window rows -> contract-style dict + extras.

        ``tier`` (or ``window_sec``) is required -- see :meth:`resolve_tier`.
        """
        Xw = np.asarray(X_windows, dtype=float) if not hasattr(X_windows, "iloc") else X_windows
        n_windows = int(len(Xw))
        tier_name = self.resolve_tier(n_windows, tier, window_sec)
        band = list(BUDGET_BY_NAME[tier_name].uncertain_band)
        raw_rows = self.predict_rows_raw(Xw)
        pooled_raw = _pool_row_probs(raw_rows)
        prob = float(apply_calibrators(self.calibrators, tier_name,
                                       np.array([pooled_raw]))[0])
        prob = float(np.clip(prob, 0.0, 1.0))
        if self.threshold is None:
            label = "uncertain"  # explicit no-threshold state, never silent 0.5
        elif band[0] < prob < band[1]:
            label = "uncertain"
        elif prob >= float(self.threshold):
            label = "likely_depressed"
        else:
            label = "likely_not_depressed"
        phq_pred = None
        phq_vals = []
        for m in self.models:
            try:
                if getattr(m, "_reg_pipeline", None) is not None:
                    phq_vals.append(float(np.mean(np.asarray(m.predict_phq8(Xw), dtype=float))))
            except Exception:
                continue
        if phq_vals:
            phq_pred = float(np.clip(np.mean(phq_vals), 0.0, 24.0))
        return {
            "depression_prob": prob,
            "depression_label": label,
            "phq8_regression": phq_pred,
            "budget_tier": tier_name,
            "uncertain_band": band,
            "threshold": (None if self.threshold is None else float(self.threshold)),
            "threshold_available": self.threshold is not None,
            "threshold_space": self.threshold_space,
            "n_windows": n_windows,
            "raw_pooled_prob": float(pooled_raw),
            "model_name": f"seed-ensemble[{';'.join(sorted({str(getattr(m, 'model_name', 'cell')) for m in self.models}))}]",
            "dataset_kind": self.dataset_kind,
            "synthetic": str(self.dataset_kind).upper().startswith("SYNTHETIC"),
            "disclaimer": DISCLAIMER,
        }

    @classmethod
    def from_artifacts(cls, out_dir) -> "SeedEnsemblePredictor":
        """Load from ``ensemble_manifest.json`` (+ ``calibrators.joblib``)."""
        out = Path(out_dir)
        manifest_path = out / "ensemble_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"no ensemble_manifest.json in {out}; train first with train_seed_ensemble")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        models = [DepressionClassifier.load(str(out / c["artifact"]))
                  if not Path(c["artifact"]).is_absolute()
                  else DepressionClassifier.load(c["artifact"])
                  for c in manifest.get("cells", [])]
        calibrators: dict[str, BudgetCalibrator] = {}
        cal_path = out / "calibrators.joblib"
        if cal_path.exists():
            import joblib
            calibrators = dict(joblib.load(str(cal_path)))
        thr = manifest.get("threshold")
        return cls(models=models, calibrators=calibrators,
                   threshold=(None if thr is None else float(thr)),
                   threshold_space=str(manifest.get("threshold_space", "raw")),
                   dataset_kind=str(manifest.get("dataset_kind", "unknown")),
                   feature_cols=list(manifest.get("feature_cols", [])) or None)


def fit_threshold_calibrated(y, p_raw, calibrator: BudgetCalibrator) -> Optional[float]:
    """Threshold in *calibrated* space: fit calibrator, then choose on calibrated probs."""
    return choose_threshold(y, calibrator.predict(np.asarray(p_raw, dtype=float)))


def build_predictor_from_result(result: EnsembleResult,
                                calibrators: Optional[Mapping[str, BudgetCalibrator]] = None,
                                threshold: Optional[float] = None,
                                threshold_space: Optional[str] = None,
                                ) -> SeedEnsemblePredictor:
    """Build a predictor; with calibrators the threshold is refit in calibrated space.

    Default with calibrators: calibrated threshold derived from the
    result's train-CV OOF participant probs at the ``full`` tier (global
    frozen calibrated threshold).  Explicit ``threshold``/``threshold_space``
    override (must be consistent: calibrated space iff calibrators present).
    """
    cals = dict(calibrators or {})
    if threshold_space is None:
        threshold_space = "calibrated" if cals else "raw"
    if cals and threshold is None:
        row_prob, _ = result.ensemble_oof()
        if row_prob is not None and result.prepared.y_binary is not None:
            _, p_part, y_part = _participant_pool(
                row_prob, result.prepared.groups, result.prepared.y_binary)
            cal = cals.get("full") or next(iter(cals.values()))
            threshold = fit_threshold_calibrated(y_part, p_part, cal)
        else:
            threshold = None
    if threshold is None and cals:
        # fall back to result raw threshold only in raw space (no calibrators case)
        threshold = result.threshold if not cals else None
    return SeedEnsemblePredictor(
        models=result.cell_models(),
        calibrators=cals,
        threshold=threshold,
        threshold_space=threshold_space,
        dataset_kind=result.prepared.dataset_kind,
        feature_cols=list(result.prepared.feature_cols),
    )


def ensemble_manifest_dict(result: EnsembleResult,
                           calibrators: Optional[Mapping[str, BudgetCalibrator]] = None,
                           extra: Optional[Mapping[str, Any]] = None,
                           threshold: Optional[float] = None,
                           threshold_space: Optional[str] = None) -> dict[str, Any]:
    """Wave-2 serving manifest (``ensemble_manifest.json`` schema)."""
    cells = []
    out_dir = Path(result.checkpoint_path).parent
    for rec in result.records:
        cells.append({
            "model": rec["model"], "model_type": rec["model_type"], "seed": rec["seed"],
            "artifact": _rel_or_abs(rec["artifact"], out_dir),
            "oof_artifact": _rel_or_abs(rec["oof_artifact"], out_dir),
            "threshold": rec.get("threshold"),
            "metrics": rec.get("metrics", {}),
        })
    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_kind": result.prepared.dataset_kind,
        "synthetic": str(result.prepared.dataset_kind).upper().startswith("SYNTHETIC"),
        "features_hash": result.prepared.features_hash,
        "feature_cols": list(result.prepared.feature_cols),
        "participant_col": result.prepared.participant_col,
        "n_participants": result.prepared.n_participants,
        "n_rows": result.prepared.n_rows,
        "threshold": (float(threshold) if threshold is not None
                      else (None if result.threshold is None else float(result.threshold))),
        "threshold_space": (threshold_space or result.threshold_space),
        "threshold_raw_train_cv_oof": (None if result.threshold is None
                                       else float(result.threshold)),
        "threshold_available": (threshold is not None or result.threshold is not None),
        "threshold_source": result.threshold_source,
        "calibrator_provenance": sorted({c.fitted_on for c in (calibrators or {}).values()}),
        "uncertain_bands": UNCERTAIN_BANDS,
        "budget_order": list(BUDGET_ORDER),
        "calibrators": {t: c.to_dict() for t, c in (calibrators or {}).items()},
        "cells": cells,
        "checkpoint": Path(result.checkpoint_path).name,
        "artifacts": {
            "calibrators_joblib": "calibrators.joblib",
            "calibrators_json": "calibrators.json",
            "budget_curve_json": "budget_curve.json",
            "gate_decision_json": "gate_decision.json",
            "metrics_json": "metrics.json",
        },
        "disclaimer": DISCLAIMER,
    }
    if extra:
        manifest.update(dict(extra))
    return manifest


def _rel_or_abs(path: str, base: Path) -> str:
    p = Path(path)
    try:
        return str(p.relative_to(base))
    except Exception:
        return str(p)


# ---------------------------------------------------------------------------
# Budget-curve evaluation
# ---------------------------------------------------------------------------
def _draw_once(row_probs: np.ndarray, indices_per_participant: Sequence[Any],
               n_windows: Optional[int], rng: np.random.Generator):
    """One draw -> (pooled_probs[P], unique_window_counts[P]).

    Unique counts expose replacement-draw downgrades: requesting 10 windows
    from a participant with 6 rows yields 6 *unique* windows (60s effective
    at 10s/window), never a nominal 100s.
    """
    out = np.empty(len(indices_per_participant), dtype=float)
    uniq = np.empty(len(indices_per_participant), dtype=int)
    for j, idx in enumerate(indices_per_participant):
        idx = np.asarray(idx)
        if n_windows is None or len(idx) == 0:
            chosen = idx
        elif len(idx) >= int(n_windows):
            chosen = rng.choice(idx, size=int(n_windows), replace=False)
        else:
            chosen = rng.choice(idx, size=int(n_windows), replace=True)
        uniq[j] = int(len(np.unique(chosen))) if len(chosen) else 0
        out[j] = _pool_row_probs(row_probs[chosen]) if len(chosen) else 0.5
    return out, uniq


def _budget_draw_task(task: dict) -> dict[str, Any]:
    rng = np.random.default_rng(int(task["seed_int"]))
    probs, uniq = _draw_once(np.asarray(task["row_probs"], dtype=float),
                             task["indices"], task["n_windows"], rng)
    return {"tier": task["tier"], "draw": int(task["draw"]),
            "participant_probs": probs.tolist(),
            "participant_unique_windows": uniq.tolist()}


def participant_probs_for_budget_detailed(row_probs, prepared: PreparedTable,
                                          budget: Budget, draws: int = 20,
                                          seed: int = 42) -> dict[str, Any]:
    """Sequential helper with unique-window tracking (effective budget)."""
    pids, indices, _ = prepared.participant_index()
    y_part = prepared.participant_y()
    n_draws = 1 if budget.n_windows is None else max(1, int(draws))
    tier_idx = BUDGET_ORDER.index(budget.name)
    matrix = np.empty((n_draws, len(pids)), dtype=float)
    uniq_mat = np.empty((n_draws, len(pids)), dtype=int)
    for d in range(n_draws):
        rng = np.random.default_rng(int(seed) * 1_000_003 + tier_idx * 10_000 + d)
        matrix[d], uniq_mat[d] = _draw_once(np.asarray(row_probs, dtype=float),
                                            indices, budget.n_windows, rng)
    return {"participant_ids": pids, "y_participant": y_part,
            "draw_matrix": matrix, "unique_matrix": uniq_mat}


def participant_probs_for_budget(row_probs, prepared: PreparedTable, budget: Budget,
                                 draws: int = 20, seed: int = 42):
    """Sequential helper: (participant_ids, y_part, draw_matrix[n_draws, P])."""
    d = participant_probs_for_budget_detailed(row_probs, prepared, budget,
                                              draws=draws, seed=seed)
    return d["participant_ids"], d["y_participant"], d["draw_matrix"]


def _ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error (equal-width bins) on participant probs."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    total = 0.0
    for b in range(int(n_bins)):
        mask = (p >= edges[b]) & (p < edges[b + 1] if b < n_bins - 1 else p <= edges[b + 1])
        if np.any(mask):
            total += float(np.mean(mask)) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(total)


def _effective_tier_name(budget: Budget, mean_unique: float, frac_at_budget: float) -> str:
    if budget.n_windows is None or frac_at_budget >= 1.0:
        return budget.name
    if budget.window_sec is not None:
        return f"{int(round(mean_unique))}x{budget.window_sec:g}s"
    return f"{int(round(mean_unique))}win"


def _bootstrap_auc_ci(y, p, n_boot: int, seed: int) -> tuple[Optional[float], Optional[float]]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n = len(y)
    if n < 4 or len(np.unique(y)) != 2 or n_boot <= 0:
        return None, None
    rng = np.random.default_rng(int(seed))
    vals = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) != 2:
            continue
        a = _auc(y[idx], p[idx])
        if a is not None:
            vals.append(a)
    if len(vals) < 5:
        return None, None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _gender_slice(y, p, threshold: Optional[float], mask: np.ndarray) -> dict[str, Any]:
    y_s, p_s = np.asarray(y)[mask], np.asarray(p)[mask]
    out: dict[str, Any] = {"n_participants": int(len(y_s)),
                           "n_pos": int(np.sum(y_s == 1)) if len(y_s) else 0,
                           "roc_auc": _auc(y_s, p_s) if len(y_s) else None}
    if len(y_s) and threshold is not None:
        m = _binary_metrics(y_s, (p_s >= threshold).astype(int))
        out.update({"f1": m["f1"], "balanced_accuracy": m["balanced_accuracy"],
                    "sensitivity": m["sensitivity"], "specificity": m["specificity"]})
    else:
        out.update({"f1": None, "balanced_accuracy": None,
                    "sensitivity": None, "specificity": None})
    return out


def evaluate_budget_curve(data, row_probs, *, row_phq_pred=None,
                          probs_provenance: Optional[str] = None,
                          threshold: Optional[float] = None,
                          threshold_source: Optional[str] = None,
                          threshold_space: str = "raw",
                          draws: int = 20, workers: int = 3,
                          bootstrap_n: int = 1000, seed: int = 42,
                          calibrators: Optional[Mapping[str, BudgetCalibrator]] = None,
                          baseline_mean: Optional[float] = None,
                          baseline_mean_source: Optional[str] = None,
                          dataset_kind: str = "unknown",
                          budgets: Sequence[Budget] = BUDGETS) -> dict[str, Any]:
    """Budget curve over seeded window draws from per-row probabilities.

    ``probs_provenance`` is **required** and recorded: ``train_cv_oof`` /
    ``dev_oof`` / ``external``.  Threshold derivation (when ``threshold``
    is None) happens only for ``train_cv_oof`` probs; dev/external probs
    must arrive with a frozen train-CV threshold.  With calibrators, the
    threshold must be in ``calibrated`` space (same scale as applied
    probs); without, ``raw`` space is required.  Degenerate derivation
    yields an explicit ``threshold_available=False`` (rows report None
    forced-label metrics), never a silent 0.5.  Metrics are
    participant-level (one pooled prob per participant -- participant-
    balanced by construction).  Per-gender slices only when metadata exists.
    """
    probs_provenance = _check_provenance(probs_provenance)
    if threshold_space not in THRESHOLD_SPACES:
        raise ValueError(f"threshold_space={threshold_space!r} invalid; choose from {THRESHOLD_SPACES}")
    if calibrators and threshold_space != "calibrated":
        raise ValueError("calibrators supplied but threshold_space='raw': "
                         "fit/apply the threshold in calibrated space")
    if not calibrators and threshold_space != "raw":
        raise ValueError("no calibrators but threshold_space='calibrated': "
                         "use raw space (or supply calibrators)")
    workers = _check_workers(workers)
    prepared = _ensure_prepared(data, dataset_kind)
    row_probs = np.asarray(row_probs, dtype=float)
    if len(row_probs) != prepared.n_rows:
        raise ValueError(f"row_probs length {len(row_probs)} != n_rows {prepared.n_rows}")
    pids, indices, _ = prepared.participant_index()
    y_part = prepared.participant_y()
    phq_part = prepared.participant_phq()
    gender_part = prepared.participant_gender()
    if y_part is None:
        raise ValueError("budget curve needs binary labels (or PHQ to derive them)")

    threshold_available = threshold is not None
    if threshold is None:
        if probs_provenance != "train_cv_oof":
            raise ValueError(
                f"threshold=None with probs_provenance={probs_provenance!r}: threshold "
                "derivation is allowed only from train-CV OOF probs; pass a frozen "
                "train-CV threshold for dev/external evaluation")
        full_probs_raw = np.array([_pool_row_probs(row_probs[idx]) for idx in indices])
        full_probs = full_probs_raw
        if calibrators and "full" in calibrators:
            full_probs = calibrators["full"].predict(full_probs_raw)
        threshold = choose_threshold(y_part, full_probs)
        threshold_available = threshold is not None
        threshold_source = threshold_source or (
            "derived in-evaluator from train-CV OOF full-budget participant probs "
            f"({threshold_space} space)"
            if threshold_available else
            "unavailable: degenerate train-CV OOF (single-class/insufficient); "
            "no forced-label metrics (explicit no-threshold state)")
    else:
        threshold_source = threshold_source or (
            f"caller-supplied frozen train-CV threshold ({threshold_space} space)")

    # Build (tier, draw) tasks; "full" is deterministic => 1 effective draw.
    tasks = []
    for tier_idx, budget in enumerate(budgets):
        n_draws = 1 if budget.n_windows is None else max(1, int(draws))
        for d in range(n_draws):
            tasks.append({
                "tier": budget.name, "draw": d,
                "seed_int": int(seed) * 1_000_003 + tier_idx * 10_000 + d,
                "row_probs": row_probs, "indices": [idx.tolist() for idx in indices],
                "n_windows": budget.n_windows,
            })
    draw_results: dict[str, dict[int, Any]] = {b.name: {} for b in budgets}
    uniq_results: dict[str, dict[int, Any]] = {b.name: {} for b in budgets}

    def _store(r) -> None:
        draw_results[r["tier"]][r["draw"]] = np.asarray(r["participant_probs"], dtype=float)
        uniq_results[r["tier"]][r["draw"]] = np.asarray(
            r["participant_unique_windows"], dtype=int)

    if workers > 1 and len(tasks) > 1:
        with _bounded_pool(workers) as ex:
            futs = [ex.submit(_budget_draw_task, t) for t in tasks]
            for fut in futs:
                _store(fut.result())
    else:
        for t in tasks:
            _store(_budget_draw_task(t))

    rows: list[dict[str, Any]] = []
    for budget in budgets:
        mat_raw = np.stack([draw_results[budget.name][d]
                            for d in sorted(draw_results[budget.name])])
        mat = (apply_calibrators(calibrators, budget.name, mat_raw)
               if calibrators else mat_raw)
        avg_p = np.mean(mat, axis=0)
        uniq_mat = np.stack([uniq_results[budget.name][d]
                             for d in sorted(uniq_results[budget.name])])
        mean_unique = float(np.mean(uniq_mat)) if uniq_mat.size else 0.0
        if budget.n_windows is None:
            frac_at = 1.0
        else:
            frac_at = float(np.mean(uniq_mat >= int(budget.n_windows))) if uniq_mat.size else 0.0
        eff_seconds = (float(mean_unique * float(budget.window_sec))
                       if budget.window_sec is not None else None)
        f1s, baccs, briers, aucs, senss, specs, eces = [], [], [], [], [], [], []
        collapse_count = 0
        for d in range(mat.shape[0]):
            briers.append(float(np.mean((mat[d] - y_part) ** 2)))
            eces.append(_ece(y_part, mat[d]))
            a = _auc(y_part, mat[d])
            if a is not None:
                aucs.append(a)
            if threshold_available:
                pred_d = (mat[d] >= float(threshold)).astype(int)  # type: ignore[arg-type]
                m = _binary_metrics(y_part, pred_d)
                f1s.append(m["f1"]); baccs.append(m["balanced_accuracy"])
                senss.append(m["sensitivity"]); specs.append(m["specificity"])
                if len(np.unique(pred_d)) == 1 or m["f1"] == 0.0:
                    collapse_count += 1
        ci_lo, ci_hi = _bootstrap_auc_ci(y_part, avg_p, bootstrap_n, seed + 777)
        row: dict[str, Any] = {
            "budget": budget.name,
            "effective_tier": _effective_tier_name(budget, mean_unique, frac_at),
            "budget_downgraded": bool(frac_at < 1.0),
            "fraction_participant_draws_at_budget": frac_at,
            "mean_unique_windows": mean_unique,
            "effective_seconds_mean": eff_seconds,
            "n_windows": budget.n_windows,
            "window_sec": budget.window_sec,
            "nominal_seconds": (None if budget.n_windows is None else float(budget.nominal_seconds)),
            "nominal_seconds_is_measured": False,
            "n_draws": int(mat.shape[0]),
            "uncertain_band": list(budget.uncertain_band),
            "roc_auc_mean": float(np.mean(aucs)) if aucs else None,
            "roc_auc_sd_draws": float(np.std(aucs)) if len(aucs) > 1 else 0.0,
            "roc_auc_raw_mean": float(np.mean([a for a in
                                               (_auc(y_part, mat_raw[d]) for d in range(mat_raw.shape[0]))
                                               if a is not None])) if len(y_part) else None,
            "roc_auc_ci95": [ci_lo, ci_hi],
            "f1_mean_at_threshold": float(np.mean(f1s)) if f1s else None,
            "balanced_accuracy_mean_at_threshold": float(np.mean(baccs)) if baccs else None,
            "sensitivity_mean_at_threshold": float(np.mean(senss)) if senss else None,
            "specificity_mean_at_threshold": float(np.mean(specs)) if specs else None,
            "ece_mean": float(np.mean(eces)) if eces else None,
            "collapse_rate": (float(collapse_count / mat.shape[0])
                              if threshold_available and mat.shape[0] else None),
            "brier_mean": float(np.mean(briers)) if briers else None,
            "n_participants": int(len(pids)),
            "n_pos_participants": int(np.sum(y_part == 1)),
        }
        if gender_part is not None:
            row["per_gender"] = {
                str(g): _gender_slice(y_part, avg_p,
                                      (float(threshold) if threshold_available else None),
                                      gender_part == g)
                for g in sorted(set(gender_part.tolist()))
            }
        rows.append(row)

    # Mean-predictor PHQ baseline (A2 §7.5 reporting checklist).
    baseline: dict[str, Any] = {"available": False}
    if phq_part is not None:
        base_mean = float(baseline_mean) if baseline_mean is not None else float(np.mean(phq_part))
        base_pred = np.full(len(phq_part), base_mean)
        base_mae = float(np.mean(np.abs(phq_part - base_pred)))
        ss_tot = float(np.sum((phq_part - np.mean(phq_part)) ** 2))
        base_r2 = float(1.0 - np.sum((phq_part - base_pred) ** 2) / ss_tot) if ss_tot else None
        baseline = {"available": True, "phq_mean": base_mean,
                    "phq_mean_source": (baseline_mean_source or (
                        "caller-supplied TRAIN mean" if baseline_mean is not None else
                        "evaluation-set mean FALLBACK (pass baseline_mean=train mean)")),
                    "mae": base_mae, "r2": base_r2,
                    "note": "train-mean predictor; compare any PHQ regression R2/MAE against this"}
        if row_phq_pred is not None:
            row_phq_pred = np.asarray(row_phq_pred, dtype=float)
            part_phq_pred = np.array([float(np.mean(row_phq_pred[idx])) for idx in indices])
            ss_res = float(np.sum((phq_part - part_phq_pred) ** 2))
            baseline["model_full_budget"] = {
                "mae": float(np.mean(np.abs(phq_part - part_phq_pred))),
                "r2": float(1.0 - ss_res / ss_tot) if ss_tot else None,
            }

    cal_provenance = sorted({c.fitted_on for c in calibrators.values()}) if calibrators else []
    return {
        "dataset_kind": prepared.dataset_kind,
        "synthetic": str(prepared.dataset_kind).upper().startswith("SYNTHETIC"),
        "probs_provenance": probs_provenance,
        "calibrator_provenance": cal_provenance,
        "threshold": (None if threshold is None else float(threshold)),
        "threshold_available": bool(threshold_available),
        "threshold_space": threshold_space,
        "threshold_source": threshold_source,
        "uncertain_bands": UNCERTAIN_BANDS,
        "metrics_weighting": ("participant-level: one pooled prob per participant "
                              "(windows are never independent participants)"),
        "nominal_seconds_is_measured": False,
        "n_participants": int(len(pids)),
        "n_rows": int(prepared.n_rows),
        "draws_requested": int(draws),
        "bootstrap_n": int(bootstrap_n),
        "has_gender_metadata": gender_part is not None,
        "mean_predictor_baseline": baseline,
        "rows": rows,
        "disclaimer": DISCLAIMER,
        "note": ("AUC CIs are participant-bootstrap intervals on draw-averaged "
                 "probs; window draws shrink sampling variance but not "
                 "participant variance (A2 §6/§7.2). effective_seconds are "
                 "unique-window counts x window_sec, never nominal claims."),
    }


# ---------------------------------------------------------------------------
# Adoption gate (frozen SSL/deep head vs classical, identical splits)
# ---------------------------------------------------------------------------
def _sanitize_jsonable(obj: Any) -> Any:
    """Replace non-finite floats with None recursively (strict JSON out)."""
    if isinstance(obj, float):
        return _finite_or_none(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_jsonable(v) for v in obj]
    return obj


def participant_splits_fingerprint(participant_ids: Sequence[Any], y_participant,
                                   n_splits: int = 5, seed: int = 42) -> str:
    """Hash of canonical (pid-sorted) participant CV folds.

    Canonical sorting makes the fingerprint order-invariant: two heads get
    identical splits iff participant sets, labels, n_splits and seed match
    *and* the generated folds match.
    """
    pairs = sorted((str(p), int(y)) for p, y in zip(participant_ids, y_participant))
    if not pairs:
        return ""
    pids = np.array([p for p, _ in pairs])
    y = np.array([yy for _, yy in pairs], dtype=int)
    X_dummy = np.zeros((len(pairs), 1))
    folds = []
    for _tr, te in make_participant_cv_splits(X_dummy, y, pids, int(n_splits),
                                              shuffle=True, random_state=int(seed)):
        folds.append(sorted(pids[np.asarray(te)].tolist()))
    payload = json.dumps({"pids": [p for p, _ in pairs], "y": y.tolist(),
                          "n_splits": int(n_splits), "seed": int(seed),
                          "folds": folds}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def adoption_gate(classical_dev_auc: Optional[float], deep_dev_auc: Optional[float],
                  *, deep_name: str = "deep/ssl-head",
                  classical_name: str = "classical",
                  identical_splits: bool = False,
                  dataset_kind: str = "unknown",
                  out_path: Optional[Any] = None,
                  extra: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """Decide whether the deep/SSL head may ship (CONTRACT3 principle 2).

    ``identical_splits`` defaults to **False** (fail closed): callers must
    affirmatively prove identical participant splits (e.g. matching
    :func:`participant_splits_fingerprint`).  Non-finite AUCs (NaN/inf) are
    sanitized to None and fail closed; written JSON is strict
    (``allow_nan=False``).  Ships **only** if finite deep AUC > finite
    classical AUC on identical splits.

    Schema: ``{gate_version, decision: "deep_ssl"|"classical_only",
    ship_deep, selected_head, fallback_head, classical_dev_auc,
    deep_dev_auc, margin, identical_splits, deep_model, classical_model,
    reason, dataset_kind, synthetic, created_at_utc, disclaimer[, extra]}``.
    """
    c_auc = _finite_or_none(classical_dev_auc)
    d_auc = _finite_or_none(deep_dev_auc)
    margin = None
    if c_auc is not None and d_auc is not None:
        margin = float(d_auc - c_auc)
    nonfinite = (classical_dev_auc is not None and c_auc is None) or \
                (deep_dev_auc is not None and d_auc is None)
    if nonfinite:
        ship, reason = False, "non-finite AUC (NaN/inf) supplied; gate fails closed"
    elif d_auc is None:
        ship, reason = False, "deep/SSL head not evaluated; classical-only"
    elif c_auc is None:
        ship, reason = False, "classical AUC missing; cannot verify identical-split superiority"
    elif not identical_splits:
        ship, reason = False, "splits not proven identical; gate fails closed to classical-only"
    elif float(d_auc) > float(c_auc):
        ship, reason = True, "deep AUC > classical AUC on identical splits"
    else:
        ship, reason = False, "deep AUC <= classical AUC on identical splits"

    record: dict[str, Any] = {
        "gate_version": 2,
        "decision": "deep_ssl" if ship else "classical_only",
        "ship_deep": bool(ship),
        "selected_head": "deep_ssl" if ship else "classical",
        "fallback_head": "classical",
        "classical_dev_auc": c_auc,
        "deep_dev_auc": d_auc,
        "margin_deep_minus_classical": margin,
        "identical_splits": bool(identical_splits),
        "deep_model": str(deep_name),
        "classical_model": str(classical_name),
        "reason": reason,
        "dataset_kind": str(dataset_kind),
        "synthetic": str(dataset_kind).upper().startswith("SYNTHETIC"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "disclaimer": DISCLAIMER,
    }
    if extra:
        record.update(dict(extra))
    record = _sanitize_jsonable(record)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(record, indent=2, default=str, allow_nan=False) + "\n",
                     encoding="utf-8")
    return record


evaluate_adoption_gate = adoption_gate


# ---------------------------------------------------------------------------
# Embeddings-dir support for the gate (no torch, no fine-tuning)
# ---------------------------------------------------------------------------
def load_embedding_table(embeddings_dir) -> tuple[list[str], np.ndarray, list[str]]:
    """Load participant embeddings: ``embeddings.csv`` or per-participant ``*.npy``.

    Returns ``(participant_ids_as_str, X[n_participants, dim], feature_names)``.
    Per-participant ``.npy`` files (2-D windows x dim) are mean-pooled.
    """
    d = Path(embeddings_dir)
    if not d.exists():
        raise FileNotFoundError(f"embeddings dir not found: {d}")
    csv_path = d / "embeddings.csv"
    if csv_path.exists():
        if pd is None:
            raise ImportError("pandas is required")
        df = pd.read_csv(csv_path)
        cols = resolve_feature_columns(df)
        if cols["participant_col"] is None:
            raise ValueError("embeddings.csv needs a participant id column")
        emb_cols = [c for c in cols["feature_cols"]]
        ids = [str(v) for v in df[cols["participant_col"]].tolist()]
        return ids, df[emb_cols].to_numpy(dtype=float), emb_cols
    npy_files = sorted(d.glob("*.npy"))
    if not npy_files:
        raise FileNotFoundError(
            f"no embeddings.csv and no *.npy files in {d}")
    ids, vecs = [], []
    dim = None
    for f in npy_files:
        arr = np.load(str(f))
        vec = np.asarray(arr, dtype=float)
        if vec.ndim == 2:
            vec = vec.mean(axis=0)
        vec = vec.reshape(-1)
        if dim is None:
            dim = len(vec)
        ids.append(f.stem)
        vecs.append(vec)
    names = [f"emb_{i}" for i in range(dim or 0)]
    return ids, np.stack(vecs), names


def embedding_dev_auc_and_fingerprint(
        emb_ids: Sequence[Any], X_emb, y_participant_by_id: Mapping[Any, int],
        *, n_splits: int = 5, seed: int = 42) -> tuple[Optional[float], Optional[str]]:
    """(AUC, splits_fingerprint) with participants canonically pid-sorted.

    Sorting before CV makes folds comparable to the classical fingerprint
    (:func:`participant_splits_fingerprint`) on the same participant set.
    """
    ids = [str(v) for v in emb_ids]
    y_map = {str(k): int(v) for k, v in y_participant_by_id.items()}
    keep = [i for i, pid in enumerate(ids) if pid in y_map]
    if len(keep) < 4:
        return None, None
    order = sorted(keep, key=lambda i: ids[i])
    X = np.asarray(X_emb, dtype=float)[order]
    y = np.array([y_map[ids[i]] for i in order], dtype=int)
    groups = np.array([ids[i] for i in order])
    fingerprint = participant_splits_fingerprint(groups, y, n_splits, seed)
    if len(np.unique(y)) != 2:
        return None, fingerprint
    if pd is None:
        raise ImportError("pandas is required")
    X_df = pd.DataFrame(X, columns=[f"emb_{j}" for j in range(X.shape[1])])
    oof = np.full(len(y), np.nan)
    try:
        from .deep_audio import EmbeddingHead
        use_embedding_head = True
    except Exception:
        use_embedding_head = False
    for tr, te in make_participant_cv_splits(X_df, y, groups, n_splits,
                                             shuffle=True, random_state=seed):
        assert_no_group_leakage(tr, te, groups)
        if len(np.unique(y[tr])) == 1:
            oof[te] = float(y[tr][0])
            continue
        if use_embedding_head:
            head = EmbeddingHead(model_name="deep_audio/embedding-head-gate")
            head.fit(X[tr], y[tr])
            for i in te:
                oof[i] = float(head.predict_from_vector(X[i])["depression_prob"])
        else:
            clf = DepressionClassifier(model_type="logistic_regression",
                                       task="classification", random_state=seed)
            clf.fit(X_df.iloc[tr], y_binary=y[tr])
            oof[te] = clf.predict_proba_positive(X_df.iloc[te])
    if np.all(np.isnan(oof)):
        return None, fingerprint
    return _auc(y, np.where(np.isnan(oof), float(np.mean(y)), oof)), fingerprint


def embedding_dev_auc(emb_ids: Sequence[Any], X_emb, y_participant_by_id: Mapping[Any, int],
                      *, n_splits: int = 5, seed: int = 42) -> Optional[float]:
    """Participant-CV OOF AUC of an ``EmbeddingHead`` (deep_audio) on embeddings.

    Despite the historical name this is participant-CV OOF on the supplied
    participant set (canonically sorted), not an official-dev-split AUC.
    Uses ``deep_audio.EmbeddingHead`` when importable, else a logistic head.
    """
    auc, _fp = embedding_dev_auc_and_fingerprint(
        emb_ids, X_emb, y_participant_by_id, n_splits=n_splits, seed=seed)
    return auc
