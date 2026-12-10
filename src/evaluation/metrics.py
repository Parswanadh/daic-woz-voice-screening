"""Evaluation metrics for DAIC-WOZ depression screening (Agent 5).

Pure numpy / scikit-learn.  No clinical claims: every metric here scores a
*proxy* label (PHQ-8 >= 10 by default in this project), not a diagnosis.

Contents
--------
- classification_metrics / regression_metrics
- calibration_summary (ECE + reliability bins; a small predicted-probability
  sample is not enough to claim calibration -- read the note in the result)
- participant_level_splits / participant_level_train_test_split
  (group = Participant_ID; a participant never appears in both sides)
- fairness_by_gender (per-group slices + gaps, only if the caller supplies
  a Gender-like column; nothing is inferred about participants)
"""
from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np


def _as_1d(values) -> np.ndarray:
    arr = np.asarray(values)
    return arr.ravel()


def classification_metrics(y_true, y_pred, y_prob=None) -> dict[str, Any]:
    """Accuracy / balanced accuracy / F1 / ROC-AUC / confusion matrix.

    ``y_prob`` is the probability of the positive class (label 1).  ROC-AUC is
    ``None`` when it is undefined (single class present, or no probabilities),
    never silently replaced with 0.5.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    yt = _as_1d(y_true).astype(int)
    yp = _as_1d(y_pred).astype(int)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_pred differ in length: {yt.size} vs {yp.size}")
    if yt.size == 0:
        raise ValueError("classification_metrics requires at least one sample")

    labels = sorted(set(yt.tolist()) | set(yp.tolist()))
    cm = confusion_matrix(yt, yp, labels=labels)

    roc_auc: Optional[float] = None
    if y_prob is not None and len(set(yt.tolist())) == 2:
        try:
            roc_auc = float(roc_auc_score(yt, _as_1d(y_prob).astype(float)))
        except ValueError:
            roc_auc = None

    pos_label = 1 if 1 in labels else labels[-1]
    return {
        "n": int(yt.size),
        "accuracy": float(accuracy_score(yt, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, pos_label=pos_label, zero_division=0)),
        "recall": float(recall_score(yt, yp, pos_label=pos_label, zero_division=0)),
        "f1": float(f1_score(yt, yp, pos_label=pos_label, zero_division=0)),
        "roc_auc": roc_auc,
        "labels": [int(x) for x in labels],
        "confusion_matrix": [[int(v) for v in row] for row in cm.tolist()],
        "support_positive": int((yt == pos_label).sum()),
        "support_negative": int((yt != pos_label).sum()),
    }


def regression_metrics(y_true, y_pred) -> dict[str, Any]:
    """MAE / RMSE / R2 for an optional PHQ-8 score regression head."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    yt = _as_1d(y_true).astype(float)
    yp = _as_1d(y_pred).astype(float)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_pred differ in length: {yt.size} vs {yp.size}")
    if yt.size == 0:
        raise ValueError("regression_metrics requires at least one sample")

    r2: Optional[float] = None
    if yt.size > 1 and float(np.var(yt)) > 0:
        r2 = float(r2_score(yt, yp))
    return {
        "n": int(yt.size),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "r2": r2,
    }


def calibration_summary(y_true, y_prob, n_bins: int = 10) -> dict[str, Any]:
    """Expected calibration error (ECE) over uniform probability bins.

    Probability sets from small participant counts (DAIC-WOZ has ~189
    participants total) are far too small to *establish* calibration; treat
    ECE on a dev split as a smoke signal and report the bin counts.
    """
    yt = _as_1d(y_true).astype(float)
    yp = np.clip(_as_1d(y_prob).astype(float), 0.0, 1.0)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_prob differ in length: {yt.size} vs {yp.size}")
    if yt.size == 0:
        raise ValueError("calibration_summary requires at least one sample")

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for i in range(int(n_bins)):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (yp >= lo) & (yp <= hi if i == int(n_bins) - 1 else yp < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_prob = float(yp[mask].mean())
        frac_pos = float(yt[mask].mean())
        ece += (count / yt.size) * abs(mean_prob - frac_pos)
        bins.append(
            {
                "lower": lo,
                "upper": hi,
                "count": count,
                "mean_prob": mean_prob,
                "frac_positive": frac_pos,
            }
        )
    return {
        "ece": float(ece),
        "n_bins": int(n_bins),
        "bins": bins,
        "note": (
            "ECE near 0 on a large held-out set suggests the probabilities are "
            "roughly calibrated; on DAIC-WOZ-sized participant counts this is "
            "only a noisy smoke check, not proof of calibration."
        ),
    }


def calibration_note(y_true, y_prob, n_bins: int = 10) -> str:
    """One-line human-readable calibration summary."""
    summary = calibration_summary(y_true, y_prob, n_bins=n_bins)
    return f"ECE={summary['ece']:.3f} over {summary['n_bins']} bins (n={int(_as_1d(y_true).size)}); {summary['note']}"


def participant_level_splits(groups, y=None, n_splits: int = 5):
    """Yield (train_idx, test_idx) folds with no participant in both sides.

    Uses StratifiedGroupKFold when labels are supplied (participant-level
    stratification), falling back to GroupKFold.  ``groups`` is one group id
    (Participant_ID) per row.
    """
    groups_arr = _as_1d(groups)
    n = int(groups_arr.size)
    if n == 0:
        raise ValueError("participant_level_splits requires at least one row")
    n_groups = int(len(set(groups_arr.tolist())))
    if n_groups < 2:
        raise ValueError("need at least 2 distinct participants/groups")
    k = int(max(2, min(int(n_splits), n_groups)))

    splitter = None
    if y is not None:
        try:
            from sklearn.model_selection import StratifiedGroupKFold

            splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
            cv = splitter.split(np.zeros(n, dtype=int), _as_1d(y), groups_arr)
            yield from cv
            return
        except Exception:
            splitter = None
    from sklearn.model_selection import GroupKFold

    splitter = GroupKFold(n_splits=k)
    yield from splitter.split(np.zeros(n, dtype=int), None, groups_arr)


def participant_level_train_test_split(groups, y=None, test_size: float = 0.25, random_state: int = 42):
    """Single participant-disjoint train/test split.  Returns index arrays.

    Stratifies greedily by each participant's (first-seen) label when ``y``
    is given, so the test fraction is met without splitting a participant.
    """
    groups_arr = _as_1d(groups)
    n = int(groups_arr.size)
    if n == 0 or not (0.0 < float(test_size) < 1.0):
        raise ValueError("need rows and 0 < test_size < 1")
    unique_groups = sorted(set(groups_arr.tolist()), key=lambda v: str(v))
    if len(unique_groups) < 2:
        raise ValueError("need at least 2 distinct participants/groups")

    first_label: dict[Any, Any] = {}
    if y is not None:
        y_arr = _as_1d(y)
        for g, lab in zip(groups_arr.tolist(), y_arr.tolist()):
            first_label.setdefault(g, lab)

    rng = np.random.default_rng(int(random_state))
    by_label: dict[Any, list[Any]] = {}
    for g in unique_groups:
        by_label.setdefault(first_label.get(g, 0), []).append(g)
    for lab in by_label:
        rng.shuffle(by_label[lab])

    target = int(round(float(test_size) * n))
    test_groups: set[Any] = set()
    test_count = 0
    # Round-robin across labels keeps the split roughly stratified.
    label_order = sorted(by_label.keys(), key=lambda v: str(v))
    progressed = True
    while test_count < target and progressed:
        progressed = False
        for lab in label_order:
            pool = by_label[lab]
            if not pool:
                continue
            g = pool.pop()
            size = int((groups_arr == g).sum())
            if test_count >= target and test_groups:
                pool.append(g)
                continue
            test_groups.add(g)
            test_count += size
            progressed = True
            if test_count >= target:
                break

    test_mask = np.array([g in test_groups for g in groups_arr.tolist()], dtype=bool)
    train_idx = np.flatnonzero(~test_mask)
    test_idx = np.flatnonzero(test_mask)
    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError("split produced an empty side; use fewer/more participants")
    return train_idx, test_idx


def fairness_by_gender(y_true, y_pred, gender, y_prob=None) -> dict[str, Any]:
    """Per-group classification slices + max-min gaps for a Gender column.

    ``gender`` is whatever labels the caller supplies (array/Series/list of
    per-row values); values are never inferred.  Groups with a single class
    get ``roc_auc=None``.
    """
    yt = _as_1d(y_true).astype(int)
    yp = _as_1d(y_pred).astype(int)
    g = _as_1d(list(gender))
    if not (yt.size == yp.size == g.size):
        raise ValueError("y_true, y_pred and gender must have equal length")
    prob = None if y_prob is None else _as_1d(y_prob).astype(float)

    groups_out: dict[str, Any] = {}
    for value in sorted(set(g.tolist()), key=lambda v: str(v)):
        mask = g == value
        groups_out[str(value)] = classification_metrics(
            yt[mask], yp[mask], None if prob is None else prob[mask]
        )

    def _gap(key: str) -> Optional[float]:
        vals = [v[key] for v in groups_out.values() if v.get(key) is not None]
        return float(max(vals) - min(vals)) if len(vals) >= 2 else None

    return {
        "groups": groups_out,
        "gaps": {
            "accuracy": _gap("accuracy"),
            "balanced_accuracy": _gap("balanced_accuracy"),
            "f1": _gap("f1"),
            "roc_auc": _gap("roc_auc"),
        },
        "note": (
            "Fairness slice over caller-supplied gender labels only. Small "
            "per-group participant counts in DAIC-WOZ make these gaps noisy; "
            "report counts alongside any gap."
        ),
    }


LEAKAGE_WARNING = (
    "LEAKAGE WARNING — participant-level splits only: never random segment/row splits "
    "(same speaker in train and test inflates validation, then test collapses: "
    "Danylenko & Unold 2026; the famous ~96% Huang et al. numbers come from a random "
    "segment re-split). Never train on Ellie/interviewer turns (Ellie-only text reaches "
    "macro-F1 ~0.88-0.90 on dev via shortcut — participant speech only). Never use gender "
    "as a model feature; gender may only be reported as an evaluation slice."
)

TEST_LABEL_NOTE = (
    "DAIC-WOZ official test_split_Depression_AVEC2017.csv contains Participant_ID + gender "
    "only — NO PHQ labels. Never fabricate test metrics from it; evaluate on dev or "
    "participant-level CV, and recompute y=(PHQ8>=10) from the PHQ8 score (some copies "
    "mislabel ID 409, whose PHQ8=10)."
)


def leakage_warning() -> str:
    return LEAKAGE_WARNING


def mean_predictor_baseline(y_train, y_test) -> dict[str, Any]:
    """MAE/RMSE/R2 of always predicting the *train* mean (the bar to beat).

    Agent 1: leakage-free DAIC-WOZ regression MAEs (~5.0 on the 0-24 PHQ-8
    scale) are close to the dataset SD; a model whose R2 vs this mean
    predictor is <= 0 has learned nothing measurable.
    """
    yt = _as_1d(y_test).astype(float)
    ytr = _as_1d(y_train).astype(float)
    if yt.size == 0 or ytr.size == 0:
        raise ValueError("mean_predictor_baseline requires non-empty y_train and y_test")
    pred = np.full_like(yt, float(ytr.mean()))
    out = regression_metrics(yt, pred)
    out["train_mean"] = float(ytr.mean())
    out["note"] = "Constant train-mean predictor. Compare model MAE/RMSE/R2 against this; R2 <= 0 means no measurable skill."
    return out


def audit_participant_splits(splits, groups, y=None, gender=None) -> dict[str, Any]:
    """Split audit: participant IDs per fold, overlap, positive counts, gender counts.

    ``splits`` is an iterable of (train_idx, test_idx) pairs (e.g. from
    :func:`participant_level_splits`); ``groups`` is one Participant_ID per
    row.  The audit *fails loudly per fold* (``overlap`` lists offending IDs)
    instead of averaging leakage away.  ``y`` (binary, PHQ8>=10) and
    ``gender`` are optional per-row columns for count reporting only --
    gender must never be a model feature.
    """
    groups_arr = _as_1d(groups)
    y_arr = None if y is None else _as_1d(y).astype(int)
    g_arr = None if gender is None else _as_1d(list(gender))

    def _side(idx) -> dict[str, Any]:
        idx = np.asarray(idx, dtype=int)
        ids = sorted({groups_arr[i] for i in idx.tolist()}, key=lambda v: str(v))
        side: dict[str, Any] = {
            "participant_ids": [int(v) if float(v).is_integer() else str(v) for v in ids],
            "n_participants": int(len(ids)),
            "n_rows": int(idx.size),
        }
        if y_arr is not None:
            side["n_positive"] = int(y_arr[idx].sum())
            side["n_negative"] = int(idx.size - side["n_positive"])
        if g_arr is not None:
            counts: dict[str, int] = {}
            for v in g_arr[idx].tolist():
                counts[str(v)] = counts.get(str(v), 0) + 1
            side["gender_counts"] = counts
        return side

    folds: list[dict[str, Any]] = []
    any_overlap = False
    for fold_i, (train_idx, test_idx) in enumerate(splits):
        train_side = _side(train_idx)
        test_side = _side(test_idx)
        overlap = sorted(
            set(train_side["participant_ids"]) & set(test_side["participant_ids"]),
            key=lambda v: str(v),
        )
        any_overlap = any_overlap or bool(overlap)
        folds.append(
            {
                "fold": int(fold_i),
                "train": train_side,
                "test": test_side,
                "overlap_participant_ids": overlap,
                "overlap_free": not overlap,
            }
        )
    return {
        "folds": folds,
        "n_folds": int(len(folds)),
        "any_overlap": bool(any_overlap),
        "overlap_free": not any_overlap,
        "test_label_note": TEST_LABEL_NOTE,
        "leakage_warning": LEAKAGE_WARNING,
    }


def evaluate_predictions(
    y_true,
    y_pred,
    y_prob=None,
    *,
    y_true_reg=None,
    y_pred_reg=None,
    gender=None,
    groups=None,
    splits=None,
    y_reg_train=None,
) -> dict[str, Any]:
    """Convenience bundle: classification (+ regression/fairness/audit/baseline)."""
    out: dict[str, Any] = {"classification": classification_metrics(y_true, y_pred, y_prob)}
    out["leakage_warning"] = LEAKAGE_WARNING
    if y_prob is not None:
        out["calibration"] = calibration_summary(y_true, y_prob)
    if y_true_reg is not None and y_pred_reg is not None:
        out["regression"] = regression_metrics(y_true_reg, y_pred_reg)
        baseline_train = y_reg_train if y_reg_train is not None else y_true_reg
        out["regression_mean_baseline"] = mean_predictor_baseline(baseline_train, y_true_reg)
    if gender is not None:
        out["fairness_by_gender"] = fairness_by_gender(y_true, y_pred, gender, y_prob)
    if groups is not None:
        g = _as_1d(groups)
        out["n_participants"] = int(len(set(g.tolist())))
        if splits is not None:
            out["split_audit"] = audit_participant_splits(splits, g, y=_as_1d(y_true), gender=gender)
    return out


__all__ = [
    "classification_metrics",
    "regression_metrics",
    "calibration_summary",
    "calibration_note",
    "participant_level_splits",
    "participant_level_train_test_split",
    "fairness_by_gender",
    "evaluate_predictions",
    "audit_participant_splits",
    "mean_predictor_baseline",
    "leakage_warning",
    "LEAKAGE_WARNING",
    "TEST_LABEL_NOTE",
]
