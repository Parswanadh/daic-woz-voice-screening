#!/usr/bin/env python3
"""Train the classical ML baseline (Agent 3) with participant-level CV.

Usage:
    # synthetic data (works standalone, no DAIC-WOZ / Agent-2 output needed)
    python scripts/train_classical.py --synthetic

    # real Agent-2 feature table
    python scripts/train_classical.py --features data/processed/features.csv

Outputs:
    model:   models/classical.joblib          (project root, gitignore-able)
    metrics: src/models/metrics_classical.json

Metrics are participant-level (GroupKFold by Participant_ID): Accuracy,
balanced accuracy, F1, ROC-AUC and the confusion matrix (classification);
MAE/RMSE/R2 (regression, when PHQ scores are present).  Synthetic runs are
labelled SYNTHETIC in stdout and in the metrics JSON -- never real-data claims.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classical import (  # noqa: E402
    DISCLAIMER,
    DepressionClassifier,
    cross_validate_participant,
    encode_binary_labels,
    make_synthetic_features,
    resolve_feature_columns,
)

MODEL_CHOICES = ["logistic_regression", "svm", "random_forest",
                 "hist_gradient_boosting", "xgboost", "lightgbm"]


def _resolve_input(p: str) -> Path:
    pth = Path(p)
    if pth.is_absolute() or pth.exists():
        return pth
    return PROJECT_ROOT / pth


def _resolve_output(p: str) -> Path:
    pth = Path(p)
    return pth if pth.is_absolute() else PROJECT_ROOT / pth


def load_dataset(args) -> tuple[Path | None, dict, str]:
    """Return (features_df, resolved_columns, dataset_kind)."""
    import pandas as pd

    if args.synthetic:
        df = make_synthetic_features(n_participants=args.n_synthetic, seed=args.seed)
        return df, resolve_feature_columns(df), "SYNTHETIC"
    path = _resolve_input(args.features)
    if not path.exists():
        raise FileNotFoundError(
            f"Features CSV not found: {path}\n"
            "Agent 2 should produce it (data/processed/features.csv), or run "
            "with --synthetic for a standalone smoke run.")
    df = pd.read_csv(path)
    return df, resolve_feature_columns(df), "real"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/processed/features.csv",
                    help="Agent-2 feature CSV (default: data/processed/features.csv)")
    ap.add_argument("--synthetic", action="store_true",
                    help="train on the built-in synthetic feature table instead")
    ap.add_argument("--n-synthetic", type=int, default=180,
                    help="synthetic participants when --synthetic (default 180)")
    ap.add_argument("--model", "--model-type", dest="model_type",
                    default="logistic_regression", choices=MODEL_CHOICES,
                    help="classical model (default logistic_regression)")
    ap.add_argument("--task", default="both",
                    choices=["classification", "regression", "both"])
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--cv-seeds", default="42,43,44",
                    help="comma-separated seeds for repeated stratified participant "
                         "CV, reported as mean+-std (default '42,43,44')")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-out", default="models/classical.joblib")
    ap.add_argument("--metrics-out", default="src/models/metrics_classical.json")
    args = ap.parse_args(argv)

    try:
        df, cols, dataset_kind = load_dataset(args)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    feature_cols = cols["feature_cols"]
    participant_col = cols["participant_col"]

    # Canonical-X rule for real Agent-2 tables: X = FEATURE_NAMES only.
    # Metadata columns (participant_id, split, channel, phq8_score,
    # phq8_binary, gender, ptsd, quality_flag, label_source) are never
    # features; any other non-canonical numeric column is dropped too.
    canonical_applied = False
    dropped_noncanonical: list[str] = []
    if dataset_kind != "SYNTHETIC":
        try:
            from src.features.audio_features import FEATURE_NAMES as _CANONICAL
        except Exception:
            _CANONICAL = None
        if _CANONICAL:
            present = [c for c in _CANONICAL if c in df.columns]
            if present:
                dropped_noncanonical = [c for c in feature_cols if c not in present]
                feature_cols = present
                canonical_applied = True
                print(f"Canonical features: using {len(present)} Agent2 FEATURE_NAMES "
                      f"columns as X; dropped non-canonical numeric columns: "
                      f"{dropped_noncanonical or 'none'}")
            else:
                print("WARNING: no Agent2 FEATURE_NAMES columns found in CSV; "
                      "falling back to resolved numeric feature columns.",
                      file=sys.stderr)
    if not feature_cols:
        print("ERROR: no numeric feature columns found in input.", file=sys.stderr)
        return 2
    # --- labels: ALWAYS recompute y=(PHQ8>=10) from the PHQ score when a PHQ
    # column exists (Agent 1: some DAIC-WOZ copies have a wrong binary, e.g.
    # ID 409).  A provided binary column is used only as a disagreement check
    # or, if no PHQ column exists, as the classification target itself.
    phq = df[cols["phq_col"]].to_numpy(dtype=float) if cols["phq_col"] else None
    provided_binary = None
    n_binary_disagreements = None
    binary_recomputed = False
    if cols["binary_col"]:
        provided_binary = encode_binary_labels(df[cols["binary_col"]].to_numpy())
    if phq is not None:
        y_binary = (phq >= 10.0).astype(int)
        binary_recomputed = True
        if provided_binary is not None:
            both = ~np.isnan(phq)
            n_binary_disagreements = int(np.sum(y_binary[both] != provided_binary[both]))
    else:
        y_binary = provided_binary
    if args.task in ("classification", "both") and y_binary is None:
        print("ERROR: no binary label or PHQ column to derive it from.", file=sys.stderr)
        return 2
    if args.task == "regression" and phq is None:
        print("ERROR: regression task needs a PHQ score column.", file=sys.stderr)
        return 2

    # Drop rows without usable labels (e.g. official test rows carry no PHQ --
    # they must never enter training or metrics).
    if cols["phq_col"]:
        label_mask = df[cols["phq_col"]].notna().to_numpy()
    elif cols["binary_col"]:
        label_mask = df[cols["binary_col"]].notna().to_numpy()
    else:
        label_mask = np.ones(len(df), dtype=bool)
    n_dropped_unlabeled = int(np.sum(~label_mask))
    split_col = next((c for c in ("split", "Split", "dataset_split") if c in df.columns), None)
    if n_dropped_unlabeled:
        df = df.loc[label_mask].reset_index(drop=True)
        if phq is not None:
            phq = phq[label_mask]
        if y_binary is not None:
            y_binary = y_binary[label_mask]
        print(f"NOTE: dropped {n_dropped_unlabeled} row(s) without labels "
              "(never used for training or metrics).")

    if participant_col is None:
        print("WARNING: no Participant_ID column found; each row treated as its "
              "own participant (row-level CV).", file=sys.stderr)
        groups = np.arange(len(df))
    else:
        groups = df[participant_col].to_numpy()

    tag = "SYNTHETIC" if dataset_kind == "SYNTHETIC" else "REAL FEATURES CSV"
    print(f"Dataset: [{tag}] rows={len(df)} participants={len(np.unique(groups))} "
          f"features={len(feature_cols)} model={args.model_type} task={args.task}")
    if y_binary is not None:
        print(f"  positives (PHQ>=10): {int(np.sum(y_binary))}/{len(y_binary)}")

    # ---- participant-level CV ------------------------------------------------
    try:
        cv_seeds = [int(s) for s in str(args.cv_seeds).split(",") if s.strip()]
    except ValueError:
        print(f"ERROR: --cv-seeds must be comma-separated ints, got {args.cv_seeds!r}",
              file=sys.stderr)
        return 2
    cv = cross_validate_participant(
        df[feature_cols], y_binary=y_binary, groups=groups, phq_scores=phq,
        model_type=args.model_type, task=args.task,
        n_splits=args.n_splits, random_state=args.seed, cv_seeds=cv_seeds)

    print(f"\nParticipant-level CV ({cv['n_splits']} folds = "
          f"{cv['n_splits_per_seed']} splits x seeds {cv['cv_seeds']}, groups: "
          f"{cv['groups_source']}, {cv['n_participants']} participants)")
    if cv["mean_classification"]:
        for name in ("accuracy", "balanced_accuracy", "f1", "roc_auc"):
            s = cv["mean_classification"].get(name)
            if s:
                print(f"  CV {name:<18} {s['mean']:.4f} +- {s['std']:.4f} "
                      f"(over {s['n_folds']} folds)")
    if cv["oof_classification"]:
        o = cv["oof_classification"]
        print(f"  OOF (pooled): accuracy={o['accuracy']:.4f} "
              f"balanced_accuracy={o['balanced_accuracy']:.4f} f1={o['f1']:.4f} "
              f"roc_auc={o['roc_auc'] if o['roc_auc'] is None else round(o['roc_auc'], 4)}")
        print(f"  OOF confusion matrix [[TN, FP],[FN, TP]] = "
              f"[[{o['tn']}, {o['fp']}], [{o['fn']}, {o['tp']}]]")
    if cv["mean_regression"]:
        for name in ("mae", "rmse", "r2"):
            s = cv["mean_regression"].get(name)
            if s:
                print(f"  CV regression {name:<10} {s['mean']:.4f} +- {s['std']:.4f}")
    if cv["oof_regression"]:
        o = cv["oof_regression"]
        print(f"  OOF regression: MAE={o['mae']:.4f} RMSE={o['rmse']:.4f} R2={o['r2']}")
    if cv.get("oof_regression_mean_baseline"):
        b = cv["oof_regression_mean_baseline"]
        print(f"  OOF train-mean baseline (first seed): MAE={b['mae']:.4f} "
              f"RMSE={b['rmse']:.4f} R2={b['r2']}  <- compare regression honestly vs this")
    mb = cv.get("mean_regression_baseline") or {}
    for name in ("mae", "rmse"):
        s = mb.get(name)
        if s:
            print(f"  CV mean-baseline {name:<10} {s['mean']:.4f} +- {s['std']:.4f}")

    # ---- official-split dev evaluation (only if a split column with labelled
    # train/dev rows exists; test rows are NEVER evaluated -- the official
    # test CSV has no labels) ---------------------------------------------------
    official_dev = {"available": False,
                    "reason": "no split column with labelled train+dev rows"}
    if split_col is not None and y_binary is not None:
        split_vals = df[split_col].astype(str).str.lower().to_numpy()
        tr_mask = split_vals == "train"
        dev_mask = split_vals == "dev"
        overlap = len(set(groups[tr_mask].tolist()) & set(groups[dev_mask].tolist()))
        if tr_mask.sum() >= 5 and dev_mask.sum() >= 3 and overlap == 0:
            from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                         f1_score, mean_absolute_error,
                                         mean_squared_error, roc_auc_score)
            dev_clf = DepressionClassifier(model_type=args.model_type, task=args.task,
                                           random_state=args.seed)
            dev_clf.fit(df.loc[tr_mask, feature_cols],
                        y_binary=y_binary[tr_mask],
                        phq_scores=phq[tr_mask] if phq is not None else None)
            dev_prob = dev_clf.predict_proba_positive(df.loc[dev_mask, feature_cols])
            dev_pred = (dev_prob >= 0.5).astype(int)
            y_dev = y_binary[dev_mask]
            official_dev = {
                "available": True,
                "n_train_participants": int(len(np.unique(groups[tr_mask]))),
                "n_dev_participants": int(len(np.unique(groups[dev_mask]))),
                "participant_overlap_train_dev": int(overlap),
                "accuracy": float(accuracy_score(y_dev, dev_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_dev, dev_pred)),
                "f1_pos": float(f1_score(y_dev, dev_pred, pos_label=1, zero_division=0)),
                "roc_auc": (float(roc_auc_score(y_dev, dev_prob))
                            if len(np.unique(y_dev)) == 2 else None),
                "confusion_TN_FP_FN_TP": [
                    int(np.sum((y_dev == 0) & (dev_pred == 0))),
                    int(np.sum((y_dev == 0) & (dev_pred == 1))),
                    int(np.sum((y_dev == 1) & (dev_pred == 0))),
                    int(np.sum((y_dev == 1) & (dev_pred == 1)))],
            }
            if phq is not None and dev_clf._reg_pipeline is not None:
                dev_phq = dev_clf.predict_phq8(df.loc[dev_mask, feature_cols])
                base = np.full(len(y_dev), float(np.mean(phq[tr_mask])))
                official_dev["regression"] = {
                    "mae": float(mean_absolute_error(phq[dev_mask], dev_phq)),
                    "rmse": float(np.sqrt(mean_squared_error(phq[dev_mask], dev_phq))),
                    "mean_baseline_mae": float(mean_absolute_error(phq[dev_mask], base)),
                    "mean_baseline_rmse": float(np.sqrt(mean_squared_error(phq[dev_mask], base))),
                }
            print(f"\nOfficial dev (train on official train, evaluate on dev only): "
                  f"balanced_acc={official_dev['balanced_accuracy']:.4f} "
                  f"F1(pos)={official_dev['f1_pos']:.4f} AUC={official_dev['roc_auc']} "
                  f"confusion[TN,FP,FN,TP]={official_dev['confusion_TN_FP_FN_TP']}")
            if "regression" in official_dev:
                r = official_dev["regression"]
                print(f"  dev regression MAE={r['mae']:.4f} (mean baseline "
                      f"{r['mean_baseline_mae']:.4f}) RMSE={r['rmse']:.4f} "
                      f"(mean baseline {r['mean_baseline_rmse']:.4f})")
        elif overlap:
            official_dev["reason"] = (f"official train/dev participant overlap "
                                      f"({overlap}); dev evaluation skipped")

    # ---- final fit on all data + save ------------------------------------------
    final = DepressionClassifier(model_type=args.model_type, task=args.task,
                                 random_state=args.seed)
    final.fit(df[feature_cols], y_binary=y_binary, phq_scores=phq)
    final.trained_on = dataset_kind  # "SYNTHETIC" or "real" (provenance marker)
    warnings_used = [final._fallback_note] if final._fallback_note else []
    try:
        imp = final.feature_importance(n_repeats=5, random_state=args.seed)
        top_features = imp.head(10).to_dict(orient="records")
    except Exception as exc:  # importance is diagnostic only
        top_features = []
        warnings_used.append(f"feature importance failed: {exc}")

    model_out = _resolve_output(args.model_out)
    final.save(str(model_out))
    metrics_out = _resolve_output(args.metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    metrics = {
        "dataset_kind": dataset_kind,
        "synthetic": dataset_kind == "SYNTHETIC",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type_requested": args.model_type,
        "model_type_used": final.model_type,
        "model_name": final.model_name,
        "task": args.task,
        "n_rows": int(len(df)),
        "n_participants": int(len(np.unique(groups))),
        "n_features": len(feature_cols),
        "feature_names": feature_cols,
        "participant_col": participant_col,
        "binary_col": cols["binary_col"],
        "phq_col": cols["phq_col"],
        "n_positive_phq_ge_10": int(np.sum(y_binary)) if y_binary is not None else None,
        "binary_recomputed_from_phq": binary_recomputed,
        "n_binary_disagreements_vs_provided_column": n_binary_disagreements,
        "split_col": split_col,
        "canonical_feature_names_applied": canonical_applied,
        "dropped_noncanonical_feature_cols": dropped_noncanonical,
        "n_dropped_unlabeled_rows": n_dropped_unlabeled,
        "official_dev": official_dev,
        "cv": cv,
        "top10_feature_importance": top_features,
        "warnings": warnings_used,
        "model_path": str(model_out.relative_to(PROJECT_ROOT)) if model_out.is_relative_to(PROJECT_ROOT) else str(model_out),
        "disclaimer": DISCLAIMER,
    }
    metrics_out.write_text(json.dumps(metrics, indent=2, default=str) + "\n")

    print(f"\nSaved model:   {model_out}")
    print(f"Saved metrics: {metrics_out}")
    if dataset_kind == "SYNTHETIC":
        print("NOTE: SYNTHETIC data only -- these numbers are NOT DAIC-WOZ results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
