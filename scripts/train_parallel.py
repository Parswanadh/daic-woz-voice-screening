#!/usr/bin/env python3
"""Parallel seed-ensemble training CLI (Round-3 Wave-1-C expert trainer).

Usage:
    # SYNTHETIC smoke run (no real data; outputs labelled SYNTHETIC ONLY)
    python scripts/train_parallel.py --synthetic --n-synthetic 60 \
        --windows-per-participant 10 --seeds 3 --workers 2

    # caller-supplied feature table (+ optional frozen-embedding dir for gate)
    python scripts/train_parallel.py --features data/processed/features.csv \
        --embeddings data/processed/embeddings --seeds 5 --workers 3

Artifacts (default ``--out-dir outputs/parallel_training``):
    checkpoint.jsonl          append-only cell log, key=(model,seed,features_hash)
    models/<model>_seed<s>_<hash8>.joblib (+ .oof.npz sidecars)
    calibrators.joblib/.json  per-budget-tier Platt/isotonic calibrators
    budget_curve.json         1x5s/1x10s/3x10s/10x10s/full curve + CIs
    gate_decision.json        deep/SSL adoption gate (ships only if deep>classical)
    ensemble_manifest.json    Wave-2 serving manifest (filenames + threshold)
    metrics.json              full summary (also printed to stdout)

Speedup = sum of measured *fresh* per-cell wall times (cells trained in this
run only; resumed historic times excluded) / parallel wall time.  WARNING:
pool startup is ~1s, so tiny logistic cells run *slower* pooled (0.31x on a
60-participant synthetic toy measured in Round-3 verification) -- pooling
pays only when per-cell time >> startup.  ``--sequential-benchmark``
additionally re-runs cells with one worker for a direct wall-clock ratio.

Calibrator provenance: this CLI trains and evaluates on one table via
train-CV OOF, so its per-tier calibrators are fitted on **train-CV OOF**
probs (labelled ``train_cv_oof`` in every artifact, with an explicit
NOT-dev-OOF warning) -- there is no separate dev split in this flow.  The
official dev-OOF protocol is the library path: pass genuine dev probs to
``fit_calibrators_for_tiers(..., fitted_on="dev_oof")`` /
``evaluate_budget_curve(..., probs_provenance="dev_oof", threshold=<frozen
train-CV calibrated threshold>, threshold_space="calibrated")``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.parallel_training import (  # noqa: E402
    UNCERTAIN_BANDS,
    adoption_gate,
    embedding_dev_auc_and_fingerprint,
    ensemble_manifest_dict,
    evaluate_budget_curve,
    fit_calibrators_for_tiers,
    fit_threshold_calibrated,
    load_embedding_table,
    participant_probs_for_budget,
    participant_splits_fingerprint,
    prepare_table,
    save_calibrators,
    train_seed_ensemble,
)
from src.models.parallel_training import BUDGETS  # noqa: E402


def _parse_seeds(spec: str, seed_start: int) -> list[int]:
    """``--seeds 5`` => a count (seeds seed_start..); ``--seeds 42,43`` => list."""
    spec = str(spec).strip()
    if "," in spec:
        return [int(s) for s in spec.split(",") if s.strip()]
    n = int(spec)
    if n < 1:
        raise ValueError("--seeds count must be >= 1")
    return [int(seed_start) + i for i in range(n)]


def _available_ram_mb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        return None
    return None


def _resolve_input(p: str) -> Path:
    pth = Path(p)
    return pth if pth.is_absolute() or pth.exists() else PROJECT_ROOT / pth


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true",
                    help="generate a labelled SYNTHETIC participants x windows table")
    ap.add_argument("--n-synthetic", type=int, default=120,
                    help="synthetic participants when --synthetic (default 120)")
    ap.add_argument("--windows-per-participant", type=int, default=10,
                    help="synthetic window rows per participant (default 10)")
    ap.add_argument("--features", default=None,
                    help="feature CSV (windows x features) when not --synthetic")
    ap.add_argument("--embeddings", default=None,
                    help="optional frozen-embedding dir (embeddings.csv or <pid>.npy) "
                         "for the deep-head adoption gate; CPU probe only, no fine-tuning")
    ap.add_argument("--models", default="logistic",
                    help="comma list of logistic,svm,rf,histgb (default logistic)")
    ap.add_argument("--seeds", default="5",
                    help="ensemble size as a count (e.g. 5) or comma list (e.g. 42,43,44)")
    ap.add_argument("--seed", type=int, default=42, help="base seed / data seed (default 42)")
    ap.add_argument("--seed-start", type=int, default=42,
                    help="first ensemble seed when --seeds is a count (default 42)")
    ap.add_argument("--workers", type=int, default=3,
                    help="bounded process-pool workers, 1..4 (default 3)")
    ap.add_argument("--n-splits", type=int, default=5, help="participant CV folds (default 5)")
    ap.add_argument("--draws", type=int, default=20,
                    help="window draws per budget tier, >=20 recommended (default 20)")
    ap.add_argument("--bootstrap-n", type=int, default=1000,
                    help="participant-bootstrap resamples for AUC CIs (default 1000)")
    ap.add_argument("--calibrator", default="platt", choices=["platt", "isotonic"],
                    help="per-tier calibrator; CLI fits on TRAIN-CV OOF (not dev-OOF) "
                         "and labels it train_cv_oof (default platt)")
    ap.add_argument("--gate-identical-splits", action="store_true",
                    help="assert classical/deep gate AUCs used identical participant "
                         "splits; CLI also requires matching participant-splits "
                         "fingerprints, else the gate fails closed")
    ap.add_argument("--out-dir", default="outputs/parallel_training",
                    help="artifact directory (default outputs/parallel_training)")
    ap.add_argument("--sequential-benchmark", action="store_true",
                    help="also re-time cells sequentially (workers=1, separate checkpoint)")
    args = ap.parse_args(argv)

    try:
        seeds = _parse_seeds(args.seeds, args.seed_start)
        models = [m.strip() for m in str(args.models).split(",") if m.strip()]
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # --- dataset ------------------------------------------------------------
    if args.synthetic:
        import pandas as pd
        from src.models.classical import make_synthetic_features
        df = make_synthetic_features(n_participants=int(args.n_synthetic),
                                     rows_per_participant=int(args.windows_per_participant),
                                     seed=int(args.seed))
        # Gender is METADATA ONLY (per-gender slices; never a feature -- the
        # classical resolver excludes it and prepare_table re-asserts that).
        rng = np.random.default_rng(int(args.seed) + 12345)
        part_gender = {pid: ("F" if rng.random() < 0.5 else "M")
                       for pid in df["Participant_ID"].unique()}
        df = df.copy()
        df["gender"] = df["Participant_ID"].map(part_gender)
        dataset_kind = "SYNTHETIC"
        tag = "SYNTHETIC ONLY"
    elif args.features:
        import pandas as pd
        path = _resolve_input(args.features)
        if not path.exists():
            print(f"ERROR: features CSV not found: {path}", file=sys.stderr)
            return 2
        df = pd.read_csv(path)
        dataset_kind = "features-csv (caller-supplied)"
        tag = "CALLER-SUPPLIED FEATURES CSV"
    else:
        ap.error("pass --synthetic or --features <csv>")
        return 2

    try:
        prepared = prepare_table(df, dataset_kind=dataset_kind)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if prepared.split_col:
        print(f"  split filter applied={prepared.split_filter_applied} "
              f"counts_before={prepared.split_counts_before_filter} "
              f"dropped_non_train={prepared.n_rows_dropped_by_split}")
    if len(seeds) < 5:
        print(f"WARNING: only {len(seeds)} seed(s); A2 recommends >=5-seed ensembles "
              "to counter collapse", file=sys.stderr)
    if prepared.y_binary is None and prepared.phq is None:
        print("ERROR: no label/PHQ column to derive PHQ>=10 from.", file=sys.stderr)
        return 2
    if not prepared.feature_cols:
        print("ERROR: no numeric feature columns found.", file=sys.stderr)
        return 2

    ram = _available_ram_mb()
    print(f"Dataset: [{tag}] rows={prepared.n_rows} participants={prepared.n_participants} "
          f"features={len(prepared.feature_cols)} models={models} seeds={seeds} "
          f"workers={args.workers} available_RAM={ram if ram is None else round(ram)}MB")
    if prepared.y_binary is not None:
        print(f"  positives (PHQ>=10): {int(np.sum(prepared.y_binary))}/{prepared.n_rows} rows")
    print(f"  features_hash={prepared.features_hash[:12]}... "
          f"uncertain_bands={UNCERTAIN_BANDS}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- seed ensemble --------------------------------------------------------
    t_start = time.perf_counter()
    result = train_seed_ensemble(
        prepared, out_dir=out_dir, models=models, seeds=seeds,
        workers=int(args.workers), n_splits=int(args.n_splits),
        dataset_kind=dataset_kind)
    ensemble_wall = time.perf_counter() - t_start
    if result.failed:
        print(f"WARNING: {len(result.failed)} cell(s) failed: {result.failed}", file=sys.stderr)
    print(f"Ensemble: trained={result.trained_count} resumed={result.resumed_count} "
          f"failed={len(result.failed)} wall={result.wall_time_s:.2f}s "
          f"fresh-sum-cell-times={result.sequential_cell_time_s:.2f}s "
          f"resumed-historic-times={result.resumed_cell_time_s:.2f}s "
          f"speedup_fresh={result.speedup} "
          "(pool startup ~1s can make tiny LR cells slower pooled)")

    seq_benchmark = None
    if args.sequential_benchmark:
        t_seq = time.perf_counter()
        seq_result = train_seed_ensemble(
            prepared, out_dir=out_dir / "sequential_benchmark", models=models, seeds=seeds,
            workers=1, n_splits=int(args.n_splits), dataset_kind=dataset_kind)
        seq_wall = time.perf_counter() - t_seq
        seq_benchmark = {"sequential_wall_s": float(seq_wall),
                         "speedup_vs_parallel_wall": (float(seq_wall / ensemble_wall)
                                                      if ensemble_wall > 0 else None),
                         "note": "direct workers=1 re-run into sequential_benchmark/"}
        print(f"Sequential benchmark: wall={seq_wall:.2f}s "
              f"speedup_vs_parallel={seq_benchmark['speedup_vs_parallel_wall']}")

    row_prob, row_phq = result.ensemble_oof()
    if row_prob is None:
        print("ERROR: no cell produced OOF probabilities.", file=sys.stderr)
        return 2

    # Frozen train-CV threshold (already on result) + classical full-budget AUC.
    from src.models.parallel_training import _participant_pool  # noqa: E402
    _, p_part_full, y_part = _participant_pool(row_prob, prepared.groups, prepared.y_binary)
    from sklearn.metrics import roc_auc_score
    classical_auc = (float(roc_auc_score(y_part, p_part_full))
                     if len(set(y_part.tolist())) == 2 else None)
    print(f"Threshold raw (train-CV OOF): {result.threshold} [{result.threshold_source}]")
    print(f"Classical ensemble full-budget OOF AUC: {classical_auc}")

    # --- per-tier calibrators on TRAIN-CV OOF (explicitly NOT dev-OOF) ----------
    CAL_PROVENANCE = "train_cv_oof"
    CAL_WARNING = ("Calibrators fitted on TRAIN-CV OOF probs from this CLI table -- "
                   "NOT dev-OOF. Budget-curve calibration metrics on the same OOF "
                   "are optimistic w.r.t. calibration. Use the library dev_oof path "
                   "for the official protocol.")
    tier_oof: dict[str, tuple] = {}
    for budget in BUDGETS:
        _, y_b, mat = participant_probs_for_budget(row_prob, prepared, budget,
                                                   draws=int(args.draws), seed=int(args.seed))
        tier_oof[budget.name] = (y_b, np.mean(mat, axis=0))
    calibrators = fit_calibrators_for_tiers(tier_oof, method=args.calibrator,
                                            fitted_on=CAL_PROVENANCE)
    cal_joblib = save_calibrators(calibrators, out_dir / "calibrators.joblib")
    cal_summary = {t: c.to_dict() for t, c in calibrators.items()}
    cal_json = out_dir / "calibrators.json"
    cal_json.write_text(json.dumps(cal_summary, indent=2) + "\n")
    print(f"Calibrators ({args.calibrator}, fitted_on={CAL_PROVENANCE} NOT dev-OOF): "
          + ", ".join(f"{t}={c.method_used}" for t, c in calibrators.items()))
    print(f"  WARNING: {CAL_WARNING}")
    # Calibrated-space frozen threshold (full tier), consistent with evaluator.
    _y_full, _p_full_raw = tier_oof["full"]
    calibrated_threshold = fit_threshold_calibrated(_y_full, _p_full_raw,
                                                    calibrators["full"])
    print(f"Threshold calibrated (train-CV OOF, full tier): {calibrated_threshold} "
          "[space=calibrated]")
    train_phq_mean = (float(np.mean(prepared.participant_phq()))
                      if prepared.participant_phq() is not None else None)

    # --- budget curve -----------------------------------------------------------
    curve = evaluate_budget_curve(
        prepared, row_prob, row_phq_pred=row_phq,
        probs_provenance=CAL_PROVENANCE,
        threshold=calibrated_threshold,
        threshold_source=("train-CV OOF calibrated-space threshold (full tier, "
                          "CLI train_cv_oof path)"),
        threshold_space="calibrated",
        draws=int(args.draws), workers=int(args.workers),
        bootstrap_n=int(args.bootstrap_n), seed=int(args.seed),
        calibrators=calibrators, baseline_mean=train_phq_mean,
        baseline_mean_source="TRAIN mean over prepared (train-split-filtered) participants",
        dataset_kind=dataset_kind)
    (out_dir / "budget_curve.json").write_text(json.dumps(curve, indent=2, default=str) + "\n")
    for r in curve["rows"]:
        auc = r["roc_auc_mean"]
        print(f"  budget {r['budget']:<8} AUC={auc if auc is None else round(auc, 4)} "
              f"CI95={r['roc_auc_ci95']} band={r['uncertain_band']}")

    # --- adoption gate (fail-closed unless fingerprints match AND asserted) -----
    deep_auc = None
    deep_note = "not evaluated (no --embeddings dir); classical-only"
    pids_part, _idx, _codes = prepared.participant_index()
    y_part_arr = prepared.participant_y()
    classical_fp = participant_splits_fingerprint(
        pids_part, y_part_arr, n_splits=int(args.n_splits), seed=int(args.seed))
    deep_fp = None
    if args.embeddings:
        emb_dir = _resolve_input(args.embeddings)
        try:
            emb_ids, X_emb, _emb_names = load_embedding_table(emb_dir)
            y_by_pid = {str(pid): int(y)
                        for pid, y in zip(pids_part, y_part_arr.tolist())}
            deep_auc, deep_fp = embedding_dev_auc_and_fingerprint(
                emb_ids, X_emb, y_by_pid,
                n_splits=int(args.n_splits), seed=int(args.seed))
            deep_note = f"EmbeddingHead participant-CV probe on {len(emb_ids)} embedding rows"
        except Exception as exc:
            deep_auc = None
            deep_note = f"embeddings probe failed ({type(exc).__name__}: {exc}); classical-only"
    fingerprints_match = deep_fp is not None and deep_fp == classical_fp
    gate_identical = bool(args.gate_identical_splits and fingerprints_match)
    gate = adoption_gate(
        classical_auc, deep_auc, deep_name="deep/ssl frozen-embedding head (CPU probe)",
        classical_name="classical seed-ensemble", identical_splits=gate_identical,
        dataset_kind=dataset_kind, out_path=out_dir / "gate_decision.json",
        extra={"deep_evaluation_note": deep_note,
               "classical_splits_fingerprint": classical_fp,
               "deep_splits_fingerprint": deep_fp,
               "splits_fingerprints_match": bool(fingerprints_match),
               "gate_identical_splits_asserted_by_caller": bool(args.gate_identical_splits),
               "auc_basis": ("classical: seed-ensemble train-CV OOF participant AUC; "
                             "deep: canonical participant-CV probe AUC; identical_splits "
                             "requires caller assertion AND matching fingerprints")})
    print(f"Gate: decision={gate['decision']} ship_deep={gate['ship_deep']} "
          f"classical_auc={gate['classical_dev_auc']} deep_auc={gate['deep_dev_auc']} "
          f"({gate['reason']})")

    # --- manifest + metrics -------------------------------------------------------
    manifest = ensemble_manifest_dict(
        result, calibrators,
        extra={"gate_file": "gate_decision.json",
               "budget_curve_file": "budget_curve.json",
               "calibrator_provenance": CAL_PROVENANCE,
               "calibrator_warning": CAL_WARNING},
        threshold=calibrated_threshold, threshold_space="calibrated")
    (out_dir / "ensemble_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n")

    total_wall = time.perf_counter() - t_start
    metrics = {
        "dataset_kind": dataset_kind,
        "synthetic": dataset_kind == "SYNTHETIC",
        "label": tag,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "out_dir": str(out_dir),
        "n_rows": prepared.n_rows,
        "n_participants": prepared.n_participants,
        "n_features": len(prepared.feature_cols),
        "feature_cols": prepared.feature_cols,
        "participant_col": prepared.participant_col,
        "features_hash": prepared.features_hash,
        "has_gender_metadata": prepared.gender is not None,
        "split_filter_applied": prepared.split_filter_applied,
        "split_counts_before_filter": prepared.split_counts_before_filter,
        "n_rows_dropped_by_split": prepared.n_rows_dropped_by_split,
        "dropped_metadata_cols": prepared.dropped_metadata_cols,
        "canonical_features_applied": prepared.canonical_features_applied,
        "feature_selection_branch": prepared.feature_selection_branch,
        "models_requested": models,
        "seeds": seeds,
        "workers": int(args.workers),
        "n_splits": int(args.n_splits),
        "ensemble": {
            "cells": [{k: v for k, v in r.items()} for r in result.records],
            "trained_count": result.trained_count,
            "resumed_count": result.resumed_count,
            "failed": result.failed,
            "wall_time_s": float(result.wall_time_s),
            "sequential_cell_time_s": float(result.sequential_cell_time_s),
            "fresh_sequential_cell_time_s": float(result.sequential_cell_time_s),
            "resumed_cell_time_s": float(result.resumed_cell_time_s),
            "speedup_vs_sum_cell_times": result.speedup,
            "speedup_note": ("fresh-cell speedup only (resumed historic times excluded); "
                             "pool startup ~1s can make tiny LR cells slower pooled"),
            "sequential_benchmark": seq_benchmark,
            "checkpoint": str(out_dir / "checkpoint.jsonl"),
        },
        "threshold": (None if calibrated_threshold is None else float(calibrated_threshold)),
        "threshold_space": "calibrated",
        "threshold_raw_train_cv_oof": (None if result.threshold is None
                                       else float(result.threshold)),
        "threshold_calibrated_train_cv_oof": (
            None if calibrated_threshold is None else float(calibrated_threshold)),
        "threshold_source": result.threshold_source,
        "classical_dev_auc_full_oof": classical_auc,
        "deep_dev_auc": deep_auc,
        "calibrator_provenance": CAL_PROVENANCE,
        "calibrator_warning": CAL_WARNING,
        "calibrators": cal_summary,
        "budget_curve": curve,
        "gate": gate,
        "total_wall_time_s": float(total_wall),
        "artifacts": {
            "checkpoint_jsonl": str(out_dir / "checkpoint.jsonl"),
            "models_dir": str(out_dir / "models"),
            "calibrators_joblib": cal_joblib,
            "calibrators_json": str(cal_json),
            "budget_curve_json": str(out_dir / "budget_curve.json"),
            "gate_decision_json": str(out_dir / "gate_decision.json"),
            "ensemble_manifest_json": str(out_dir / "ensemble_manifest.json"),
            "metrics_json": str(out_dir / "metrics.json"),
        },
        "disclaimer": "Research screening only — not medical diagnosis.",
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")

    summary = {
        "label": tag,
        "synthetic": metrics["synthetic"],
        "wall_time_s": float(total_wall),
        "ensemble_wall_time_s": float(result.wall_time_s),
        "sequential_cell_time_s": float(result.sequential_cell_time_s),
        "fresh_sequential_cell_time_s": float(result.sequential_cell_time_s),
        "resumed_cell_time_s": float(result.resumed_cell_time_s),
        "speedup_vs_sum_cell_times": result.speedup,
        "trained_count": result.trained_count,
        "resumed_count": result.resumed_count,
        "threshold": (None if calibrated_threshold is None else float(calibrated_threshold)),
        "threshold_space": "calibrated",
        "threshold_raw_train_cv_oof": (None if result.threshold is None
                                       else float(result.threshold)),
        "calibrator_provenance": CAL_PROVENANCE,
        "calibrator_warning": CAL_WARNING,
        "classical_dev_auc_full_oof": classical_auc,
        "gate_decision": gate["decision"],
        "budget_rows": [{k: r[k] for k in ("budget", "effective_tier", "effective_seconds_mean",
                                           "roc_auc_mean", "roc_auc_ci95",
                                           "uncertain_band", "n_draws")}
                        for r in curve["rows"]],
        "artifacts_dir": str(out_dir),
        "metrics_json": str(out_dir / "metrics.json"),
        "note": ("SYNTHETIC ONLY — these numbers are not DAIC-WOZ results."
                 if metrics["synthetic"] else
                 "Caller-supplied features CSV; not verified DAIC-WOZ labels."),
    }
    print("\n=== SUMMARY JSON ===")
    print(json.dumps(summary, indent=2, default=str))
    if metrics["synthetic"]:
        print("NOTE: SYNTHETIC ONLY — not DAIC-WOZ results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
