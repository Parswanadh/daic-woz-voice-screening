#!/usr/bin/env python3
"""Aggregate window-level features (parallel_windows) to participant level.

Reads outputs/parallel_windows/features.csv (one row per 5-10s window),
averages the 119 canonical FEATURE_NAMES per participant, keeps participant
metadata (split/phq8_score/phq8_binary/gender) from the first row, and writes
features_participant.csv in the Round-1 Agent-2 schema that
scripts/train_classical.py + the serving predictor (whole-file features)
expect. Participant is the group key; no window crosses participants.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features.audio_features import FEATURE_NAMES  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", default="outputs/parallel_windows/features.csv")
    ap.add_argument("--out", default="outputs/parallel_windows/features_participant.csv")
    args = ap.parse_args()
    df = pd.read_csv(args.features)
    missing = [c for c in FEATURE_NAMES if c not in df.columns]
    if missing:
        raise SystemExit(f"missing canonical features: {missing[:5]}... ({len(missing)})")
    meta_cols = [c for c in ("participant_id", "split", "phq8_score", "phq8_binary", "gender", "backend") if c in df.columns]
    agg = df.groupby("participant_id", sort=True)[FEATURE_NAMES].mean().reset_index()
    meta = df.groupby("participant_id", sort=True)[[c for c in meta_cols if c != "participant_id"]].first().reset_index()
    out = meta.merge(agg, on="participant_id", how="inner")
    cols = meta_cols + [c for c in FEATURE_NAMES]
    out = out[[c for c in cols if c in out.columns]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} participants x {len(FEATURE_NAMES)} features")
    if "split" in out.columns and "phq8_binary" in out.columns:
        print(out.groupby(["split", "phq8_binary"]).size().to_dict())


if __name__ == "__main__":
    main()
