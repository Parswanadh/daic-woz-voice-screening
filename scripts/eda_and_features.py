"""EDA + feature extraction CLI (Agent 2).

Usage (from project root):

    python scripts/eda_and_features.py                       # auto-discover real DAIC-WOZ
    python scripts/eda_and_features.py --data-root ~/DAIC-WOZ --n-files 20
    python scripts/eda_and_features.py --synthetic           # no real data needed

Real mode prints whether the dataset was found, per-split counts and the
PHQ-8 distribution, then extracts features for up to ``--n-files``
participants (one primary wav per participant -- participant-level, no
channel leakage) to ``data/processed/features.csv``.

Label/metadata rules (Agent 1 verified): ``phq8_binary`` is recomputed
as PHQ8 >= 10; the official test split CSV has no labels, so its
``phq8_*`` columns stay blank -- never invent test labels/metrics.
``gender``/``ptsd``/``quality_flag`` in the CSV are metadata, NOT
features: downstream models must select ``FEATURE_NAMES`` columns as X
and use ``participant_id`` as the group key. Known-bad sessions
(318/321/341/362 sync, 373/444 interruptions, 451/458/480 missing
Ellie part) are flagged in ``quality_flag``, not silently dropped.

Synthetic mode generates 4 short wavs (2 low/slow/paused "depressed-like"
proxy patterns, 2 brighter/faster ones) with *fake* labels, extracts the
same features and writes the same CSV, so the whole pipeline -- and
Agents 3/4/5 -- are verifiable before real data is mounted. Synthetic
rows are marked ``label_source=synthetic_fake``; never report them as
real-data metrics. No real audio is ever written by this script.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import (  # noqa: E402
    candidate_roots,
    discover_daic_woz_root,
    find_participant_overlap,
    load_participants,
    load_splits,
    split_count_warnings,
)
from src.features.audio_features import (  # noqa: E402
    FEATURE_NAMES,
    LIBROSA_AVAILABLE,
    extract_features,
    make_synthetic_wav,
)

META_COLUMNS = ["participant_id", "split", "channel", "phq8_score", "phq8_binary",
                "gender", "ptsd", "quality_flag", "label_source"]
KEY_FEATURES = ["duration_sec", "f0_median", "rms_mean", "pause_ratio",
                "words_per_sec", "participant_only_applied"]


def _write_features_csv(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = META_COLUMNS + FEATURE_NAMES
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _phq_summary(label: str, records) -> None:
    scores = [r.phq8_score for r in records if r.phq8_score is not None]
    bins = [r.phq8_binary for r in records if r.phq8_binary is not None]
    if not scores:
        print(f"  {label}: n={len(records)} (no PHQ scores)")
        return
    print(f"  {label}: n={len(records)}  PHQ-8 mean={statistics.mean(scores):.2f} "
          f"median={statistics.median(scores):.1f} min={min(scores):.0f} max={max(scores):.0f} "
          f"binary_positive={sum(bins)}/{len(bins) if bins else 0}")


def _extract_rows(people, label_source: str = "real") -> list[dict]:
    rows: list[dict] = []
    for person in people:
        wav = person.primary_wav
        if wav is None:
            continue
        channel = next((c for c, p in person.wav_paths.items() if p == wav), "")
        try:
            feats, _names = extract_features(wav, person.transcript_path)
        except Exception as exc:  # keep EDA going; report the bad file loudly
            print(f"  WARNING: skipping {wav.name}: {exc}", file=sys.stderr)
            continue
        rows.append({
            "participant_id": person.participant_id,
            "split": person.split or "",
            "channel": channel,
            "phq8_score": "" if person.phq8_score is None else person.phq8_score,
            "phq8_binary": "" if person.phq8_binary is None else person.phq8_binary,
            "gender": person.gender or "",
            "ptsd": "" if person.ptsd is None else person.ptsd,
            "quality_flag": person.quality_flag or "",
            "label_source": label_source,
            **feats,
        })
    return rows


def _print_group_means(rows: list[dict], group_key: str) -> None:
    groups: dict = {}
    for r in rows:
        groups.setdefault(r[group_key], []).append(r)
    for key in sorted(groups, key=str):
        grp = groups[key]
        parts = ", ".join(f"{k}={statistics.mean(float(g[k]) for g in grp):.3f}" for k in KEY_FEATURES)
        print(f"  {group_key}={key} (n={len(grp)}): {parts}")


# --------------------------------------------------------------------------
# Synthetic mode
# --------------------------------------------------------------------------
_SYNTHETIC_SPEC = [
    # id, freq, amp, tone_sec, pause_sec, duration, fake PHQ-8, fake binary
    (9001, 110.0, 0.25, 0.5, 0.6, 3.0, 18, 1),   # low, quiet, long pauses
    (9002, 135.0, 0.30, 0.6, 0.5, 3.0, 15, 1),   # low, quiet, paused
    (9003, 260.0, 0.70, 1.5, 0.1, 3.0, 4, 0),    # brighter, louder, fluent
    (9004, 300.0, 0.60, 1.8, 0.1, 3.0, 6, 0),    # brighter, louder, fluent
]


def run_synthetic(out: Path, synth_dir: Path) -> int:
    print("SYNTHETIC MODE: generating 4 fake wavs (no real DAIC-WOZ data used).")
    print("Fake labels are for pipeline verification only -- not real metrics.")
    synth_dir.mkdir(parents=True, exist_ok=True)
    rows_meta = []
    for pid, freq, amp, tone, pause, dur, phq, binary in _SYNTHETIC_SPEC:
        wav = make_synthetic_wav(
            synth_dir / f"{pid}_P.wav", frequency_hz=freq, duration_sec=dur,
            amplitude=amp, tone_sec=tone, pause_sec=pause)
        rows_meta.append((pid, wav, phq, binary, freq, amp, pause))
        print(f"  synthetic {wav.name}: freq={freq:.0f}Hz amp={amp} pause={pause}s fake_PHQ8={phq} binary={binary}")
    rows: list[dict] = []
    for pid, wav, phq, binary, _freq, _amp, _pause in rows_meta:
        feats, _names = extract_features(wav, None)
        rows.append({
            "participant_id": pid, "split": "synthetic", "channel": "P",
            "phq8_score": phq, "phq8_binary": binary, "gender": "", "ptsd": "",
            "quality_flag": "", "label_source": "synthetic_fake", **feats,
        })
    _write_features_csv(rows, out)
    print(f"\nWrote {len(rows)} rows x {len(FEATURE_NAMES)} features -> {out}")
    print("\nMean key features by fake binary label (synthetic_fake):")
    _print_group_means(rows, "phq8_binary")
    print("\nPer-row key features:")
    for r in rows:
        print(f"  id={r['participant_id']} phq={r['phq8_score']} binary={r['phq8_binary']} "
              + " ".join(f"{k}={float(r[k]):.3f}" for k in KEY_FEATURES))
    return 0


# --------------------------------------------------------------------------
# Real mode
# --------------------------------------------------------------------------
def run_real(data_root_arg: str | None, out: Path, n_files: int) -> int:
    print(f"Feature backend: {'librosa' if LIBROSA_AVAILABLE else 'numpy fallback (librosa not installed; pip install librosa soundfile for the librosa backend)'}")
    root = discover_daic_woz_root(data_root_arg)
    if root is None:
        print("\nDAIC-WOZ dataset NOT FOUND.")
        print("Searched (in order):")
        for cand in candidate_roots(data_root_arg):
            print(f"  - {cand}")
        print("  - ~/Downloads/**/DAIC* (depth 3)")
        print("  - ~/projects/**/DAIC-WOZ* (depth 4)")
        print("\nFix: set DAIC_WOZ_PATH=/path/to/DAIC-WOZ, pass --data-root, "
              "or place the dataset under data/raw/.")
        print("Re-run with --synthetic to verify the pipeline without real data.")
        _write_features_csv([], out)
        print(f"\nWrote header-only features.csv ({len(FEATURE_NAMES)} feature columns) -> {out}")
        return 2

    print(f"\nDAIC-WOZ dataset FOUND at: {root}")
    splits = load_splits(root)
    people = load_participants(root, splits)
    overlap = find_participant_overlap(splits)
    with_wav = [p for p in people if p.primary_wav is not None]
    with_transcript = [p for p in people if p.transcript_path is not None]
    print(f"\nParticipants: {len(people)} total | with wav: {len(with_wav)} | with transcript: {len(with_transcript)}")
    print("Per-split counts + PHQ-8 distribution:")
    for split_name in ("train", "dev", "test"):
        ids = {r['participant_id'] for r in splits[split_name]}
        recs = [p for p in people if p.participant_id in ids]
        _phq_summary(split_name, recs)
    _phq_summary("ALL", people)
    for warning in split_count_warnings(splits):
        print(f"  NOTE: split size differs from official 107/35/47 -- {warning}")
    flagged = [p for p in people if p.quality_flag]
    if flagged:
        print(f"Known-bad sessions flagged ({len(flagged)}): "
              + ", ".join(f"{p.participant_id}({p.quality_flag})" for p in flagged))
    n_covarep = sum(1 for p in people if p.covarep_path is not None)
    if n_covarep:
        print(f"COVAREP files present for {n_covarep} participants (indexed; respect VUV=0 if used).")
    if overlap:
        print(f"\nWARNING: participant(s) in multiple splits (leakage!): {sorted(overlap)}")
    else:
        print("\nParticipant overlap across splits: none (participant-level splits OK)")

    selected = with_wav[:n_files] if n_files > 0 else with_wav
    print(f"\nExtracting features for {len(selected)} participants (primary wav each)...")
    rows = _extract_rows(selected, label_source="real")
    _write_features_csv(rows, out)
    print(f"\nWrote {len(rows)} rows x {len(FEATURE_NAMES)} features -> {out}")
    if rows:
        print("\nMean key features by PHQ binary:")
        _print_group_means(rows, "phq8_binary")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", default=None,
                        help="DAIC-WOZ root (else $DAIC_WOZ_PATH / auto-discovery)")
    parser.add_argument("--synthetic", action="store_true",
                        help="generate 4 synthetic wavs with fake labels (no real data needed)")
    parser.add_argument("--n-files", type=int, default=20,
                        help="max participants to extract in real mode (0 = all)")
    parser.add_argument("--out", default=None,
                        help="output CSV (default: <project>/data/processed/features.csv)")
    parser.add_argument("--synth-dir", default=None,
                        help="synthetic wav dir (default: <project>/data/processed/synthetic_wavs)")
    args = parser.parse_args(argv)

    out = Path(args.out) if args.out else PROJECT_ROOT / "data" / "processed" / "features.csv"
    if args.synthetic:
        synth_dir = Path(args.synth_dir) if args.synth_dir else PROJECT_ROOT / "data" / "processed" / "synthetic_wavs"
        return run_synthetic(out, synth_dir)
    return run_real(args.data_root, out, args.n_files)


if __name__ == "__main__":
    raise SystemExit(main())
