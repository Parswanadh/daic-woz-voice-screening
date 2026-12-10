#!/usr/bin/env python3
"""End-to-end training orchestration (Agent 5).

Modes
-----
--synthetic : ALWAYS available. Generates deterministic synthetic wavs
              (quiet/monotone/pause-heavy vs bright/lively fixtures),
              extracts the stdlib acoustic features, trains a small
              LogisticRegression pipeline, saves
              ``models/synthetic_fallback.joblib`` and reports participant-
              level synthetic metrics.  Proves the plumbing only -- the
              numbers say nothing about real depression acoustics.
--real      : requires real DAIC-WOZ (see README for placement). Orchestrates
              the landed CLIs as subprocesses: Agent 2 feature extraction
              (scripts/eda_and_features.py) -> Agent 3 classical training
              (scripts/train_classical.py) -> models/classical.joblib.
              Deep training (Agent 4, scripts/train_deep.py) needs a
              mel/embeddings .npz and is guidance-only under --deep.
              Official split CSVs are 107/35/47 participant-disjoint; the
              official test CSV has NO labels (ID+gender only) -- never
              fabricate test metrics. Binary labels must be recomputed as
              PHQ8>=10 (some copies mislabel ID 409).
(auto)      : real DAIC-WOZ if discovered, else synthetic with a loud note.

Real-data discovery: $DAIC_WOZ_PATH, then <root>/data/raw, <root>/data,
~/Downloads (shallow), and ~/projects/**/DAIC-WOZ* (bounded walk).  A
candidate counts only if it contains split CSVs or participant wavs.
NEVER reports real-data metrics unless real data was actually found.
"""
from __future__ import annotations

import argparse
import glob as globmod
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MODELS_DIR = PROJECT_ROOT / "models"
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic_smoke"


# --------------------------------------------------------------------------
# Real DAIC-WOZ discovery
# --------------------------------------------------------------------------
def _looks_like_daic_woz(candidate: Path) -> bool:
    """Strict marker check (a loose `**/*_P.wav` falsely matched this repo's
    own synthetic wavs under data/processed/ and truncated features.csv)."""
    if not candidate.is_dir():
        return False
    if list(candidate.glob("*_split.csv")):
        return True
    direct_wavs = list(candidate.glob("*_P.wav")) + list(candidate.glob("*_AUDIO.wav"))
    if len(direct_wavs) >= 10:
        return True
    # Dataset nested one level down in a DAIC-named subdir.
    try:
        for child in candidate.iterdir():
            if child.is_dir() and "daic" in child.name.lower() and list(child.glob("*_split.csv")):
                return True
    except Exception:
        pass
    return False


_SKIP_WALK_DIRS = {"node_modules", ".git", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache"}


def _bounded_projects_glob(home: Path, max_depth: int = 3, limit: int = 20) -> list[Path]:
    """Depth-bounded ~/projects/**/DAIC-WOZ* search (a recursive glob over a
    tree containing node_modules took >2 min in practice -- do not reintroduce)."""
    hits: list[Path] = []
    base = home / "projects"
    if not base.is_dir():
        return hits
    stack: list[tuple[Path, int]] = [(base, 0)]
    while stack and len(hits) < limit:
        current, depth = stack.pop()
        if depth > max_depth:
            continue
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except Exception:
            continue
        for entry in entries:
            if entry.name in _SKIP_WALK_DIRS:
                continue
            if entry.is_dir() and entry.name.lower().startswith(("daic-woz", "daic_woz", "daicwoz")):
                hits.append(entry)
            elif entry.is_dir() and depth < max_depth:
                stack.append((entry, depth + 1))
    return hits


def discover_daic_woz(root: Path = PROJECT_ROOT) -> Optional[Path]:
    """Bounded auto-discovery per CONTRACT.md. Returns None if not found.

    Prefers Agent 2's canonical ``src.data.loader.discover_daic_woz_root``
    (bounded walk, recomputes y=PHQ8>=10 downstream, handles label-less test
    CSV); falls back to a local bounded search if that import fails.
    """
    try:
        from src.data.loader import discover_daic_woz_root

        found = discover_daic_woz_root(None)
        if found is not None and _looks_like_daic_woz(Path(found)):
            return Path(found)
        # Agent 2 discovery can loosely match this repo's own data/ tree
        # (synthetic *_P.wav fixtures); fall through to the strict local check.
    except Exception:
        pass

    candidates: list[Path] = []
    env_val = os.environ.get("DAIC_WOZ_PATH")
    if env_val:
        env_path = Path(env_val).expanduser()
        if env_path.is_dir():
            return env_path  # explicit user pointer wins over marker heuristics
        candidates.append(env_path)
    candidates += [root / "data" / "raw", root / "data", root]
    home = Path.home()
    candidates += [home / "Downloads", home / "Downloads" / "DAIC-WOZ", home / "Downloads" / "DAIC_WOZ"]
    candidates += _bounded_projects_glob(home)
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand.resolve()) if cand.exists() else str(cand)
        if key in seen:
            continue
        seen.add(key)
        try:
            if _looks_like_daic_woz(cand):
                return cand
        except Exception:
            continue
    return None


# --------------------------------------------------------------------------
# Synthetic fallback training (plumbing proof; labelled SYNTHETIC everywhere)
# --------------------------------------------------------------------------
def run_synthetic_training(
    n_participants_per_class: int = 12,
    output_dir: Path = MODELS_DIR,
    synthetic_dir: Path = SYNTHETIC_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from src.evaluation.metrics import classification_metrics, participant_level_train_test_split
    from src.evaluation.predictor import FEATURE_NAMES, extract_simple_features, make_synthetic_wav

    synthetic_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    wav_by_participant: dict[int, Path] = {}
    pid = 0
    for label, depressed in ((0, False), (1, True)):
        for i in range(int(n_participants_per_class)):
            pid += 1
            wav = synthetic_dir / f"synthetic_{'dep' if depressed else 'ctl'}_{i:02d}_P.wav"
            make_synthetic_wav(wav, depressed_like=depressed, seed=int(seed) + pid * 17, seconds=3.0)
            feats = extract_simple_features(wav)
            rows.append({"participant": pid, "label": label, **{k: feats[k] for k in FEATURE_NAMES}})
            wav_by_participant[pid] = wav

    X = np.array([[r[k] for k in FEATURE_NAMES] for r in rows], dtype=float)
    y = np.array([r["label"] for r in rows], dtype=int)
    groups = np.array([r["participant"] for r in rows], dtype=int)
    train_idx, test_idx = participant_level_train_test_split(groups, y, test_size=0.25, random_state=42)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X[train_idx], y[train_idx])

    def _metrics(idx) -> dict[str, Any]:
        prob = model.predict_proba(X[idx])[:, list(model.classes_).index(1)] if hasattr(model, "predict_proba") else None
        pred = model.predict(X[idx])
        return classification_metrics(y[idx], pred, prob)

    held_out = _metrics(test_idx)
    train_metrics = _metrics(train_idx)
    overlap = int(len(set(groups[train_idx].tolist()) & set(groups[test_idx].tolist())))

    bundle = {
        "model": model,
        "features": list(FEATURE_NAMES),
        "model_name": "synthetic_fallback_logistic_regression",
        "trained_on": "SYNTHETIC",
        "note": "Trained ONLY on synthetic fixture tones to prove end-to-end plumbing. Not a real depression model.",
    }
    bundle_path = output_dir / "synthetic_fallback.joblib"
    joblib.dump(bundle, str(bundle_path))

    sample_wav = wav_by_participant[rows[0]["participant"]]
    return {
        "mode": "synthetic",
        "label": "SYNTHETIC FIXTURES ONLY — not real DAIC-WOZ data, not real speech, no clinical meaning",
        "n_participants": int(pid),
        "n_train_participants": int(len(set(groups[train_idx].tolist()))),
        "n_test_participants": int(len(set(groups[test_idx].tolist()))),
        "participant_overlap_train_test": overlap,
        "features": list(FEATURE_NAMES),
        "model_path": str(bundle_path),
        "metrics_train_synthetic": train_metrics,
        "metrics_heldout_synthetic": held_out,
        "example_wav": str(sample_wav),
    }


# --------------------------------------------------------------------------
# Real-data training: subprocess orchestration of Agent 2 + Agent 3 scripts
# (their landed CLIs are the stable interface -- no invented call signatures)
# --------------------------------------------------------------------------
def _run_step(cmd: list[str]) -> dict[str, Any]:
    import subprocess

    try:
        proc = subprocess.run(
            [sys.executable, *cmd],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=3600,
            check=False,
        )
        return {
            "cmd": " ".join(cmd),
            "returncode": proc.returncode,
            "stdout_tail": (proc.stdout or "")[-1500:],
            "stderr_tail": (proc.stderr or "")[-1500:],
        }
    except Exception as exc:
        return {"cmd": " ".join(cmd), "returncode": None, "error": f"{type(exc).__name__}: {exc}"}


def run_real_training(
    data_root: Path,
    output_dir: Path,
    deep: bool = False,
    features_csv: Optional[Path] = None,
    skip_feature_extraction: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    steps: list[dict[str, Any]] = []
    trained: list[str] = []
    notes: list[str] = []

    features_path = features_csv or (PROJECT_ROOT / "data" / "processed" / "features.csv")

    # Step 1 (Agent 2): extract features from raw DAIC-WOZ, unless the caller
    # already produced a feature table.
    eda_script = PROJECT_ROOT / "scripts" / "eda_and_features.py"
    if skip_feature_extraction:
        notes.append("feature extraction skipped by caller; using existing feature table.")
    elif eda_script.is_file():
        step = _run_step([str(eda_script), "--data-root", str(data_root), "--out", str(features_path)])
        steps.append(step)
        if step.get("returncode") != 0:
            notes.append(f"feature extraction step failed (rc={step.get('returncode')}); see steps.")
    else:
        notes.append("scripts/eda_and_features.py not found; assuming a feature table already exists.")

    n_feature_lines = 0
    if features_path.is_file():
        try:
            n_feature_lines = sum(1 for _ in features_path.open(encoding="utf-8", errors="ignore"))
        except Exception:
            n_feature_lines = 0
    if n_feature_lines < 2:
        raise RuntimeError(
            f"Real DAIC-WOZ found at {data_root}, but no usable feature table at {features_path} "
            f"({n_feature_lines} line(s); header-only means extraction produced no participants). "
            "Notes: " + " ".join(notes)
        )

    # Step 2 (Agent 3): classical training on the Agent 2 feature table.
    classical_script = PROJECT_ROOT / "scripts" / "train_classical.py"
    classical_done = False
    if classical_script.is_file():
        step = _run_step(
            [
                str(classical_script),
                "--features",
                str(features_path),
                "--model-out",
                str(output_dir / "classical.joblib"),
                "--metrics-out",
                str(output_dir / "metrics_classical.json"),
            ]
        )
        steps.append(step)
        if step.get("returncode") == 0 and (output_dir / "classical.joblib").is_file():
            classical_done = True
            trained.append("scripts/train_classical.py")
        else:
            notes.append(f"classical training step failed (rc={step.get('returncode')}); see steps.")
    else:
        notes.append("scripts/train_classical.py not found (Agent 3 code not landed yet).")

    # Step 3 (Agent 4, opt-in): train_deep.py needs a mel/embeddings .npz (or a
    # participant_id,label CSV), which the Agent 2 table is not -- so --deep
    # only records guidance instead of launching a mismatched run.
    if deep:
        notes.append(
            "deep training NOT auto-run: scripts/train_deep.py expects a mel/embeddings .npz "
            "(keys X,y,participant_id) or a participant_id,label CSV, neither of which the "
            "Agent 2 feature table is. Prepare that artefact and run "
            "`python scripts/train_deep.py --features <path.npz>` directly (Agent 4 owns it)."
        )
    else:
        notes.append("deep training skipped (pass --deep for guidance; classical model is the default deliverable).")

    if not classical_done:
        raise RuntimeError(
            "Real DAIC-WOZ was found but classical training did not produce a model. "
            + " ".join(notes)
        )
    return {
        "mode": "real",
        "data_root": str(data_root),
        "features_csv": str(features_path),
        "trained_via": trained,
        "output_dir": str(output_dir),
        "model_path": str(output_dir / "classical.joblib"),
        "steps": steps,
        "notes": notes,
    }


def verify_with_prediction(summary: dict[str, Any]) -> dict[str, Any]:
    """Run the CONTRACT predictor once on a sample wav as an end-to-end check."""
    from src.evaluation.predictor import predict_audio

    candidate: Optional[Path] = None
    if summary.get("mode") == "synthetic" and summary.get("example_wav"):
        candidate = Path(summary["example_wav"])
    elif summary.get("data_root"):
        hits = sorted(Path(summary["data_root"]).glob("**/*_P.wav"))
        candidate = hits[0] if hits else None
    if candidate is None or not candidate.is_file():
        return {"verified": False, "reason": "no sample wav available for verification prediction"}
    try:
        pred = predict_audio(candidate)
        return {
            "verified": pred.get("status") == "ok",
            "wav": str(candidate),
            "depression_prob": pred.get("depression_prob"),
            "depression_label": pred.get("depression_label"),
            "model_name": pred.get("model_name"),
            "status": pred.get("status"),
        }
    except Exception as exc:
        return {"verified": False, "wav": str(candidate), "reason": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train DAIC-WOZ screening pipeline (synthetic fallback or real data).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true", help="Force synthetic-fixture training (plumbing proof only)")
    mode.add_argument("--real", action="store_true", help="Require real DAIC-WOZ data; fail loudly if not found")
    parser.add_argument("--data-root", default=None, help="Explicit DAIC-WOZ root (overrides $DAIC_WOZ_PATH discovery)")
    parser.add_argument("--output-dir", default=str(MODELS_DIR), help="Where trained bundles are written (default models/)")
    parser.add_argument("--deep", action="store_true", help="Also attempt the Agent 4 deep trainer in real mode")
    parser.add_argument("--features", default=None, help="Existing Agent 2 feature CSV for real mode (default data/processed/features.csv)")
    parser.add_argument("--skip-feature-extraction", action="store_true", help="Real mode: do not re-run scripts/eda_and_features.py; use --features as-is")
    parser.add_argument("--n-per-class", type=int, default=12, help="Synthetic participants per class (default 12)")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    # --synthetic must stay fast/offline: never walk the filesystem for it.
    if args.data_root:
        discovered = Path(args.data_root).expanduser()
    elif args.synthetic:
        discovered = None
    else:
        discovered = discover_daic_woz()
    if args.data_root and not _looks_like_daic_woz(discovered):
        print(f"warning: --data-root {discovered} does not look like DAIC-WOZ (no *_split.csv / *_P.wav found)", file=sys.stderr)

    summary: dict[str, Any]
    if args.synthetic:
        summary = run_synthetic_training(n_participants_per_class=args.n_per_class, output_dir=output_dir)
    elif args.real:
        if discovered is None:
            print(
                "error: real DAIC-WOZ not found. Place it per README (data/raw layout) "
                "or set $DAIC_WOZ_PATH, then re-run. Refusing to fabricate real-data results.",
                file=sys.stderr,
            )
            return 2
        try:
            summary = run_real_training(
                discovered,
                output_dir,
                deep=args.deep,
                features_csv=Path(args.features).expanduser() if args.features else None,
                skip_feature_extraction=args.skip_feature_extraction,
            )
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3
    else:  # auto
        if discovered is not None:
            print(f"Real DAIC-WOZ discovered at {discovered} — attempting real training…", file=sys.stderr)
            try:
                summary = run_real_training(
                    discovered,
                    output_dir,
                    deep=args.deep,
                    features_csv=Path(args.features).expanduser() if args.features else None,
                    skip_feature_extraction=args.skip_feature_extraction,
                )
            except RuntimeError as exc:
                print(f"warning: real training unavailable ({exc}); falling back to SYNTHETIC plumbing run.", file=sys.stderr)
                summary = run_synthetic_training(n_participants_per_class=args.n_per_class, output_dir=output_dir)
                summary["real_data_found_but_unused"] = str(discovered)
        else:
            print("No real DAIC-WOZ found (checked $DAIC_WOZ_PATH, data/raw, data/, ~/Downloads, ~/projects/**/DAIC-WOZ*). Running SYNTHETIC plumbing training.", file=sys.stderr)
            summary = run_synthetic_training(n_participants_per_class=args.n_per_class, output_dir=output_dir)

    summary["verification_prediction"] = verify_with_prediction(summary)
    summary["disclaimer"] = "Research screening only — not medical diagnosis."

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "training_summary.json"
    try:
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        summary["_summary_written_to"] = str(summary_path)
    except Exception as exc:
        print(f"warning: could not write {summary_path}: {exc}", file=sys.stderr)

    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
