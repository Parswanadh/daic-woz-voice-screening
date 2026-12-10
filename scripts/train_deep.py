#!/usr/bin/env python3
"""Train deep-audio (and embedding-head) models for DAIC-WOZ. Agent 4.

Modes (exactly one; default --synthetic with a warning):
  --synthetic            Generated waveforms (class-conditional tones/noise)
                         -> log-mel. Participant-level split. Smoke-runnable
                         on CPU in <2 min. SYNTHETIC METRICS ARE MEANINGLESS
                         for depression -- they only prove the pipeline runs.
  --features PATH        .npz with X (N,n_mels,T) or (N,D), y, participant ids
                         (keys: X|x|mel|features, y|label|labels,
                         participant_id|participant_ids|groups|ids; optional
                         valence/arousal/phq8) -- or a .csv with columns
                         participant_id,label,<numeric features...>.
  --embeddings PATH      .npz like --features but X is (N,D) frozen
                         embeddings (e.g. wav2vec2 pooled). Trains the
                         sklearn EmbeddingHead (no torch needed).

Backends: torch mel-CNN if torch is installed (sklearn-free training loop
with BCE + valence/arousal MSE heads and EarlyStopper patience), otherwise
an sklearn LogisticRegression head over mel-stats/embeddings. If neither
torch nor sklearn is available the script writes an "unavailable" metrics
file and exits 0 (degraded, not crashed) -- check ``status`` in the JSON.

Metrics are participant-level: segment probs are averaged per Participant_ID
before scoring (no frame/segment leakage across folds). The metrics JSON
records the exact split participant-id lists so Agent 5 can compare backends
under identical splits (adoption gate: frozen-SSL probe ships only if it
beats the classical Tier-1 on dev under the same splits; no official-test
metrics are ever computed here without legitimate labels in the input).
Early stopping for
the sklearn path is a documented no-op (single closed-form fit); the torch
path monitors validation loss with ``--patience``.

Output: metrics JSON (default src/models/metrics_deep.json) + stdout summary.
Exit codes: 0 = trained or gracefully unavailable; 2 = bad input path/shape.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "src" / "models"
sys.path.insert(0, str(MODELS_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

import deep_audio  # noqa: E402
from deep_audio import (  # noqa: E402
    DISCLAIMER, EarlyStopper, EmbeddingHead, group_participant_split,
    load_wav_mono, log_mel_spectrogram, mel_stats_vector, available_backends,
)


def _metrics_for(y_true, prob, ids, valence_true=None, valence_pred=None,
                 arousal_true=None, arousal_pred=None) -> dict:
    """Participant-aggregated classification (+ optional VA regression) metrics."""
    from collections import defaultdict
    by_id: dict = defaultdict(list)
    label_of: dict = {}
    for yt, p, pid in zip(y_true, prob, ids):
        by_id[str(pid)].append(float(p))
        label_of[str(pid)] = int(yt)
    pids = sorted(by_id)
    yt = [label_of[p] for p in pids]
    pp = [sum(by_id[p]) / len(by_id[p]) for p in pids]
    pred = [1 if p >= 0.5 else 0 for p in pp]
    n = len(yt)
    acc = sum(int(a == b) for a, b in zip(yt, pred)) / n if n else 0.0
    tp = sum(1 for a, b in zip(yt, pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(yt, pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(yt, pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(yt, pred) if a == 1 and b == 0)
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tpr
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    out = {
        "n_participants": int(n), "accuracy": float(acc),
        "balanced_accuracy": float(0.5 * (tpr + tnr)),
        "f1": float(f1), "precision": float(prec), "recall": float(rec),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }
    # AUC by rank (Mann-Whitney), no sklearn dependency for the metric itself
    pos = [p for a, p in zip(yt, pp) if a == 1]
    neg = [p for a, p in zip(yt, pp) if a == 0]
    if pos and neg:
        wins = 0.0
        for p in pos:
            for q in neg:
                wins += 1.0 if p > q else (0.5 if p == q else 0.0)
        out["auc"] = float(wins / (len(pos) * len(neg)))
    # log-loss
    import math
    out["logloss"] = float(-sum(
        (a * math.log(max(p, 1e-7)) + (1 - a) * math.log(max(1 - p, 1e-7)))
        for a, p in zip(yt, pp)) / n) if n else None
    if valence_true is not None and valence_pred is not None:
        out["valence_mae"] = float(sum(abs(float(a) - float(b))
                                       for a, b in zip(valence_true, valence_pred)) / len(valence_true))
    if arousal_true is not None and arousal_pred is not None:
        out["arousal_mae"] = float(sum(abs(float(a) - float(b))
                                       for a, b in zip(arousal_true, arousal_pred)) / len(arousal_true))
    return out


def _split_indices(ids, seed, val_frac=0.2, test_frac=0.2):
    train_ids, val_ids, test_ids = group_participant_split(ids, seed=seed,
                                                           val_frac=val_frac, test_frac=test_frac)
    idx = {s: [i for i, pid in enumerate(ids) if str(pid) == s] for s in set(map(str, ids))}
    def flat(group):
        out = []
        for s in group:
            out.extend(idx.get(s, []))
        return sorted(out)
    return flat(train_ids), flat(val_ids), flat(test_ids), {
        "train_participants": len(train_ids), "val_participants": len(val_ids),
        "test_participants": len(test_ids),
        "train_ids": sorted(train_ids), "val_ids": sorted(val_ids),
        "test_ids": sorted(test_ids),
        "overlap": bool(set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids)
                        or set(val_ids) & set(test_ids)),
    }


# ---------------------------------------------------------------- synthetic
def make_synthetic_dataset(n_participants=24, segments_per=3, seed=0, seconds=2.0, sr=16000):
    """Class-conditional synthetic waveforms -> log-mels. Returns dict of arrays.

    Depressed-like: lower fundamental, flatter amplitude/spectral variation,
    more pauses. Not-depressed-like: brighter, more variable. This is a
    pipeline fixture, NOT a depression model -- labels are invented here.
    """
    import numpy as np
    rng = np.random.default_rng(int(seed))
    mels, labels, ids, phqs, vals, ars = [], [], [], [], [], []
    t = np.arange(int(seconds * sr)) / float(sr)
    labels_pid = [i % 2 for i in range(n_participants)]
    rng.shuffle(labels_pid)
    for pid in range(n_participants):
        y_dep = int(labels_pid[pid])
        phq = float(np.clip(rng.normal(16 if y_dep else 5, 3), 0, 24))
        base = (rng.uniform(95, 130) if y_dep else rng.uniform(140, 210))
        for _seg in range(segments_per):
            env = 0.7 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * t + rng.uniform(0, 6))
            if y_dep:  # flatter envelope + pauses
                env = 0.85 + 0.15 * np.sin(2 * np.pi * 0.4 * t)
                pause = (np.sin(2 * np.pi * 0.5 * t + pid) > 0.6)
                env = np.where(pause, env * 0.05, env)
            wave = (np.sin(2 * np.pi * base * t)
                    + 0.5 * np.sin(2 * np.pi * 2 * base * t)
                    + 0.25 * np.sin(2 * np.pi * 3.7 * base * t)) * env
            wave += rng.normal(0, 0.03 if y_dep else 0.08, size=len(t))
            wave = (wave / (np.max(np.abs(wave)) + 1e-12) * 0.6).astype(np.float32)
            mels.append(log_mel_spectrogram(wave, sr=sr))
            labels.append(y_dep); ids.append(pid); phqs.append(phq)
            vals.append(float(np.clip((0.45 if y_dep == 0 else -0.45) + rng.normal(0, 0.15), -1, 1)))
            ars.append(float(np.clip((0.35 if y_dep else 0.65) + rng.normal(0, 0.1), 0, 1)))
    import numpy as np
    return {"X_mel": mels, "y": labels, "ids": ids, "phq8": phqs,
            "valence": vals, "arousal": ars, "synthetic": True}


# ------------------------------------------------------------------- loading
def load_npz_dataset(path: str) -> dict:
    import numpy as np
    z = np.load(path, allow_pickle=True)
    keys = set(z.files)
    def pick(*names, required=True):
        for n in names:
            if n in keys:
                return z[n]
        if required:
            raise ValueError(f"{path} missing key among {names}; has {sorted(keys)}")
        return None
    X = pick("X", "x", "mel", "features", "embeddings")
    y = pick("y", "label", "labels")
    ids = pick("participant_id", "participant_ids", "groups", "ids", "group")
    return {"X": X, "y": np.asarray(y).reshape(-1), "ids": np.asarray(ids).reshape(-1),
            "valence": pick("valence", required=False), "arousal": pick("arousal", required=False),
            "phq8": pick("phq8", "phq", required=False), "synthetic": False}


def load_csv_features(path: str) -> dict:
    import numpy as np
    import csv as _csv
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(_csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty csv: {path}")
    cols = list(rows[0].keys())
    id_col = next((c for c in cols if c.lower() in ("participant_id", "participant", "id")), None)
    y_col = next((c for c in cols if c.lower() in ("label", "y", "depression")), None)
    if id_col is None or y_col is None:
        raise ValueError(f"csv needs participant_id + label columns; got {cols}")
    feat_cols = [c for c in cols if c not in (id_col, y_col)]
    X = np.array([[float(r[c]) for c in feat_cols] for r in rows], dtype=np.float32)
    return {"X": X, "y": np.array([int(float(r[y_col])) for r in rows]),
            "ids": np.array([r[id_col] for r in rows]), "valence": None,
            "arousal": None, "phq8": None, "synthetic": False}


# ------------------------------------------------------------------ training
def train_torch_cnn(train_mels, y_tr, va_tr, ar_tr, phq_tr, val_mels, y_va, va_va, ar_va,
                    epochs, patience, seed, device_name, fixed_t=96):
    """Sketch-quality torch loop: BCE(dep) + MSE(valence,arousal,phq), early stop
    on val BCE. Returns (model_wrapper, history) or raises OptionalDependencyError."""
    import numpy as np
    import torch
    from deep_audio import build_mel_cnn, normalize_mel
    torch.manual_seed(int(seed))

    def prep(mels):
        out = []
        for m in mels:
            mm = normalize_mel(m)
            if mm.shape[1] != fixed_t:  # linear time-resize to fixed T (documented)
                xp = np.linspace(0, mm.shape[1] - 1, fixed_t)
                mm = np.stack([np.interp(xp, np.arange(mm.shape[1]), row) for row in mm]).astype(np.float32)
            out.append(mm)
        return torch.from_numpy(np.stack(out)[:, None, :, :])

    Xtr, Xva = prep(train_mels), prep(val_mels)
    ytr = torch.from_numpy(np.asarray(y_tr, dtype=np.float32))
    yva = torch.from_numpy(np.asarray(y_va, dtype=np.float32))
    vtr = torch.from_numpy(np.asarray(va_tr, dtype=np.float32))
    atr = torch.from_numpy(np.asarray(ar_tr, dtype=np.float32))
    ptr = torch.from_numpy(np.asarray(phq_tr, dtype=np.float32))
    vva = torch.from_numpy(np.asarray(va_va, dtype=np.float32))
    ava = torch.from_numpy(np.array(ar_va, dtype=np.float32))
    device = torch.device(device_name if device_name != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    net = build_mel_cnn().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = torch.nn.BCEWithLogitsLoss()
    mse = torch.nn.MSELoss()
    stopper = EarlyStopper(patience=patience, mode="min")
    import copy
    best_state, history = None, []
    n = len(Xtr)
    for epoch in range(int(epochs)):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            out = net(Xtr[b].to(device))
            loss = (bce(out["depression_logit"], ytr[b].to(device))
                    + 0.5 * mse(out["valence"], vtr[b].to(device))
                    + 0.5 * mse(out["arousal"], atr[b].to(device))
                    + 0.05 * mse(out["phq8"] / 24.0, (ptr[b] / 24.0).to(device)))
            loss.backward(); opt.step()
            tot += float(loss.item()) * len(b)
        net.eval()
        with torch.no_grad():
            vout = net(Xva.to(device))
            val_loss = float(bce(vout["depression_logit"], yva.to(device)).item()) if len(Xva) else float("inf")
        history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_bce": val_loss})
        if stopper.update(-val_loss) is False and stopper.best_epoch == epoch:
            best_state = copy.deepcopy(net.state_dict())
        if stopper.counter >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)

    class _Wrap:
        model_name = "deep_audio/mel-cnn-v1"
        def __init__(self, net):
            self.net = net
            self._best_epoch = stopper.best_epoch
        def predict_from_mel(self, mel):
            from deep_audio import _label_from_prob, _sentiment_label, _confidence_from_prob, _clip01, DISCLAIMER as _D
            mm = normalize_mel(mel)
            # resize to fixed_t like training
            xp = np.linspace(0, mm.shape[1] - 1, fixed_t)
            mm = np.stack([np.interp(xp, np.arange(mm.shape[1]), row) for row in mm]).astype(np.float32)
            x = torch.from_numpy(mm[None, None]).to(device)
            self.net.eval()
            with torch.no_grad():
                o = self.net(x)
            prob = float(torch.sigmoid(o["depression_logit"]).item())
            valence = float(min(1.0, max(-1.0, o["valence"].item())))
            return {"depression_prob": _clip01(prob), "depression_label": _label_from_prob(prob),
                    "phq8_regression": float(o["phq8"].item()),
                    "sentiment": {"valence": valence, "arousal": _clip01(float(o["arousal"].item())),
                                  "label": _sentiment_label(valence)},
                    "confidence": _confidence_from_prob(prob, cap=0.95),
                    "model_name": self.model_name, "disclaimer": _D}
    return _Wrap(net), {"history": history, "best_epoch": stopper.best_epoch,
                        "device": str(device)}


def evaluate_predictor(predict_fn, test_mels_or_X, y_te, ids_te, va_te, ar_te, mode):
    """predict_fn(item) -> contract-ish dict; item is a mel array or vector."""
    probs, vals, ars = [], [], []
    for item in test_mels_or_X:
        if mode == "embeddings":
            r = predict_fn(item)
        else:
            r = predict_fn(item)
        probs.append(r["depression_prob"])
        vals.append(r["sentiment"]["valence"])
        ars.append(r["sentiment"]["arousal"])
    return _metrics_for(y_te, probs, ids_te,
                        valence_true=va_te, valence_pred=vals if va_te is not None else None,
                        arousal_true=ar_te, arousal_pred=ars if ar_te is not None else None)


def _write_metrics(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true", help="generated-wav smoke dataset")
    mode.add_argument("--features", metavar="PATH", help=".npz (mel/features) or .csv with participant_id,label,...")
    mode.add_argument("--embeddings", metavar="PATH", help=".npz with X (N,D) frozen embeddings")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-participants", type=int, default=24)
    ap.add_argument("--segments-per-participant", type=int, default=3)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", default=str(MODELS_DIR / "metrics_deep.json"))
    ap.add_argument("--save-model", default=None, help="optional torch checkpoint path (only with torch backend)")
    args = ap.parse_args(argv)
    started = time.time()
    backends = available_backends()
    out_path = Path(args.out)

    def fail_unavailable(reason):
        payload = {"status": "unavailable", "reason": reason, "backend": None,
                   "available_backends": backends, "disclaimer": DISCLAIMER,
                   "metrics": None, "runtime_s": round(time.time() - started, 3)}
        _write_metrics(out_path, payload)
        print(f"[train_deep] UNAVAILABLE: {reason}")
        print(f"[train_deep] metrics written to {out_path} (status=unavailable)")
        return 0

    if not deep_audio.HAS_NUMPY:
        return fail_unavailable("numpy not installed (pip install numpy); cannot compute mel features")

    # ---- load / generate -------------------------------------------------
    try:
        if args.features and args.features.lower().endswith(".csv"):
            data = load_csv_features(args.features); mode_name = "features_csv"
        elif args.features:
            data = load_npz_dataset(args.features); mode_name = "features"
        elif args.embeddings:
            data = load_npz_dataset(args.embeddings); mode_name = "embeddings"
        else:
            if not args.synthetic:
                print("[train_deep] no mode given; defaulting to --synthetic smoke data "
                      "(metrics are meaningless for depression).")
            data = make_synthetic_dataset(args.n_participants, args.segments_per_participant, args.seed)
            mode_name = "synthetic"
            data["X"] = None  # sentinel: mels live in X_mel
    except Exception as e:
        print(f"[train_deep] ERROR loading input: {e}", file=sys.stderr)
        payload = {"status": "error", "reason": str(e), "disclaimer": DISCLAIMER}
        _write_metrics(out_path, payload)
        return 2

    import numpy as np
    y = np.asarray(data["y"]).reshape(-1)
    ids = np.asarray(data["ids"]).reshape(-1)
    if len(y) != len(ids) or len(y) == 0:
        print("[train_deep] ERROR: X/y/participant ids length mismatch or empty", file=sys.stderr)
        _write_metrics(out_path, {"status": "error", "reason": "length mismatch/empty",
                                  "disclaimer": DISCLAIMER})
        return 2
    va = None if data.get("valence") is None else np.asarray(data["valence"], dtype=np.float32).reshape(-1)
    ar = None if data.get("arousal") is None else np.asarray(data["arousal"], dtype=np.float32).reshape(-1)
    phq = None if data.get("phq8") is None else np.asarray(data["phq8"], dtype=np.float32).reshape(-1)

    tr_idx, va_idx, te_idx, split_info = _split_indices(ids, args.seed)
    if not tr_idx or not te_idx:
        return fail_unavailable(f"too few participants ({len(set(map(str, ids)))}) for train/test split")

    # ---- pick backend ------------------------------------------------------
    is_mel = mode_name in ("synthetic", "features") and (
        data.get("X_mel") is not None or (data.get("X") is not None and np.asarray(data["X"]).ndim == 3))
    backend = None
    metrics, extra = None, {}
    try:
        if is_mel and backends["torch"]:
            mels_all = data["X_mel"] if data.get("X_mel") is not None else list(data["X"])
            tr_mels = [mels_all[i] for i in tr_idx]; va_mels = [mels_all[i] for i in va_idx] or tr_mels[:1]
            va_y = y[va_idx] if va_idx else y[tr_idx][:1]
            def _z(a, idx, default=0.0):
                return (np.zeros(len(idx), dtype=np.float32) if a is None
                        else np.asarray(a, dtype=np.float32)[idx])
            wrap, extra = train_torch_cnn(
                tr_mels, y[tr_idx], _z(va, tr_idx), _z(ar, tr_idx), _z(phq, tr_idx, 12.0),
                va_mels, va_y, _z(va, va_idx), _z(ar, va_idx),
                args.epochs, args.patience, args.seed, args.device)
            backend = "torch_mel_cnn"
            metrics = evaluate_predictor(wrap.predict_from_mel, [mels_all[i] for i in te_idx],
                                         y[te_idx], ids[te_idx],
                                         va[te_idx] if va is not None else None,
                                         ar[te_idx] if ar is not None else None, "mel")
            if args.save_model:
                import torch
                torch.save({"state_dict": wrap.net.state_dict()}, args.save_model)
                extra["saved_model"] = args.save_model
        elif backends["sklearn"]:
            if is_mel:
                mels_all = data["X_mel"] if data.get("X_mel") is not None else list(data["X"])
                Xall = np.stack([mel_stats_vector(m) for m in mels_all])
                backend = "sklearn_mel_stats_head"
                head_name = "deep_audio/mel-stats-sklearn-head"
            else:
                Xall = np.asarray(data["X"], dtype=np.float32)
                if Xall.ndim > 2:
                    Xall = Xall.reshape(len(Xall), -1)
                backend = "sklearn_embedding_head"
                head_name = "deep_audio/frozen-embedding-head"
            head = EmbeddingHead(model_name=head_name)
            head.fit(Xall[tr_idx], y[tr_idx],
                     valence=va[tr_idx] if va is not None else None,
                     arousal=ar[tr_idx] if ar is not None else None)
            metrics = evaluate_predictor(head.predict_from_vector,
                                         [Xall[i] for i in te_idx], y[te_idx], ids[te_idx],
                                         va[te_idx] if va is not None else None,
                                         ar[te_idx] if ar is not None else None, "embeddings")
            extra = {"early_stopping": "n/a (closed-form sklearn fit; --patience applies to torch CNN)"}
        else:
            return fail_unavailable("neither torch nor scikit-learn installed; "
                                    "pip install torch (optional) or scikit-learn")
    except Exception as e:
        # torch present but broken (e.g. no CUDA build when --device cuda): degrade
        if is_mel and backends["sklearn"] and backend != "torch_mel_cnn":
            print(f"[train_deep] torch path failed ({e}); falling back to sklearn mel-stats head")
            mels_all = data["X_mel"] if data.get("X_mel") is not None else list(data["X"])
            Xall = np.stack([mel_stats_vector(m) for m in mels_all])
            head = EmbeddingHead(model_name="deep_audio/mel-stats-sklearn-head")
            head.fit(Xall[tr_idx], y[tr_idx],
                     valence=va[tr_idx] if va is not None else None,
                     arousal=ar[tr_idx] if ar is not None else None)
            backend = "sklearn_mel_stats_head(fallback_after_torch_error)"
            metrics = evaluate_predictor(head.predict_from_vector, [Xall[i] for i in te_idx],
                                         y[te_idx], ids[te_idx],
                                         va[te_idx] if va is not None else None,
                                         ar[te_idx] if ar is not None else None, "embeddings")
            extra = {"torch_error": str(e)}
        else:
            print(f"[train_deep] ERROR during training: {e}", file=sys.stderr)
            _write_metrics(out_path, {"status": "error", "reason": str(e), "disclaimer": DISCLAIMER})
            return 2

    payload = {
        "status": "ok", "mode": mode_name, "synthetic": bool(data.get("synthetic")),
        "backend": backend, "seed": args.seed, "epochs_requested": args.epochs,
        "n_segments": int(len(y)), "n_participants_total": int(len(set(map(str, ids)))),
        "split": split_info, "metrics": metrics, "training": extra,
        "device_requested": args.device,
        "available_backends": backends,
        "participant_level": True, "overlap_between_splits": split_info["overlap"],
        "runtime_s": round(time.time() - started, 3),
        "disclaimer": DISCLAIMER,
        "note": ("SYNTHETIC data: metrics prove the pipeline only, not depression "
                 "screening performance." if data.get("synthetic") else
                 "Real-feature run; verify participant-level split before trusting metrics."),
    }
    _write_metrics(out_path, payload)
    print(f"[train_deep] mode={mode_name} backend={backend} synthetic={payload['synthetic']}")
    print(f"[train_deep] split={split_info} metrics={json.dumps(metrics)}")
    print(f"[train_deep] metrics written to {out_path} in {payload['runtime_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
