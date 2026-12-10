"""Deep-audio models for DAIC-WOZ depression screening (Agent 4).

Design contract (see docs/CONTRACT.md):
    predict_audio(wav_path) -> {
        "depression_prob": float,                 # 0..1, PHQ-8 >= 10 proxy
        "depression_label": "likely_depressed"|"likely_not_depressed"|"uncertain",
        "phq8_regression": float | None,
        "sentiment": {"valence": float, "arousal": float, "label": str},
        "confidence": float,
        "model_name": str,
        "disclaimer": "Research screening only — not medical diagnosis.",
    }

Backends, in priority order when a *fitted* predictor is supplied:
  1. A fitted torch log-mel CNN (``MelCNN`` wrapper / ``build_mel_cnn()``).
  2. A frozen wav2vec2/HuBERT/WavLM embedding extractor + sklearn head(s)
     (``FrozenEmbeddingExtractor`` + ``EmbeddingHead``). Model ids:
     ``facebook/wav2vec2-base`` (default) / ``facebook/hubert-base-ls960`` /
     ``microsoft/wavlm-base-plus``. Per Agent 1 recommendation: 10 s windows,
     mean-pooled, hidden blocks 8+10 averaged by default (Wu 2023 style);
     participant-mean happens in the training/eval aggregation. Adoption
     gate (Agent 5): this probe should only replace the classical Tier-1
     model if it beats it on dev under identical participant splits.
  3. An *untrained heuristic* over mel statistics (numpy only). Its
     ``model_name`` says so and confidence is capped low. This exists so
     ``predict_audio`` never crashes on a host without torch/transformers,
     and so smoke tests can run anywhere. It is NOT a validated model.

Optional dependencies (torch, transformers) are imported lazily, never at
module import time, so ``import deep_audio`` always succeeds. Calling a
torch/transformers feature without the dependency raises
``OptionalDependencyError`` / ``OptionalModelUnavailable`` with install /
offline-fallback instructions instead of a bare traceback.

Offline fallback for the frozen embedder: if the HF model cannot be
downloaded (no network, gated, cache miss), ``try_extract`` returns
``(None, reason)`` and callers should fall back to log-mel features
(backends 1 or 3 above). Nothing here downloads at import time.

Interfaces for Agent 5 (fusion / app):
  - ``predict_audio(wav_path, predictor=None)`` -> CONTRACT dict (exact keys).
  - ``DeepAudioPredictor(...).predict_audio(wav_path)`` -> CONTRACT dict.
  - ``DeepAudioPredictor(...).predict_detailed(wav_path)`` -> (contract, extras)
    where extras carries backend/mel diagnostics for fusion logging.
  - ``available_backends()`` -> presence + versions of numpy/torch/sklearn/
    transformers, for health endpoints. Never imports the heavy deps.
  - ``log_mel_spectrogram``, ``mel_stats_vector``, ``load_wav_mono``,
    ``group_participant_split``, ``EarlyStopper`` are reusable building blocks.

Speech sentiment here is a *speech proxy* (spectral/energy cues correlates
of arousal/valence), not text sentiment -- see text_sentiment.py for the
transcript modality. Depression != sentiment: flat affect / low arousal /
slow, pausy speech may accompany depression, but neither implies the other.
"""
from __future__ import annotations

import importlib.util
import math
import os
import wave
from typing import Any, Callable, Optional, Sequence

DISCLAIMER = "Research screening only — not medical diagnosis."
TARGET_SR = 16000
DEFAULT_N_MELS = 64
WAV2VEC2_MODEL_ID = "facebook/wav2vec2-base"
HUBERT_MODEL_ID = "facebook/hubert-base-ls960"
WAVLM_MODEL_ID = "microsoft/wavlm-base-plus"
EMBEDDING_MODEL_IDS = (WAV2VEC2_MODEL_ID, HUBERT_MODEL_ID, WAVLM_MODEL_ID)


class OptionalDependencyError(RuntimeError):
    """An optional dependency (torch/numpy/sklearn) is needed but absent."""


class OptionalModelUnavailable(RuntimeError):
    """A downloadable HF model (wav2vec2/HuBERT) could not be loaded."""


def _spec_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


HAS_NUMPY = _spec_present("numpy")
HAS_TORCH = _spec_present("torch")
HAS_TRANSFORMERS = _spec_present("transformers")
HAS_SKLEARN = _spec_present("sklearn")
def available_backends() -> dict:
    """Report optional-dep presence without importing heavy packages."""
    versions: dict[str, Optional[str]] = {}
    _dist_names = {"numpy": "numpy", "torch": "torch",
                   "transformers": "transformers", "sklearn": "scikit-learn"}
    for name in ("numpy", "torch", "transformers", "sklearn"):
        versions[name] = None
        if _spec_present(name):
            try:
                from importlib import metadata
                versions[name] = metadata.version(_dist_names[name])
            except Exception:
                versions[name] = "installed (version probe failed)"
    return {
        "numpy": HAS_NUMPY, "torch": HAS_TORCH,
        "transformers": HAS_TRANSFORMERS, "sklearn": HAS_SKLEARN,
        "versions": versions,
        "embedding_model_ids": list(EMBEDDING_MODEL_IDS),
        "offline_fallback": "log-mel CNN if torch present, else mel-statistics heuristic (untrained, low confidence)",
    }


def _require_numpy():
    if not HAS_NUMPY:
        raise OptionalDependencyError(
            "numpy is required for mel computation but is not installed. "
            "Install with: pip install numpy  (or use the project venv). "
            "This module still imports so text-only paths keep working."
        )
    import numpy as np
    return np


def _require_torch():
    if not HAS_TORCH:
        raise OptionalDependencyError(
            "PyTorch is optional and not installed, so the log-mel CNN cannot "
            "be built/trained. Install with: pip install torch "
            "(CPU wheel is enough for the smoke path; CUDA build for the "
            "RTX 4070). Fallback without torch: mel-statistics features + "
            "sklearn head, or the untrained heuristic in predict_audio."
        )
    import torch
    return torch


# --------------------------------------------------------------------------
# WAV loading (stdlib first; soundfile only as a lazy fallback for float wavs)
# --------------------------------------------------------------------------
def load_wav_mono(path: str, target_sr: int = TARGET_SR):
    """Load a wav as mono float32 in [-1, 1] at ``target_sr``. Returns (y, sr).

    Uses stdlib ``wave`` (16/8/32-bit PCM, any channel count downmixed by
    averaging). If ``wave`` cannot parse it (e.g. float wav) and soundfile
    happens to be installed, that is tried lazily. Resampling is linear
    interpolation -- adequate for mel features, not audiophile work.
    """
    np = _require_numpy()
    try:
        with wave.open(str(path), "rb") as wf:
            n_ch, width, sr, n_frames = (wf.getnchannels(), wf.getsampwidth(),
                                         wf.getframerate(), wf.getnframes())
            raw = wf.readframes(n_frames)
        if width == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            vals = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
            vals = np.where(vals >= 1 << 23, vals - (1 << 24), vals)
            data = vals.astype(np.float32) / float(1 << 23)
        elif width == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
        else:
            raise ValueError(f"unsupported wav sample width: {width} bytes")
        if n_ch > 1:
            data = data[: (len(data) // n_ch) * n_ch].reshape(-1, n_ch).mean(axis=1)
    except (wave.Error, EOFError):
        # Lazy fallback for float-encoded wavs stdlib wave cannot read.
        try:
            import soundfile as sf  # type: ignore
        except Exception as e:
            raise ValueError(
                f"could not parse wav {path!r} with stdlib wave and soundfile "
                "is not installed; convert to 16-bit PCM wav."
            ) from e
        data, sr = sf.read(str(path), always_2d=False)
        data = np.asarray(data, dtype=np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
    data = np.asarray(data, dtype=np.float32).reshape(-1)
    if sr != target_sr and len(data) > 1:
        n_out = max(1, int(round(len(data) * target_sr / float(sr))))
        data = np.interp(np.linspace(0, len(data) - 1, n_out),
                         np.arange(len(data)), data).astype(np.float32)
        sr = target_sr
    return data, int(sr)


# --------------------------------------------------------------------------
# Log-mel spectrogram (numpy only; no librosa needed)
# --------------------------------------------------------------------------
def _hz_to_mel(hz):
    import numpy as np
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    import numpy as np
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(sr: int = TARGET_SR, n_fft: int = 1024, n_mels: int = DEFAULT_N_MELS,
                   fmin: float = 0.0, fmax: Optional[float] = None):
    """Triangular mel filterbank, shape (n_mels, n_fft//2+1)."""
    np = _require_numpy()
    if fmax is None:
        fmax = sr / 2.0
    mels = np.linspace(float(_hz_to_mel(fmin)), float(_hz_to_mel(fmax)), n_mels + 2)
    freqs_hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * freqs_hz / float(sr)).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        lo, ctr, hi = int(bins[i]), int(bins[i + 1]), int(bins[i + 2])
        hi = max(hi, ctr + 1)
        for j in range(lo, ctr):
            fb[i, j] = (j - lo) / max(1, ctr - lo)
        for j in range(ctr, hi):
            fb[i, j] = (hi - j) / max(1, hi - ctr)
    return fb


def log_mel_spectrogram(y, sr: int = TARGET_SR, n_mels: int = DEFAULT_N_MELS,
                        n_fft: int = 1024, hop: int = 256, win_length: Optional[int] = None):
    """Waveform -> log-mel spectrogram of shape (n_mels, n_frames), float32.

    Hann-windowed frames, power spectrum, mel filterbank, natural log with
    floor 1e-10. Empty/short audio yields a (n_mels, >=1) finite array so
    downstream code never sees NaN shapes. Not per-utterance normalised --
    use ``normalize_mel`` for CNN input consistency.
    """
    np = _require_numpy()
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if win_length is None:
        win_length = n_fft
    if len(y) < win_length:
        y = np.pad(y, (0, win_length - len(y)))
    window = np.hanning(win_length).astype(np.float32)
    if hasattr(np.lib.stride_tricks, "sliding_window_view"):
        frames = np.lib.stride_tricks.sliding_window_view(y, win_length)[::hop]
    else:  # very old numpy: manual framing (still correct, just slower)
        idx = np.arange(win_length)[None, :] + hop * np.arange(
            1 + (len(y) - win_length) // hop)[:, None]
        frames = y[idx]
    frames = frames[:, :win_length] * window[None, :]
    power = (np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2) / float(n_fft)
    fb = mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels)
    mel_power = fb @ power.T.astype(np.float32)          # (n_mels, T)
    log_mel = np.log(np.maximum(mel_power, 1e-10)).astype(np.float32)
    if not np.all(np.isfinite(log_mel)):
        log_mel = np.nan_to_num(log_mel, nan=-23.0, posinf=0.0, neginf=-23.0)
    return log_mel


def normalize_mel(mel):
    """Per-utterance zero-mean/unit-std normalisation (clipped) for CNNs."""
    np = _require_numpy()
    m = np.asarray(mel, dtype=np.float32)
    mu, sd = float(m.mean()), float(m.std())
    out = (m - mu) / sd if sd > 1e-8 else m - mu
    return np.clip(out, -5.0, 5.0).astype(np.float32)


def mel_stats_vector(mel) -> Any:
    """Fixed-length pooled mel statistics: per-bin mean/std/max + globals.

    Usable as sklearn-head features with no torch and regardless of T.
    Dimension = 3*n_mels + 4.
    """
    np = _require_numpy()
    m = np.asarray(mel, dtype=np.float32)
    if m.ndim != 2 or m.shape[1] == 0:
        m = m.reshape(m.shape[0] if m.ndim else DEFAULT_N_MELS, -1)
    feats = np.concatenate([
        m.mean(axis=1), m.std(axis=1), m.max(axis=1),
        np.array([m.mean(), m.std(), float(np.mean(m.std(axis=1))), float(m.shape[1])], dtype=np.float32),
    ])
    return feats.astype(np.float32)


def _spectral_centroid_mel_norm(mel) -> float:
    """Mean mel-bin index (0..1) weighted by energy -- brightness proxy."""
    np = _require_numpy()
    m = np.asarray(mel, dtype=np.float32)
    w = np.exp(m - m.max())
    idx = np.arange(m.shape[0], dtype=np.float32)[:, None]
    denom = float(w.sum())
    return float((w * idx).sum() / denom / max(1, m.shape[0] - 1)) if denom > 0 else 0.5


def _label_from_prob(prob: float) -> str:
    if prob >= 0.65:
        return "likely_depressed"
    if prob <= 0.35:
        return "likely_not_depressed"
    return "uncertain"


def _sentiment_label(valence: float) -> str:
    if valence >= 0.15:
        return "positive"
    if valence <= -0.15:
        return "negative"
    return "neutral"


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


# --------------------------------------------------------------------------
# Small log-mel CNN (torch, lazy). Wrapper so import never needs torch.
# --------------------------------------------------------------------------
def build_mel_cnn(n_mels: int = DEFAULT_N_MELS, hidden: int = 128, dropout: float = 0.3,
                  pretrained: bool = False):
    """Return a raw ``torch.nn.Module`` mel CNN (raises if torch absent).

    Architecture: Conv2d(1->32), BN, ReLU, MaxPool -> Conv2d(32->64), BN,
    ReLU, MaxPool -> Conv2d(64->hidden), BN, ReLU -> AdaptiveAvgPool ->
    Linear(hidden->64) -> heads: depression logit (1), valence tanh (1),
    arousal sigmoid (1), optional PHQ-8 regression (1, unbounded).
    forward(mel_batch (B,1,n_mels,T)) -> dict of tensors with keys
    ``depression_logit``, ``valence``, ``arousal``, ``phq8``.
    ``pretrained`` is accepted for API symmetry but currently always False
    behaviour (small CNN trained from scratch; no download attempted).
    """
    torch = _require_torch()
    nn = torch.nn

    class _MelCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.trunk = nn.Sequential(nn.Flatten(), nn.Linear(hidden, 64), nn.ReLU(), nn.Dropout(dropout))
            self.head_dep = nn.Linear(64, 1)
            self.head_valence = nn.Linear(64, 1)
            self.head_arousal = nn.Linear(64, 1)
            self.head_phq = nn.Linear(64, 1)

        def forward(self, x):  # x: (B,1,n_mels,T) normalised log-mel
            h = self.trunk(self.features(x))
            return {
                "depression_logit": self.head_dep(h).squeeze(-1),
                "valence": torch.tanh(self.head_valence(h).squeeze(-1)),
                "arousal": torch.sigmoid(self.head_arousal(h).squeeze(-1)),
                "phq8": self.head_phq(h).squeeze(-1),
            }

    return _MelCNN()


class MelCNN:
    """Friendly wrapper around ``build_mel_cnn``; raises clearly w/o torch.

    ``model.net`` is the raw nn.Module (for training loops). ``predict_from_mel``
    returns CONTRACT-shaped pieces for one (n_mels,T) log-mel array.
    Constructing without torch raises OptionalDependencyError -- construction
    explicitly asks for torch, unlike module import which never does.
    """

    def __init__(self, n_mels: int = DEFAULT_N_MELS, hidden: int = 128, dropout: float = 0.3):
        self.net = build_mel_cnn(n_mels=n_mels, hidden=hidden, dropout=dropout)
        self.n_mels = n_mels
        self.model_name = "deep_audio/mel-cnn-v1"

    def predict_from_mel(self, mel) -> dict:
        torch = _require_torch()
        np = _require_numpy()
        x = torch.from_numpy(normalize_mel(mel)[None, None, :, :].astype(np.float32))
        self.net.eval()
        with torch.no_grad():
            out = self.net(x)
        prob = float(torch.sigmoid(out["depression_logit"]).item())
        valence = float(min(1.0, max(-1.0, out["valence"].item())))
        arousal = _clip01(float(out["arousal"].item()))
        return {
            "depression_prob": _clip01(prob),
            "depression_label": _label_from_prob(prob),
            "phq8_regression": float(out["phq8"].item()),
            "sentiment": {"valence": valence, "arousal": arousal, "label": _sentiment_label(valence)},
            "confidence": _confidence_from_prob(prob, cap=0.95),
            "model_name": self.model_name,
            "disclaimer": DISCLAIMER,
        }


def _confidence_from_prob(prob: float, cap: float = 0.95) -> float:
    return float(min(cap, 0.5 + abs(prob - 0.5) * 0.9))


class EarlyStopper:
    """Patience-based early stopping on a scalar score (higher=better if
    ``mode='max'``). Pure python; the training loop owns copying weights."""

    def __init__(self, patience: int = 3, mode: str = "max", min_delta: float = 0.0):
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        self.patience = int(patience)
        self.mode = mode
        self.min_delta = float(min_delta)
        self.best_score: Optional[float] = None
        self.best_epoch: Optional[int] = None
        self.counter = 0
        self.epoch = -1

    def update(self, score: float) -> bool:
        """Record one epoch's score; return True when training should stop."""
        self.epoch += 1
        score = float(score)
        if self.best_score is None:
            improved = True
        elif self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        if improved:
            self.best_score, self.best_epoch, self.counter = score, self.epoch, 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def group_participant_split(ids: Sequence[Any], seed: int = 0,
                            val_frac: float = 0.2, test_frac: float = 0.2):
    """Participant-level split: unique ids shuffled, disjoint train/val/test.

    Returns (train_ids, val_ids, test_ids) as lists. Pure python (no numpy),
    deterministic for a seed. This is THE splitting rule for DAIC-WOZ here:
    frames/segments from one Participant_ID never cross folds.
    """
    import random
    unique = sorted({str(i) for i in ids}, key=lambda s: (len(s), s))
    # stable order first, then seeded shuffle of a copy
    shuffled = list(unique)
    random.Random(int(seed)).shuffle(shuffled)
    n = len(shuffled)
    n_test = int(round(test_frac * n)) if n >= 5 else (1 if n >= 3 else 0)
    n_val = int(round(val_frac * n)) if n >= 5 else (1 if n >= 3 and n_test == 0 else 0)
    test_ids = shuffled[:n_test]
    val_ids = shuffled[n_test:n_test + n_val]
    train_ids = shuffled[n_test + n_val:]
    return train_ids, val_ids, test_ids


# --------------------------------------------------------------------------
# Frozen wav2vec2/HuBERT embedding extractor (lazy transformers) + sklearn head
# --------------------------------------------------------------------------
class FrozenEmbeddingExtractor:
    """Pooled frozen embeddings from facebook/wav2vec2-base (default).

    Lazily imports transformers+torch inside ``_load`` and wraps every
    failure (missing deps, no network, cache miss, OOM) as
    ``OptionalModelUnavailable`` with the mel fallback spelled out.
    ``extract`` raises that; ``try_extract`` returns ``(emb|None, reason)``.
    Audio is chunked into ``window_s`` (default 10 s, per Agent 1
    recommendation) windows and embeddings mean-averaged across chunks.
    ``pool_layers`` defaults to hidden blocks (8, 10) averaged (Wu 2023
    style); pass ``None`` for plain last-hidden-state pooling; out-of-range
    layers fall back to the last hidden state automatically.
    16 kHz input is required by wav2vec2 -- ``load_wav_mono`` handles that.
    """

    def __init__(self, model_id: str = WAV2VEC2_MODEL_ID, device: Optional[str] = None,
                 window_s: float = 10.0, pool_layers: Optional[Sequence[int]] = (8, 10)):
        self.model_id = model_id
        self.device = device
        self.window_s = float(window_s)
        self.pool_layers = tuple(pool_layers) if pool_layers is not None else None
        self._model = None
        self._processor = None
        self._load_error: Optional[str] = None

    def _load(self):
        if self._model is not None:
            return
        if self._processor is not None and self._load_error:
            raise OptionalModelUnavailable(self._load_error)
        try:
            import torch  # noqa: F401  (checked explicitly for a clear msg)
            from transformers import AutoFeatureExtractor, AutoModel  # type: ignore
        except Exception as e:
            self._load_error = (
                f"frozen embedding model {self.model_id!r} unavailable: "
                f"import failed ({e}). Install torch+transformers "
                "(pip install torch transformers) or use the log-mel fallback "
                "(mel_stats_vector / MelCNN / heuristic)."
            )
            raise OptionalModelUnavailable(self._load_error) from e
        try:
            self._processor = AutoFeatureExtractor.from_pretrained(
                self.model_id, local_files_only=False, trust_remote_code=False)
            self._model = AutoModel.from_pretrained(
                self.model_id, local_files_only=False, trust_remote_code=False)
        except Exception as e:
            self._load_error = (
                f"frozen embedding model {self.model_id!r} could not be loaded "
                f"({type(e).__name__}: {e}). Likely offline/cache-miss. Offline "
                "fallback: log-mel features via log_mel_spectrogram + "
                "mel_stats_vector with an sklearn head, or the untrained "
                "heuristic. Pre-download the model once with network access "
                "(transformers cache) to enable this backend."
            )
            raise OptionalModelUnavailable(self._load_error) from e
        try:
            import torch
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model.to(dev).eval()
        except Exception:
            pass

    def extract(self, wav_path: str):
        """Return mean-pooled embedding (1-D np array). Raises
        OptionalModelUnavailable if the backend cannot be loaded."""
        np = _require_numpy()
        self._load()
        import torch
        y, _sr = load_wav_mono(wav_path, target_sr=TARGET_SR)
        chunk = max(1, int(TARGET_SR * self.window_s))
        embs = []
        for start in range(0, max(len(y), 1), chunk):
            seg = y[start:start + chunk]
            if len(seg) == 0:
                continue
            inputs = self._processor(seg, sampling_rate=TARGET_SR, return_tensors="pt")
            with torch.no_grad():
                if self.pool_layers:
                    out = self._model(**inputs, output_hidden_states=True)
                    states = getattr(out, "hidden_states", None)
                    if states:
                        picked = [states[i] for i in self.pool_layers
                                  if 0 <= int(i) < len(states)]
                        hidden = (torch.stack(picked, dim=0).mean(dim=0)
                                  if picked else states[-1])  # (1, T, D)
                    else:
                        hidden = out.last_hidden_state
                else:
                    out = self._model(**inputs)
                    hidden = out.last_hidden_state  # (1, T, D)
            embs.append(hidden.mean(dim=1).squeeze(0).cpu().numpy())
            if start + chunk >= len(y):
                break
        if not embs:
            raise OptionalModelUnavailable("empty audio: no embedding produced")
        return np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)

    def try_extract(self, wav_path: str):
        """(embedding|None, reason|None) -- never raises for backend issues."""
        try:
            return self.extract(wav_path), None
        except Exception as e:  # backend problems are data for the caller
            return None, str(e)


class EmbeddingHead:
    """sklearn heads over frozen embeddings (or mel-stats vectors).

    ``fit(X, y_dep, valence=None, arousal=None)`` trains LogisticRegression
    for depression and optional Ridge regressors for valence/arousal.
    ``predict_from_vector(x)`` returns CONTRACT-shaped dict pieces.
    Raises OptionalDependencyError if sklearn absent -- at fit time only.
    """

    def __init__(self, model_name: str = "deep_audio/mel-stats-sklearn-head"):
        self.model_name = model_name
        self.clf = None
        self.reg_valence = None
        self.reg_arousal = None
        self.dim: Optional[int] = None

    def fit(self, X, y_dep, valence=None, arousal=None):
        if not HAS_SKLEARN:
            raise OptionalDependencyError(
                "scikit-learn is required for EmbeddingHead but is not "
                "installed. Install with: pip install scikit-learn")
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        np = _require_numpy()
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        self.dim = int(X.shape[1])
        self.clf = make_pipeline(StandardScaler(),
                                 LogisticRegression(max_iter=1000, class_weight="balanced"))
        self.clf.fit(X, np.asarray(y_dep).astype(int))
        if valence is not None:
            self.reg_valence = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            self.reg_valence.fit(X, np.asarray(valence, dtype=np.float32))
        if arousal is not None:
            self.reg_arousal = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            self.reg_arousal.fit(X, np.asarray(arousal, dtype=np.float32))
        return self

    def predict_from_vector(self, x) -> dict:
        if self.clf is None:
            raise RuntimeError("EmbeddingHead is not fitted; call fit() first")
        np = _require_numpy()
        v = np.asarray(x, dtype=np.float32).reshape(1, -1)
        prob = float(self.clf.predict_proba(v)[0][-1])
        valence = float(self.reg_valence.predict(v)[0]) if self.reg_valence is not None else 0.0
        arousal = float(self.reg_arousal.predict(v)[0]) if self.reg_arousal is not None else 0.5
        valence = float(min(1.0, max(-1.0, valence)))
        arousal = _clip01(arousal)
        return {
            "depression_prob": _clip01(prob),
            "depression_label": _label_from_prob(prob),
            "phq8_regression": None,
            "sentiment": {"valence": valence, "arousal": arousal, "label": _sentiment_label(valence)},
            "confidence": _confidence_from_prob(prob, cap=0.9),
            "model_name": self.model_name,
            "disclaimer": DISCLAIMER,
        }

    def predict_from_mel(self, mel) -> dict:
        return self.predict_from_vector(mel_stats_vector(mel))


# --------------------------------------------------------------------------
# Untrained heuristic fallback (numpy only) + top-level predict_audio
# --------------------------------------------------------------------------
def _heuristic_predict(mel, y) -> dict:
    """UNTRAINED proxy so predict_audio always returns a CONTRACT dict.

    Uses only interpretable, unvalidated cues: low temporal variability of
    mel energy (flat affect proxy), low RMS, long pauses. Confidence is
    deliberately capped at 0.35 and model_name says 'untrained-heuristic'.
    Never present these numbers as a trained model's output.
    """
    np = _require_numpy()
    m = np.asarray(mel, dtype=np.float32)
    temporal_std = float(np.mean(m.std(axis=1))) if m.size else 0.0
    # frame energies from the waveform (100ms hops) -> pause fraction + CV
    hop = max(1, len(y) // 50) if len(y) else 1
    energies = np.array([float(np.mean(np.abs(y[i:i + hop]) ** 2))
                         for i in range(0, max(len(y), 1), hop)], dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.asarray(y, dtype=np.float32) ** 2))) if len(y) else 0.0
    pause_frac = float(np.mean(energies < 0.1 * (energies.max() + 1e-12))) if energies.size else 1.0
    energy_cv = float(energies.std() / (energies.mean() + 1e-12)) if energies.size else 0.0
    # squash temporal_std (log-mel units, typically ~0.5..3) to 0..1 variability
    variability = _clip01(temporal_std / 3.0)
    flatness = 1.0 - variability
    score = 0.45 * flatness + 0.35 * pause_frac + 0.20 * max(0.0, 1.0 - energy_cv)
    # map score (roughly 0..1, centred ~0.5) to a prob near the prior, gently
    prob = _clip01(0.5 + (score - 0.5) * 0.6)
    centroid = _spectral_centroid_mel_norm(m)
    valence = float(min(1.0, max(-1.0, (centroid - 0.5) * 0.8)))
    arousal = _clip01(0.25 + 0.5 * variability + 0.25 * energy_cv)
    return {
        "depression_prob": prob,
        "depression_label": _label_from_prob(prob),
        "phq8_regression": None,
        "sentiment": {"valence": valence, "arousal": _clip01(arousal), "label": _sentiment_label(valence)},
        "confidence": min(0.35, _confidence_from_prob(prob, cap=0.35)),
        "model_name": "deep_audio/heuristic-untrained-fallback",
        "disclaimer": DISCLAIMER,
    }


def _coerce_contract(raw: dict, fallback_name: str) -> dict:
    """Guarantee exact CONTRACT keys/ranges whatever a backend returned."""
    prob = _clip01(float(raw.get("depression_prob", 0.5)))
    label = raw.get("depression_label") or _label_from_prob(prob)
    if label not in ("likely_depressed", "likely_not_depressed", "uncertain"):
        label = _label_from_prob(prob)
    sent = raw.get("sentiment") or {}
    valence = float(min(1.0, max(-1.0, float(sent.get("valence", 0.0)))))
    arousal = _clip01(float(sent.get("arousal", 0.5)))
    phq = raw.get("phq8_regression")
    try:
        phq = None if phq is None else float(phq)
    except Exception:
        phq = None
    return {
        "depression_prob": prob,
        "depression_label": label,
        "phq8_regression": phq,
        "sentiment": {"valence": valence, "arousal": arousal,
                      "label": str(sent.get("label") or _sentiment_label(valence))},
        "confidence": _clip01(float(raw.get("confidence", 0.5))),
        "model_name": str(raw.get("model_name") or fallback_name),
        "disclaimer": DISCLAIMER,
    }


class DeepAudioPredictor:
    """Fuse-ready predictor: optional fitted head/model/extractor combo.

    Provide at most one primary backend:
      - ``model``: object with ``predict_from_mel(mel)`` (MelCNN / EmbeddingHead)
      - ``head``: alias for a fitted EmbeddingHead used on embeddings/mel-stats
      - ``extractor`` + ``head``: frozen embeddings -> head.predict_from_vector
    With none fitted, predict_audio falls back to the untrained heuristic.
    """

    def __init__(self, model: Any = None, head: Any = None,
                 extractor: Optional[FrozenEmbeddingExtractor] = None,
                 model_name: Optional[str] = None):
        self.model = model
        self.head = head
        self.extractor = extractor
        self.model_name = model_name

    def predict_detailed(self, wav_path: str):
        """(contract_dict, extras_dict) -- extras for fusion/logging only."""
        y, sr = load_wav_mono(wav_path)
        mel = log_mel_spectrogram(y, sr=sr)
        extras: dict[str, Any] = {"mel_shape": list(mel.shape), "sr": int(sr),
                                  "duration_s": float(len(y) / max(sr, 1)), "backend": None}
        # 1) explicit mel model
        for candidate, kind in ((self.model, "model.predict_from_mel"),
                                (self.head, "head.predict_from_mel")):
            if candidate is not None and hasattr(candidate, "predict_from_mel"):
                try:
                    raw = candidate.predict_from_mel(mel)
                    extras["backend"] = kind
                    return _coerce_contract(raw, "deep_audio/model"), extras
                except Exception as e:
                    extras.setdefault("backend_errors", []).append(f"{kind}: {e}")
        # 2) frozen embeddings -> head on vector
        if self.extractor is not None and self.head is not None and hasattr(self.head, "predict_from_vector"):
            emb, reason = self.extractor.try_extract(wav_path)
            if emb is not None:
                extras["backend"] = "frozen-embedding+head"
                extras["embedding_dim"] = int(len(emb))
                return _coerce_contract(self.head.predict_from_vector(emb),
                                        "deep_audio/frozen-embedding-head"), extras
            extras.setdefault("backend_errors", []).append(
                f"frozen-embedding+head: {reason}")
        # 3) head fitted on mel-stats vectors but exposed only as vector head
        if self.head is not None and hasattr(self.head, "predict_from_vector"):
            try:
                raw = self.head.predict_from_vector(mel_stats_vector(mel))
                extras["backend"] = "head.predict_from_vector(mel-stats)"
                return _coerce_contract(raw, "deep_audio/mel-stats-head"), extras
            except Exception as e:
                extras.setdefault("backend_errors", []).append(f"mel-stats head: {e}")
        # 4) untrained heuristic (always available with numpy)
        extras["backend"] = "heuristic-untrained"
        return _coerce_contract(_heuristic_predict(mel, y),
                                "deep_audio/heuristic-untrained-fallback"), extras

    def predict_audio(self, wav_path: str) -> dict:
        contract, _extras = self.predict_detailed(wav_path)
        return contract


def predict_audio(wav_path: str, predictor: Optional[DeepAudioPredictor] = None,
                  model: Any = None, head: Any = None,
                  extractor: Optional[FrozenEmbeddingExtractor] = None) -> dict:
    """CONTRACT ``predict_audio(wav_path) -> dict`` (speech modality).

    Builds a temporary DeepAudioPredictor from any supplied fitted objects;
    with none supplied, uses the mel-statistics heuristic (numpy only).
    Raises FileNotFoundError for a missing wav and OptionalDependencyError
    only if numpy itself is absent (module import never raises).
    """
    if not os.path.exists(str(wav_path)):
        raise FileNotFoundError(f"wav file not found: {wav_path}")
    pred = predictor or DeepAudioPredictor(model=model, head=head, extractor=extractor)
    return pred.predict_audio(wav_path)


__all__ = [
    "DISCLAIMER", "TARGET_SR", "DEFAULT_N_MELS", "WAV2VEC2_MODEL_ID", "HUBERT_MODEL_ID", "WAVLM_MODEL_ID",
    "OptionalDependencyError", "OptionalModelUnavailable",
    "HAS_NUMPY", "HAS_TORCH", "HAS_TRANSFORMERS", "HAS_SKLEARN", "available_backends",
    "load_wav_mono", "mel_filterbank", "log_mel_spectrogram", "normalize_mel",
    "mel_stats_vector", "build_mel_cnn", "MelCNN", "EarlyStopper",
    "group_participant_split", "FrozenEmbeddingExtractor", "EmbeddingHead",
    "DeepAudioPredictor", "predict_audio",
]
