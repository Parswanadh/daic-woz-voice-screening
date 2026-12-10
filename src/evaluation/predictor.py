"""Contract prediction resolver (Agent 5 integration layer).

Implements the CONTRACT.md ``predict_audio(wav_path) -> dict`` shape and
degrades tier-by-tier (Agent 1 recommendation, research/RECOMMENDATION.md):

1. Deep tier: ``src.models.deep_audio.predict_audio`` (canonical import only)
   -- only when a *trained* deep artifact/marker is detected BEFORE calling
   predict (see ``_deep_trained_status``).  Agent 4's module-level default
   returns an untrained acoustic heuristic; with no artifact/marker the
   heuristic probe is skipped entirely (never called), and any heuristic
   result is detected and ignored (it must never shadow a trained model or
   pass as a probability).  Unknown trained-state => treated as untrained.
2. Classical tier: ``src.models.classical.predict_audio`` (Agent 3), called
   with NO ``model_path`` so its module-level (path, mtime, size) cache
   (``_load_default_classifier``) serves the joblib once, not per call.
   Passing ``model_path=`` bypasses that cache (``DepressionClassifier.load``
   direct) and reloads on every call -- that was the serving-hygiene bug.
   If both trained tiers answer, their probabilities are late-fused by a
   simple average (documented, uncalibrated-by-default; confidence is
   reduced when the tiers disagree).  p in [0.35, 0.65] => ``uncertain``.
3. Text sentiment (Agent 4): used only to fill the *sentiment* proxy when a
   transcript is supplied; text sentiment never invents a depression prob.
4. A joblib bundle under ``models/`` (incl. the synthetic fallback trained by
   ``scripts/train_all.py --synthetic``) scored on stdlib-extracted acoustic
   features -- no librosa required.
5. Heuristics / honest no-model tier: ``status="no_model"``,
   ``depression_prob=None`` plus extracted acoustic features.  A probability
   is never invented when no trained model is loaded.

Every return value carries the full CONTRACT keys (disclaimer always) plus
additive extras documented at each return site (``status``, ``features``,
and on applicable tiers ``attempt_errors`` / ``fusion``).
"""
from __future__ import annotations

import inspect
import math
import os
import sys
import wave
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

DISCLAIMER = "Research screening only — not medical diagnosis."
POS_THRESHOLD = 0.65
NEG_THRESHOLD = 0.35

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

FEATURE_NAMES = [
    "duration_s",
    "rms",
    "peak",
    "mean_abs",
    "zcr",
    "silence_ratio",
    "low_energy_ratio",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff85",
]

# Tier order per Agent 1: deep -> classical -> text (text handled as a
# sentiment-only fusion step below, never as a depression-probability source
# unless a future text predict_audio returns a full CONTRACT dict).
#
# Canonical imports ONLY (serving hygiene, W2-B): the old alias list also
# tried ``models.X`` and bare ``X``.  Those are *distinct module objects*
# for the same file (e.g. ``src.models.deep_audio`` vs bare ``deep_audio``
# when ``src/models`` is on sys.path), each with its own module state --
# the resolver then called the discarded deep heuristic twice per predict
# and could hold two classical ``_MODEL_CACHE`` dicts.  ``_import_candidate``
# below resolves every alias to the single ``src.models.*`` object (and
# aliases ``sys.modules`` so a later bare import reuses it too).
_CANDIDATE_MODULES = [
    ("src.models.deep_audio", "deep_audio"),
    ("src.models.classical", "classical"),
    ("src.models.text_sentiment", "text_sentiment"),
]
_ALIAS_TO_KIND = {}
for _canonical, _kind in _CANDIDATE_MODULES:
    _ALIAS_TO_KIND[_canonical] = _kind
    _ALIAS_TO_KIND[f"models.{_kind}"] = _kind
    _ALIAS_TO_KIND[_kind] = _kind
_KIND_TO_CANONICAL = {kind: name for name, kind in _CANDIDATE_MODULES}

# Trained-deep detection (W2-B fix 2/3).  ``src/models/deep_audio.py`` today
# has NO artifact loader and NO trained flag: its module-level
# ``predict_audio(wav)`` with no fitted objects supplied always returns the
# untrained heuristic.  So the resolver must not call it speculatively.
# A deep probe is allowed only when _deep_trained_status() finds, checked
# ONCE before any predict call:
#   * an explicit module-level trained marker (TRAINED / MODEL_TRAINED /
#     IS_TRAINED / HAS_TRAINED_MODEL / TRAINED_MODEL_LOADED, or a
#     has_trained_model()/is_trained() callable) that is True, or
#   * a trained deep artifact file under ``models/`` (see patterns below).
# An explicit False marker vetoes artifacts.  No marker + no artifact =>
# unknown => untrained: skip the call entirely (fail-safe; never ship a
# heuristic probability).  ``classical.joblib``/``synthetic_fallback.joblib``
# are classical/bundle artifacts, NOT deep artifacts, and never match.
_DEEP_ARTIFACT_SUFFIXES = (".joblib", ".pkl", ".pickle", ".pt", ".pth", ".bin", ".safetensors")
_DEEP_ARTIFACT_PREFIXES = ("deep", "melcnn", "mel_cnn", "mel-cnn", "embedding_head", "embed_head")
_DEEP_TRAINED_ATTRS = ("TRAINED", "MODEL_TRAINED", "IS_TRAINED", "HAS_TRAINED_MODEL", "TRAINED_MODEL_LOADED")
_DEEP_TRAINED_CALLABLES = ("has_trained_model", "is_trained")
_PREDICT_FUNCS = ("predict_audio", "predict_wav", "predict")
_BUNDLE_NAMES = [
    "classical.joblib",
    "best_model.joblib",
    "model.joblib",
    "synthetic_fallback.joblib",
]


def _ensure_paths() -> None:
    # src/models is included because Agent 4's scripts import bare
    # `deep_audio` after inserting src/models; src.models.X (regular package,
    # __init__ added by Agent 5 as integration seam) is tried first anyway.
    for p in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "src" / "models"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _clip(value: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, float(value))))


def label_for_prob(prob: float) -> str:
    # Agent 1 band: p in [0.35, 0.65] => "uncertain" (boundaries included).
    if prob > POS_THRESHOLD:
        return "likely_depressed"
    if prob < NEG_THRESHOLD:
        return "likely_not_depressed"
    return "uncertain"


# --------------------------------------------------------------------------
# Stdlib feature extraction (fallback path; Agent 2 owns the real features)
# --------------------------------------------------------------------------
def extract_simple_features(wav_path: str | Path) -> dict[str, float]:
    """10 coarse acoustic features via stdlib ``wave`` + numpy FFT.

    Supports 8/16/32-bit PCM wav.  Raises ValueError on unsupported audio so
    callers can degrade honestly instead of guessing.
    """
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"unsupported wav sample width: {width} bytes")
    if channels > 1 and samples.size:
        samples = samples[: (samples.size // channels) * channels].reshape(-1, channels).mean(axis=1)
    if samples.size == 0 or sr <= 0:
        raise ValueError("empty or invalid wav audio")

    duration = float(samples.size / sr)
    peak = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples**2)))
    mean_abs = float(np.mean(np.abs(samples)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(samples).astype(np.int8)).astype(float))) / 2.0) if samples.size > 1 else 0.0

    frame = max(1, int(0.025 * sr))
    n_frames_win = max(1, samples.size // frame)
    framed = samples[: n_frames_win * frame].reshape(n_frames_win, frame)
    frame_rms = np.sqrt(np.mean(framed**2, axis=1))
    silence_ratio = float(np.mean(frame_rms < max(0.005, 0.05 * peak))) if peak > 0 else 1.0
    low_energy_ratio = float(np.mean(frame_rms < max(0.01, 0.10 * peak))) if peak > 0 else 1.0

    capped = samples[: int(sr * 120)] if samples.size > int(sr * 120) else samples
    spectrum = np.abs(np.fft.rfft(capped * np.hanning(capped.size)))
    freqs = np.fft.rfftfreq(capped.size, d=1.0 / sr)
    total = float(spectrum.sum())
    if total > 0:
        centroid = float((freqs * spectrum).sum() / total)
        bandwidth = float(np.sqrt(((freqs - centroid) ** 2 * spectrum).sum() / total))
        cumulative = np.cumsum(spectrum) / total
        rolloff = float(freqs[int(np.searchsorted(cumulative, 0.85))]) if cumulative.size else 0.0
    else:
        centroid = bandwidth = rolloff = 0.0

    return {
        "duration_s": duration,
        "rms": rms,
        "peak": peak,
        "mean_abs": mean_abs,
        "zcr": zcr,
        "silence_ratio": silence_ratio,
        "low_energy_ratio": low_energy_ratio,
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
        "spectral_rolloff85": rolloff,
        "sample_rate": float(sr),
        "n_channels": float(channels),
    }


def feature_vector(features: dict[str, float], names: Sequence[str] = FEATURE_NAMES) -> np.ndarray:
    return np.array([[float(features.get(name, 0.0)) for name in names]], dtype=float)


def heuristic_sentiment(features: dict[str, float]) -> dict[str, Any]:
    """Deterministic acoustic proxy, labelled heuristic -- NOT a trained model.

    Arousal rises with energy / zero-crossing rate; valence follows spectral
    centroid relative to a neutral band.  This exists so the app can show a
    *clearly-labelled heuristic proxy* beside a real fallback-model probability
    or in the no-model feature panel.  It must not be read as sentiment ground
    truth, and depression is not sentiment (see README).
    """
    arousal = _clip(0.6 * min(features.get("rms", 0.0) / 0.30, 1.0) + 0.4 * min(features.get("zcr", 0.0) / 0.30, 1.0), 0.0, 1.0)
    valence = _clip((features.get("spectral_centroid", 1500.0) - 1500.0) / 2000.0, -1.0, 1.0)
    if valence > 0.2:
        tone = "positive"
    elif valence < -0.2:
        tone = "negative"
    else:
        tone = "neutral"
    level = "high_arousal" if arousal >= 0.5 else "low_arousal"
    return {"valence": float(valence), "arousal": float(arousal), "label": f"{tone}_{level}"}


def make_synthetic_wav(
    path: str | Path,
    depressed_like: bool = False,
    seed: int = 0,
    seconds: float = 3.0,
    sample_rate: int = 16000,
) -> Path:
    """Deterministic synthetic speech-like tone for smoke tests only.

    ``depressed_like`` wavs are quieter, lower, more monotone and pause-heavy;
    the other class is brighter, louder and continuously modulated.  These are
    *fixtures*, not speech, and prove nothing about real depression acoustics.
    """
    rng = np.random.default_rng(int(seed))
    sr = int(sample_rate)
    t = np.arange(int(sr * float(seconds))) / sr
    if depressed_like:
        f0 = float(rng.uniform(105, 140))
        freq = f0 + rng.uniform(-4, 4) * np.sin(2 * np.pi * 0.4 * t)
        amp = float(rng.uniform(0.06, 0.11))
        sig = amp * (np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(4 * np.pi * freq * t))
        envelope = (np.sin(2 * np.pi * 0.25 * t) > -0.2).astype(float)  # long pauses
        envelope = np.convolve(envelope, np.ones(int(0.08 * sr)) / max(1, int(0.08 * sr)), mode="same")
    else:
        f0 = float(rng.uniform(180, 260))
        sweep = np.linspace(f0, f0 * float(rng.uniform(1.6, 2.4)), t.size)
        phase = 2 * np.pi * np.cumsum(sweep) / sr
        amp = float(rng.uniform(0.28, 0.42))
        sig = amp * (np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase))
        envelope = 0.75 + 0.25 * np.sin(2 * np.pi * 1.7 * t + rng.uniform(0, 6.28))
    sig = sig * envelope
    sig = sig + rng.normal(0, 0.002, size=sig.size)
    pcm = np.clip(sig, -1.0, 1.0)
    pcm16 = (pcm * 32767).astype("<i2")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return out


# --------------------------------------------------------------------------
# Normalisation to the CONTRACT shape
# --------------------------------------------------------------------------
def _first(d: dict, keys: Sequence[str]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def normalize_prediction(raw: Any, model_name: str, features: Optional[dict] = None) -> dict[str, Any]:
    """Coerce a model-module result (dict / tuple / float) into CONTRACT shape."""
    prob: Optional[float] = None
    label: Optional[str] = None
    phq: Optional[float] = None
    confidence: Optional[float] = None
    sentiment_in: Any = None
    extra_features = features

    if isinstance(raw, dict):
        prob = _first(raw, ["depression_prob", "probability", "prob", "p_depressed", "score"])
        label = _first(raw, ["depression_label", "label", "prediction"])
        phq = _first(raw, ["phq8_regression", "phq8", "phq_8_regression", "phq8_score"])
        confidence = _first(raw, ["confidence"])
        sentiment_in = raw.get("sentiment")
        if sentiment_in is None and ("valence" in raw or "arousal" in raw):
            sentiment_in = {"valence": raw.get("valence"), "arousal": raw.get("arousal"), "label": raw.get("sentiment_label", "unknown")}
        if extra_features is None and isinstance(raw.get("features"), dict):
            extra_features = raw["features"]
        model_name = str(raw.get("model_name") or model_name)
    elif isinstance(raw, (tuple, list)) and len(raw) >= 1:
        if isinstance(raw[0], str):
            label = raw[0]
            prob = raw[1] if len(raw) > 1 else None
        else:
            prob = raw[0]
            label = raw[1] if len(raw) > 1 and isinstance(raw[1], str) else None
    elif isinstance(raw, (int, float, np.integer, np.floating)):
        prob = float(raw)
    else:
        raise TypeError(f"unsupported prediction type: {type(raw).__name__}")

    if prob is None:
        raise TypeError("prediction did not contain a depression probability")
    prob_f = _clip(float(prob), 0.0, 1.0)
    # Predictor is authoritative for the CONTRACT tier label: always derive
    # it from the pooled [0.35, 0.65] band.  A tier's own band can conflict
    # (classical defaults to (0.4, 0.6) and emits likely_* inside the pooled
    # band, e.g. p=0.62 -> likely_depressed); trusting it would leak a
    # definitive label for a pooled-uncertain probability.  No extra key is
    # added (CONTRACT keys are exact); the label is simply corrected.
    label = label_for_prob(prob_f)
    if confidence is None:
        confidence = max(prob_f, 1.0 - prob_f)

    if isinstance(sentiment_in, dict):
        valence = sentiment_in.get("valence")
        arousal = sentiment_in.get("arousal")
        s_label = str(sentiment_in.get("label") or "unknown")
        sentiment = {
            "valence": _clip(float(valence), -1.0, 1.0) if valence is not None else 0.0,
            "arousal": _clip(float(arousal), 0.0, 1.0) if arousal is not None else 0.0,
            "label": s_label,
        }
    elif features is not None:
        sentiment = heuristic_sentiment(features)
    else:
        sentiment = {"valence": 0.0, "arousal": 0.0, "label": "unknown"}

    return {
        "depression_prob": prob_f,
        "depression_label": str(label),
        "phq8_regression": float(phq) if phq is not None else None,
        "sentiment": sentiment,
        "confidence": _clip(float(confidence), 0.0, 1.0),
        "model_name": str(model_name),
        "disclaimer": DISCLAIMER,
        "status": "ok",
        "features": {k: float(v) for k, v in extra_features.items()} if extra_features else None,
    }


def no_model_result(features: Optional[dict] = None, errors: Optional[list[str]] = None) -> dict[str, Any]:
    """Honest CONTRACT-shaped result when nothing trained is loadable."""
    return {
        "depression_prob": None,
        "depression_label": "uncertain",
        "phq8_regression": None,
        "sentiment": {"valence": 0.0, "arousal": 0.0, "label": "unknown"},
        "confidence": 0.0,
        "model_name": "none_trained_model_loaded",
        "disclaimer": DISCLAIMER,
        "status": "no_model",
        "message": "no trained model loaded — run training (python scripts/train_all.py)",
        "features": {k: float(v) for k, v in features.items()} if features else None,
        "attempt_errors": list(errors or []),
    }


# --------------------------------------------------------------------------
# Candidate discovery
# --------------------------------------------------------------------------
def _kind_for_module_name(module_name: str) -> Optional[str]:
    return _ALIAS_TO_KIND.get(str(module_name))


def _resolve_canonical_module(kind: str):
    """Single canonical ``src.models.<kind>`` module object, or None.

    Adoption order (fix round 1): an already-loaded canonical module wins;
    otherwise an already-loaded bare-name twin (``deep_audio`` etc., put
    there by a script that inserted ``src/models`` on sys.path) is adopted
    AS the canonical object -- aliased into ``sys.modules[canonical]``
    without importing anything, so no second module object (and no second
    classical ``_MODEL_CACHE``) is ever created.  Only when neither is
    loaded is the canonical module imported (then aliased under the bare
    name so a later bare import reuses the same object).
    """
    _ensure_paths()
    import importlib

    canonical = _KIND_TO_CANONICAL.get(kind, f"src.models.{kind}")
    existing = sys.modules.get(canonical)
    if existing is not None:
        if sys.modules.get(kind) is None:
            sys.modules[kind] = existing
        return existing
    bare = sys.modules.get(kind)
    if bare is not None:
        sys.modules[canonical] = bare
        return bare
    try:
        mod = importlib.import_module(canonical)
    except Exception:
        mod = None
    if mod is not None:
        sys.modules.setdefault(kind, mod)
        return mod
    try:
        mod = importlib.import_module(kind)
    except Exception:
        return None
    sys.modules[canonical] = mod
    return mod


def _import_candidate(module_name: str):
    kind = _kind_for_module_name(module_name)
    if kind is not None:
        return _resolve_canonical_module(kind)
    _ensure_paths()
    import importlib

    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _find_deep_artifacts(models_dir: Optional[Path] = None) -> list[Path]:
    """Trained-deep artifact files under ``models/`` (classical excluded).

    Prefix brittleness (documented, fix round 1): the recognised prefixes
    in ``_DEEP_ARTIFACT_PREFIXES`` (``deep*``, ``melcnn*``/``mel_cnn*``/
    ``mel-cnn*``, ``embedding_head*``/``embed_head*``) with suffixes in
    ``_DEEP_ARTIFACT_SUFFIXES`` are *guessed* naming conventions -- no
    trainer in this repo writes deep artifacts under a fixed name today
    (``scripts/train_deep.py --save-model`` takes an arbitrary path), so a
    future artifact named e.g. ``ssl_head.joblib`` would be missed.
    Fail-safe direction is deliberate: a miss (false negative) merely skips
    the deep probe and the classical tier serves; a false positive (any
    deep-prefixed file) costs at most one probe call whose result must
    still pass the trained-result check before it can be used.
    """
    root = Path(models_dir) if models_dir is not None else MODELS_DIR
    if not root.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(root.iterdir()):
        if not p.is_file():
            continue
        name = p.name.lower()
        if name.startswith(("classical", "synthetic_fallback", "best_model", "model.")):
            continue
        if p.suffix.lower() in _DEEP_ARTIFACT_SUFFIXES and name.startswith(_DEEP_ARTIFACT_PREFIXES):
            found.append(p)
    return found


def _parse_trained_marker(value: Any) -> bool:
    """Parse a present marker/flag value to bool (never via bare ``bool()``).

    ``bool("false")`` is True in Python -- the bug this fixes.  Rules:
    bools pass through; strings (case/space-insensitive) ``true/1/yes/y/t/on``
    -> True and ``false/0/no/n/f/off`` (or empty) -> False; numbers by
    truthiness.  A present ``None`` -> False: an explicit-but-null marker is
    a veto, not "unknown" (unknown is reserved for a *missing* marker).
    Any other present-but-unrecognised value -> False (fail-safe veto).
    """
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1", "yes", "y", "t", "on"):
            return True
        return False  # recognised false spellings, empty, or unrecognised: veto
    return bool(value)


def _module_trained_marker(mod: Any) -> Optional[bool]:
    """Explicit trained marker on a deep module: True/False, or None=unknown.

    Checks (in order) boolean module attrs ``TRAINED``/``MODEL_TRAINED``/
    ``IS_TRAINED``/``HAS_TRAINED_MODEL``/``TRAINED_MODEL_LOADED`` and
    callables ``has_trained_model()``/``is_trained()``.  Present values are
    parsed by ``_parse_trained_marker`` (string-safe; present None vetoes).
    Current ``deep_audio`` has none of these, so this returns None there.
    """
    if mod is None:
        return None
    for attr in _DEEP_TRAINED_ATTRS:
        if hasattr(mod, attr):
            try:
                return _parse_trained_marker(getattr(mod, attr))
            except Exception:
                return None
    for fname in _DEEP_TRAINED_CALLABLES:
        fn = getattr(mod, fname, None)
        if callable(fn):
            try:
                return _parse_trained_marker(fn())
            except Exception:
                return None
    return None


def _deep_trained_status(mod: Any = None, models_dir: Optional[Path] = None) -> tuple[bool, str, list[Path], Optional[bool]]:
    """Decide ONCE, before any deep predict call, whether a probe is allowed.

    Returns ``(should_probe, reason, artifacts, marker)``.  Fail-safe:
    unknown (no marker, no artifact) => ``should_probe=False``.  An explicit
    marker of False vetoes artifacts; a marker of True allows the probe
    even without artifact files (in-memory fitted predictor).  When artifacts
    exist but the module gives no marker, the probe is allowed once and the
    result must still pass ``_deep_result_is_trained`` before it is used.
    """
    artifacts = _find_deep_artifacts(models_dir)
    marker = _module_trained_marker(mod)
    if marker is True:
        return True, "deep module trained marker is True", artifacts, marker
    if marker is False:
        return False, "deep module trained marker is False (explicit veto)", artifacts, marker
    if artifacts:
        return True, f"trained deep artifact(s) present: {[p.name for p in artifacts]}", artifacts, marker
    return False, "no trained deep artifact and no module TRAINED marker (unknown => untrained, fail-safe)", artifacts, marker


def model_availability() -> dict[str, Any]:
    """Report (without predicting) which prediction routes look loadable.

    One route per canonical ``src.models.*`` module.  The deep route is
    reported available only when ``_deep_trained_status`` allows a probe
    (trained marker True or a deep artifact under ``models/``); a bare
    importable deep module whose default predict is the untrained
    heuristic is reported unavailable, with the gate reason in ``reason``.
    """
    routes: list[dict[str, Any]] = []
    seen_modules: set[int] = set()
    deep_status = _deep_trained_status(_resolve_canonical_module("deep_audio"))
    for module_name, kind in _CANDIDATE_MODULES:
        mod = _import_candidate(module_name)
        if mod is None:
            routes.append({"route": kind, "module": module_name, "available": False, "reason": "module not importable (not landed yet or optional dep missing)"})
            continue
        if id(mod) in seen_modules:
            continue  # alias resolved to an already-reported canonical object
        seen_modules.add(id(mod))
        fn_name = next((f for f in _PREDICT_FUNCS if callable(getattr(mod, f, None))), None)
        extra: dict[str, Any] = {}
        available = fn_name is not None
        reason = "ok" if fn_name else "module present but no predict function found"
        if kind == "deep_audio":
            should_probe, why, artifacts, marker = deep_status
            available = bool(fn_name is not None and should_probe)
            reason = why if (fn_name is not None and not should_probe) else reason
            extra = {
                "caveat": (
                    "module-level predict_audio falls back to an UNTRAINED heuristic when no fitted "
                    "head/model is supplied; the resolver skips the probe entirely unless a trained "
                    "marker/artifact is present, and ignores any heuristic result"
                ),
                "trained_marker": marker,
                "deep_artifacts": [p.name for p in artifacts],
                "probe_allowed": bool(should_probe),
            }
        routes.append(
            {
                "route": kind,
                "module": module_name,
                "available": available,
                "function": fn_name,
                "reason": reason,
                **extra,
            }
        )
    bundles = _find_bundles()
    return {"routes": routes, "joblib_bundles": [str(p) for p in bundles], "any_available": any(r["available"] for r in routes) or bool(bundles)}


def _find_bundles() -> list[Path]:
    if not MODELS_DIR.is_dir():
        return []
    found: list[Path] = []
    for name in _BUNDLE_NAMES:
        p = MODELS_DIR / name
        if p.is_file():
            found.append(p)
    for p in sorted(MODELS_DIR.glob("*.joblib")) + sorted(MODELS_DIR.glob("*.pkl")):
        if p not in found:
            found.append(p)
    return found


def _call_predict(fn, wav_path: Path, transcript: Optional[str] = None):
    """Call a tier ``predict_audio`` WITHOUT passing ``model_path``.

    Classical ``predict_audio(wav_path, model_path=...)`` bypasses its
    module-level (path, mtime, size) cache and calls
    ``DepressionClassifier.load`` on every invocation -- the old resolver
    always passed ``model_path=<models/classical.joblib>``, reloading the
    joblib 3/3 calls (A3 load-counter probe).  Calling with no
    ``model_path``/``classifier`` uses ``_load_default_classifier()``,
    which loads once and serves the cached object thereafter.  The bundle
    fallback in ``predict_audio`` (below) still covers the case where the
    classical module itself is absent/unusable.

    ``fn`` is called exactly once: transcript acceptance is decided up
    front from ``inspect.signature`` (explicit ``transcript`` parameter or
    ``**kwargs``), never by blind TypeError retry -- a TypeError raised
    *inside* ``fn`` propagates to the tier loop's handler, recorded once,
    instead of silently re-executing the model.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_transcript = "transcript" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_transcript:
        return fn(str(wav_path), transcript=transcript)
    return fn(str(wav_path))


def _explicit_trained_flag(payload: Any) -> Optional[bool]:
    """Explicit trained flag carried on a raw/normalized result, if any.

    Recognised keys (checked on the RAW deep result before normalization
    drops unknown keys): ``trained``, ``is_trained``, ``model_trained``,
    ``trained_model`` (bools).  Also honours a ``backend``/``source``
    string naming a heuristic backend (deep ``predict_detailed`` extras
    use ``backend="heuristic-untrained"``).  Returns None when the payload
    carries no explicit flag -- the current deep_audio contract does not,
    which is exactly why the artifact/marker gate above exists.
    """
    if not isinstance(payload, dict):
        return None
    for key in ("trained", "is_trained", "model_trained", "trained_model"):
        if key in payload and payload[key] is not None:
            return _parse_trained_marker(payload[key])  # string-safe ("false" != True)
    for key in ("backend", "source"):
        val = str(payload.get(key) or "").lower()
        if "heuristic" in val or "untrained" in val:
            return False
    return None


def _is_untrained_heuristic(result: dict[str, Any], raw: Any = None) -> bool:
    """Agent 4's deep_audio returns an untrained-CAP375 heuristic when no head
    is fitted.  That is a graceful demo fallback inside that module, but it is
    NOT a trained model -- the resolver must not let it shadow a trained
    classical/bundle model or masquerade as a real probability.

    Decision order (W2-B fix 3): an explicit trained flag on the raw (or
    normalized) payload wins; otherwise fall back to the legacy
    model_name check (``untrained`` / ``heuristic``+``fallback``), which is
    retained only for payloads with no explicit flag.
    """
    flag = _explicit_trained_flag(raw) if raw is not None else None
    if flag is None:
        flag = _explicit_trained_flag(result)
    if flag is not None:
        return not flag
    name = str(result.get("model_name") or "").lower()
    return "untrained" in name or ("heuristic" in name and "fallback" in name)


def _deep_result_is_trained(raw: Any, normalized: dict[str, Any], probe_allowed: bool) -> bool:
    """Fail-safe trained check for a deep-tier result (see fix 3).

    * explicit flag True/False on the raw payload decides;
    * otherwise any heuristic indicator (backend/name) => untrained;
    * otherwise accept only if the pre-call gate allowed the probe
      (trained marker True or artifact present).  Unknown => untrained.
    """
    flag = _explicit_trained_flag(raw)
    if flag is not None:
        return flag
    if _is_untrained_heuristic(normalized, raw):
        return False
    return bool(probe_allowed)


def _text_sentiment(transcript: Optional[str]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Agent 4 text sentiment for an optional transcript (fusion of the
    sentiment signal only -- text sentiment never invents a depression prob)."""
    if not transcript:
        return None, None
    mod = _resolve_canonical_module("text_sentiment")
    if mod is None:
        return None, None
    raw = None
    source = None
    try:
        if callable(getattr(mod, "predict_text_sentiment", None)):
            raw = mod.predict_text_sentiment(transcript)
        elif callable(getattr(mod, "score_text", None)):
            raw = mod.score_text(transcript)
    except Exception:
        return None, None
    if not isinstance(raw, dict) or "valence" not in raw:
        return None, None
    source = str(raw.get("source") or "text_sentiment")
    sentiment = {
        "valence": _clip(float(raw.get("valence", 0.0)), -1.0, 1.0),
        "arousal": _clip(float(raw.get("arousal", raw.get("arousal_proxy", 0.0))), 0.0, 1.0),
        "label": str(raw.get("label") or "unknown"),
    }
    return sentiment, source


_BUNDLE_CACHE: dict[tuple[str, float, int], Any] = {}


def _load_bundle_cached(bundle_path: Path):
    """``joblib.load`` cached by (resolved path, mtime, size).

    Same key discipline as classical ``_load_default_classifier``: a bundle
    unchanged on disk is loaded once and served from cache thereafter; a
    rewritten bundle (mtime/size change) reloads.  Used by the bundle
    fallback so it cannot regress into a per-call reload if it becomes the
    serving path (classical module absent/unusable).
    """
    import joblib

    p = Path(bundle_path)
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime, st.st_size)
    if key not in _BUNDLE_CACHE:
        _BUNDLE_CACHE[key] = joblib.load(str(p))
    return _BUNDLE_CACHE[key]


def _predict_with_bundle(bundle_path: Path, features: dict[str, float], wav_path: Path) -> dict[str, Any]:
    obj = _load_bundle_cached(bundle_path)
    # Agent 3's DepressionClassifier (and similar objects) predict from a wav
    # directly; prefer that over feeding our 10 fallback features to it.
    candidate = obj.get("model") or obj.get("classifier") or obj.get("estimator") if isinstance(obj, dict) else obj
    if candidate is not None and callable(getattr(candidate, "predict_audio", None)):
        return normalize_prediction(candidate.predict_audio(str(wav_path)), model_name=bundle_path.stem, features=features)
    estimator = obj
    names: list[str] = list(FEATURE_NAMES)
    model_name = bundle_path.stem
    if isinstance(obj, dict):
        estimator = obj.get("model") or obj.get("estimator") or obj.get("pipeline") or obj.get("classifier")
        names = list(obj.get("features") or obj.get("feature_names") or FEATURE_NAMES)
        model_name = str(obj.get("model_name") or model_name)
        if obj.get("trained_on") == "SYNTHETIC" and "synthetic" not in model_name.lower():
            model_name = f"{model_name}_SYNTHETIC"
    if estimator is None:
        raise TypeError(f"bundle {bundle_path.name} contains no estimator")
    usable = [n for n in names if n in features] or list(FEATURE_NAMES)
    X = feature_vector(features, usable)
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(X), dtype=float)
        classes = list(getattr(estimator, "classes_", [0, 1]))
        if 1 in classes:
            prob = float(proba[0, classes.index(1)])
        else:
            prob = float(proba[0, -1])
    elif hasattr(estimator, "decision_function"):
        score = float(np.asarray(estimator.decision_function(X)).ravel()[0])
        prob = 1.0 / (1.0 + math.exp(-score))
    else:
        prob = float(np.asarray(estimator.predict(X)).ravel()[0])
    return normalize_prediction(prob, model_name=model_name, features=features)


def _with_text_sentiment(result: dict[str, Any], transcript: Optional[str]) -> dict[str, Any]:
    text_sent, text_src = _text_sentiment(transcript)
    if text_sent is not None:
        result["sentiment"] = text_sent
        result["sentiment_source"] = text_src
    return result


def _fuse_tiers(deep_result: dict[str, Any], classical_result: dict[str, Any]) -> dict[str, Any]:
    """Late fusion of two *trained* tiers: simple mean (uncalibrated).

    Weights/thresholds should be fixed on dev and frozen before any test
    look-in (Agent 1); with no dev calibration available we average equally
    and shrink confidence by tier disagreement.  p in [0.35, 0.65] is
    ``uncertain`` via :func:`label_for_prob`.
    """
    p_deep = float(deep_result["depression_prob"])
    p_cl = float(classical_result["depression_prob"])
    prob = _clip(0.5 * (p_deep + p_cl), 0.0, 1.0)
    disagreement = abs(p_deep - p_cl)
    confidence = _clip(max(prob, 1.0 - prob) * (1.0 - 0.5 * disagreement), 0.0, 1.0)
    fused = dict(classical_result)
    fused.update(
        {
            "depression_prob": prob,
            "depression_label": label_for_prob(prob),
            "phq8_regression": classical_result.get("phq8_regression", deep_result.get("phq8_regression")),
            "sentiment": deep_result.get("sentiment") or classical_result.get("sentiment"),
            "confidence": confidence,
            "model_name": f"late_fusion(deep+classical) deep={deep_result.get('model_name')} classical={classical_result.get('model_name')}",
            "disclaimer": DISCLAIMER,
            "status": "ok",
            "fusion": {
                "deep_prob": p_deep,
                "classical_prob": p_cl,
                "weights": {"deep": 0.5, "classical": 0.5},
                "note": "simple uncalibrated average; fix weights/threshold on dev before using seriously",
            },
        }
    )
    return fused


def predict_audio(wav_path: str | Path, transcript: Optional[str] = None) -> dict[str, Any]:
    """CONTRACT ``predict_audio``: degrade deep -> classical -> bundles ->
    heuristics/no-model.  Never fakes a probability; disclaimer always set."""
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"wav file not found: {path}")

    features: Optional[dict[str, float]] = None
    try:
        features = extract_simple_features(path)
    except Exception:
        features = None

    errors: list[str] = []
    tier_results: dict[str, dict[str, Any]] = {}

    # --- Deep gate, checked ONCE before any predict call (W2-B fix 2/3) ---
    # Marker is read from an already-loaded deep module if there is one;
    # otherwise artifact presence decides whether the (single, canonical)
    # deep module is even imported/probed.  No marker + no artifact =>
    # skip the heuristic probe entirely: 0 deep predict calls.
    _loaded_deep = sys.modules.get("src.models.deep_audio") or sys.modules.get("deep_audio")
    deep_probe_allowed, deep_reason, _deep_artifacts, _deep_marker = _deep_trained_status(_loaded_deep)
    if deep_probe_allowed and _loaded_deep is None:
        _deep_mod = _resolve_canonical_module("deep_audio")
        deep_probe_allowed, deep_reason, _deep_artifacts, _deep_marker = _deep_trained_status(_deep_mod)

    seen_module_ids: set[int] = set()
    attempted_kinds: set[str] = set()
    for module_name, kind in _CANDIDATE_MODULES:
        if kind == "text_sentiment" and transcript is None:
            continue  # text route needs words; wav-only callers skip it
        if kind in tier_results or kind in attempted_kinds:
            continue  # at most one attempt (hence at most one call) per tier
        if kind == "deep_audio" and not deep_probe_allowed:
            attempted_kinds.add(kind)
            errors.append(
                f"{module_name}: deep probe skipped -- {deep_reason}; "
                "untrained heuristic is never called or shipped"
            )
            continue
        mod = _import_candidate(module_name)
        if mod is None:
            continue
        if id(mod) in seen_module_ids:
            continue  # alias resolved to the canonical object already tried
        seen_module_ids.add(id(mod))
        attempted_kinds.add(kind)
        fn = next((getattr(mod, f) for f in _PREDICT_FUNCS if callable(getattr(mod, f, None))), None)
        if fn is None:
            errors.append(f"{module_name}: no predict function")
            continue
        try:
            raw = _call_predict(fn, path, transcript)
            result = normalize_prediction(raw, model_name=f"{module_name}.{fn.__name__}", features=features)
            if kind == "deep_audio":
                if not _deep_result_is_trained(raw, result, deep_probe_allowed):
                    errors.append(
                        f"{module_name}.{fn.__name__}: untrained/unknown deep result "
                        f"({result['model_name']}) -- not a trained model, ignoring"
                    )
                    continue
            elif _is_untrained_heuristic(result, raw):
                errors.append(
                    f"{module_name}.{fn.__name__}: untrained heuristic only "
                    f"({result['model_name']}) -- not a trained model, ignoring"
                )
                continue
            tier_results[kind] = result
            if kind == "classical":
                break  # classical is the last depression-probability tier; stop here
        except Exception as exc:  # model exists but untrained / dep missing etc.
            errors.append(f"{module_name}.{fn.__name__}: {type(exc).__name__}: {exc}")
            continue

    if "deep_audio" in tier_results and "classical" in tier_results:
        return _with_text_sentiment(_fuse_tiers(tier_results["deep_audio"], tier_results["classical"]), transcript)
    if "classical" in tier_results:
        return _with_text_sentiment(tier_results["classical"], transcript)
    if "deep_audio" in tier_results:
        return _with_text_sentiment(tier_results["deep_audio"], transcript)
    if "text_sentiment" in tier_results:
        return _with_text_sentiment(tier_results["text_sentiment"], transcript)

    for bundle in _find_bundles():
        if features is None:
            break
        try:
            result = _predict_with_bundle(bundle, features, path)
            if _is_untrained_heuristic(result):
                errors.append(f"bundle {bundle.name}: untrained heuristic only, ignoring")
                continue
            return _with_text_sentiment(result, transcript)
        except Exception as exc:
            errors.append(f"bundle {bundle.name}: {type(exc).__name__}: {exc}")
            continue

    # Heuristics/no-model tier: text sentiment (if a transcript was supplied)
    # may still fill the *sentiment* proxy, but depression_prob stays None.
    result = no_model_result(features=features, errors=errors)
    return _with_text_sentiment(result, transcript)


__all__ = [
    "DISCLAIMER",
    "FEATURE_NAMES",
    "extract_simple_features",
    "feature_vector",
    "heuristic_sentiment",
    "make_synthetic_wav",
    "label_for_prob",
    "normalize_prediction",
    "no_model_result",
    "model_availability",
    "predict_audio",
]
