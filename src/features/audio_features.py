"""Speech audio feature extraction (Agent 2: features domain).

Backend strategy (deliberate, for Agents 3/4/5 reproducibility):

* If **librosa** is available it is used (``pip install librosa soundfile``).
* Otherwise a **numpy fallback** computes the *same* feature names/ shapes
  from a hand-rolled STFT (mel filterbank + DCT MFCC, chroma, spectral
  stats, FFT-autocorrelation F0). The fallback needs only numpy + the
  stdlib ``wave`` module, so the pipeline stays verifiable on a bare box.
* Either way the returned dict keys are exactly ``FEATURE_NAMES``
  (fixed, ordered, finite -- no NaN/Inf; unvoiced F0 stats are 0.0).
  Pass ``require_librosa=True`` to make a missing librosa a hard,
  instructive ``ImportError`` instead of the fallback.

``extract_features(wav_path, transcript_path=None) -> (dict, names)``

Participant-only masking: when a transcript is given, audio is sliced to
the participant's own segments (Ellie dropped -- Ellie features are a
known shortcut, never shipped) *before* acoustic stats, following the
verified recipe: ``scrubbed_entry`` / ``xxx``-only / <1 s turns dropped
(see ``src.data.loader.participant_segments``; exact turn text is
preserved separately for Agent 4's text branch), near-zero-energy
slices dropped here, and each kept slice padded by 50 ms per side.
Transcript proxies (words/sec over kept turns, inter-turn pauses) are
added. ``participant_only_applied`` says whether masking happened.
Gender is never a feature (not in ``FEATURE_NAMES``); group = participant.

Feature families (eGeMAPS-style summary, hand-rolled subset):
duration/RMS/energy, ZCR, spectral centroid/rolloff/bandwidth,
16 mel-band log-stats, 13 MFCC mean/std, 12 chroma mean/std,
F0 median/IQR/p10/p90 + voiced ratio + jitter proxy (mean |dF0|/mean F0)
+ shimmer proxy (frame-RMS variability), energy-VAD pause/speech ratios,
and transcript speech-rate proxies. Silence/pause = RMS frames below
``max(1e-4, 0.08 * 95th-percentile frame RMS)``.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

try:  # numpy is the one hard dep of the fallback; librosa is optional.
    import numpy as np
except ImportError:  # pragma: no cover - exercised only on bare boxes
    np = None  # type: ignore[assignment]

try:
    import librosa
except ImportError:
    librosa = None  # type: ignore[assignment]

LIBROSA_AVAILABLE = librosa is not None

N_MFCC = 13
N_MEL = 16
N_CHROMA = 12
FRAME_LENGTH = 2048
HOP_LENGTH = 512
FMIN_HZ = 50.0
FMAX_HZ = 400.0
TARGET_SR = 16000

_LIBROSA_MISSING_MSG = (
    "librosa is required but not installed. Install it with:\n"
    "    pip install librosa soundfile\n"
    "(or pass require_librosa=False to use the built-in numpy fallback, "
    "which needs only numpy.)"
)


def _fd(name: str, value) -> tuple[str, float]:
    return name, _finite(value)


def _finite(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0


def _build_feature_names() -> list[str]:
    names: list[str] = [
        "duration_sec", "sample_rate",
        "rms_mean", "rms_std", "rms_max", "energy_mean",
        "zcr_mean", "zcr_std",
        "spectral_centroid_mean", "spectral_centroid_std",
        "spectral_rolloff_mean", "spectral_rolloff_std",
        "spectral_bandwidth_mean", "spectral_bandwidth_std",
        "spectral_flux_mean",
    ]
    names += [f"mel_mean_{i}" for i in range(N_MEL)] + [f"mel_std_{i}" for i in range(N_MEL)]
    names += [f"mfcc_mean_{i}" for i in range(N_MFCC)] + [f"mfcc_std_{i}" for i in range(N_MFCC)]
    names += [f"chroma_mean_{i}" for i in range(N_CHROMA)] + [f"chroma_std_{i}" for i in range(N_CHROMA)]
    names += [
        "f0_median", "f0_mean", "f0_std", "f0_iqr", "f0_p10", "f0_p90",
        "voiced_ratio", "f0_jitter_proxy", "shimmer_proxy",
        "pause_ratio", "speech_ratio", "n_pauses", "mean_pause_sec",
        "max_pause_sec", "pauses_per_sec",
        "transcript_available", "participant_only_applied", "segment_count",
        "words_total", "words_per_sec", "mean_utterance_chars", "mean_turn_pause_sec",
    ]
    return names


FEATURE_NAMES: list[str] = _build_feature_names()


def get_feature_names() -> list[str]:
    return list(FEATURE_NAMES)


def _require_numpy():
    if np is None:
        raise ImportError(
            "numpy is required for audio features. Install it with: pip install numpy "
            "(plus, for the librosa backend: pip install librosa soundfile)"
        )


# --------------------------------------------------------------------------
# Wav IO (stdlib) + synthetic helper
# --------------------------------------------------------------------------
def load_wav_stdlib(path: str | Path) -> tuple["np.ndarray", int]:
    """Load a PCM wav via stdlib ``wave`` -> (mono float32 in [-1,1], sample_rate)."""
    _require_numpy()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    with wave.open(str(path), "rb") as wf:
        n_ch, sw, sr, n_frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(n_frames)
    if n_frames == 0 or not raw:
        return np.zeros(0, dtype=np.float32), int(sr)
    if sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        triplets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (triplets[:, 0].astype(np.int32) | (triplets[:, 1].astype(np.int32) << 8)
                | (triplets[:, 2].astype(np.int32) << 16))
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        data = ints.astype(np.float32) / float(1 << 23)
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / float(1 << 31)
    else:
        raise ValueError(f"unsupported wav sample width {sw} bytes: {path}")
    if n_ch > 1:
        data = data[: (len(data) // n_ch) * n_ch].reshape(-1, n_ch).mean(axis=1)
    return data.astype(np.float32), int(sr)


def write_pcm_wav(path: str | Path, samples, sr: int = TARGET_SR) -> Path:
    """Write mono 16-bit PCM wav from floats in [-1,1] (stdlib only)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"".join(struct.pack("<h", int(max(-1.0, min(1.0, float(s))) * 32767)) for s in samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(frames)
    return path


def make_synthetic_wav(
    path: str | Path,
    frequency_hz: float = 220.0,
    *,
    duration_sec: float = 2.0,
    sr: int = TARGET_SR,
    amplitude: float = 0.5,
    tone_sec: float = 0.0,
    pause_sec: float = 0.0,
    end_frequency_hz: float | None = None,
    segments: list[tuple[float, float, float]] | None = None,
) -> Path:
    """Generate a short synthetic wav (tones/sweeps, optional pauses) -- stdlib only.

    ``segments`` overrides the tone/pause pattern: list of
    ``(freq_hz, duration_sec, amplitude)``; freq 0 = silence. Otherwise a
    tone at ``frequency_hz`` (optionally gliding to ``end_frequency_hz``)
    fills ``duration_sec``, optionally chopped into ``tone_sec`` bursts
    separated by ``pause_sec`` silences. Used by the EDA script + tests so
    the pipeline is verifiable with no real DAIC-WOZ audio.
    """
    samples: list[float] = []
    if segments:
        for freq, dur, amp in segments:
            n = int(sr * dur)
            for i in range(n):
                t = i / sr
                samples.append(amp * math.sin(2 * math.pi * freq * t) if freq > 0 else 0.0)
        return write_pcm_wav(path, samples, sr)
    total = int(sr * duration_sec)
    phase = 0.0
    for i in range(total):
        t = i / sr
        in_pause = False
        if pause_sec > 0 and tone_sec > 0:
            cycle = tone_sec + pause_sec
            in_pause = (t % cycle) >= tone_sec
        if in_pause:
            samples.append(0.0)
            continue
        f = frequency_hz if end_frequency_hz is None else (
            frequency_hz + (end_frequency_hz - frequency_hz) * (t / duration_sec if duration_sec else 0))
        phase += 2 * math.pi * f / sr
        envelope = 0.85 + 0.15 * math.sin(2 * math.pi * 3.0 * t)
        samples.append(amplitude * envelope * math.sin(phase))
    return write_pcm_wav(path, samples, sr)


# alias kept for readability at call sites
write_synthetic_wav = make_synthetic_wav


# --------------------------------------------------------------------------
# Frame helpers shared by backends
# --------------------------------------------------------------------------
def _frame_signal(y: "np.ndarray", frame_length: int = FRAME_LENGTH, hop: int = HOP_LENGTH) -> "np.ndarray":
    if len(y) < frame_length:
        y = np.concatenate([y, np.zeros(frame_length - len(y), dtype=y.dtype)])
    n_frames = 1 + (len(y) - frame_length) // hop
    idx = np.arange(frame_length)[None, :] + hop * np.arange(n_frames)[:, None]
    return y[idx]


def _rms_zcr_frames(y: "np.ndarray") -> tuple["np.ndarray", "np.ndarray"]:
    frames = _frame_signal(y)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)
    return rms, zcr


def _pause_stats(rms: "np.ndarray", sr: int, duration: float) -> dict:
    if len(rms) == 0 or duration <= 0:
        return dict(pause_ratio=0.0, speech_ratio=0.0, n_pauses=0.0,
                    mean_pause_sec=0.0, max_pause_sec=0.0, pauses_per_sec=0.0)
    thresh = max(1e-4, 0.08 * float(np.percentile(rms, 95)))
    silent = rms < thresh
    frame_sec = HOP_LENGTH / float(sr)
    runs: list[float] = []
    run = 0
    for s in silent:
        if s:
            run += 1
        elif run:
            runs.append(run * frame_sec)
            run = 0
    if run:
        runs.append(run * frame_sec)
    pauses = [r for r in runs if r >= 0.05]
    pause_ratio = float(np.mean(silent)) if len(silent) else 0.0
    return dict(
        pause_ratio=_finite(pause_ratio),
        speech_ratio=_finite(1.0 - pause_ratio),
        n_pauses=float(len(pauses)),
        mean_pause_sec=_finite(np.mean(pauses)) if pauses else 0.0,
        max_pause_sec=_finite(np.max(pauses)) if pauses else 0.0,
        pauses_per_sec=_finite(len(pauses) / duration) if duration > 0 else 0.0,
    )


def _f0_stats(f0_voiced: "np.ndarray", f0_all_len: int) -> dict:
    if f0_voiced is None or len(f0_voiced) == 0:
        return dict(f0_median=0.0, f0_mean=0.0, f0_std=0.0, f0_iqr=0.0, f0_p10=0.0,
                    f0_p90=0.0, voiced_ratio=0.0, f0_jitter_proxy=0.0, shimmer_proxy=0.0)
    jitter = float(np.mean(np.abs(np.diff(f0_voiced))) / np.mean(f0_voiced)) if len(f0_voiced) > 1 and np.mean(f0_voiced) > 0 else 0.0
    return dict(
        f0_median=_finite(np.median(f0_voiced)),
        f0_mean=_finite(np.mean(f0_voiced)),
        f0_std=_finite(np.std(f0_voiced)),
        f0_iqr=_finite(np.percentile(f0_voiced, 75) - np.percentile(f0_voiced, 25)),
        f0_p10=_finite(np.percentile(f0_voiced, 10)),
        f0_p90=_finite(np.percentile(f0_voiced, 90)),
        voiced_ratio=_finite(len(f0_voiced) / f0_all_len) if f0_all_len else 0.0,
        f0_jitter_proxy=_finite(jitter),
        shimmer_proxy=0.0,  # filled from frame RMS by caller
    )


def _summarize(arrays: dict, f0_voiced, sr: int, duration: float, rms_frames) -> dict:
    """arrays: mfcc, mel_db, chroma, centroid, rolloff, bandwidth, flux, zcr (per-feature 1-D or 2-D rows=coeffs)."""
    out: dict[str, float] = {}
    def meanstd(prefix: str, arr, n: int):
        a = np.atleast_2d(np.asarray(arr, dtype=float)) if arr is not None and len(np.atleast_1d(arr)) else None
        for i in range(n):
            if a is not None and a.shape[0] > i and a.shape[1] > 0:
                out[f"{prefix}_mean_{i}"] = _finite(np.mean(a[i]))
                out[f"{prefix}_std_{i}"] = _finite(np.std(a[i]))
            else:
                out[f"{prefix}_mean_{i}"] = 0.0
                out[f"{prefix}_std_{i}"] = 0.0

    def meanstd1(prefix: str, arr):
        a = np.asarray(arr, dtype=float).ravel() if arr is not None else np.array([])
        out[f"{prefix}_mean"] = _finite(np.mean(a)) if len(a) else 0.0
        out[f"{prefix}_std"] = _finite(np.std(a)) if len(a) else 0.0

    meanstd("mel", arrays.get("mel_db"), N_MEL)
    meanstd("mfcc", arrays.get("mfcc"), N_MFCC)
    meanstd("chroma", arrays.get("chroma"), N_CHROMA)
    meanstd1("spectral_centroid", arrays.get("centroid"))
    meanstd1("spectral_rolloff", arrays.get("rolloff"))
    meanstd1("spectral_bandwidth", arrays.get("bandwidth"))
    meanstd1("zcr", arrays.get("zcr"))
    out["spectral_flux_mean"] = _finite(np.mean(arrays["flux"])) if arrays.get("flux") is not None and len(np.atleast_1d(arrays["flux"])) else 0.0
    out["duration_sec"] = _finite(duration)
    out["sample_rate"] = _finite(sr)
    if rms_frames is not None and len(rms_frames):
        out["rms_mean"] = _finite(np.mean(rms_frames))
        out["rms_std"] = _finite(np.std(rms_frames))
        out["rms_max"] = _finite(np.max(rms_frames))
        out["energy_mean"] = _finite(np.mean(np.asarray(rms_frames, dtype=float) ** 2))
    else:
        out.update(rms_mean=0.0, rms_std=0.0, rms_max=0.0, energy_mean=0.0)
    f0s = _f0_stats(f0_voiced, len(rms_frames) if rms_frames is not None else 0)
    if rms_frames is not None and len(rms_frames) > 1 and np.mean(rms_frames) > 0:
        f0s["shimmer_proxy"] = _finite(np.mean(np.abs(np.diff(rms_frames))) / np.mean(rms_frames))
    out.update(f0s)
    out.update(_pause_stats(np.asarray(rms_frames, dtype=float) if rms_frames is not None else np.array([]), sr, duration))
    return out


# --------------------------------------------------------------------------
# Numpy fallback backend
# --------------------------------------------------------------------------
def _mel_filterbank(sr: int, n_fft: int, n_mels: int = N_MEL, fmin: float = 20.0) -> "np.ndarray":
    fmax = sr / 2.0
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    freqs = mel2hz(mels)
    bins = np.floor((n_fft + 1) * freqs / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        lo, ce, hi = bins[i], bins[i + 1], bins[i + 2]
        if ce > lo:
            fb[i, lo:ce] = np.linspace(0, 1, ce - lo, endpoint=False)
        if hi > ce:
            fb[i, ce:hi] = np.linspace(1, 0, hi - ce, endpoint=False)
    return fb


def _dct_matrix(n_in: int, n_out: int) -> "np.ndarray":
    n = np.arange(n_in)[None, :]
    k = np.arange(n_out)[:, None]
    m = np.cos(np.pi * k * (2 * n + 1) / (2 * n_in))
    m[0] *= 1.0 / math.sqrt(2.0)
    return m * math.sqrt(2.0 / n_in)


def _features_numpy(y: "np.ndarray", sr: int) -> dict:
    frames = _frame_signal(y)
    window = np.hanning(FRAME_LENGTH).astype(np.float32)
    spec = np.fft.rfft(frames * window, axis=1)  # (frames, bins)
    mag = np.abs(spec).T  # (bins, frames)
    power = mag ** 2
    fb = _mel_filterbank(sr, FRAME_LENGTH)
    mel_power = fb @ power
    mel_db = 10.0 * np.log10(np.maximum(mel_power, 1e-10))
    mfcc = _dct_matrix(N_MEL, N_MFCC) @ mel_db
    freqs = np.fft.rfftfreq(FRAME_LENGTH, d=1.0 / sr)
    denom = np.maximum(mag.sum(axis=0), 1e-12)
    centroid = (freqs[:, None] * mag).sum(axis=0) / denom
    var = (((freqs[:, None] - centroid[None, :]) ** 2) * mag).sum(axis=0) / denom
    bandwidth = np.sqrt(np.maximum(var, 0.0))
    csum = np.cumsum(mag, axis=0)
    thresh = 0.85 * csum[-1][None, :]
    idx = np.argmax(csum >= thresh, axis=0)
    rolloff = freqs[np.clip(idx, 0, len(freqs) - 1)]
    # chroma: pitch class of each bin
    chroma = np.zeros((N_CHROMA, mag.shape[1]))
    valid = freqs > 20.0
    if np.any(valid):
        pc = np.round(12 * np.log2(np.maximum(freqs[valid], 1e-9) / 16.3516)).astype(int) % 12
        np.add.at(chroma, pc, mag[valid])
        mx = np.maximum(chroma.max(axis=0), 1e-12)
        chroma = chroma / mx[None, :]
    if mag.shape[1] > 1:
        flux = np.mean(np.abs(np.diff(mag, axis=1)), axis=0)
    else:
        flux = np.zeros(1)
    rms, zcr = _rms_zcr_frames(y)
    # F0: FFT autocorrelation, chunked (lag in [sr/FMAX, sr/FMIN])
    f0_voiced = _f0_autocorr(frames, sr, rms)
    return _summarize(
        dict(mfcc=mfcc, mel_db=mel_db, chroma=chroma, centroid=centroid,
             rolloff=rolloff, bandwidth=bandwidth, flux=flux, zcr=zcr),
        f0_voiced, sr, len(y) / float(sr) if sr else 0.0, rms)


def _f0_autocorr(frames: "np.ndarray", sr: int, rms: "np.ndarray") -> "np.ndarray":
    if len(frames) == 0 or sr <= 0:
        return np.array([])
    lo = max(1, int(sr / FMAX_HZ))
    hi = min(FRAME_LENGTH - 1, int(sr / FMIN_HZ))
    if hi <= lo:
        return np.array([])
    window = np.hanning(FRAME_LENGTH).astype(np.float32)
    out: list[float] = []
    rms_thresh = max(1e-4, 0.08 * float(np.percentile(rms, 95))) if len(rms) else 1e-4
    chunk = 256
    spec_n = 1 << int(math.ceil(math.log2(2 * FRAME_LENGTH)))
    for start in range(0, len(frames), chunk):
        block = frames[start:start + chunk] * window[None, :]
        spectrum = np.fft.rfft(block, n=spec_n, axis=1)
        ac = np.fft.irfft(spectrum * np.conj(spectrum), n=spec_n, axis=1)[:, :FRAME_LENGTH]
        ac0 = np.maximum(ac[:, 0], 1e-12)
        seg = ac[:, lo:hi + 1] / ac0[:, None]
        lag_rel = np.argmax(seg, axis=1)
        strength = seg[np.arange(len(block)), lag_rel]
        lag = lag_rel + lo
        block_rms = rms[start:start + len(block)]
        voiced = (strength > 0.3) & (block_rms > rms_thresh)
        out.extend((sr / np.maximum(lag[voiced], 1)).tolist())
    return np.asarray(out, dtype=float)


# --------------------------------------------------------------------------
# librosa backend
# --------------------------------------------------------------------------
def _features_librosa(y: "np.ndarray", sr: int) -> dict:
    def feat(fn, **kw):
        try:
            return fn(**kw)
        except Exception:
            return None  # degraded gracefully; summarizer zero-fills
    mfcc = feat(librosa.feature.mfcc, y=y, sr=sr, n_mfcc=N_MFCC, n_fft=FRAME_LENGTH,
                hop_length=HOP_LENGTH, n_mels=N_MEL, fmin=20.0, fmax=sr / 2.0)
    mel = feat(librosa.feature.melspectrogram, y=y, sr=sr, n_fft=FRAME_LENGTH,
               hop_length=HOP_LENGTH, n_mels=N_MEL, fmin=20.0, fmax=sr / 2.0)
    mel_db = librosa.power_to_db(mel) if mel is not None else None
    chroma = feat(librosa.feature.chroma_stft, y=y, sr=sr, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)
    centroid = feat(librosa.feature.spectral_centroid, y=y, sr=sr, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)
    rolloff = feat(librosa.feature.spectral_rolloff, y=y, sr=sr, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)
    bandwidth = feat(librosa.feature.spectral_bandwidth, y=y, sr=sr, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH)
    zcr = feat(librosa.feature.zero_crossing_rate, y=y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)
    rms = feat(librosa.feature.rms, y=y, frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)
    rms_frames = np.asarray(rms, dtype=float).ravel() if rms is not None else _rms_zcr_frames(y)[0]
    # flux proxy from mel spectrogram frame diffs
    flux = np.mean(np.abs(np.diff(mel, axis=1)), axis=0) if mel is not None and mel.shape[1] > 1 else np.zeros(1)
    # F0: pyin preferred, piptrack fallback
    f0_voiced = np.array([])
    try:
        f0, voiced, _probs = librosa.pyin(y, fmin=FMIN_HZ, fmax=FMAX_HZ, sr=sr,
                                          frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH)
        if f0 is not None:
            f0_voiced = np.asarray(f0, dtype=float)[np.asarray(voiced, dtype=bool)]
            f0_voiced = f0_voiced[np.isfinite(f0_voiced) & (f0_voiced > 0)]
    except Exception:
        try:
            D, f0mat, _mag = librosa.piptrack(y=y, sr=sr, fmin=FMIN_HZ, fmax=FMAX_HZ)
            if f0mat is not None and f0mat.size:
                flat = np.asarray(f0mat, dtype=float).ravel()
                f0_voiced = flat[(flat >= FMIN_HZ) & (flat <= FMAX_HZ)]
        except Exception:
            f0_voiced = _f0_autocorr(_frame_signal(y), sr, rms_frames)
    return _summarize(
        dict(mfcc=mfcc, mel_db=mel_db, chroma=chroma,
             centroid=np.asarray(centroid, dtype=float).ravel() if centroid is not None else None,
             rolloff=np.asarray(rolloff, dtype=float).ravel() if rolloff is not None else None,
             bandwidth=np.asarray(bandwidth, dtype=float).ravel() if bandwidth is not None else None,
             flux=flux,
             zcr=np.asarray(zcr, dtype=float).ravel() if zcr is not None else None),
        f0_voiced, sr, len(y) / float(sr) if sr else 0.0, rms_frames)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def _transcript_features(transcript_path: Path | None, y_len_sec: float, sr: int) -> tuple[dict, list]:
    """Return (meta feature dict, participant audio slices as (start,end) seconds)."""
    meta = dict(transcript_available=0.0, participant_only_applied=0.0, segment_count=0.0,
                words_total=0.0, words_per_sec=0.0, mean_utterance_chars=0.0, mean_turn_pause_sec=0.0)
    slices: list[tuple[float, float]] = []
    if transcript_path is None:
        return meta, slices
    if not Path(transcript_path).is_file():
        raise FileNotFoundError(f"transcript file not found: {transcript_path}")
    # Local import: loader is stdlib-only, avoid package coupling surprises.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.data.loader import parse_transcript, participant_segments

    segments = parse_transcript(transcript_path)
    psegs = participant_segments(segments)
    meta["transcript_available"] = 1.0
    meta["segment_count"] = float(len(psegs))
    words = sum(len(s.text.split()) for s in psegs)
    speech_dur = sum(max(0.0, s.end_sec - s.start_sec) for s in psegs)
    meta["words_total"] = float(words)
    meta["words_per_sec"] = _finite(words / speech_dur) if speech_dur > 0 else 0.0
    meta["mean_utterance_chars"] = _finite(np.mean([len(s.text) for s in psegs])) if psegs else 0.0
    gaps = [max(0.0, psegs[i + 1].start_sec - psegs[i].end_sec) for i in range(len(psegs) - 1)]
    meta["mean_turn_pause_sec"] = _finite(np.mean(gaps)) if gaps else 0.0
    slices = [(s.start_sec, s.end_sec) for s in psegs if s.end_sec > s.start_sec]
    return meta, slices


def extract_features(
    wav_path: str | Path,
    transcript_path: str | Path | None = None,
    *,
    require_librosa: bool = False,
) -> tuple[dict, list[str]]:
    """Extract acoustic features for one wav (+ optional transcript).

    Returns ``(feature_dict, FEATURE_NAMES)``: dict keys are exactly
    ``FEATURE_NAMES`` in order, all finite floats. Raises
    ``FileNotFoundError`` for a missing wav/transcript, ``ImportError``
    with install instructions when numpy is absent, or when
    ``require_librosa=True`` and librosa is absent (default ``False``:
    graceful numpy fallback; a warning-free path so the pipeline stays
    verifiable without librosa).
    """
    _require_numpy()
    wav_path = Path(wav_path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"audio file not found: {wav_path}")
    if require_librosa and not LIBROSA_AVAILABLE:
        raise ImportError(_LIBROSA_MISSING_MSG)

    if LIBROSA_AVAILABLE:
        y, sr = librosa.load(str(wav_path), sr=TARGET_SR, mono=True)
        y = np.asarray(y, dtype=np.float32)
        sr = TARGET_SR
        backend_feats = _features_librosa
    else:
        y, sr = load_wav_stdlib(wav_path)
        backend_feats = _features_numpy

    meta, slices = _transcript_features(Path(transcript_path) if transcript_path else None,
                                        len(y) / float(sr) if sr else 0.0, sr)
    duration = len(y) / float(sr) if sr else 0.0
    if slices:
        pieces = []
        for a, b in slices:
            # 50 ms pad per side (verified recipe); drop near-zero slices.
            i0 = int(max(0.0, a - 0.05) * sr)
            i1 = int(min(duration, b + 0.05) * sr)
            if i1 > i0:
                piece = y[i0:i1]
                if float(np.sqrt(np.mean(piece.astype(float) ** 2))) >= 1e-4:
                    pieces.append(piece)
        if pieces:
            joined = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
            if len(joined) > 0:
                meta["participant_only_applied"] = 1.0
                feats = backend_feats(joined, sr)
                feats.update(meta)
                return {k: _finite(feats.get(k, 0.0)) for k in FEATURE_NAMES}, list(FEATURE_NAMES)

    feats = backend_feats(y, sr)
    feats.update(meta)
    return {k: _finite(feats.get(k, 0.0)) for k in FEATURE_NAMES}, list(FEATURE_NAMES)


def extract_feature_dict(wav_path: str | Path, transcript_path: str | Path | None = None, **kw) -> dict:
    feats, _names = extract_features(wav_path, transcript_path, **kw)
    return feats


def extract_features_for_files(
    wav_paths,
    transcripts_by_participant: dict[int, str | Path] | None = None,
    participant_ids: dict | None = None,
    **kw,
) -> tuple[list[dict], list[str]]:
    """Batch helper for Agents 3/4/5: one flat dict per wav (no id/label columns added)."""
    rows: list[dict] = []
    transcripts_by_participant = transcripts_by_participant or {}
    participant_ids = participant_ids or {}
    for p in wav_paths:
        tpath = None
        if participant_ids:
            pid = participant_ids.get(str(p))
            tpath = transcripts_by_participant.get(pid) if pid is not None else None
        feats, _ = extract_features(p, tpath, **kw)
        rows.append(feats)
    return rows, list(FEATURE_NAMES)


__all__ = [
    "FEATURE_NAMES",
    "LIBROSA_AVAILABLE",
    "get_feature_names",
    "extract_features",
    "extract_feature_dict",
    "extract_features_for_files",
    "load_wav_stdlib",
    "make_synthetic_wav",
    "write_synthetic_wav",
    "write_pcm_wav",
]
