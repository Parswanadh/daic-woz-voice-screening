"""Participant-sharded parallel windows + features + embeddings (W1-B, Round 3).

Implements CONTRACT3 parallelism for the windows/features stage:

* Windows: 10 s windows at 5 s stride on the *participant-only joined
  timeline* (participant segments padded 50 ms/side, clipped, merged --
  the same recipe as ``audio_features.extract_features`` /
  ``loader.participant_segments``), plus seeded random 5 s subcrops
  inside each 10 s window.  The RNG is seeded per participant
  (``sha256("<seed>:<pid>")``) so windows are reproducible regardless of
  sharding/order and no participant's draws depend on another's.
  PROVENANCE (Critical fix): the 50 ms pad is part of the Round-1 recipe
  -- a window piece may include up to 50 ms of audio just outside a
  participant turn (segment edges only), and ``pieces`` in every
  WindowSpec records exactly what was concatenated.  Crucially, a
  wav-only source (no transcript) can NEVER prove participant-only
  audio: such sources are REFUSED by default (zero feature rows, reason
  code recorded in the run summary/manifest).  The documented opt-in
  ``allow_unproven_windows=True`` (diagnostics only) emits whole-file
  windows flagged ``participant_only_proven=False`` -- training must
  exclude those rows.
* Features: participant-sharded ``ProcessPoolExecutor`` (bounded; default
  8 workers for production, tests pass 2).  One task = one participant,
  ``chunksize=1`` (tasks are coarse and length-heterogeneous, so chunk 1
  balances load; results are appended per participant in submission
  order as the pool yields them).  Rows are keyed
  ``(participant_id, window_id, start_sec)``;
  feature values are exactly ``FEATURE_NAMES`` (119, ordered) and all
  metadata (split/label/weight/backend/...) live in separate columns.
* Backend pin (CONTRACT3 rule 4 / A3 risk R3): the pinned backend is
  ``numpy``.  If librosa is importable, :func:`assert_pinned_backend`
  *refuses* (``BackendDriftError``) unless ``allow_librosa=True``, in
  which case a ``UserWarning`` says existing features must be
  re-extracted and re-validated.  The backend actually used is recorded
  in every row and in ``run_manifest.json``; a checkpoint whose recorded
  backend differs from the current one is refused (new out-dir or an
  explicit ``force_reextract=True``).
* Participant-balanced weights: each row carries
  ``participant_weight = 1 / n_windows(participant)`` so every
  participant contributes total weight 1.
* Checkpoints: ``features.jsonl`` is the append-only, resume-truth file
  (one JSON object per row, flushed per participant; a truncated final
  line from a crash is ignored on resume).  ``features.csv`` is appended
  in the same per-participant batches and is *derived* -- repair it any
  time with :func:`rebuild_csv_from_jsonl`.  Resume skips keys already
  in the JSONL; completed outputs are never rewritten (except
  ``force_reextract``).

Interface consumed by W1-C (parallel training)::

    <out_dir>/features.csv     header = METADATA_COLS + FEATURE_NAMES (119)
    <out_dir>/features.jsonl   {"key", *METADATA_COLS, "features": {119}}
    <out_dir>/windows.jsonl    one WindowSpec dict per window (provenance)
    <out_dir>/embeddings/<pid>.npy       float16 (n_windows(pid), dim)
    <out_dir>/embeddings/<pid>.meta.json window_ids/starts/kinds aligned
                                         row-for-row with the .npy rows,
                                         pid-sorted, in builder order
    <out_dir>/run_manifest.json, walltime_report.json

Row order in features.csv is pool.map submission order (results are
yielded in task order) -- sort by ``(participant_id, window_id,
start_sec)`` before use.  Group key for splits is always
``participant_id``; never split windows of one participant across folds.
Resume is config-bound: every row carries ``run_config`` (seed, window
geometry, backend) and a seed/geometry/backend change against an
existing checkpoint is refused (new out-dir, or explicit
``force_reextract=True``) rather than silently appending stale rows.

Embeddings run in a *single* process (see ``scripts/extract_parallel.py``
--embedding-worker; ``CUDA_VISIBLE_DEVICES=0``, fp16, batch 16).  Modes:
``timing-only`` builds a random-weight wav2vec2-base-config model when
torch+transformers are importable, otherwise a deterministic numpy stub;
both are labelled in the meta JSON and their outputs are MEANINGLESS --
timing only, never train on them.  ``pretrained`` loads
``local_files_only=True`` (never downloads).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
import warnings
import wave
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

try:  # package import (src.features.parallel_windows)
    from .audio_features import (
        FEATURE_NAMES,
        LIBROSA_AVAILABLE,
        _features_librosa,
        _features_numpy,
        load_wav_stdlib,
        make_synthetic_wav,
    )
except ImportError:  # pragma: no cover - direct-module import fallback
    from src.features.audio_features import (  # type: ignore
        FEATURE_NAMES,
        LIBROSA_AVAILABLE,
        _features_librosa,
        _features_numpy,
        load_wav_stdlib,
        make_synthetic_wav,
    )

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

PINNED_BACKEND = "numpy"
DEFAULT_WORKERS_PROD = 8
MAX_WORKERS = 8  # CONTRACT3 prod bound (review: 9..16 must not be accepted)
DEFAULT_SEED = 20261210
# Refusal reason codes recorded in run summaries/manifests (never silent).
REFUSAL_NO_TRANSCRIPT = "no_transcript_participant_only_unproven"
REFUSAL_EXCLUDED = "excluded_participant_id"
REFUSAL_UNPROVEN_WINDOWS = "unproven_windows_skipped"
REFUSAL_MISSING_SOURCE = "missing_source"
PAD_SEC = 0.05  # Round-1 recipe pad (see module docstring provenance note)
EMBEDDING_DIM = 768
EMBEDDING_BATCH = 16
EMBEDDING_MODEL_ID = "facebook/wav2vec2-base"
# A3/A4 measured planning number (latency_benchmark §2c/§6): wav2vec2 fp16
# B=16 amortised ~7.4 ms/win = 136 win/s on the RTX 4070 Laptop. ESTIMATE
# for Amdahl reporting when the GPU stage itself was stubbed.
ESTIMATED_GPU_WIN_PER_SEC_FP16 = 136.0
SCHEMA_VERSION = "parallel_windows_v1"
METADATA_COLS = [
    "participant_id", "window_id", "start_sec", "end_sec", "window_kind",
    "orig_start_sec", "split", "phq8_score", "phq8_binary",
    "participant_weight", "backend", "synthetic", "participant_only_proven",
]


class BackendDriftError(RuntimeError):
    """Feature backend would differ from the pinned/recorded backend."""


class ResumeConfigMismatchError(BackendDriftError):
    """Existing checkpoint was built under a different run configuration
    (seed / window geometry / backend); refusing to append stale rows."""


def _validate_window_geometry(window_sec, stride_sec, subcrop_sec,
                              subcrops_per_window, pad_sec=PAD_SEC) -> None:
    if float(window_sec) <= 0:
        raise ValueError(f"window_sec must be > 0, got {window_sec}")
    if float(stride_sec) <= 0:
        raise ValueError(f"stride_sec must be > 0, got {stride_sec}")
    if float(stride_sec) > float(window_sec):
        raise ValueError(
            f"stride_sec ({stride_sec}) must be <= window_sec ({window_sec})")
    if float(subcrop_sec) <= 0 or float(subcrop_sec) > float(window_sec):
        raise ValueError(
            f"subcrop_sec must be in (0, window_sec], got {subcrop_sec}")
    if int(subcrops_per_window) < 0:
        raise ValueError("subcrops_per_window must be >= 0")
    if float(pad_sec) < 0:
        raise ValueError("pad_sec must be >= 0")


def window_config(*, seed=DEFAULT_SEED, backend=PINNED_BACKEND,
                  window_sec=10.0, stride_sec=5.0, subcrop_sec=5.0,
                  subcrops_per_window=1, pad_sec=PAD_SEC) -> dict:
    """Canonical run identity bound to rows, checkpoints and windows.jsonl."""
    _validate_window_geometry(window_sec, stride_sec, subcrop_sec,
                              subcrops_per_window, pad_sec)
    return {
        "seed": int(seed), "backend": str(backend),
        "window_sec": float(window_sec), "stride_sec": float(stride_sec),
        "subcrop_sec": float(subcrop_sec),
        "subcrops_per_window": int(subcrops_per_window),
        "pad_sec": float(pad_sec),
    }


def _config_fingerprint(config: dict) -> str:
    canon = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def _is_synthetic(participant_id, source=None) -> bool:
    """Synthetic rows: explicit source flag wins, else pid>=9000 convention."""
    flag = getattr(source, "synthetic", None)
    if flag is not None:
        return bool(flag)
    try:
        return int(participant_id) >= 9000
    except (TypeError, ValueError):
        return False


def detect_backend() -> str:
    """Backend ``extract_features`` would actually use right now."""
    return "librosa" if LIBROSA_AVAILABLE else "numpy"


def assert_pinned_backend(allow_librosa: bool = False, *, expected: str | None = None) -> str:
    """Return the backend to use, refusing silent librosa drift.

    Pinned backend is ``numpy`` (CONTRACT3 rule 4).  librosa-present =>
    refuse unless ``allow_librosa`` (then warn: re-extract + re-validate;
    pyin/F0 values differ from the numpy fallback).
    """
    backend = detect_backend()
    if expected is not None and backend != expected:
        raise BackendDriftError(
            f"feature backend drift: expected {expected!r}, detected {backend!r}. "
            "Refusing to mix backends in one extract->train->serve chain; "
            "use a fresh --out-dir for a deliberate re-extract.")
    if backend == "librosa" and not allow_librosa:
        raise BackendDriftError(
            "librosa is importable but the pinned feature backend is 'numpy' "
            "(CONTRACT3 rule 4; librosa.pyin changes feature values, A3 R3). "
            "Uninstall librosa, or pass --allow-librosa to deliberately "
            "re-extract with the librosa backend into a NEW --out-dir.")
    if backend == "librosa" and allow_librosa:
        warnings.warn(
            "librosa backend selected via allow_librosa: feature values will "
            "differ from the pinned numpy backend; re-extract everything and "
            "re-validate before training/serving.", UserWarning, stacklevel=2)
    if backend != PINNED_BACKEND and backend != "librosa":  # pragma: no cover
        raise BackendDriftError(f"unknown feature backend {backend!r}")
    return backend


def _finite(v) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0


def _seed_for_participant(base_seed: int, participant_id) -> int:
    h = hashlib.sha256(f"{int(base_seed)}:{participant_id}".encode()).digest()
    return int.from_bytes(h[:8], "little")


def row_key(participant_id, window_id: str, start_sec: float) -> str:
    return f"{participant_id}|{window_id}|{float(start_sec):.3f}"


# --------------------------------------------------------------------------
# Sources + windows
# --------------------------------------------------------------------------
@dataclass
class ParticipantSource:
    participant_id: int
    wav_path: Path
    transcript_path: Path | None = None
    split: str | None = None
    phq8_score: float | None = None
    phq8_binary: int | None = None
    synthetic: bool | None = None  # None -> pid>=9000 convention at row time

    def to_dict(self) -> dict:
        return {
            "participant_id": self.participant_id,
            "wav_path": str(self.wav_path),
            "transcript_path": str(self.transcript_path) if self.transcript_path else None,
            "split": self.split,
            "phq8_score": self.phq8_score,
            "phq8_binary": self.phq8_binary,
            "synthetic": self.synthetic,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ParticipantSource":
        return cls(
            participant_id=int(d["participant_id"]),
            wav_path=Path(d["wav_path"]),
            transcript_path=Path(d["transcript_path"]) if d.get("transcript_path") else None,
            split=d.get("split"),
            phq8_score=d.get("phq8_score"),
            phq8_binary=d.get("phq8_binary"),
            synthetic=d.get("synthetic"),
        )


@dataclass(frozen=True)
class WindowSpec:
    """One audio window on the participant-only joined timeline.

    ``start_sec``/``end_sec`` are joined-timeline seconds (the row key);
    ``orig_start_sec`` is the first covered original-audio second;
    ``pieces`` are the original-audio intervals to concatenate for this
    window (worker slices exactly these -- provenance is checkable).
    ``participant_only_proven`` is False ONLY for whole-file windows built
    under the diagnostics opt-in (``allow_unproven_windows``).
    """

    participant_id: int
    window_id: str
    start_sec: float
    end_sec: float
    kind: str  # e.g. "10s", "5s"
    orig_start_sec: float
    pieces: tuple[tuple[float, float], ...]
    participant_only_proven: bool = True

    @property
    def key(self) -> str:
        return row_key(self.participant_id, self.window_id, self.start_sec)

    def to_dict(self) -> dict:
        return {
            "participant_id": self.participant_id,
            "window_id": self.window_id,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "kind": self.kind,
            "orig_start_sec": self.orig_start_sec,
            "pieces": [[a, b] for a, b in self.pieces],
            "participant_only_proven": bool(self.participant_only_proven),
            "key": self.key,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WindowSpec":
        return cls(
            participant_id=int(d["participant_id"]),
            window_id=str(d["window_id"]),
            start_sec=float(d["start_sec"]),
            end_sec=float(d["end_sec"]),
            kind=str(d["kind"]),
            orig_start_sec=float(d["orig_start_sec"]),
            pieces=tuple((float(a), float(b)) for a, b in d["pieces"]),
            participant_only_proven=bool(d.get("participant_only_proven", True)),
        )


def wav_duration_sec(path) -> float:
    """Header-only wav duration (no audio decode)."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        return wf.getnframes() / float(sr) if sr else 0.0


def participant_intervals(segments, duration_sec: float, *, pad_sec: float = PAD_SEC,
                          allow_unproven: bool = False):
    """Normalise participant-only intervals: pad, clip, sort, merge.

    ``segments`` may be a transcript path, a list of
    ``TranscriptSegment`` (filtered via ``loader.participant_segments``:
    participant-only, scrubbed/xxx/<1 s dropped), or a list of
    ``(start, end)`` tuples (assumed already participant-filtered).
    ``segments=None`` means NO transcript evidence: refused
    (``ValueError``) unless ``allow_unproven=True`` (diagnostics opt-in,
    whole-file intervals, windows flagged unproven).  Note the pad:
    pieces may extend ≤``pad_sec`` beyond a participant turn edge
    (Round-1 recipe; recorded in each window's ``pieces``).
    """
    raw: list[tuple[float, float]] = []
    if segments is None:
        if not allow_unproven:
            raise ValueError(
                "participant-only intervals unproven: a transcript "
                "(or participant segments) is required; segments=None "
                "would silently include Ellie audio. Pass "
                "allow_unproven=True only for diagnostics.")
        raw = [(0.0, float(duration_sec))]
    elif isinstance(segments, (str, Path)):
        from src.data.loader import parse_transcript, participant_segments
        segs = participant_segments(parse_transcript(segments))
        raw = [(s.start_sec, s.end_sec) for s in segs]
    else:
        items = list(segments)
        if items and hasattr(items[0], "speaker"):
            from src.data.loader import participant_segments
            items = participant_segments(items)
            raw = [(s.start_sec, s.end_sec) for s in items]
        else:
            raw = [(float(a), float(b)) for a, b in items]
    clipped = []
    for a, b in raw:
        a2, b2 = max(0.0, a - pad_sec), min(float(duration_sec), b + pad_sec)
        if b2 > a2:
            clipped.append((a2, b2))
    clipped.sort()
    merged: list[tuple[float, float]] = []
    for a, b in clipped:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _pieces_for(joined_intervals, start: float, end: float):
    pieces, off = [], 0.0
    for a, b in joined_intervals:
        seg_lo, seg_hi = off, off + (b - a)
        lo, hi = max(start, seg_lo), min(end, seg_hi)
        if hi > lo:
            pieces.append((a + (lo - seg_lo), a + (hi - seg_lo)))
        off = seg_hi
    return tuple(pieces)


def build_windows_for_participant(
    participant_id,
    *,
    duration_sec: float | None = None,
    wav_path=None,
    segments=None,
    seed: int = DEFAULT_SEED,
    window_sec: float = 10.0,
    stride_sec: float = 5.0,
    subcrop_sec: float = 5.0,
    subcrops_per_window: int = 1,
    pad_sec: float = PAD_SEC,
    allow_unproven: bool = False,
) -> list[WindowSpec]:
    """10 s stride-5 windows + seeded random 5 s subcrops, one participant.

    Subcrop offsets are drawn in window order from the per-participant
    RNG, so the result is identical on every rerun/shard.  Audio shorter
    than ``subcrop_sec`` (joined timeline) yields no windows; audio in
    ``[subcrop_sec, window_sec)`` yields one ``"S0000"`` window.
    ``segments=None`` is refused unless ``allow_unproven=True``
    (diagnostics; resulting windows have
    ``participant_only_proven=False``).
    """
    _validate_window_geometry(window_sec, stride_sec, subcrop_sec,
                              subcrops_per_window, pad_sec)
    pid = int(participant_id)
    if wav_path is not None and duration_sec is None:
        duration_sec = wav_duration_sec(wav_path)
    if duration_sec is None:
        raise ValueError("duration_sec (or wav_path) is required")
    proven = not (segments is None and allow_unproven)
    intervals = participant_intervals(segments, duration_sec, pad_sec=pad_sec,
                                      allow_unproven=allow_unproven)
    total = sum(b - a for a, b in intervals)
    rng = random.Random(_seed_for_participant(seed, pid))
    windows: list[WindowSpec] = []

    def _add(window_id, start, length, kind):
        pieces = _pieces_for(intervals, start, start + length)
        if pieces:
            windows.append(WindowSpec(pid, window_id, round(start, 6),
                                      round(start + length, 6), kind,
                                      round(pieces[0][0], 6), pieces,
                                      participant_only_proven=proven))

    idx, start = 0, 0.0
    while start + window_sec <= total + 1e-9:
        _add(f"W{idx:04d}", start, window_sec, f"{window_sec:g}s")
        for k in range(max(0, int(subcrops_per_window))):
            span = window_sec - subcrop_sec
            off = rng.uniform(0.0, span) if span > 0 else 0.0
            _add(f"W{idx:04d}_s{k}", start + off, subcrop_sec, f"{subcrop_sec:g}s")
        idx += 1
        start += stride_sec
    if not windows and total >= subcrop_sec:
        span = total - subcrop_sec
        _add("S0000", rng.uniform(0.0, span) if span > 0 else 0.0,
             subcrop_sec, f"{subcrop_sec:g}s")
    return windows


def _excluded_ids() -> frozenset:
    from src.data.loader import EXCLUDED_PARTICIPANT_IDS
    return EXCLUDED_PARTICIPANT_IDS


def build_all_windows(sources, *, seed: int = DEFAULT_SEED,
                      allow_unproven: bool = False,
                      refusals: list[dict] | None = None, **kw) -> dict[int, list[WindowSpec]]:
    """``{participant_id: [WindowSpec]}`` from sources (transcripts parsed).

    Refusals are RECORDED (appended to ``refusals`` when given), never
    silent: excluded participants (342/394/398/460) and -- unless
    ``allow_unproven`` -- transcript-less sources produce an empty
    window list plus a reason-coded entry.  ``allow_unproven=True``
    (diagnostics) builds whole-file windows flagged unproven.
    """
    from src.data.loader import parse_transcript, participant_segments

    excluded = _excluded_ids()
    out: dict[int, list[WindowSpec]] = {}
    for src in sources:
        pid = int(src.participant_id)
        if pid in excluded:
            if refusals is not None:
                refusals.append({"participant_id": pid,
                                 "reason_code": REFUSAL_EXCLUDED,
                                 "participant_only_proven": False})
            out[pid] = []
            continue
        has_transcript = bool(src.transcript_path
                              and Path(src.transcript_path).is_file())
        if not has_transcript and not allow_unproven:
            if refusals is not None:
                refusals.append({"participant_id": pid,
                                 "reason_code": REFUSAL_NO_TRANSCRIPT,
                                 "participant_only_proven": False})
            out[pid] = []
            continue
        duration = wav_duration_sec(src.wav_path)
        segments = None
        if has_transcript:
            segments = participant_segments(parse_transcript(src.transcript_path))
        out[pid] = build_windows_for_participant(
            pid, duration_sec=duration, segments=segments,
            seed=seed, allow_unproven=allow_unproven, **kw)
    return out


def participant_weights(windows_by_pid) -> dict[int, float]:
    """Per-row participant-balanced weight: 1/n_windows(pid) (0 if none)."""
    return {int(pid): (1.0 / len(ws) if ws else 0.0)
            for pid, ws in windows_by_pid.items()}


def discover_sources(input_dir, *, manifest_path=None) -> list[ParticipantSource]:
    """Sources from a W1-A extracted layout (flat or ``<pid>_P/`` nested).

    Priority:
    1. **W1-A extraction manifest** (``<root>/extraction_manifest.jsonl``
       or ``manifest_path``): consumed via
       ``parallel_extract.iter_completed`` -- latest record per pid with
       ``status="done"`` only (non-done skipped).  ``wav_deleted``
       participants are skipped here (their wav is gone -- nothing to
       featurize; W1-A treats such records as consumed, which is wrong
       for windows/features).  Split/labels are merged from the loader
       when split CSVs are present.
    2. Split CSVs present: ``loader.load_participants``.
    3. Fallback: loader wav/transcript indexes (primary wav
       ``_P`` > ``_AUDIO`` > plain > ``_D`` > ``_R``).

    Officially excluded participants (342/394/398/460) are skipped on
    EVERY path.  Transcript-less sources are returned here but REFUSED
    downstream at window/feature build (see ``build_all_windows``).
    """
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"input dir not found: {root}")
    from src.data.loader import index_transcripts, index_wavs, load_participants

    excluded = _excluded_ids()
    manifest = Path(manifest_path) if manifest_path else \
        root / "extraction_manifest.jsonl"
    has_splits = any(p.is_file() and "split" in p.name.lower()
                     for p in root.iterdir())

    def _labels_by_pid():
        if not has_splits:
            return {}
        try:
            return {r.participant_id: r for r in load_participants(root)}
        except Exception:
            return {}

    sources: list[ParticipantSource] = []
    if manifest.is_file():
        from src.data.parallel_extract import iter_completed
        labels = _labels_by_pid()
        for done in iter_completed(manifest, root):
            pid = int(done.participant_id)
            if pid in excluded or done.wav_deleted:
                continue
            if not done.wav_path or not Path(done.wav_path).is_file():
                continue
            rec = labels.get(pid)
            sources.append(ParticipantSource(
                pid, Path(done.wav_path),
                Path(done.transcript_path)
                if done.transcript_path and Path(done.transcript_path).is_file()
                else None,
                split=rec.split if rec else None,
                phq8_score=rec.phq8_score if rec else None,
                phq8_binary=rec.phq8_binary if rec else None))
    elif has_splits:
        sources = [ParticipantSource(
            participant_id=r.participant_id,
            wav_path=r.primary_wav,
            transcript_path=r.transcript_path,
            split=r.split, phq8_score=r.phq8_score,
            phq8_binary=r.phq8_binary)
            for r in load_participants(root)
            if r.primary_wav and r.participant_id not in excluded]
    else:
        wavs, transcripts = index_wavs(root), index_transcripts(root)
        for pid in sorted(wavs):
            if pid in excluded:
                continue
            channels = wavs[pid]
            wav = next((channels[c] for c in ("P", "AUDIO", "", "D", "R")
                        if c in channels), None)
            if wav is not None:
                sources.append(ParticipantSource(
                    pid, wav, transcripts.get(pid)))
    sources.sort(key=lambda s: s.participant_id)
    return sources


def make_synthetic_sources(n_participants: int, root, *, duration_sec: float = 16.0,
                           seed: int = DEFAULT_SEED) -> list[ParticipantSource]:
    """Synthetic flat layout ``<root>/<pid>_AUDIO.wav`` + transcript.

    Pids 9001.., tones drawn from ``Random(seed)`` (honoured: same seed
    -> identical wavs, different seed -> different pitches),
    participant/Ellie/participant transcript (joined participant audio
    = duration-2 s).  Split/labels are synthetic placeholders (meta
    only, never features); every source is flagged ``synthetic=True``.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(seed))
    sources = []
    for i in range(int(n_participants)):
        pid = 9001 + i
        freq = rng.uniform(150.0, 350.0)
        wav = make_synthetic_wav(root / f"{pid}_AUDIO.wav", frequency_hz=freq,
                                 duration_sec=duration_sec,
                                 tone_sec=1.2, pause_sec=0.4)
        transcript = None
        if duration_sec >= 6:
            transcript = root / f"{pid}_TRANSCRIPT.csv"
            transcript.write_text(
                "start\tstop\tspeaker\tvalue\n"
                f"0.0\t{duration_sec - 3:.3f}\tParticipant\ta synthetic participant answer here\n"
                f"{duration_sec - 3:.3f}\t{duration_sec - 1:.3f}\tEllie\ta synthetic interviewer prompt\n"
                f"{duration_sec - 1:.3f}\t{duration_sec:.3f}\tParticipant\tfinal synthetic words\n",
                encoding="utf-8")
        binary = i % 2
        sources.append(ParticipantSource(
            pid, wav, transcript,
            split=("train", "dev", "test")[i % 3],
            phq8_score=12.0 if binary else 5.0, phq8_binary=binary,
            synthetic=True))
    return sources


# --------------------------------------------------------------------------
# Checkpoint IO (JSONL = resume truth; CSV derived-but-appended)
# --------------------------------------------------------------------------
def _jsonl_rows(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # truncated final line after a crash: resume ignores it
    return rows


def existing_checkpoint_detail(jsonl_path) -> dict:
    """Resume identity from ALL rows (not first-row-only).

    Returns keys, the set of backends seen, and the set of run-config
    fingerprints seen (``None`` marks a legacy row without ``run_config``).
    """
    keys, backends, fingerprints = set(), set(), set()
    for row in _jsonl_rows(Path(jsonl_path)):
        if row.get("key"):
            keys.add(str(row["key"]))
        if row.get("backend"):
            backends.add(str(row["backend"]))
        rc = row.get("run_config")
        fingerprints.add(_config_fingerprint(rc) if isinstance(rc, dict) else None)
    return {"keys": keys, "backends": backends, "fingerprints": fingerprints}


def existing_checkpoint(jsonl_path) -> tuple[set[str], str | None]:
    """(keys, backend|None); raises if rows mix backends (corrupt chain)."""
    detail = existing_checkpoint_detail(jsonl_path)
    if len(detail["backends"]) > 1:
        raise BackendDriftError(
            f"checkpoint mixes feature backends {sorted(detail['backends'])}; "
            "refusing to resume a mixed extract->train chain.")
    backend = next(iter(detail["backends"]), None)
    return detail["keys"], backend


def _flat_row(jsonl_row: dict) -> dict:
    feats = jsonl_row.get("features") or {}
    flat = {**{c: jsonl_row.get(c) for c in METADATA_COLS},
            **{k: feats.get(k, 0.0) for k in FEATURE_NAMES}}
    # Legacy rows (pre-fix checkpoints) lack the provenance columns.
    if flat.get("synthetic") is None:
        flat["synthetic"] = _is_synthetic(jsonl_row.get("participant_id"))
    if flat.get("participant_only_proven") is None:
        flat["participant_only_proven"] = True
    return flat


def rebuild_csv_from_jsonl(jsonl_path, csv_path) -> int:
    """Materialise sorted, de-duplicated features.csv from the JSONL."""
    seen, rows = set(), []
    for row in _jsonl_rows(Path(jsonl_path)):
        key = row.get("key") or row_key(row.get("participant_id"),
                                         row.get("window_id"), row.get("start_sec", 0))
        if key in seen:
            continue
        seen.add(key)
        rows.append(_flat_row(row))
    rows.sort(key=lambda r: (str(r["participant_id"]).zfill(12),
                             str(r["window_id"]), float(r["start_sec"] or 0)))
    with Path(csv_path).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=METADATA_COLS + FEATURE_NAMES)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def read_windows_jsonl(path) -> tuple[dict | None, list[WindowSpec]]:
    """(config|None, specs) from a windows.jsonl (header line optional)."""
    config, specs = None, []
    p = Path(path)
    if not p.is_file():
        return config, specs
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "_windows_config" in obj:
            config = obj["_windows_config"]
        elif isinstance(obj, dict) and "window_id" in obj:
            specs.append(WindowSpec.from_dict(obj))
    return config, specs


def write_windows_jsonl(windows_by_pid, path, *, config=None, force=False) -> int:
    """Write windows.jsonl, config-aware.

    With ``config`` (a ``window_config`` dict) the file gets a header
    line; an existing file whose header config differs is REFUSED
    (``ResumeConfigMismatchError``) unless ``force=True`` -- overwriting
    provenance silently under a changed seed/geometry is exactly the
    stale-resume bug this prevents.  Legacy header-less files count as
    mismatched when a config is supplied.
    """
    path = Path(path)
    if config is not None and path.is_file() and path.stat().st_size > 0 \
            and not force:
        existing_config, _ = read_windows_jsonl(path)
        if existing_config != config:
            raise ResumeConfigMismatchError(
                f"windows.jsonl at {path} was built under a different config "
                f"({existing_config!r} != {config!r}); refusing to overwrite. "
                "Use a new out-dir or force=True (--force-reextract).")
    flat = [w for pid in sorted(windows_by_pid, key=lambda p: int(p))
            for w in windows_by_pid[pid]]
    with path.open("w", encoding="utf-8") as fh:
        if config is not None:
            fh.write(json.dumps({"_windows_config": config}) + "\n")
        for w in flat:
            fh.write(json.dumps(w.to_dict()) + "\n")
    return len(flat)


# --------------------------------------------------------------------------
# Per-participant feature worker (top-level: picklable for ProcessPool)
# --------------------------------------------------------------------------
def _window_transcript_meta(segments, pieces) -> dict:
    meta = dict(transcript_available=0.0, participant_only_applied=0.0,
                segment_count=0.0, words_total=0.0, words_per_sec=0.0,
                mean_utterance_chars=0.0, mean_turn_pause_sec=0.0)
    if not segments:
        return meta
    meta["transcript_available"] = 1.0
    meta["participant_only_applied"] = 1.0
    hits, covered = [], 0.0
    for seg in segments:
        ov = sum(max(0.0, min(seg.end_sec, b) - max(seg.start_sec, a))
                 for a, b in pieces)
        if ov > 0:
            hits.append(seg)
            covered += ov
    meta["segment_count"] = float(len(hits))
    words = sum(len(s.text.split()) for s in hits)
    meta["words_total"] = float(words)
    meta["words_per_sec"] = _finite(words / covered) if covered > 0 else 0.0
    meta["mean_utterance_chars"] = _finite(
        sum(len(s.text) for s in hits) / len(hits)) if hits else 0.0
    gaps = [max(0.0, hits[i + 1].start_sec - hits[i].end_sec)
            for i in range(len(hits) - 1)]
    meta["mean_turn_pause_sec"] = _finite(sum(gaps) / len(gaps)) if gaps else 0.0
    return meta


def _slice_pieces(y, sr, pieces):
    if np is None:
        raise ImportError("numpy is required for feature extraction")
    chunks = []
    for a, b in pieces:
        i0, i1 = int(round(a * sr)), int(round(b * sr))
        i0, i1 = max(0, i0), min(len(y), i1)
        if i1 > i0:
            chunks.append(y[i0:i1])
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]


def _extract_participant_windows(task: dict) -> dict:
    t_io = time.perf_counter()
    backend = task["backend"]
    if backend == "librosa":
        import librosa
        y, sr = librosa.load(str(task["wav_path"]), sr=16000, mono=True)
        y, sr = np.asarray(y, dtype=np.float32), 16000
        backend_fn = _features_librosa
    else:
        y, sr = load_wav_stdlib(task["wav_path"])
        backend_fn = _features_numpy
    segments = []
    if task.get("transcript_path") and Path(task["transcript_path"]).is_file():
        from src.data.loader import parse_transcript, participant_segments
        segments = participant_segments(parse_transcript(task["transcript_path"]))
    io_sec = time.perf_counter() - t_io

    t_cpu = time.perf_counter()
    rows = []
    src_meta = task.get("meta") or {}
    for win in task["windows"]:
        audio = _slice_pieces(y, sr, win["pieces"])
        feats = dict(backend_fn(audio, sr))
        feats.update(_window_transcript_meta(segments, win["pieces"]))
        features = {k: _finite(feats.get(k, 0.0)) for k in FEATURE_NAMES}
        meta = {
            "participant_id": task["participant_id"],
            "window_id": win["window_id"],
            "start_sec": win["start_sec"],
            "end_sec": win["end_sec"],
            "window_kind": win["kind"],
            "orig_start_sec": win["orig_start_sec"],
            "split": src_meta.get("split"),
            "phq8_score": src_meta.get("phq8_score"),
            "phq8_binary": src_meta.get("phq8_binary"),
            "participant_weight": task["weight"],
            "backend": backend,
            "synthetic": bool(src_meta.get(
                "synthetic", _is_synthetic(task["participant_id"]))),
            "participant_only_proven": bool(
                win.get("participant_only_proven", True)),
        }
        rows.append({"key": row_key(meta["participant_id"], meta["window_id"],
                                     meta["start_sec"]), **meta,
                     "run_config": task.get("run_config"),
                     "features": features})
    return {"participant_id": task["participant_id"], "rows": rows,
            "io_sec": io_sec, "compute_sec": time.perf_counter() - t_cpu}


def extract_features_parallel(
    sources,
    out_dir,
    *,
    windows_by_pid=None,
    workers: int = DEFAULT_WORKERS_PROD,
    chunksize: int = 1,
    seed: int = DEFAULT_SEED,
    allow_librosa: bool = False,
    allow_unproven_windows: bool = False,
    resume: bool = True,
    force_reextract: bool = False,
    window_kw: dict | None = None,
    progress=None,
) -> dict:
    """Extract per-window features for ``sources`` into ``out_dir``.

    Returns a summary dict (counts, backend, worker IO/CPU seconds,
    wall seconds, ``refusals``, ``config``/``config_fingerprint``).
    ``workers=1`` runs inline (no pool).  ``chunksize`` defaults to 1:
    participant tasks are coarse/heterogeneous and chunk-1 balances
    load; each participant's rows append when the pool yields that
    participant's result (submission order).

    Resume is config-bound: existing rows (all of them) must share this
    run's backend AND ``run_config`` fingerprint (seed + window
    geometry + backend), else ``ResumeConfigMismatchError`` -- unless
    ``force_reextract=True``, which discards features.jsonl/.csv,
    windows.jsonl and checkpoint_config.json and re-extracts.
    Transcript-less / excluded / unproven sources produce ZERO rows
    plus a reason-coded ``refusals`` entry unless
    ``allow_unproven_windows=True`` (diagnostics only).
    """
    geometry = {"window_sec": 10.0, "stride_sec": 5.0, "subcrop_sec": 5.0,
                "subcrops_per_window": 1, "pad_sec": PAD_SEC}
    for k in geometry:
        if window_kw and k in window_kw:
            geometry[k] = window_kw[k]
    _validate_window_geometry(geometry["window_sec"], geometry["stride_sec"],
                              geometry["subcrop_sec"],
                              geometry["subcrops_per_window"],
                              geometry["pad_sec"])
    if not (1 <= int(workers) <= MAX_WORKERS):
        raise ValueError(f"workers must be in [1, {MAX_WORKERS}], got {workers}")
    if int(chunksize) < 1:
        raise ValueError("chunksize must be >= 1")
    if np is None:
        raise ImportError(
            "numpy is required for parallel feature extraction and is not "
            "importable in this interpreter; use the project conda env "
            "(e.g. python3.13 with numpy) -- workers would fail identically.")
    backend = assert_pinned_backend(allow_librosa)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path, csv_path = out_dir / "features.jsonl", out_dir / "features.csv"

    if not resume:
        # Append-only checkpoint is never bypassed (that would duplicate
        # keys in the CSV); redoing work means a new out-dir or the
        # explicit force_reextract path below.
        warnings.warn("resume=False ignored: existing checkpoint keys are "
                      "always skipped to keep features.jsonl/CSV append-only; "
                      "use a new out_dir or force_reextract=True to redo.",
                      UserWarning, stacklevel=2)
    config = window_config(seed=seed, backend=backend, **geometry)
    fingerprint = _config_fingerprint(config)
    detail = existing_checkpoint_detail(jsonl_path)
    existing_keys = detail["keys"]
    mismatch = None
    if len(detail["backends"]) > 1:
        mismatch = f"checkpoint mixes backends {sorted(detail['backends'])}"
    elif detail["backends"] and backend not in detail["backends"]:
        mismatch = (f"existing checkpoint backend {sorted(detail['backends'])}"
                    f" != current {backend!r}")
    elif existing_keys and detail["fingerprints"] != {fingerprint}:
        mismatch = (f"existing checkpoint config fingerprints "
                    f"{sorted(str(f) for f in detail['fingerprints'])} != "
                    f"current {fingerprint} (seed/geometry/backend changed)")
    if mismatch:
        if not force_reextract:
            raise ResumeConfigMismatchError(
                f"{mismatch}; refusing to append stale/mixed rows. Use a "
                "new --out-dir, or --force-reextract to discard and redo.")
        warnings.warn(f"force_reextract: discarding checkpoint ({mismatch}) "
                      "and re-extracting from scratch.",
                      UserWarning, stacklevel=2)
        # windows.jsonl is NOT deleted here: it is config-guarded by
        # write_windows_jsonl (the CLI rewrites it under --force-reextract
        # before calling us); deleting it here would lose provenance.
        for p in (jsonl_path, csv_path,
                  out_dir / "checkpoint_config.json"):
            p.unlink(missing_ok=True)
        existing_keys = set()
    (out_dir / "checkpoint_config.json").write_text(
        json.dumps({"config": config, "fingerprint": fingerprint},
                   indent=2) + "\n", encoding="utf-8")

    refusals: list[dict] = []
    built_internally = windows_by_pid is None
    t_windows = time.perf_counter()
    if built_internally:
        windows_by_pid = build_all_windows(
            sources, seed=seed, allow_unproven=allow_unproven_windows,
            refusals=refusals, **geometry)
    windows_sec = time.perf_counter() - t_windows
    weights = participant_weights(windows_by_pid)
    src_by_pid = {int(s.participant_id): s for s in sources}
    excluded = _excluded_ids()

    tasks, n_skipped, n_eligible = [], 0, 0
    for pid in sorted(windows_by_pid, key=int):
        wins = list(windows_by_pid[pid])
        if not built_internally:
            # Caller-supplied windows get the same refusal gate.
            src0 = src_by_pid.get(pid)
            if src0 is None:
                refusals.append({"participant_id": pid,
                                 "reason_code": REFUSAL_MISSING_SOURCE,
                                 "participant_only_proven": False})
                continue
            if pid in excluded:
                refusals.append({"participant_id": pid,
                                 "reason_code": REFUSAL_EXCLUDED,
                                 "participant_only_proven": False})
                continue
            has_transcript = bool(src0.transcript_path
                                  and Path(src0.transcript_path).is_file())
            if not allow_unproven_windows and not has_transcript:
                refusals.append({"participant_id": pid,
                                 "reason_code": REFUSAL_NO_TRANSCRIPT,
                                 "participant_only_proven": False})
                continue
            if not allow_unproven_windows:
                unproven = [w for w in wins if not w.participant_only_proven]
                if unproven:
                    refusals.append({"participant_id": pid,
                                     "reason_code": REFUSAL_UNPROVEN_WINDOWS,
                                     "participant_only_proven": False,
                                     "n_windows_skipped": len(unproven)})
                    wins = [w for w in wins if w.participant_only_proven]
        n_eligible += len(wins)
        pending = [w for w in wins if w.key not in existing_keys]
        n_skipped += len(wins) - len(pending)
        if not pending:
            continue
        src = src_by_pid[pid]
        tasks.append({
            "participant_id": pid, "wav_path": str(src.wav_path),
            "transcript_path": str(src.transcript_path) if src.transcript_path else None,
            "windows": [w.to_dict() for w in pending],
            "backend": backend,
            "weight": (1.0 / len(wins) if wins else 0.0),
            "run_config": config,
            "meta": {"split": src.split, "phq8_score": src.phq8_score,
                     "phq8_binary": src.phq8_binary,
                     "synthetic": _is_synthetic(pid, src)},
        })

    # Repair a missing/short CSV from the JSONL truth before appending.
    if existing_keys and (not csv_path.is_file()
                          or sum(1 for _ in csv_path.open(encoding="utf-8")) - 1
                          != len(existing_keys)):
        rebuild_csv_from_jsonl(jsonl_path, csv_path)

    t0 = time.perf_counter()
    n_written, io_sum, cpu_sum = 0, 0.0, 0.0
    csv_needs_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    with jsonl_path.open("a", encoding="utf-8") as jf, \
            csv_path.open("a", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=METADATA_COLS + FEATURE_NAMES)
        if csv_needs_header:
            writer.writeheader()
            cf.flush()

        def _append(result):
            nonlocal n_written, io_sum, cpu_sum
            for row in result["rows"]:
                jf.write(json.dumps(row) + "\n")
                writer.writerow(_flat_row(row))
            jf.flush()
            cf.flush()
            n_written += len(result["rows"])
            io_sum += float(result["io_sec"])
            cpu_sum += float(result["compute_sec"])
            if progress:
                progress(f"features pid={result['participant_id']} "
                         f"rows={len(result['rows'])} total_written={n_written}")

        if tasks and int(workers) == 1:
            for task in tasks:
                _append(_extract_participant_windows(task))
        elif tasks:
            ctx = None
            try:
                import multiprocessing as mp
                ctx = mp.get_context("fork")
            except (ValueError, RuntimeError):  # pragma: no cover
                ctx = None
            with ProcessPoolExecutor(max_workers=int(workers),
                                     mp_context=ctx) as pool:
                for result in pool.map(_extract_participant_windows, tasks,
                                       chunksize=int(chunksize)):
                    _append(result)
    wall = time.perf_counter() - t0
    return {
        "schema": SCHEMA_VERSION, "backend": backend, "workers": int(workers),
        "chunksize": int(chunksize), "seed": int(seed),
        "n_participants": len(windows_by_pid),
        "n_windows_total": n_eligible,
        "n_written": n_written, "n_skipped_existing": n_skipped,
        "config": config, "config_fingerprint": fingerprint,
        "refusals": refusals,
        "n_refused_participants": len({r["participant_id"] for r in refusals}),
        "windows_sec": windows_sec, "extract_wall_sec": wall,
        "worker_io_sec_sum": io_sum, "worker_compute_sec_sum": cpu_sum,
        "features_jsonl": str(jsonl_path), "features_csv": str(csv_path),
        "feature_names": list(FEATURE_NAMES),
    }


# --------------------------------------------------------------------------
# Embeddings: single process, fp16 cache, timing-only modes never download
# --------------------------------------------------------------------------
def _stub_embedding(audio, pid, window_id: str, start_sec: float,
                    dim: int, seed: int) -> np.ndarray:
    s = int.from_bytes(hashlib.sha256(
        f"{seed}:{pid}:{window_id}:{start_sec:.3f}".encode()).digest()[:8],
        "little") % (2 ** 32)
    rng = np.random.default_rng(s)
    level = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if len(audio) else 0.0
    return (rng.standard_normal(dim, dtype=np.float32) * 0.05
            + level).astype(np.float16)


def _torch_available() -> bool:
    import importlib.util
    return (importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None)


def _load_torch_model(*, mode: str, dim: int, model_id: str):
    """Random-weight (timing) or cached-pretrained wav2vec2 model.

    Returns ``(model, device, compute_dtype, actual_mode, warmed_ref)``.
    Never downloads: random branch builds from config; pretrained branch
    passes ``local_files_only=True``.
    """
    import torch
    from transformers import AutoModel, Wav2Vec2Config, Wav2Vec2Model

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if mode == "pretrained":
        model = AutoModel.from_pretrained(model_id, local_files_only=True,
                                          trust_remote_code=False)
        actual_mode = "pretrained-cached"
    else:
        model = Wav2Vec2Model(Wav2Vec2Config())
        actual_mode = "random-weight-timing"
    compute_dtype = torch.float16 if device == "cuda:0" else torch.float32
    model = model.to(device).to(compute_dtype).eval()
    return model, device, compute_dtype, actual_mode, [False]


def _torch_batch_embeddings(model, device, compute_dtype, audios, *,
                            dim, batch_size, warmed):
    """Embeddings for ONE participant's windows (audio freed by caller)."""
    import torch
    embs = []
    for i in range(0, len(audios), batch_size):
        batch = audios[i:i + batch_size]
        maxlen = max((len(a) for a in batch), default=0)
        x = torch.zeros(len(batch), maxlen, dtype=compute_dtype)
        mask = torch.zeros(len(batch), maxlen, dtype=torch.long)
        for j, a in enumerate(batch):
            n = min(len(a), maxlen)
            if n:
                x[j, :n] = torch.from_numpy(
                    np.asarray(a[:n], dtype=np.float32)).to(compute_dtype)
                mask[j, :n] = 1
        x, mask = x.to(device), mask.to(device)
        with torch.inference_mode():
            if not warmed[0]:
                model(input_values=x, attention_mask=mask,
                      output_hidden_states=True)
                warmed[0] = True
            res = model(input_values=x, attention_mask=mask,
                        output_hidden_states=True)
        states = getattr(res, "hidden_states", None)
        if states and len(states) > 10:
            hidden = (states[8].float() + states[10].float()) / 2.0
        else:
            hidden = res.last_hidden_state.float()
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        pooled = (hidden * mask.unsqueeze(-1).float()).sum(dim=1) / lengths
        embs.append(pooled.cpu().numpy().astype(np.float16))
    return (np.concatenate(embs, axis=0) if embs
            else np.zeros((0, dim), dtype=np.float16))


def run_embedding_worker(spec: dict) -> dict:
    """Compute per-participant embedding caches. ONE process by contract.

    ``spec`` keys: out_dir, sources[{participant_id,wav_path,...}],
    windows_by_pid{"<pid>": [WindowSpec dicts]}, mode
    ("timing-only"|"pretrained"), dim, batch_size, model_id, seed,
    resume.  Writes ``<out>/embeddings/<pid>.npy`` + ``<pid>.meta.json``;
    returns a summary dict.
    """
    if np is None:
        raise ImportError("numpy is required for embeddings")
    mode = spec.get("mode", "timing-only")
    dim = int(spec.get("dim", EMBEDDING_DIM))
    batch_size = int(spec.get("batch_size", EMBEDDING_BATCH))
    model_id = spec.get("model_id", EMBEDDING_MODEL_ID)
    seed = int(spec.get("seed", DEFAULT_SEED))
    resume = bool(spec.get("resume", True))
    emb_dir = Path(spec["out_dir"]) / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    sources = {int(s["participant_id"]): ParticipantSource.from_dict(s)
               for s in spec["sources"]}
    windows_by_pid = {int(pid): [WindowSpec.from_dict(w) for w in ws]
                      for pid, ws in spec["windows_by_pid"].items()}

    # Resume check first (no audio loaded).  Audio is then processed ONE
    # participant at a time and freed before the next, so peak RAM is one
    # participant's windows, not the whole cohort's (wav IO ~0.3 ms/clip, A3;
    # a depth-2 prefetch would save <1% at real RAM cost).
    # Resume is config-bound: mode/dim/model_id/seed/batch must match the
    # cached meta (plus window alignment + array shape), else recompute
    # and atomically replace the derived cache file.
    expected_cfg = {"mode_requested": mode, "dim": dim, "model_id": model_id,
                    "seed": seed, "batch_size": batch_size}
    pending = []
    for pid in sorted(windows_by_pid):
        wins = windows_by_pid[pid]
        npy_path, meta_path = emb_dir / f"{pid}.npy", emb_dir / f"{pid}.meta.json"
        if resume and npy_path.is_file() and meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                shape = np.load(str(npy_path), mmap_mode="r").shape
                if meta.get("config") == expected_cfg and \
                        meta.get("window_ids") == [w.window_id for w in wins] and \
                        meta.get("starts") == [w.start_sec for w in wins] and \
                        shape == (len(wins), int(meta.get("dim", dim))):
                    continue
            except (ValueError, OSError):
                pass
        pending.append(pid)

    t0 = time.perf_counter()
    device, compute_dtype = "cpu", "float32"
    model, warmed, actual_mode, compute_sec = None, [False], "stub-numpy-timing", 0.0
    if mode == "pretrained" and not _torch_available():
        raise RuntimeError("pretrained embeddings need torch+transformers; "
                           "none importable in this process (no download attempted)")
    if pending and (mode == "pretrained"
                    or (mode == "timing-only" and _torch_available())):
        t_load = time.perf_counter()
        model, device, compute_dtype, actual_mode, warmed = _load_torch_model(
            mode=mode, dim=dim, model_id=model_id)
        compute_dtype = str(compute_dtype)
        compute_sec = time.perf_counter() - t_load

    per_pid = {}
    for pid in pending:
        wins = windows_by_pid[pid]
        y, sr = load_wav_stdlib(sources[pid].wav_path)
        audios = [_slice_pieces(y, sr, w.pieces) for w in wins]
        del y
        t_c = time.perf_counter()
        if model is not None:
            import torch as _torch
            arr = _torch_batch_embeddings(
                model, device, _torch.float16 if compute_dtype == "torch.float16"
                else _torch.float32, audios, dim=dim,
                batch_size=batch_size, warmed=warmed)
        elif wins:
            arr = np.stack([_stub_embedding(a, pid, w.window_id, w.start_sec,
                                            dim, seed)
                            for a, w in zip(audios, wins)], axis=0)
        else:
            arr = np.zeros((0, dim), dtype=np.float16)
        compute_sec += time.perf_counter() - t_c
        del audios
        arr = np.asarray(arr, dtype=np.float16)
        npy_path, meta_path = emb_dir / f"{pid}.npy", emb_dir / f"{pid}.meta.json"
        tmp = npy_path.with_name(f"{pid}.tmp.npy")  # .npy suffix: np.save won't append another
        np.save(str(tmp), arr)
        os.replace(tmp, npy_path)
        meta = {
            "participant_id": pid, "window_ids": [w.window_id for w in wins],
            "starts": [w.start_sec for w in wins], "kinds": [w.kind for w in wins],
            "dim": int(arr.shape[1]) if arr.ndim == 2 else dim,
            "dtype": "float16", "mode": actual_mode,
            "timing_only": mode == "timing-only",
            "label": ("STUB timing only (no torch/transformers in the worker "
                      "env); outputs are MEANINGLESS -- do not train on them"
                      if actual_mode == "stub-numpy-timing" else
                      "MEASURED-random-weight timing only; outputs are "
                      "MEANINGLESS -- do not train on them"
                      if actual_mode == "random-weight-timing"
                      else "cached pretrained encoder, local_files_only=True"),
            "model_id": model_id, "device": device,
            "compute_dtype": compute_dtype, "batch_size": batch_size,
            "config": expected_cfg,
            "npy": npy_path.name,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        per_pid[str(pid)] = {"n_windows": len(wins), "dim": meta["dim"]}
    return {
        "mode_requested": mode, "mode_actual": actual_mode,
        "device": device, "compute_dtype": compute_dtype,
        "batch_size": batch_size, "dim": dim,
        "n_participants_computed": len(pending),
        "n_participants_skipped_resume": len(windows_by_pid) - len(pending),
        "n_windows": sum(len(windows_by_pid[p]) for p in pending),
        "compute_sec": compute_sec, "wall_sec": time.perf_counter() - t0,
        "config": expected_cfg,
        "embeddings_dir": str(emb_dir), "per_participant": per_pid,
    }


def embedding_worker_main(spec_path, result_path) -> dict:
    """Subprocess entrypoint: read spec JSON, run, write result JSON."""
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    result = run_embedding_worker(spec)
    Path(result_path).write_text(json.dumps(result, indent=2) + "\n",
                                  encoding="utf-8")
    return result


# --------------------------------------------------------------------------
# Amdahl wall-time estimate
# --------------------------------------------------------------------------
def amdahl_estimate(*, serial_sec: float, io_sec: float, cpu_compute_sec: float,
                    gpu_sec: float, workers: int,
                    n_participants: int | None = None,
                    parallel_efficiency: float = 0.85,
                    speedup_basis: str | None = None) -> dict:
    """Sequential-vs-parallel ESTIMATE with IO/CPU/GPU fractions.

    GPU embedding is a single process by contract, so it sits entirely
    in the serial fraction no matter how wide the CPU pool is.
    ``parallel_efficiency`` is ASSUMED (0.85 default, not measured)
    unless the caller measured a workers=1 baseline and says so via
    ``speedup_basis="MEASURED --bench-sequential ..."``.
    """
    workers = max(1, int(workers))
    eff_workers = min(workers, n_participants) if n_participants else workers
    eff_workers = max(1, int(eff_workers))
    seq = float(serial_sec + io_sec + cpu_compute_sec + gpu_sec)
    if eff_workers <= 1:  # no parallelism to apply efficiency to (no /0.85)
        cpu_wall, io_wall = float(cpu_compute_sec), float(io_sec)
    else:
        cpu_wall = cpu_compute_sec / (eff_workers * parallel_efficiency)
        io_wall = io_sec / eff_workers
    par = float(serial_sec + io_wall + cpu_wall + gpu_sec)
    basis = speedup_basis or (
        f"ASSUMED parallel_efficiency={parallel_efficiency} "
        "(not measured; no --bench-sequential baseline this run)")
    return {
        "seq_est_sec": seq, "parallel_est_sec": par,
        "speedup_est": (seq / par if par > 0 else 0.0),
        "speedup_basis": basis,
        "workers": workers, "effective_workers": eff_workers,
        "parallel_efficiency_assumed": parallel_efficiency,
        "parallel_efficiency_basis": "ASSUMED (not measured); speedup_est is "
        "the Amdahl model -- see speedup_basis for any measured baseline",
        "serial_sec": float(serial_sec), "io_sec": float(io_sec),
        "cpu_compute_sec": float(cpu_compute_sec), "gpu_sec_serial": float(gpu_sec),
        "fractions_of_seq": {
            "serial": (serial_sec / seq if seq else 0.0),
            "io": (io_sec / seq if seq else 0.0),
            "cpu_parallelizable": (cpu_compute_sec / seq if seq else 0.0),
            "gpu_serial": (gpu_sec / seq if seq else 0.0),
        },
        "amdahl_serial_fraction": ((serial_sec + gpu_sec) / seq if seq else 0.0),
        "label": "ESTIMATE from measured stage sums (efficiency ASSUMED unless "
                 "speedup_basis says MEASURED); GPU single-process is serial",
    }


__all__ = [
    "BackendDriftError", "DEFAULT_SEED", "DEFAULT_WORKERS_PROD", "EMBEDDING_BATCH",
    "EMBEDDING_DIM", "EMBEDDING_MODEL_ID", "ESTIMATED_GPU_WIN_PER_SEC_FP16",
    "FEATURE_NAMES", "MAX_WORKERS", "METADATA_COLS", "PAD_SEC", "PINNED_BACKEND",
    "REFUSAL_EXCLUDED", "REFUSAL_MISSING_SOURCE", "REFUSAL_NO_TRANSCRIPT",
    "REFUSAL_UNPROVEN_WINDOWS", "ParticipantSource",
    "ResumeConfigMismatchError", "SCHEMA_VERSION", "WindowSpec",
    "amdahl_estimate", "assert_pinned_backend", "build_all_windows",
    "build_windows_for_participant", "detect_backend", "discover_sources",
    "embedding_worker_main", "existing_checkpoint",
    "existing_checkpoint_detail", "extract_features_parallel",
    "load_wav_stdlib", "make_synthetic_sources", "participant_intervals",
    "participant_weights", "read_windows_jsonl", "rebuild_csv_from_jsonl",
    "row_key", "run_embedding_worker", "wav_duration_sec",
    "window_config", "write_windows_jsonl",
]
