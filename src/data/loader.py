"""DAIC-WOZ dataset discovery + parsing (Agent 2: data domain).

Stdlib-only by design (no pandas/librosa required), so Agents 3/4/5 can
import this anywhere. Key guarantees:

* Auto-discovery of the DAIC-WOZ root from, in order:
  explicit argument, ``$DAIC_WOZ_PATH``, ``./data/raw``, ``./data``,
  ``./data/raw/DAIC-WOZ``, ``~/Downloads/**/DAIC*`` and
  ``~/projects/**/DAIC-WOZ*`` (bounded-depth, bounded-count walk).
  Returns ``None`` cleanly when nothing plausible is found -- callers
  must handle that (e.g. fall back to synthetic wavs), never crash.
* Split CSVs parsed with flexible column aliases for ``Participant_ID``,
  ``PHQ_8Score``, ``PHQ_8Binary``, ``Gender``, ``PTSD`` (PTSD absent in
  official AVEC2017 splits -- discovered at runtime, never assumed).
  ``y`` is **recomputed as ``PHQ8 >= 10``** from the score whenever a
  score exists (some community copies have a wrong binary, e.g. ID 409;
  the CSV value is kept as ``phq8_binary_in_csv``). The official
  ``test_split`` CSV has ID+gender only -- no labels: scores/binary come
  back ``None``, never invented and never a crash. Expected official
  sizes 107/35/47 are checked softly via ``split_count_warnings``.
* Wavs located by participant id: official ``300_AUDIO.wav`` (16 kHz,
  scrubbed), community ``300_P/300_D/300_R.wav``, plain ``300.wav``.
  Precomputed ``300_COVAREP.csv`` (100 Hz; VUV=0 rows unusable) is
  indexed too -- see ``ParticipantRecord.covarep_path``.
* Transcripts ``*_TRANSCRIPT.csv`` are **tab-separated** officially
  (``start, stop, speaker, value``; comma layouts also accepted) and
  parsed into segments with a normalised speaker (``participant`` /
  ``ellie`` / other), seconds and text. Times may be float seconds or
  ``hh:mm:ss.mmm``.
* Participant-only recipe (``participant_segments``): speaker =
  Participant only, drop ``scrubbed_entry`` / ``xxx``-only / <1 s turns.
  Ellie features are a known shortcut (Burdisso) -- never use them.
  Known-bad sessions are flagged (``BAD_SESSION_FLAGS``: 318/321/341/362
  sync-suspect, 373/444 interruptions, 451/458/480 missing-Ellie-part)
  and officially excluded sessions 342/394/398/460 are skipped in the
  participant union. Gender is metadata only, **never a feature**.
* Participant-level splits only: ``find_participant_overlap`` detects
  any participant id appearing in more than one split (leakage).
  Group key = ``Participant_ID`` everywhere downstream.

Interface for Agents 3/4/5::

    from src.data.loader import (
        discover_daic_woz_root, load_splits, load_participants,
        parse_transcript, find_participant_overlap, ParticipantRecord,
    )
    root = discover_daic_woz_root()          # Path | None
    splits = load_splits(root)               # {"train": [...], "dev": [...], "test": [...]}
    people = load_participants(root)         # list[ParticipantRecord]
    segs = parse_transcript(person.transcript_path)  # list[TranscriptSegment]
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

DAIC_WOZ_ENV_VAR = "DAIC_WOZ_PATH"
_SPLIT_NAMES = ("train", "dev", "test")
EXPECTED_SPLIT_COUNTS = {"train": 107, "dev": 35, "test": 47}  # official DAIC-WOZ (189)
EXCLUDED_PARTICIPANT_IDS = frozenset({342, 394, 398, 460})  # excluded from 189 sessions
BAD_SESSION_FLAGS: dict[int, str] = {
    318: "sync_suspect", 321: "sync_suspect", 341: "sync_suspect", 362: "sync_suspect",
    373: "interruption", 444: "interruption",
    451: "missing_ellie_transcript_part", 458: "missing_ellie_transcript_part",
    480: "missing_ellie_transcript_part",
}
_WAV_RE = re.compile(r"^(\d+)(?:_([PDRpdr]|AUDIO))?\.wav$", re.IGNORECASE)
_TRANSCRIPT_RE = re.compile(r"^(\d+).*TRANSCRIPT.*\.csv$", re.IGNORECASE)
_COVAREP_RE = re.compile(r"^(\d+).*COVAREP.*\.csv$", re.IGNORECASE)
_PRUNE_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".tox"}
_MAX_SEARCH_DIRS = 6000


# --------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------
@dataclass
class TranscriptSegment:
    speaker: str  # normalised: "participant" | "ellie" | "other:<raw>"
    start_sec: float
    end_sec: float
    text: str
    speaker_raw: str = ""
    is_scrubbed: bool = False  # text/speaker marks scrubbed_entry (zeroed in audio)


@dataclass
class ParticipantRecord:
    participant_id: int
    split: str | None = None  # "train" | "dev" | "test" | None (wav-only)
    phq8_score: float | None = None
    phq8_binary: int | None = None
    gender: str | None = None
    ptsd: float | None = None
    wav_paths: dict[str, Path] = field(default_factory=dict)  # channel -> path ("", "P", "D", "R", "AUDIO")
    transcript_path: Path | None = None
    covarep_path: Path | None = None  # XXX_COVAREP.csv (100 Hz) if present; respect VUV=0
    quality_flag: str | None = None  # BAD_SESSION_FLAGS reason, else None

    @property
    def primary_wav(self) -> Path | None:
        """Preferred wav: participant channel ``_P``, then official ``_AUDIO``, plain, then _D/_R."""
        for ch in ("P", "AUDIO", "", "D", "R"):
            if ch in self.wav_paths:
                return self.wav_paths[ch]
        return next(iter(self.wav_paths.values()), None)


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------
def _looks_like_daic_root(path: Path, depth: int = 1) -> bool:
    """True if *path* (or a subdir within *depth*) holds a ``*_split.csv``."""
    if not path.is_dir():
        return False
    try:
        entries = list(path.iterdir())
    except OSError:
        return False
    for e in entries:
        if e.is_file() and e.suffix.lower() == ".csv" and "split" in e.name.lower():
            return True
    if depth > 0:
        for e in entries:
            if e.is_dir() and e.name not in _PRUNE_DIRS and _looks_like_daic_root(e, depth - 1):
                return True
    return False


def _project_root() -> Path:
    # src/data/loader.py -> project root is two levels up from this file's dir's parent.
    return Path(__file__).resolve().parents[2]


def candidate_roots(explicit: str | os.PathLike | None = None) -> list[Path]:
    """Ordered candidate roots (existing or not) -- used for EDA 'searched' output."""
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit).expanduser())
    env = os.environ.get(DAIC_WOZ_ENV_VAR)
    if env:
        cands.append(Path(env).expanduser())
    cwd = Path.cwd()
    proj = _project_root()
    for base in (cwd, proj):
        cands += [base / "data" / "raw", base / "data", base / "data" / "raw" / "DAIC-WOZ",
                  base / "DAIC-WOZ", base / "data" / "DAIC-WOZ"]
    # De-duplicate, keep order.
    seen: set[Path] = set()
    out: list[Path] = []
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _bounded_walk(base: Path, max_depth: int, name_pred, budget: list[int]) -> Path | None:
    """Walk *base* to *max_depth*, return first dir whose name matches and looks like a root."""
    if not base.is_dir():
        return None
    stack: list[tuple[Path, int]] = [(base, 0)]
    while stack:
        if budget[0] <= 0:
            break
        budget[0] -= 1
        current, depth = stack.pop()
        if name_pred(current.name) and _looks_like_daic_root(current, depth=2):
            return current
        if depth >= max_depth:
            continue
        try:
            children = [p for p in current.iterdir() if p.is_dir() and p.name not in _PRUNE_DIRS
                        and not p.name.startswith(".")]
        except OSError:
            continue
        for child in children:
            stack.append((child, depth + 1))
    return None


def discover_daic_woz_root(
    explicit: str | os.PathLike | None = None,
    *,
    search: bool = True,
    max_depth: int = 4,
) -> Path | None:
    """Find the DAIC-WOZ root, or return ``None`` cleanly if absent.

    *explicit* (argument or ``$DAIC_WOZ_PATH``) wins. With ``search=False``
    only the cheap deterministic candidates are tried (explicit/env/local
    ``data/`` dirs) -- useful for tests. With ``search=True`` (default) a
    bounded walk of ``~/Downloads`` (depth 3) and ``~/projects`` (depth
    ``max_depth``) for ``*DAIC*``-named directories is added.
    """
    for cand in candidate_roots(explicit):
        if _looks_like_daic_root(cand, depth=2):
            return cand.resolve()
        # A candidate dir that is itself named like the dataset but whose
        # splits sit deeper than depth=2: accept the dir itself.
        if cand.is_dir() and "daic" in cand.name.lower() and _looks_like_daic_root(cand, depth=3):
            return cand.resolve()
    if not search:
        return None

    budget = [_MAX_SEARCH_DIRS]
    home = Path.home()
    found = _bounded_walk(home / "Downloads", 3, lambda n: "daic" in n.lower(), budget)
    if found is not None:
        return found.resolve()
    found = _bounded_walk(home / "projects", max_depth,
                          lambda n: "daic" in n.lower() or "woz" in n.lower(), budget)
    if found is not None:
        return found.resolve()
    return None


# --------------------------------------------------------------------------
# Split CSVs
# --------------------------------------------------------------------------
def _norm_key(k: str) -> str:
    return re.sub(r"[^a-z0-9]", "", k.strip().lower())


def _pick(row: dict, aliases: tuple[str, ...]):
    norm = {_norm_key(k): v for k, v in row.items() if k}
    for a in aliases:
        if a in norm and norm[a] not in (None, ""):
            return norm[a]
    return None


def _to_float(v) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _to_int(v) -> int | None:
    f = _to_float(v)
    return int(f) if f is not None else None


def _parse_split_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for raw in csv.DictReader(fh):
            pid = _to_int(_pick(raw, ("participantid", "participant", "id", "participantnumber")))
            if pid is None:
                continue
            score = _to_float(_pick(raw, ("phq8score", "phqscore", "phq8", "score")))
            csv_binary = _to_int(_pick(raw, ("phq8binary", "phqbinary", "binary", "phq8label")))
            # Recompute y=(PHQ8>=10) from score: some copies ship a wrong
            # binary (ID 409: score 10, binary 0). No score (official test
            # split) -> stay unlabelled (None), do not invent a label.
            binary = int(score >= 10) if score is not None else None
            rows.append({
                "participant_id": pid,
                "phq8_score": score,
                "phq8_binary": binary,
                "phq8_binary_in_csv": csv_binary,
                "gender": (_pick(raw, ("gender", "sex")) or None),
                "ptsd": _to_float(_pick(raw, ("ptsd", "ptsdsore", "ptsdscore"))),
            })
    return rows


def _find_split_file(root: Path, split: str) -> Path | None:
    direct = root / f"{split}_split.csv"
    if direct.is_file():
        return direct
    # Bounded recursive search (depth <= 3) for e.g. *train*split*.csv variants.
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for e in entries:
            if e.is_file() and e.suffix.lower() == ".csv" and split in e.name.lower() and "split" in e.name.lower():
                return e
            if e.is_dir() and depth < 3 and e.name not in _PRUNE_DIRS and not e.name.startswith("."):
                stack.append((e, depth + 1))
    return None


def load_splits(root: str | os.PathLike) -> dict[str, list[dict]]:
    """Parse train/dev/test split CSVs under *root*.

    Returns ``{"train": [...], "dev": [...], "test": [...]}`` with rows
    normalised to ``participant_id / phq8_score / phq8_binary / gender /
    ptsd``. Missing split files yield empty lists (never raises for that;
    raises ``FileNotFoundError`` only if *root* itself does not exist).
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"DAIC-WOZ root not found: {root} (set $DAIC_WOZ_PATH or pass --data-root)")
    splits: dict[str, list[dict]] = {}
    for name in _SPLIT_NAMES:
        f = _find_split_file(root, name)
        splits[name] = _parse_split_csv(f) if f else []
    return splits


def find_participant_overlap(splits: dict[str, list[dict]]) -> set[int]:
    """Participant ids present in more than one split (must be empty for a valid split)."""
    seen: dict[int, str] = {}
    overlap: set[int] = set()
    for split_name, rows in splits.items():
        for r in rows:
            pid = r["participant_id"]
            if pid in seen and seen[pid] != split_name:
                overlap.add(pid)
            seen[pid] = split_name
    return overlap


def split_count_warnings(splits: dict[str, list[dict]]) -> list[str]:
    """Soft check against the official 107/35/47 sizes (warns, never asserts).

    A locally mounted subset/copy may legitimately differ, so callers
    should print these rather than crash. Empty when all present splits
    match the official counts (or a split file is absent entirely).
    """
    warnings: list[str] = []
    for name, expected in EXPECTED_SPLIT_COUNTS.items():
        rows = splits.get(name) or []
        if rows and len(rows) != expected:
            warnings.append(f"{name}: {len(rows)} participants, official DAIC-WOZ expects {expected}")
    return warnings


def participant_ids(splits: dict[str, list[dict]], split: str) -> list[int]:
    return [r["participant_id"] for r in splits.get(split, [])]


# --------------------------------------------------------------------------
# Wavs + transcripts
# --------------------------------------------------------------------------
def index_wavs(root: str | os.PathLike) -> dict[int, dict[str, Path]]:
    """``{participant_id: {channel: path}}`` for every ``<id>[_P|_D|_R].wav`` under *root* (depth<=4)."""
    root = Path(root).expanduser()
    out: dict[int, dict[str, Path]] = {}
    if not root.is_dir():
        return out
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for e in entries:
            if e.is_file() and e.suffix.lower() == ".wav":
                m = _WAV_RE.match(e.name)
                if m:
                    out.setdefault(int(m.group(1)), {})[(m.group(2) or "").upper()] = e
            elif e.is_dir() and depth < 4 and e.name not in _PRUNE_DIRS and not e.name.startswith("."):
                stack.append((e, depth + 1))
    return out


def index_transcripts(root: str | os.PathLike) -> dict[int, Path]:
    """``{participant_id: path}`` for every ``<id>_TRANSCRIPT.csv`` under *root* (depth<=4)."""
    root = Path(root).expanduser()
    out: dict[int, Path] = {}
    if not root.is_dir():
        return out
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for e in entries:
            if e.is_file() and e.suffix.lower() == ".csv":
                m = _TRANSCRIPT_RE.match(e.name)
                if m:
                    out.setdefault(int(m.group(1)), e)
            elif e.is_dir() and depth < 4 and e.name not in _PRUNE_DIRS and not e.name.startswith("."):
                stack.append((e, depth + 1))
    return out


def index_covarep(root: str | os.PathLike) -> dict[int, Path]:
    """``{participant_id: path}`` for ``<id>_COVAREP.csv`` under *root* (depth<=4).

    Downstream users must respect the VUV column (VUV=0 => F0/glottal
    values invalid) and scrubbed zero rows. Indexed here, not silently
    turned into features -- Agents 3/4 may opt in explicitly.
    """
    root = Path(root).expanduser()
    out: dict[int, Path] = {}
    if not root.is_dir():
        return out
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for e in entries:
            if e.is_file() and e.suffix.lower() == ".csv":
                m = _COVAREP_RE.match(e.name)
                if m:
                    out.setdefault(int(m.group(1)), e)
            elif e.is_dir() and depth < 4 and e.name not in _PRUNE_DIRS and not e.name.startswith("."):
                stack.append((e, depth + 1))
    return out


def load_participants(
    root: str | os.PathLike,
    splits: dict[str, list[dict]] | None = None,
) -> list[ParticipantRecord]:
    """One record per participant (union of split rows and wav files), sorted by id.

    Participant-level: exactly one record per ``Participant_ID`` -- never
    one row per audio channel/segment, so Agents 3/4/5 cannot leak a
    speaker across folds by accident. ``phq8_binary`` is the recomputed
    ``PHQ8 >= 10`` (``None`` for the unlabelled official test split).
    Officially excluded sessions (342/394/398/460) are skipped from the
    wav-only union; known-bad sessions get ``quality_flag`` set.
    """
    root = Path(root)
    if splits is None:
        splits = load_splits(root)
    wavs = index_wavs(root)
    transcripts = index_transcripts(root)
    covarep = index_covarep(root)

    people: dict[int, ParticipantRecord] = {}
    for split_name, rows in splits.items():
        for r in rows:
            if r["participant_id"] in EXCLUDED_PARTICIPANT_IDS:
                continue
            people[r["participant_id"]] = ParticipantRecord(
                participant_id=r["participant_id"], split=split_name,
                phq8_score=r["phq8_score"], phq8_binary=r["phq8_binary"],
                gender=str(r["gender"]) if r["gender"] is not None else None,
                ptsd=r["ptsd"],
                quality_flag=BAD_SESSION_FLAGS.get(r["participant_id"]))
    for pid, channels in wavs.items():
        if pid in EXCLUDED_PARTICIPANT_IDS:
            continue
        rec = people.setdefault(pid, ParticipantRecord(participant_id=pid))
        rec.wav_paths = dict(channels)
        if rec.quality_flag is None:
            rec.quality_flag = BAD_SESSION_FLAGS.get(pid)
    for pid, tpath in transcripts.items():
        if pid in EXCLUDED_PARTICIPANT_IDS:
            continue
        rec = people.setdefault(pid, ParticipantRecord(participant_id=pid))
        rec.transcript_path = tpath
    for pid, cpath in covarep.items():
        if pid in EXCLUDED_PARTICIPANT_IDS or pid not in people:
            continue
        people[pid].covarep_path = cpath
    return [people[pid] for pid in sorted(people)]


# --------------------------------------------------------------------------
# Transcripts
# --------------------------------------------------------------------------
def normalize_speaker(raw: str | None) -> str:
    s = (raw or "").strip().lower()
    if "participant" in s or s == "p":
        return "participant"
    if "ellie" in s or s in {"d", "interviewer", "examiner", "system"}:
        return "ellie"
    return f"other:{s}" if s else "other:"


def _parse_time(v) -> float | None:
    if v is None or str(v).strip() == "":
        return None
    s = str(v).strip()
    try:
        return float(s)
    except ValueError:
        parts = s.split(":")
        try:
            secs = 0.0
            for p in parts:
                secs = secs * 60.0 + float(p)
            return secs
        except ValueError:
            return None


def parse_transcript(path: str | os.PathLike) -> list[TranscriptSegment]:
    """Parse a ``*_TRANSCRIPT.csv`` into segments (speaker normalised, times in seconds).

    Official DAIC-WOZ transcripts are tab-separated with header
    ``start, stop, speaker, value`` -- delimiter is sniffed from the
    first line, so comma-separated copies parse too. ``scrubbed_entry``
    rows are marked ``is_scrubbed`` (their audio spans are zeroed).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"transcript not found: {path}")
    segments: list[TranscriptSegment] = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        sample = fh.read(8192)
        fh.seek(0)
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        delimiter = "\t" if "\t" in first_line else ","
        reader = csv.DictReader(fh, delimiter=delimiter)
        if not reader.fieldnames:
            return segments
        keymap = {_norm_key(f): f for f in reader.fieldnames if f}
        def col(*needles: str) -> str | None:
            for norm_key, orig in keymap.items():
                if any(n in norm_key for n in needles):
                    return orig
            return None
        spk_col = col("speaker", "who", "role")
        start_col = col("start")
        end_col = col("stop", "end")
        text_col = col("text", "transcript", "content", "value", "utterance")
        for row in reader:
            start = _parse_time(row.get(start_col) if start_col else None)
            end = _parse_time(row.get(end_col) if end_col else None)
            if start is None and end is None:
                continue
            raw_speaker = (row.get(spk_col) or "") if spk_col else ""
            text = str(row.get(text_col) or "").strip() if text_col else ""
            is_scrubbed = ("scrubbed_entry" in text.lower()
                           or "scrubbed" in str(raw_speaker).lower())
            segments.append(TranscriptSegment(
                speaker=normalize_speaker(raw_speaker),
                start_sec=start or 0.0,
                end_sec=end if end is not None else (start or 0.0),
                text=text,
                speaker_raw=str(raw_speaker),
                is_scrubbed=is_scrubbed,
            ))
    segments.sort(key=lambda s: s.start_sec)
    return segments


def _is_unrecognizable(text: str) -> bool:
    tokens = [t.strip(".,!?").lower() for t in text.split()]
    return not tokens or all(t == "xxx" for t in tokens)


def participant_segments(
    segments: list[TranscriptSegment],
    *,
    min_duration_sec: float = 1.0,
    drop_scrubbed: bool = True,
    drop_unrecognizable: bool = True,
) -> list[TranscriptSegment]:
    """Participant-only segments for masking/features (never Ellie).

    Defaults follow the verified recipe (SepidehNorouziMotlagh/Bailey):
    drop ``scrubbed_entry`` rows, ``xxx``-only turns and turns shorter
    than ``min_duration_sec`` (1 s). Text-branch callers (Agent 4) may
    pass ``min_duration_sec=0`` -- short answers are real text, just
    unreliable as standalone audio windows.
    """
    out: list[TranscriptSegment] = []
    for s in segments:
        if s.speaker != "participant":
            continue
        if drop_scrubbed and s.is_scrubbed:
            continue
        if drop_unrecognizable and _is_unrecognizable(s.text):
            continue
        if (s.end_sec - s.start_sec) < min_duration_sec:
            continue
        out.append(s)
    return out


__all__ = [
    "BAD_SESSION_FLAGS",
    "DAIC_WOZ_ENV_VAR",
    "EXPECTED_SPLIT_COUNTS",
    "EXCLUDED_PARTICIPANT_IDS",
    "ParticipantRecord",
    "TranscriptSegment",
    "candidate_roots",
    "discover_daic_woz_root",
    "find_participant_overlap",
    "index_covarep",
    "index_transcripts",
    "index_wavs",
    "load_participants",
    "load_splits",
    "normalize_speaker",
    "parse_transcript",
    "participant_ids",
    "participant_segments",
    "split_count_warnings",
]
