"""Bounded parallel extraction for DAIC-WOZ (Round-3 W1-A).

Stdlib-only. No network happens unless a caller explicitly constructs the
real remote fetchers *and* passes ``allow_remote=True`` (the CLI sets that
only from its ``--i-have-agreement`` user flag). Tests inject fake fetchers.

Whitelist (hard rule)
---------------------
Only ``<pid>_AUDIO.wav`` and ``<pid>_TRANSCRIPT.csv`` are ever extracted.
Every other zip entry (COVAREP / FORMANT / CLNF-HOG / ...) is ignored.

Extracted layout -- CONTRACT FOR W1-B (window builder)
-------------------------------------------------------
::

    <output_root>/<participant_id>_P/<participant_id>_AUDIO.wav
    <output_root>/<participant_id>_P/<participant_id>_TRANSCRIPT.csv

``output_root`` defaults (in the CLI) to ``data/raw/DAIC-WOZ`` so
``src.data.loader.load_participants`` indexes the tree unchanged.

Manifest / checkpoint (append-only JSONL)
-----------------------------------------
Default path: ``<output_root>/extraction_manifest.jsonl``
(override with ``ParallelExtractor(manifest_path=...)``).

One JSON object per line, ``schema_version: 1``, keys::

    participant_id          int      checkpoint key
    status                  "done" | "error" | "refused_cap"
    mode                    "range" | "fullzip" | "local"
    source                  str | null   zip path / url / source dir
    extracted               [{entry, path, bytes, crc32, crc32_expected,
                              sha256, sha256_expected}]
                              path = posix path relative to output_root
    total_extracted_bytes   int      this participant, whitelist only
    cumulative_extracted_bytes int   corpus total incl. prior done records
    deleted_wav             bool
    deleted_zip             bool
    callback_ok             bool | null
    error                   str | null
    started_at / finished_at  ISO-8601 UTC strings

The file is only ever opened in append mode; each record is flushed
(+fsynced) before the worker returns. Resume: the latest record per
``participant_id`` with ``status == "done"`` whose files still exist
(or whose wav was deleted after a successful callback) is skipped.

W1-B should consume via :func:`iter_completed`::

    for done in iter_completed(manifest_path, output_root):
        done.wav_path, done.transcript_path, done.participant_id

Hard cap
--------
Cumulative extracted bytes (prior done records + this run) must stay
``<= cap_bytes`` (CLI default 10 GB decimal, ``--cap-gb 10``). A task
whose expected/actual bytes would breach the cap is refused
(``status == "refused_cap"``), stages nothing in the final tree, and
does not block other participants except that the bytes it would have
used stay reserved against the cap accounting.

Worker bound: ``workers`` default 8, hard max 16 (``ValueError`` above).
Tests in this repo use <= 4 workers on this loaded machine.
"""

from __future__ import annotations

import binascii
import csv
import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_CAP_BYTES",
    "DEFAULT_USER_AGENT",
    "MAX_WORKERS",
    "WHITELIST_COMPRESSED_FRACTION_ID300",
    "WHITELIST_SUFFIXES",
    "WHITELIST_UNCOMPRESSED_PER_ZIP_BYTE_ID300",
    "ByteCap",
    "CompletedParticipant",
    "EntrySpec",
    "ExtractionResult",
    "ExtractionSummary",
    "FullZipFetcher",
    "JsonlCheckpoint",
    "ParallelExtractor",
    "ParticipantTask",
    "RangeEntryFetcher",
    "VerificationError",
    "build_local_tasks",
    "completed_from_record",
    "crc32_hex",
    "decompress_entry_data",
    "discover_local_copy",
    "estimate_plan",
    "find_local_participant_zips",
    "is_whitelisted_entry",
    "iter_completed",
    "load_manifest",
    "load_tasks_from_manifest",
    "parse_central_directory",
    "parse_local_header",
    "sha256_hex",
    "tasks_from_sizes_dict",
    "whitelist_entry_names",
]

DEFAULT_BASE_URL = "https://dcapswoz.ict.usc.edu/wwwdaicwoz/"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "DAICWOZResearch/1.0"
)
DEFAULT_CAP_BYTES = 10 * 10**9  # 10 GB decimal (--cap-gb 10)
MAX_WORKERS = 16
DEFAULT_WORKERS = 8

WHITELIST_SUFFIXES = ("_AUDIO.wav", "_TRANSCRIPT.csv")
_ENTRY_RE = re.compile(r"^(\d+)_(AUDIO\.wav|TRANSCRIPT\.csv)$", re.IGNORECASE)
_ZIP_RE = re.compile(r"^(\d+)_P\.zip$", re.IGNORECASE)
_PRUNE_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".tox"}

# ID-300 central-directory probe (analysis_v2/data_source.md SS3, MEASURED
# for ID 300 only): whitelist compressed (13,698,038 + 3,495) / zip bytes,
# and whitelist uncompressed (20,752,044 + 8,655) / zip bytes. ESTIMATE
# when extrapolated to other participants.
WHITELIST_COMPRESSED_FRACTION_ID300 = (13698038 + 3495) / 343123649
WHITELIST_UNCOMPRESSED_PER_ZIP_BYTE_ID300 = (20752044 + 8655) / 343123649

# Fetcher callable types (injectable for tests / local callers):
#   entry_fetcher(task, spec) -> decompressed bytes for one whitelist entry
#   zip_fetcher(task) -> Path | bytes of a whole participant zip
EntryFetcher = Callable[["ParticipantTask", "EntrySpec"], bytes]
ZipFetcher = Callable[["ParticipantTask"], object]
# on_complete(record_dict, paths) where paths maps entry basename -> Path
# and also "wav"/"transcript" aliases when present.
OnComplete = Callable[[dict, dict], object]


class VerificationError(ValueError):
    """CRC32 / SHA256 / size verification failed for an entry."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _crc32_int(data: bytes) -> int:
    return binascii.crc32(data) & 0xFFFFFFFF


def crc32_hex(data: bytes) -> str:
    return f"{_crc32_int(data):08x}"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def crc32_file(path: Path, chunk: int = 1024 * 1024) -> str:
    crc = 0
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            crc = binascii.crc32(block, crc)
    return f"{crc & 0xFFFFFFFF:08x}"


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _norm_crc(v) -> str | None:
    if v is None or v == "":
        return None
    s = str(v).strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    # Accept ints rendered decimal by some manifests.
    if re.fullmatch(r"[0-9a-f]{1,8}", s):
        return s.zfill(8)
    try:
        return f"{int(s):08x}"
    except ValueError:
        return s


def is_whitelisted_entry(name: str, participant_id: int | None = None) -> bool:
    base = Path(str(name).replace("\\", "/")).name
    m = _ENTRY_RE.match(base)
    if not m:
        return False
    if participant_id is not None and int(m.group(1)) != int(participant_id):
        return False
    return True


def whitelist_entry_names(participant_id: int) -> list[str]:
    return [f"{participant_id}_AUDIO.wav", f"{participant_id}_TRANSCRIPT.csv"]


# --------------------------------------------------------------------------
# Task / entry specs
# --------------------------------------------------------------------------
@dataclass
class EntrySpec:
    name: str  # basename, e.g. "300_AUDIO.wav"
    file_size: int | None = None  # uncompressed bytes
    compressed_size: int | None = None
    crc32: str | None = None  # expected, 8-hex lower
    sha256: str | None = None  # expected hex (server publishes none)
    local_header_offset: int | None = None  # range fetcher only
    method: int | None = None  # zip compression method (range fetcher)

    def __post_init__(self):
        self.name = Path(str(self.name).replace("\\", "/")).name
        self.crc32 = _norm_crc(self.crc32)
        if self.sha256:
            self.sha256 = str(self.sha256).strip().lower()


@dataclass
class ParticipantTask:
    participant_id: int
    mode: str = "local"  # "range" | "fullzip" | "local"
    source: object = None  # zip Path (local/fullzip) | dir | url str | None
    url: str | None = None
    zip_bytes: int | None = None  # exact HEAD length when MEASURED known
    entries: list[EntrySpec] = field(default_factory=list)

    def __post_init__(self):
        self.participant_id = int(self.participant_id)
        self.mode = str(self.mode).lower()
        if self.mode not in ("range", "fullzip", "local"):
            raise ValueError(f"unknown mode {self.mode!r} (range|fullzip|local)")


# --------------------------------------------------------------------------
# Byte cap (thread-safe reserve / commit / release)
# --------------------------------------------------------------------------
class ByteCap:
    """Cumulative extracted-bytes ledger with reservation.

    ``reserve(n)`` succeeds only if committed + reserved + n <= cap.
    ``finalize(reserved, actual)`` releases the reservation and commits
    the actual bytes. When the expected size is unknown, callers reserve
    the actual size at commit time via ``try_reserve(actual)`` first.
    """

    def __init__(self, cap_bytes: int, already_committed: int = 0):
        if cap_bytes <= 0:
            raise ValueError("cap_bytes must be > 0")
        self.cap_bytes = int(cap_bytes)
        self._committed = int(already_committed)
        self._reserved = 0
        self._lock = threading.Lock()

    @property
    def committed_bytes(self) -> int:
        with self._lock:
            return self._committed

    @property
    def reserved_bytes(self) -> int:
        with self._lock:
            return self._reserved

    @property
    def remaining_bytes(self) -> int:
        with self._lock:
            return self.cap_bytes - self._committed - self._reserved

    def try_reserve(self, n: int) -> bool:
        n = int(n)
        if n < 0:
            raise ValueError("cannot reserve negative bytes")
        with self._lock:
            if self._committed + self._reserved + n > self.cap_bytes:
                return False
            self._reserved += n
            return True

    def release(self, n: int) -> None:
        with self._lock:
            self._reserved = max(0, self._reserved - int(n))

    def finalize(self, reserved: int, actual: int) -> int:
        """Release ``reserved`` and commit ``actual``; return new committed."""
        with self._lock:
            self._reserved = max(0, self._reserved - int(reserved))
            self._committed += int(actual)
            return self._committed


# --------------------------------------------------------------------------
# Append-only JSONL checkpoint
# --------------------------------------------------------------------------
class JsonlCheckpoint:
    """Append-only JSONL manifest. Never truncates or rewrites."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, record: Mapping) -> None:
        line = json.dumps(dict(record), sort_keys=True, separators=(",", ":")) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass  # flush already done; fsync best-effort

    def load(self) -> dict[int, dict]:
        """Latest record per participant_id. Blank/corrupt lines skipped
        (a crash mid-write leaves at most one partial trailing line,
        which resume simply re-does)."""
        out: dict[int, dict] = {}
        if not self.path.is_file():
            return out
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                try:
                    pid = int(rec["participant_id"])
                except (KeyError, TypeError, ValueError):
                    continue
                out[pid] = rec
        return out

    def done_ids(self, output_root: Path | None = None) -> set[int]:
        return {
            pid
            for pid, rec in self.load().items()
            if _record_is_done(rec, output_root)
        }


def load_manifest(path: str | os.PathLike) -> dict[int, dict]:
    """Latest record per participant_id from an extraction JSONL."""
    return JsonlCheckpoint(path).load()


def _record_is_done(rec: Mapping, output_root: Path | None) -> bool:
    if rec.get("status") != "done":
        return False
    if output_root is None:
        return True
    if rec.get("deleted_wav"):
        return True  # consumed downstream; skipping is correct
    extracted = rec.get("extracted") or []
    if not extracted:
        return False
    for e in extracted:
        p = Path(str(e.get("path", "")))
        if not (output_root / p).is_file():
            return False
    return True


@dataclass
class CompletedParticipant:
    participant_id: int
    wav_path: Path | None
    transcript_path: Path | None
    record: dict
    wav_deleted: bool = False


def completed_from_record(rec: Mapping, output_root: str | os.PathLike) -> CompletedParticipant:
    root = Path(output_root)
    wav: Path | None = None
    transcript: Path | None = None
    for e in rec.get("extracted") or []:
        entry = str(e.get("entry", ""))
        p = root / str(e.get("path", ""))
        if entry.upper().endswith("_AUDIO.WAV"):
            wav = p
        elif entry.upper().endswith("_TRANSCRIPT.CSV"):
            transcript = p
    return CompletedParticipant(
        participant_id=int(rec["participant_id"]),
        wav_path=wav,
        transcript_path=transcript,
        record=dict(rec),
        wav_deleted=bool(rec.get("deleted_wav")),
    )


def iter_completed(
    manifest_path: str | os.PathLike, output_root: str | os.PathLike
) -> list[CompletedParticipant]:
    """W1-B entry point: done participants, sorted by id, with exact paths."""
    root = Path(output_root)
    out = [
        completed_from_record(rec, root)
        for rec in load_manifest(manifest_path).values()
        if _record_is_done(rec, root)
    ]
    out.sort(key=lambda c: c.participant_id)
    return out


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
@dataclass
class ExtractionResult:
    participant_id: int
    status: str  # done | skipped_done | error | refused_cap
    record: dict | None = None
    extracted_bytes: int = 0
    error: str | None = None
    wav_path: Path | None = None
    transcript_path: Path | None = None
    callback_ok: bool | None = None


@dataclass
class ExtractionSummary:
    results: list[ExtractionResult] = field(default_factory=list)
    elapsed_sec: float = 0.0
    workers: int = 1
    cap_bytes: int = DEFAULT_CAP_BYTES

    @property
    def done_ids(self) -> list[int]:
        return sorted(r.participant_id for r in self.results if r.status == "done")

    @property
    def skipped_ids(self) -> list[int]:
        return sorted(r.participant_id for r in self.results if r.status == "skipped_done")

    @property
    def error_ids(self) -> list[int]:
        return sorted(r.participant_id for r in self.results if r.status == "error")

    @property
    def refused_ids(self) -> list[int]:
        return sorted(r.participant_id for r in self.results if r.status == "refused_cap")

    @property
    def total_extracted_bytes(self) -> int:
        return sum(r.extracted_bytes for r in self.results if r.status == "done")

    def to_dict(self) -> dict:
        return {
            "done": self.done_ids,
            "skipped_done": self.skipped_ids,
            "errors": self.error_ids,
            "refused_cap": self.refused_ids,
            "total_extracted_bytes": self.total_extracted_bytes,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "workers": self.workers,
            "cap_bytes": self.cap_bytes,
        }


# --------------------------------------------------------------------------
# Verification helpers
# --------------------------------------------------------------------------
def _verify_bytes(
    entry: str, data: bytes, spec: EntrySpec | None
) -> tuple[str, str]:
    crc = crc32_hex(data)
    sha = sha256_hex(data)
    if spec is not None:
        if spec.file_size is not None and len(data) != spec.file_size:
            raise VerificationError(
                f"{entry}: size mismatch got {len(data)} expected {spec.file_size}"
            )
        if spec.crc32 is not None and crc != spec.crc32:
            raise VerificationError(
                f"{entry}: CRC32 mismatch got {crc} expected {spec.crc32}"
            )
        if spec.sha256 is not None and sha != spec.sha256:
            raise VerificationError(
                f"{entry}: SHA256 mismatch got {sha} expected {spec.sha256}"
            )
    return crc, sha


def _verify_file_hashes(
    entry: str, path: Path, spec: EntrySpec | None
) -> tuple[str, str, int]:
    size = path.stat().st_size
    crc = crc32_file(path)
    sha = sha256_file(path)
    if spec is not None:
        if spec.file_size is not None and size != spec.file_size:
            raise VerificationError(
                f"{entry}: size mismatch got {size} expected {spec.file_size}"
            )
        if spec.crc32 is not None and crc != spec.crc32:
            raise VerificationError(
                f"{entry}: CRC32 mismatch got {crc} expected {spec.crc32}"
            )
        if spec.sha256 is not None and sha != spec.sha256:
            raise VerificationError(
                f"{entry}: SHA256 mismatch got {sha} expected {spec.sha256}"
            )
    return crc, sha, size


# --------------------------------------------------------------------------
# Real remote fetchers (agreement-gated; exercised only after the gate)
# Pure zip-parsing helpers below are unit-tested on synthetic zips.
# --------------------------------------------------------------------------
def parse_central_directory(tail: bytes, zip_total_bytes: int) -> list[EntrySpec]:
    """Parse EOCD + central directory from the tail of a zip.

    ``tail`` is the last ``len(tail)`` bytes of the zip. Returns every
    entry (caller filters the whitelist). Zip64 / multi-disk archives
    are out of scope for this dataset (entries << 4 GB).
    """
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0 or eocd_pos + 22 > len(tail):
        raise ValueError("end-of-central-directory not found in tail")
    (_sig, _disk, _cd_disk, _n_disk, n_total, _cd_size, cd_offset, _clen) = (
        struct.unpack_from("<IHHHHIIH", tail, eocd_pos)
    )
    tail_start = int(zip_total_bytes) - len(tail)
    pos = cd_offset - tail_start
    if pos < 0:
        raise ValueError("central directory starts before fetched tail; fetch more")
    specs: list[EntrySpec] = []
    for _ in range(n_total):
        if pos + 46 > len(tail) or tail[pos : pos + 4] != b"PK\x01\x02":
            raise ValueError("bad central-directory entry")
        # After the 4-byte signature: 6H (ver_made, ver_needed, flags,
        # method, mtime, mdate), 3I (crc, comp, uncomp), 5H (fnlen,
        # extralen, commentlen, disk_start, int_attr), 2I (ext_attr,
        # local_offset) = 42 bytes; 46 with signature.
        fields = struct.unpack_from("<HHHHHHIIIHHHHHII", tail, pos + 4)
        (_vm, _vn, _flags, method, _mt, _md, crc, comp, uncomp,
         fnlen, extralen, commentlen, _ds, _ia, _ea, local_off) = fields
        name_bytes = tail[pos + 46 : pos + 46 + fnlen]
        try:
            name = name_bytes.decode("utf-8")
        except UnicodeDecodeError:
            name = name_bytes.decode("cp437", errors="replace")
        specs.append(
            EntrySpec(
                name=name,
                file_size=int(uncomp),
                compressed_size=int(comp),
                crc32=f"{crc:08x}",
                local_header_offset=int(local_off),
                method=int(method),
            )
        )
        pos += 46 + fnlen + extralen + commentlen
    return specs


def parse_local_header(header: bytes) -> tuple[int, int, int]:
    """Return (method, filename_len, extra_len) from a 30-byte local header."""
    if len(header) < 30 or header[:4] != b"PK\x03\x04":
        raise ValueError("bad local file header")
    fields = struct.unpack_from("<HHHHHIIIHH", header, 4)
    # ver, flags, method, mtime, mdate, crc, comp, uncomp, fnlen, extralen
    return int(fields[2]), int(fields[8]), int(fields[9])


def decompress_entry_data(
    data: bytes,
    method: int,
    expected_size: int | None = None,
    expected_crc32: str | None = None,
) -> bytes:
    if method == 0:
        out = data
    elif method == 8:
        decomp = zlib.decompressobj(-15)
        out = decomp.decompress(data) + decomp.flush()
    else:
        raise ValueError(f"unsupported zip compression method {method}")
    if expected_size is not None and len(out) != expected_size:
        raise VerificationError(
            f"inflated size mismatch got {len(out)} expected {expected_size}"
        )
    if expected_crc32 is not None and crc32_hex(out) != _norm_crc(expected_crc32):
        raise VerificationError(
            f"inflated CRC32 mismatch got {crc32_hex(out)} expected {_norm_crc(expected_crc32)}"
        )
    return out


def _http_range(url: str, start: int, end_inclusive: int, timeout: float,
                user_agent: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"Range": f"bytes={start}-{end_inclusive}", "User-Agent": user_agent},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        data = resp.read()
    if start > 0 and status == 200 and len(data) != (end_inclusive - start + 1):
        raise RuntimeError("server ignored Range request (200 for partial range)")
    return data


def _http_head_length(url: str, timeout: float, user_agent: str) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent}, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        v = resp.headers.get("Content-Length")
    if v is None:
        raise RuntimeError(f"HEAD {url} returned no Content-Length")
    return int(v)


class RangeEntryFetcher:
    """Real HTTP-range fetcher: tail -> CD -> per-entry ranges -> inflate.

    Constructing it does no I/O. ParallelExtractor refuses to use it
    (or to construct the default) unless ``allow_remote=True``.
    """

    def __init__(self, base_url: str = DEFAULT_BASE_URL,
                 user_agent: str = DEFAULT_USER_AGENT, timeout: float = 60.0,
                 tail_bytes: int = 65536):
        self.base_url = base_url.rstrip("/") + "/"
        self.user_agent = user_agent
        self.timeout = timeout
        self.tail_bytes = int(tail_bytes)
        self._cache: dict[int, list[EntrySpec]] = {}
        self._lock = threading.Lock()

    def _url(self, task: ParticipantTask) -> str:
        if task.url:
            return task.url
        if isinstance(task.source, str) and task.source.startswith(("http://", "https://")):
            return task.source
        return f"{self.base_url}{task.participant_id}_P.zip"

    def list_entries(self, task: ParticipantTask) -> list[EntrySpec]:
        with self._lock:
            if task.participant_id in self._cache:
                return list(self._cache[task.participant_id])
        url = self._url(task)
        total = task.zip_bytes or _http_head_length(url, self.timeout, self.user_agent)
        tail_len = min(total, max(self.tail_bytes, 1024))
        tail = _http_range(url, total - tail_len, total - 1, self.timeout, self.user_agent)
        specs = parse_central_directory(tail, total)
        with self._lock:
            self._cache[task.participant_id] = specs
        return list(specs)

    def __call__(self, task: ParticipantTask, spec: EntrySpec) -> bytes:
        cd = {s.name: s for s in self.list_entries(task)}
        cd_spec = cd.get(spec.name)
        if cd_spec is None or cd_spec.local_header_offset is None:
            raise VerificationError(f"{spec.name}: not in central directory")
        url = self._url(task)
        off = cd_spec.local_header_offset
        header = _http_range(url, off, off + 29, self.timeout, self.user_agent)
        method, fnlen, extralen = parse_local_header(header)
        data_start = off + 30 + fnlen + extralen
        comp = cd_spec.compressed_size or 0
        raw = _http_range(url, data_start, data_start + comp - 1,
                          self.timeout, self.user_agent) if comp else b""
        return decompress_entry_data(raw, method if method is not None else (cd_spec.method or 0),
                                     cd_spec.file_size, cd_spec.crc32)


class FullZipFetcher:
    """Real whole-zip fetcher (streaming to a temp file). Gated alike."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL,
                 user_agent: str = DEFAULT_USER_AGENT, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/") + "/"
        self.user_agent = user_agent
        self.timeout = timeout

    def _url(self, task: ParticipantTask) -> str:
        if task.url:
            return task.url
        if isinstance(task.source, str) and task.source.startswith(("http://", "https://")):
            return task.source
        return f"{self.base_url}{task.participant_id}_P.zip"

    def __call__(self, task: ParticipantTask) -> Path:
        url = self._url(task)
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        fd, name = tempfile.mkstemp(prefix=f"{task.participant_id}_", suffix=".zip")
        try:
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(
                req, timeout=self.timeout
            ) as resp:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
        p = Path(name)
        if task.zip_bytes is not None and p.stat().st_size != task.zip_bytes:
            p.unlink(missing_ok=True)
            raise VerificationError(
                f"{task.participant_id}: zip size mismatch got "
                f"{p.stat().st_size} expected {task.zip_bytes}"
            )
        return p


# --------------------------------------------------------------------------
# Improved local discovery (bounded, read-only, no downloads)
# --------------------------------------------------------------------------
def _has_evidence(path: Path, depth: int = 2) -> bool:
    if not path.is_dir():
        return False
    stack: list[tuple[Path, int]] = [(path, 0)]
    seen = 0
    while stack:
        seen += 1
        if seen > 2000:
            break
        current, d = stack.pop()
        try:
            entries = list(current.iterdir())
        except OSError:
            continue
        for e in entries:
            if e.is_file():
                n = e.name.lower()
                if e.suffix.lower() == ".csv" and "split" in n:
                    return True
                if _ZIP_RE.match(e.name) or _ENTRY_RE.match(e.name):
                    return True
            elif e.is_dir() and d < depth and e.name not in _PRUNE_DIRS \
                    and not e.name.startswith("."):
                stack.append((e, d + 1))
    return False


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _bounded_search(base: Path, max_depth: int, budget: list[int]) -> Path | None:
    if not base.is_dir():
        return None
    stack: list[tuple[Path, int]] = [(base, 0)]
    while stack:
        if budget[0] <= 0:
            return None
        budget[0] -= 1
        current, depth = stack.pop()
        # Evidence must be *directly* in this dir: with depth>=1 the
        # search base itself (e.g. ~/Downloads) would match merely
        # because a child (DAIC-WOZ/) holds the splits, returning the
        # parent instead of the dataset root.
        if _has_evidence(current, depth=0):
            return current.resolve()
        if depth >= max_depth:
            continue
        try:
            children = sorted(
                (p for p in current.iterdir()
                 if p.is_dir() and p.name not in _PRUNE_DIRS
                 and not p.name.startswith(".")),
                key=lambda p: p.name,
            )
        except OSError:
            continue
        for child in reversed(children):
            stack.append((child, depth + 1))
    return None


def discover_local_copy(
    explicit: str | os.PathLike | None = None,
    *,
    home: str | os.PathLike | None = None,
    cwd: str | os.PathLike | None = None,
    max_depth: int = 4,
    max_dirs: int = 6000,
    include_project_root: bool = True,
) -> Path | None:
    """Find an existing user copy of DAIC-WOZ. Read-only; never downloads.

    Order: explicit arg / ``$DAIC_WOZ_PATH`` (trusted if a dir), cwd-local
    ``data/raw[/DAIC-WOZ]`` candidates, bounded walk of ``~/Downloads``,
    ``~/Documents``, ``~/projects``, ``~/workspace`` (depth-limited,
    dir-budgeted, hidden/pruned dirs skipped), then the project-root
    ``data/raw`` candidates. Returns ``None`` cleanly when absent.
    ``home``/``cwd`` are injectable for tests.
    """
    env = os.environ.get("DAIC_WOZ_PATH")
    for cand in (explicit, env):
        if cand:
            p = Path(cand).expanduser()
            if p.is_dir():
                return p.resolve()
    cwd_path = Path(cwd).expanduser() if cwd else Path.cwd()
    for cand in (
        cwd_path / "data" / "raw" / "DAIC-WOZ",
        cwd_path / "data" / "raw",
        cwd_path / "data" / "DAIC-WOZ",
        cwd_path / "DAIC-WOZ",
    ):
        if _has_evidence(cand, depth=2):
            return cand.resolve()
    home_path = Path(home).expanduser() if home else Path.home()
    budget = [int(max_dirs)]
    for base in (
        home_path / "Downloads",
        home_path / "Documents",
        home_path / "projects",
        home_path / "workspace",
    ):
        found = _bounded_search(base, int(max_depth), budget)
        if found is not None:
            return found.resolve()
    if include_project_root:
        proj = _project_root()
        for cand in (proj / "data" / "raw" / "DAIC-WOZ", proj / "data" / "raw"):
            if _has_evidence(cand, depth=2):
                return cand.resolve()
    return None


def find_local_participant_zips(
    root: str | os.PathLike, *, max_depth: int = 4, max_dirs: int = 6000
) -> dict[int, Path]:
    """``{participant_id: zip_path}`` for ``<pid>_P.zip`` under *root*."""
    root = Path(root).expanduser()
    out: dict[int, Path] = {}
    if not root.is_dir():
        return out
    budget = [int(max_dirs)]
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        if budget[0] <= 0:
            break
        budget[0] -= 1
        current, depth = stack.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for e in entries:
            if e.is_file():
                m = _ZIP_RE.match(e.name)
                if m:
                    out.setdefault(int(m.group(1)), e)
            elif e.is_dir() and depth < max_depth and e.name not in _PRUNE_DIRS \
                    and not e.name.startswith("."):
                stack.append((e, depth + 1))
    return out


def find_local_extracted_files(
    root: str | os.PathLike, *, max_depth: int = 4, max_dirs: int = 6000
) -> dict[int, dict[str, Path]]:
    """``{pid: {entry_name: path}}`` for whitelist files under *root*."""
    root = Path(root).expanduser()
    out: dict[int, dict[str, Path]] = {}
    if not root.is_dir():
        return out
    budget = [int(max_dirs)]
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        if budget[0] <= 0:
            break
        budget[0] -= 1
        current, depth = stack.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for e in entries:
            if e.is_file() and _ENTRY_RE.match(e.name):
                m = _ENTRY_RE.match(e.name)
                assert m is not None
                out.setdefault(int(m.group(1)), {})[e.name] = e
            elif e.is_dir() and depth < max_depth and e.name not in _PRUNE_DIRS \
                    and not e.name.startswith("."):
                stack.append((e, depth + 1))
    return out


def build_local_tasks(
    source_root: str | os.PathLike,
    participant_ids: Iterable[int] | None = None,
) -> list[ParticipantTask]:
    """Local tasks from a dir of ``<pid>_P.zip`` files, else from an
    already-extracted tree (tasks then copy/adopt the whitelist files)."""
    root = Path(source_root).expanduser()
    wanted = {int(p) for p in participant_ids} if participant_ids is not None else None
    zips = find_local_participant_zips(root)
    tasks: list[ParticipantTask] = []
    if zips:
        for pid in sorted(zips):
            if wanted is not None and pid not in wanted:
                continue
            tasks.append(ParticipantTask(
                participant_id=pid, mode="local", source=zips[pid],
                zip_bytes=zips[pid].stat().st_size,
            ))
        return tasks
    extracted = find_local_extracted_files(root)
    for pid in sorted(extracted):
        if wanted is not None and pid not in wanted:
            continue
        entries = [
            EntrySpec(name=name, file_size=p.stat().st_size)
            for name, p in sorted(extracted[pid].items())
            if is_whitelisted_entry(name, pid)
        ]
        tasks.append(ParticipantTask(
            participant_id=pid, mode="local", source=root, entries=entries,
        ))
    return tasks


# --------------------------------------------------------------------------
# Manifest -> tasks, and ETA planning (A1 sizes)
# --------------------------------------------------------------------------
def tasks_from_sizes_dict(
    data: Mapping,
    mode: str = "range",
    base_url: str = DEFAULT_BASE_URL,
    participant_ids: Iterable[int] | None = None,
) -> list[ParticipantTask]:
    """``dataset_sizes.json`` shape: participant_zip_bytes_exact_head."""
    raw = data.get("participant_zip_bytes_exact_head") or {}
    wanted = {int(p) for p in participant_ids} if participant_ids is not None else None
    tasks: list[ParticipantTask] = []
    for k, v in raw.items():
        pid = int(k)
        if wanted is not None and pid not in wanted:
            continue
        tasks.append(ParticipantTask(
            participant_id=pid, mode=mode,
            url=f"{base_url.rstrip('/')}/{pid}_P.zip",
            zip_bytes=int(v),
        ))
    tasks.sort(key=lambda t: t.participant_id)
    return tasks


def _specs_from_entry_dicts(raw_entries) -> list[EntrySpec]:
    specs: list[EntrySpec] = []
    for e in raw_entries or []:
        if not isinstance(e, Mapping) or "name" not in e and "entry" not in e:
            continue
        specs.append(EntrySpec(
            name=str(e.get("name") or e.get("entry")),
            file_size=e.get("bytes") or e.get("file_size"),
            compressed_size=e.get("compressed_bytes") or e.get("compressed_size"),
            crc32=e.get("crc32") or e.get("crc32_expected"),
            sha256=e.get("sha256") or e.get("sha256_expected"),
        ))
    return [s for s in specs if is_whitelisted_entry(s.name)]


def load_tasks_from_manifest(
    manifest_path: str | os.PathLike,
    mode: str = "range",
    base_url: str = DEFAULT_BASE_URL,
    participant_ids: Iterable[int] | None = None,
) -> list[ParticipantTask]:
    """Load participant tasks from A1 sizes JSON, a JSON list, extraction
    JSONL, or a CSV/TSV manifest. Local mode + zip basenames in a
    ``source``/``zip_path`` column are honoured when present."""
    path = Path(manifest_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    wanted = {int(p) for p in participant_ids} if participant_ids is not None else None
    tasks: list[ParticipantTask] = []

    def _add(pid, zip_bytes=None, url=None, source=None, entries=None):
        pid = int(pid)
        if wanted is not None and pid not in wanted:
            return
        tasks.append(ParticipantTask(
            participant_id=pid, mode=mode, source=source,
            url=url or (f"{base_url.rstrip('/')}/{pid}_P.zip" if mode != "local" else None),
            zip_bytes=int(zip_bytes) if zip_bytes else None,
            entries=entries or [],
        ))

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        seen: dict[int, dict] = {}
        for rec in JsonlCheckpoint(path).load().values():
            seen[int(rec["participant_id"])] = rec
        for pid, rec in sorted(seen.items()):
            _add(pid, source=rec.get("source"),
                 entries=_specs_from_entry_dicts(rec.get("extracted")))
    elif suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, Mapping) and "participant_zip_bytes_exact_head" in data:
            return tasks_from_sizes_dict(data, mode=mode, base_url=base_url,
                                         participant_ids=participant_ids)
        rows = data if isinstance(data, list) else data.get("participants", [])
        for r in rows:
            if not isinstance(r, Mapping):
                continue
            pid = r.get("participant_id") or r.get("Participant_ID") or r.get("id")
            if pid is None:
                continue
            _add(pid, zip_bytes=r.get("zip_bytes") or r.get("bytes") or r.get("size"),
                 url=r.get("url"), source=r.get("source") or r.get("zip_path"),
                 entries=_specs_from_entry_dicts(r.get("entries")))
    elif suffix in (".csv", ".tsv"):
        sample = path.read_text(encoding="utf-8-sig")[:4096]
        delim = "\t" if suffix == ".tsv" or "\t" in sample.splitlines()[0] else ","
        with path.open(newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh, delimiter=delim):
                norm = {re.sub(r"[^a-z0-9]", "", (k or "").lower()): v
                        for k, v in r.items()}
                pid = norm.get("participantid") or norm.get("participant_id") \
                    or norm.get("id") or norm.get("pid")
                if pid in (None, ""):
                    continue
                _add(pid,
                     zip_bytes=norm.get("zipbytes") or norm.get("bytes") or norm.get("size"),
                     url=norm.get("url"),
                     source=norm.get("source") or norm.get("zippath") or norm.get("path"))
    else:
        raise ValueError(f"unsupported manifest type: {path}")
    tasks.sort(key=lambda t: t.participant_id)
    # De-duplicate by pid keeping the first occurrence.
    dedup: dict[int, ParticipantTask] = {}
    for t in tasks:
        dedup.setdefault(t.participant_id, t)
    return [dedup[k] for k in sorted(dedup)]


def estimate_plan(tasks: Sequence[ParticipantTask], mode: str,
                  mbps: float = 100.0) -> dict:
    """Transfer / extracted / ETA estimate. Byte totals are MEASURED
    when the manifest carries exact zip lengths (A1); transfer and
    extracted figures for range mode are ESTIMATEs from ID-300 ratios,
    labelled as such in ``basis``."""
    mode = str(mode).lower()
    known = [t.zip_bytes for t in tasks if t.zip_bytes]
    zip_total: int | None = sum(known) if known and len(known) == len(tasks) else (
        sum(known) if known else None
    )
    zip_basis = (
        "MEASURED (exact manifest zip lengths)"
        if known and len(known) == len(tasks)
        else ("partial manifest lengths" if known else "unknown (no manifest lengths)")
    )
    if mode == "local":
        transfer, basis = 0, "local files: no network transfer"
    elif mode == "fullzip":
        transfer, basis = zip_total, "full zip bytes (manifest)"
    elif mode == "range":
        transfer = (
            int(zip_total * WHITELIST_COMPRESSED_FRACTION_ID300)
            if zip_total is not None else None
        )
        basis = (
            "ESTIMATE: zip bytes x ID-300 whitelist compressed fraction "
            f"{WHITELIST_COMPRESSED_FRACTION_ID300:.5f} (n=1 probe)"
        )
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if zip_total is not None:
        extracted_est: int | None = int(
            zip_total * WHITELIST_UNCOMPRESSED_PER_ZIP_BYTE_ID300
        )
        extracted_basis = (
            "ESTIMATE: zip bytes x ID-300 whitelist uncompressed ratio "
            f"{WHITELIST_UNCOMPRESSED_PER_ZIP_BYTE_ID300:.5f} (n=1 probe)"
        )
    else:
        known_entries = [
            s.file_size for t in tasks for s in t.entries if s.file_size]
        extracted_est = sum(known_entries) if known_entries else None
        extracted_basis = "sum of known entry sizes" if known_entries else "unknown"
    eta_hours = None
    if transfer is not None and mbps and mbps > 0:
        eta_hours = transfer * 8 / (float(mbps) * 10**6) / 3600.0
    return {
        "mode": mode,
        "n_participants": len(tasks),
        "zip_bytes_total": zip_total,
        "zip_bytes_basis": zip_basis,
        "transfer_bytes_estimate": transfer,
        "transfer_basis": basis,
        "extracted_bytes_estimate": extracted_est,
        "extracted_basis": extracted_basis,
        "mbps": float(mbps) if mbps else None,
        "eta_hours_at_mbps": eta_hours,
        "participant_ids": [t.participant_id for t in tasks],
    }


# --------------------------------------------------------------------------
# ParallelExtractor
# --------------------------------------------------------------------------
class ParallelExtractor:
    """Bounded per-participant extraction engine (see module docstring)."""

    def __init__(
        self,
        output_root: str | os.PathLike,
        manifest_path: str | os.PathLike | None = None,
        *,
        cap_bytes: int = DEFAULT_CAP_BYTES,
        workers: int = DEFAULT_WORKERS,
        mode: str = "local",
        entry_fetcher: EntryFetcher | None = None,
        zip_fetcher: ZipFetcher | None = None,
        on_complete: OnComplete | None = None,
        delete_wav_after_callback: bool = False,
        delete_zip_after_callback: bool = False,
        allow_remote: bool = False,
    ):
        workers = int(workers)
        if workers < 1 or workers > MAX_WORKERS:
            raise ValueError(
                f"workers must be in [1, {MAX_WORKERS}] (bounded pool), got {workers}"
            )
        self.output_root = Path(output_root).expanduser()
        self.manifest_path = (
            Path(manifest_path).expanduser()
            if manifest_path is not None
            else self.output_root / "extraction_manifest.jsonl"
        )
        self.checkpoint = JsonlCheckpoint(self.manifest_path)
        self.workers = workers
        self.mode = str(mode).lower()
        self.entry_fetcher = entry_fetcher
        self.zip_fetcher = zip_fetcher
        self.on_complete = on_complete
        self.delete_wav_after_callback = bool(delete_wav_after_callback)
        # Zip deletion defaults OFF for user files; CLI enables it only
        # for fetcher-created temp zips (fullzip streaming).
        self.delete_zip_after_callback = bool(delete_zip_after_callback)
        self.allow_remote = bool(allow_remote)
        # Cap ledger is (re)initialised in run() so it can seed from
        # prior done records in the manifest.
        self._cap_bytes = int(cap_bytes)
        self._cap = ByteCap(self._cap_bytes)

    @property
    def cap(self) -> ByteCap:
        return self._cap

    @property
    def cap_bytes(self) -> int:
        return self._cap_bytes

    # -- gate ------------------------------------------------------
    def _check_remote_gate(self, tasks: Sequence[ParticipantTask]) -> None:
        for t in tasks:
            mode = t.mode or self.mode
            if mode == "range":
                fetcher = self.entry_fetcher
                is_real = fetcher is None or isinstance(fetcher, RangeEntryFetcher)
                if is_real and not self.allow_remote:
                    raise PermissionError(
                        "refusing real range fetch: pass allow_remote=True only "
                        "after confirming the USC DAIC data-use agreement "
                        "(CLI: --i-have-agreement). Inject a fetcher for tests/local use."
                    )
            elif mode == "fullzip":
                fetcher = self.zip_fetcher
                is_real = fetcher is None or isinstance(fetcher, FullZipFetcher)
                if is_real and not self.allow_remote:
                    raise PermissionError(
                        "refusing real full-zip fetch: pass allow_remote=True only "
                        "after confirming the USC DAIC data-use agreement "
                        "(CLI: --i-have-agreement). Inject a fetcher for tests/local use."
                    )

    # -- main entry -------------------------------------------------
    def run(
        self,
        tasks: Sequence[ParticipantTask],
        *,
        workers: int | None = None,
        resume: bool = True,
    ) -> ExtractionSummary:
        n_workers = self.workers if workers is None else int(workers)
        if n_workers < 1 or n_workers > MAX_WORKERS:
            raise ValueError(
                f"workers must be in [1, {MAX_WORKERS}] (bounded pool), got {n_workers}"
            )
        self._check_remote_gate(tasks)
        self.output_root.mkdir(parents=True, exist_ok=True)

        prior = self.checkpoint.load() if resume else {}
        prior_done_bytes = 0
        for rec in prior.values():
            if _record_is_done(rec, self.output_root):
                prior_done_bytes += int(rec.get("total_extracted_bytes") or 0)
        self._cap = ByteCap(self._cap_bytes, already_committed=prior_done_bytes)

        started = time.perf_counter()
        results: list[ExtractionResult] = []
        if n_workers == 1 or len(tasks) <= 1:
            # Sequential path (also the timing baseline): still goes
            # through the same per-task code, pool of one thread would
            # add no parallelism, so call directly.
            for t in tasks:
                results.append(self._extract_one(t, prior, resume=resume))
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = {pool.submit(self._extract_one, t, prior, resume=resume): t
                        for t in tasks}
                for fut in as_completed(futs):
                    t = futs[fut]
                    try:
                        results.append(fut.result())
                    except Exception as exc:  # _extract_one should not raise
                        results.append(ExtractionResult(
                            participant_id=t.participant_id, status="error",
                            error=f"{type(exc).__name__}: {exc}"))
        results.sort(key=lambda r: r.participant_id)
        return ExtractionSummary(
            results=results, elapsed_sec=time.perf_counter() - started,
            workers=n_workers, cap_bytes=self._cap_bytes,
        )

    # -- per-participant -------------------------------------------
    def _dest_dir(self, pid: int) -> Path:
        return self.output_root / f"{pid}_P"

    def _specs_for_task(self, task: ParticipantTask) -> list[EntrySpec]:
        pid = task.participant_id
        specs = [s for s in task.entries if is_whitelisted_entry(s.name, pid)]
        if specs:
            # Ensure canonical order wav, transcript; de-dupe by name.
            by_name = {}
            for s in specs:
                by_name.setdefault(s.name, s)
            return [by_name[n] for n in whitelist_entry_names(pid) if n in by_name]
        return [EntrySpec(name=n) for n in whitelist_entry_names(pid)]

    def _extract_one(
        self, task: ParticipantTask, prior: Mapping[int, dict], *, resume: bool
    ) -> ExtractionResult:
        pid = task.participant_id
        mode = task.mode or self.mode
        started_at = _now_iso()
        if resume:
            rec0 = prior.get(pid)
            if rec0 is not None and _record_is_done(rec0, self.output_root):
                done = completed_from_record(rec0, self.output_root)
                return ExtractionResult(
                    participant_id=pid, status="skipped_done", record=dict(rec0),
                    extracted_bytes=int(rec0.get("total_extracted_bytes") or 0),
                    wav_path=done.wav_path, transcript_path=done.transcript_path,
                )

        def base_record(status: str) -> dict:
            return {
                "schema_version": 1,
                "participant_id": pid,
                "status": status,
                "mode": mode,
                "source": str(task.source) if task.source is not None else task.url,
                "extracted": [],
                "total_extracted_bytes": 0,
                "cumulative_extracted_bytes": self._cap.committed_bytes,
                "deleted_wav": False,
                "deleted_zip": False,
                "callback_ok": None,
                "error": None,
                "started_at": started_at,
                "finished_at": _now_iso(),
            }

        staging: Path | None = None
        reserved = 0
        committed = False
        owned_zip: Path | None = None  # fetcher-created temp zip, deletable
        try:
            specs, staged, staging, owned_zip = self._stage(task, mode)
            staging_dir = staging
            # Determine reservation: specs may have gained sizes in staging.
            expected_sizes = [s.file_size for s in specs]
            actual_total = sum(p.stat().st_size for p in staged.values())
            if all(v is not None for v in expected_sizes):
                expected_total = int(sum(v for v in expected_sizes if v is not None))
                if not self._cap.try_reserve(expected_total):
                    if staging_dir is not None:
                        shutil.rmtree(staging_dir, ignore_errors=True)
                    rec = base_record("refused_cap")
                    rec["error"] = (
                        f"cap refusal: cumulative {self._cap.committed_bytes} + "
                        f"reserved {self._cap.reserved_bytes} + expected "
                        f"{expected_total} > cap {self._cap_bytes}"
                    )
                    rec["finished_at"] = _now_iso()
                    self.checkpoint.append(rec)
                    return ExtractionResult(
                        participant_id=pid, status="refused_cap", record=rec,
                        error=rec["error"])
                reserved = expected_total
            else:
                if not self._cap.try_reserve(actual_total):
                    if staging_dir is not None:
                        shutil.rmtree(staging_dir, ignore_errors=True)
                    rec = base_record("refused_cap")
                    rec["error"] = (
                        f"cap refusal: actual {actual_total} would exceed "
                        f"cap {self._cap_bytes} (committed "
                        f"{self._cap.committed_bytes}, reserved "
                        f"{self._cap.reserved_bytes})"
                    )
                    rec["finished_at"] = _now_iso()
                    self.checkpoint.append(rec)
                    return ExtractionResult(
                        participant_id=pid, status="refused_cap", record=rec,
                        error=rec["error"])
                reserved = actual_total

            # Stage -> verify already done in _stage; move into final tree.
            dest_dir = self._dest_dir(pid)
            dest_dir.mkdir(parents=True, exist_ok=True)
            final_paths: dict[str, Path] = {}
            extracted_recs: list[dict] = []
            for spec in specs:
                staged_path = staged[spec.name]
                if staged_path is None:
                    continue
                # Adopt-in-place: source already at destination.
                dest = dest_dir / spec.name
                if staged_path.resolve() == dest.resolve():
                    crc, sha, size = _verify_file_hashes(spec.name, dest, spec)
                else:
                    os.replace(staged_path, dest)
                    crc, sha, size = _verify_file_hashes(spec.name, dest, spec)
                rel = dest.relative_to(self.output_root).as_posix()
                final_paths[spec.name] = dest
                extracted_recs.append({
                    "entry": spec.name,
                    "path": rel,
                    "bytes": int(size),
                    "crc32": crc,
                    "crc32_expected": spec.crc32,
                    "sha256": sha,
                    "sha256_expected": spec.sha256,
                })
            if staging_dir is not None:
                shutil.rmtree(staging_dir, ignore_errors=True)
                staging_dir = None

            total = sum(e["bytes"] for e in extracted_recs)
            cumulative = self._cap.finalize(reserved, total)
            reserved = 0
            committed = True

            rec = base_record("done")
            rec["extracted"] = extracted_recs
            rec["total_extracted_bytes"] = int(total)
            rec["cumulative_extracted_bytes"] = int(cumulative)
            rec["finished_at"] = _now_iso()
            self.checkpoint.append(rec)  # extraction checkpoint, flushed

            wav_path = final_paths.get(f"{pid}_AUDIO.wav")
            transcript_path = final_paths.get(f"{pid}_TRANSCRIPT.csv")
            callback_paths = dict(final_paths)
            if wav_path is not None:
                callback_paths["wav"] = wav_path
            if transcript_path is not None:
                callback_paths["transcript"] = transcript_path

            callback_ok: bool | None = None
            callback_error: str | None = None
            if self.on_complete is not None:
                try:
                    self.on_complete(dict(rec), callback_paths)
                    callback_ok = True
                except Exception as exc:
                    callback_ok = False
                    callback_error = f"{type(exc).__name__}: {exc}"

            deleted_wav = False
            deleted_zip = False
            if callback_ok is not False:
                if self.delete_wav_after_callback and wav_path is not None \
                        and wav_path.is_file():
                    wav_path.unlink()
                    deleted_wav = True
                if self.delete_zip_after_callback and owned_zip is not None:
                    if owned_zip.is_file():
                        owned_zip.unlink()
                    # Bytes-fetcher zips live inside the staging dir,
                    # already removed with it above: its absence after
                    # a successful extraction is the deletion.
                    deleted_zip = not owned_zip.is_file()
            if callback_error is not None or deleted_wav or deleted_zip:
                follow = dict(rec)
                follow["callback_ok"] = callback_ok
                follow["deleted_wav"] = deleted_wav
                follow["deleted_zip"] = deleted_zip
                follow["error"] = callback_error
                follow["phase"] = "post_callback_cleanup" if callback_error is None else "callback"
                follow["finished_at"] = _now_iso()
                self.checkpoint.append(follow)
                rec = follow
            else:
                rec["callback_ok"] = callback_ok

            return ExtractionResult(
                participant_id=pid, status="done", record=rec,
                extracted_bytes=int(total), error=callback_error,
                wav_path=wav_path, transcript_path=transcript_path,
                callback_ok=callback_ok,
            )
        except VerificationError as exc:
            if reserved:
                self._cap.release(reserved)
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            rec = base_record("error")
            rec["error"] = f"verification failed: {exc}"
            rec["finished_at"] = _now_iso()
            self.checkpoint.append(rec)
            return ExtractionResult(participant_id=pid, status="error",
                                    record=rec, error=rec["error"])
        except PermissionError:
            raise
        except Exception as exc:
            if reserved and not committed:
                self._cap.release(reserved)
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            rec = base_record("error")
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["finished_at"] = _now_iso()
            try:
                self.checkpoint.append(rec)
            except Exception:
                pass
            return ExtractionResult(participant_id=pid, status="error",
                                    record=rec, error=rec["error"])
        # Note: a fetcher-created temp zip is deleted only in the
        # post-callback block above. On error/callback-failure it is
        # left in the system temp dir for inspection/retry.

    # -- staging per mode ------------------------------------------
    def _stage(
        self, task: ParticipantTask, mode: str
    ) -> tuple[list[EntrySpec], dict[str, Path | None], Path | None, Path | None]:
        """Return (specs, {entry: staged_path}, staging_dir, owned_zip).

        ``owned_zip`` is a fetcher-created temp zip (fullzip only) that
        may be deleted after the callback; it is never a user local file.
        Files are verified during staging. For local-files adopt-in-place
        the staged path may be the final destination itself. On failure
        the staging dir created here is removed before re-raising.
        """
        pid = task.participant_id
        self.output_root.mkdir(parents=True, exist_ok=True)

        if mode == "range":
            fetcher = self.entry_fetcher or RangeEntryFetcher()
            specs = self._specs_for_task(task)
            if not task.entries and hasattr(fetcher, "list_entries"):
                cd_specs = [
                    s for s in fetcher.list_entries(task)  # type: ignore[attr-defined]
                    if is_whitelisted_entry(s.name, pid)
                ]
                if cd_specs:
                    # Merge expected hashes/sizes from caller specs if any.
                    by_name = {s.name: s for s in specs}
                    merged: list[EntrySpec] = []
                    for cs in cd_specs:
                        base = by_name.get(cs.name, cs)
                        merged.append(EntrySpec(
                            name=cs.name,
                            file_size=base.file_size if base.file_size is not None else cs.file_size,
                            compressed_size=cs.compressed_size,
                            crc32=base.crc32 or cs.crc32,
                            sha256=base.sha256 or cs.sha256,
                            local_header_offset=cs.local_header_offset,
                            method=cs.method,
                        ))
                    specs = [s for s in whitelist_entry_names(pid)]
                    specs = [next(m for m in merged if m.name == n) for n in specs
                             if any(m.name == n for m in merged)]
            staging = Path(tempfile.mkdtemp(prefix=f".stage-{pid}-", dir=self.output_root))
            staged: dict[str, Path | None] = {}
            actual_specs: list[EntrySpec] = []
            try:
                for spec in specs:
                    data = fetcher(task, spec)  # injectable; fake in tests
                    if isinstance(data, (bytearray, memoryview)):
                        data = bytes(data)
                    if not isinstance(data, bytes):
                        raise TypeError(f"entry fetcher returned {type(data).__name__}, expected bytes")
                    _verify_bytes(spec.name, data, spec)
                    p = staging / spec.name
                    p.write_bytes(data)
                    staged[spec.name] = p
                    actual_specs.append(EntrySpec(
                        name=spec.name, file_size=len(data),
                        compressed_size=spec.compressed_size, crc32=spec.crc32,
                        sha256=spec.sha256,
                    ) if spec.file_size is None else spec)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            return actual_specs, staged, staging, None

        if mode in ("fullzip", "local"):
            zip_path: Path | None = None
            owned: Path | None = None
            staging_zip_bytes: bytes | None = None
            if mode == "fullzip":
                fetcher = self.zip_fetcher or FullZipFetcher()
                result = fetcher(task)
                if isinstance(result, (bytes, bytearray)):
                    staging_zip_bytes = bytes(result)
                elif isinstance(result, (str, os.PathLike)):
                    zip_path = Path(result)
                    owned = zip_path  # fetcher-created temp (fullzip only)
                else:
                    raise TypeError("zip fetcher must return Path or bytes")
            else:  # local
                if task.source is None:
                    raise FileNotFoundError(f"{pid}: local task has no source")
                src = Path(task.source).expanduser()
                if src.is_file() and src.suffix.lower() == ".zip":
                    zip_path = src
                elif src.is_dir():
                    return self._stage_local_files(task, src)
                elif src.is_file():
                    raise ValueError(f"{pid}: unsupported local source file {src}")
                else:
                    raise FileNotFoundError(f"{pid}: local source not found: {src}")

            import zipfile

            staging = Path(tempfile.mkdtemp(prefix=f".stage-{pid}-", dir=self.output_root))
            try:
                if staging_zip_bytes is not None:
                    zip_path = staging / ".source.zip"
                    zip_path.write_bytes(staging_zip_bytes)
                    owned = zip_path
                    member_zip = zip_path
                else:
                    assert zip_path is not None
                    member_zip = zip_path
                staged = {}
                actual_specs: list[EntrySpec] = []
                with zipfile.ZipFile(member_zip) as zf:
                    infos = [
                        i for i in zf.infolist()
                        if is_whitelisted_entry(i.filename, pid) and not i.is_dir()
                    ]
                    # De-dupe by basename, first wins.
                    seen: dict[str, zipfile.ZipInfo] = {}
                    for i in infos:
                        seen.setdefault(Path(i.filename).name, i)
                    caller_specs = {s.name: s for s in self._specs_for_task(task)}
                    for name in whitelist_entry_names(pid):
                        info = seen.get(name)
                        if info is None:
                            raise VerificationError(f"{name}: missing from zip {member_zip}")
                        base = caller_specs.get(name)
                        spec = EntrySpec(
                            name=name, file_size=info.file_size,
                            compressed_size=info.compress_size,
                            crc32=(base.crc32 if base and base.crc32 else f"{info.CRC:08x}"),
                            sha256=base.sha256 if base else None,
                        )
                        data = zf.read(info)  # zipfile verifies CRC on read
                        _verify_bytes(name, data, spec)
                        p = staging / name
                        p.write_bytes(data)
                        staged[name] = p
                        actual_specs.append(spec)
                return actual_specs, staged, staging, (
                    owned if mode == "fullzip" else None
                )
            except zipfile.BadZipFile as exc:
                shutil.rmtree(staging, ignore_errors=True)
                raise VerificationError(f"{pid}: bad zip / CRC failure: {exc}") from exc
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise

        raise ValueError(f"unknown mode {mode!r}")

    def _stage_local_files(
        self, task: ParticipantTask, src_dir: Path
    ) -> tuple[list[EntrySpec], dict[str, Path | None], Path | None, None]:
        pid = task.participant_id
        specs = self._specs_for_task(task)
        staging: Path | None = None
        staged: dict[str, Path | None] = {}
        actual_specs: list[EntrySpec] = []
        try:
            for spec in specs:
                candidates = [src_dir / spec.name, src_dir / f"{pid}_P" / spec.name]
                found = next((c for c in candidates if c.is_file()), None)
                if found is None:
                    raise VerificationError(f"{spec.name}: not found under {src_dir}")
                dest = self._dest_dir(pid) / spec.name
                if found.resolve() == dest.resolve():
                    # Adopt in place: verify hashes in _extract_one; stage
                    # path points at the final destination.
                    spec2 = EntrySpec(name=spec.name, file_size=found.stat().st_size,
                                      crc32=spec.crc32, sha256=spec.sha256)
                    _verify_file_hashes(spec.name, found, spec2)
                    staged[spec.name] = found
                    actual_specs.append(spec2)
                else:
                    if staging is None:
                        staging = Path(tempfile.mkdtemp(
                            prefix=f".stage-{pid}-", dir=self.output_root))
                    _crc, sha, size = _verify_file_hashes(spec.name, found, spec)
                    dest_stage = staging / spec.name
                    shutil.copyfile(found, dest_stage)
                    _verify_file_hashes(spec.name, dest_stage, spec)
                    staged[spec.name] = dest_stage
                    actual_specs.append(EntrySpec(
                        name=spec.name, file_size=size, crc32=spec.crc32, sha256=sha,
                    ))
        except BaseException:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            raise
        return actual_specs, staged, staging, None
