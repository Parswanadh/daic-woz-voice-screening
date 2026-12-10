#!/usr/bin/env python3
"""Bounded parallel DAIC-WOZ extraction CLI (Round-3 W1-A).

Safety defaults (access gate, CONTRACT3):
  * Dry-run by default: without ``--execute`` this prints the plan/ETA
    and performs NO fetch and NO extraction.
  * Remote modes (``range`` / ``fullzip``) with ``--execute`` refuse to
    fetch unless ``--i-have-agreement`` is passed. That flag is for the
    human user who confirmed the USC DAIC data-use agreement; it is
    never set by automation in this repo.
  * ``--mode local`` needs no agreement flag (user-held copy only) and
    auto-discovers one via ``$DAIC_WOZ_PATH`` / bounded home search.

Hard caps: ``--cap-gb`` default 10, must be in (0, 10]; ``--workers``
default 8, must be in [1, 16] (this machine: keep <= 4 in tests).

Examples (from the daic-woz-speech-depression project root)::

    # Plan only (prints ETA from analysis_v2/dataset_sizes.json, A1 sizes):
    python scripts/download_parallel.py --mode range --manifest analysis_v2/dataset_sizes.json

    # Local user copy, plan then execute:
    python scripts/download_parallel.py --mode local --dry-run
    python scripts/download_parallel.py --mode local --execute --workers 4

    # Remote (USER ONLY, after confirming the agreement):
    python scripts/download_parallel.py --mode range --execute --i-have-agreement --workers 8

Exit codes: 0 ok / dry-run, 1 partial errors, 2 refusal (gate/cap/workers/no copy).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.parallel_extract import (  # noqa: E402
    DEFAULT_BASE_URL,
    FullZipFetcher,
    ParallelExtractor,
    ParticipantTask,
    RangeEntryFetcher,
    build_local_tasks,
    discover_local_copy,
    estimate_plan,
    load_tasks_from_manifest,
)

DEFAULT_SIZES = PROJECT_ROOT / "analysis_v2" / "dataset_sizes.json"


def _fmt_bytes(n) -> str:
    if n is None:
        return "unknown"
    return f"{int(n):,} B ({int(n) / 1e9:.3f} GB decimal)"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bounded parallel DAIC-WOZ whitelist extraction "
                    "(_AUDIO.wav + _TRANSCRIPT.csv only). Dry-run by default.")
    p.add_argument("--mode", choices=["range", "fullzip", "local"], default="local",
                   help="range=HTTP-range whitelist entries, fullzip=whole zip "
                        "then whitelist-extract, local=user copy on disk (default local)")
    p.add_argument("--workers", type=int, default=8,
                   help="bounded IO pool size, 1..16 (default 8; use <=4 on loaded machines)")
    p.add_argument("--cap-gb", type=float, default=10.0,
                   help="hard cumulative extracted-bytes cap in decimal GB, (0,10] (default 10)")
    p.add_argument("--manifest", default=None,
                   help="participant manifest: A1 dataset_sizes.json | JSON list | "
                        "JSONL/CSV/TSV manifest (remote modes)")
    p.add_argument("--dataset-sizes", default=None,
                   help="A1 sizes JSON for ETA (default analysis_v2/dataset_sizes.json if present)")
    p.add_argument("--out-root", default="data/raw/DAIC-WOZ",
                   help="output root; layout <pid>_P/<pid>_AUDIO.wav (default data/raw/DAIC-WOZ)")
    p.add_argument("--source-root", default=None,
                   help="local mode: dir of <pid>_P.zip files or extracted tree "
                        "(default: auto-discover, incl. $DAIC_WOZ_PATH)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL,
                   help=f"remote base URL (default {DEFAULT_BASE_URL})")
    p.add_argument("--mbps", type=float, default=100.0,
                   help="assumed sustained bandwidth for ETA only (default 100 Mbps)")
    p.add_argument("--participant-ids", default=None,
                   help="comma-separated participant ids to restrict to, e.g. 300,301")
    p.add_argument("--execute", action="store_true",
                   help="actually extract (default is dry-run plan only)")
    p.add_argument("--dry-run", action="store_true",
                   help="plan only, no fetch/extraction (the default behaviour)")
    p.add_argument("--i-have-agreement", action="store_true",
                   help="USER ONLY: confirm the USC DAIC data-use agreement permits "
                        "this download. Required for remote --execute; automation must not set it.")
    p.add_argument("--delete-wav-after-extract", action="store_true",
                   help="delete each wav after extraction (no downstream callback in "
                        "this CLI; only pass if you really mean it)")
    p.add_argument("--keep-zip", action="store_true",
                   help="fullzip mode: keep the fetched temp zip instead of deleting "
                        "it after extraction (default: delete, streaming)")
    return p


def _parse_ids(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(x) for x in raw.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # --- validation refusals (exit 2, nothing fetched) -------------------
    if args.execute and args.dry_run:
        print("REFUSED: --execute and --dry-run are mutually exclusive", file=sys.stderr)
        return 2
    if not (1 <= int(args.workers) <= 16):
        print(f"REFUSED: --workers must be in [1, 16] (bounded pool), got {args.workers}",
              file=sys.stderr)
        return 2
    if not (0 < float(args.cap_gb) <= 10.0):
        print(f"REFUSED: --cap-gb must be in (0, 10] (hard extraction cap), got {args.cap_gb}",
              file=sys.stderr)
        return 2
    dry_run = args.dry_run or not args.execute
    remote = args.mode in ("range", "fullzip")

    pids = None
    try:
        pids = _parse_ids(args.participant_ids)
    except ValueError:
        print(f"REFUSED: --participant-ids not parseable: {args.participant_ids!r}",
              file=sys.stderr)
        return 2

    # --- build task list ---------------------------------------------------
    tasks: list[ParticipantTask] = []
    source_note = ""
    try:
        if args.mode == "local":
            source_root = Path(args.source_root).expanduser() if args.source_root else None
            if source_root is None:
                found = discover_local_copy()
                if found is None:
                    print("REFUSED: local mode, no DAIC-WOZ copy found. Searched "
                          "$DAIC_WOZ_PATH, ./data/raw, ~/Downloads, ~/Documents, "
                          "~/projects, ~/workspace (bounded, read-only). "
                          "Pass --source-root or set $DAIC_WOZ_PATH.", file=sys.stderr)
                    return 2
                source_root = found
                source_note = f"discovered local copy: {source_root}"
            tasks = build_local_tasks(source_root, pids)
            if not tasks:
                print(f"REFUSED: no <pid>_P.zip files or extracted whitelist files "
                      f"under {source_root}", file=sys.stderr)
                return 2
            source_note = source_note or f"source root: {source_root}"
        else:
            manifest = args.manifest
            if manifest is None:
                sizes = Path(args.dataset_sizes).expanduser() if args.dataset_sizes \
                    else DEFAULT_SIZES
                manifest = str(sizes) if sizes.is_file() else None
            if manifest is None:
                print("REFUSED: remote mode needs --manifest (or A1 "
                      "analysis_v2/dataset_sizes.json next to the project). "
                      "No manifest, no plan.", file=sys.stderr)
                return 2
            tasks = load_tasks_from_manifest(manifest, mode=args.mode,
                                             base_url=args.base_url,
                                             participant_ids=pids)
            if not tasks:
                print(f"REFUSED: manifest {manifest} produced no tasks", file=sys.stderr)
                return 2
            source_note = f"manifest: {manifest}"
    except (FileNotFoundError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2

    plan = estimate_plan(tasks, mode=args.mode, mbps=args.mbps)
    cap_bytes = int(float(args.cap_gb) * 10**9)
    out_root = Path(args.out_root).expanduser()

    # --- plan output -------------------------------------------------------
    print("DAIC-WOZ parallel extraction plan")
    print(f"  mode:            {args.mode}")
    print(f"  {source_note}")
    print(f"  participants:    {plan['n_participants']}")
    print(f"  zip bytes total: {_fmt_bytes(plan['zip_bytes_total'])}  [{plan['zip_bytes_basis']}]")
    print(f"  transfer (est):  {_fmt_bytes(plan['transfer_bytes_estimate'])}  [{plan['transfer_basis']}]")
    print(f"  extracted (est): {_fmt_bytes(plan['extracted_bytes_estimate'])}  [{plan['extracted_basis']}]")
    if plan["eta_hours_at_mbps"] is not None:
        print(f"  ETA @ {args.mbps:g} Mbps: {plan['eta_hours_at_mbps']:.3f} h "
              f"(line-rate ESTIMATE; x1.25 at 80% goodput)")
    print(f"  workers:         {args.workers} (hard max 16)")
    print(f"  extracted cap:   {_fmt_bytes(cap_bytes)} (--cap-gb {args.cap_gb:g})")
    print(f"  output root:     {out_root}")
    print(f"  manifest JSONL:  {out_root / 'extraction_manifest.jsonl'}")
    print(f"  whitelist only:  <pid>_AUDIO.wav, <pid>_TRANSCRIPT.csv")
    if plan["extracted_bytes_estimate"] is not None \
            and plan["extracted_bytes_estimate"] > cap_bytes:
        print("  WARNING: estimated extracted bytes exceed the cap; "
              "the engine will refuse participants past the cap.")

    # --- dry-run / agreement gate ------------------------------------------
    if dry_run:
        print("DRY-RUN: no fetch, no extraction. Pass --execute to run"
              + ("." if remote else " (local mode needs no agreement flag)."))
        if remote:
            print("  remote --execute additionally requires --i-have-agreement "
                  "(USER ONLY, after confirming USC DAIC terms).")
        print("PLAN_JSON " + json.dumps({k: v for k, v in plan.items()
                                          if k != "participant_ids"}))
        return 0

    if remote and not args.i_have_agreement:
        print("REFUSED: remote fetch requires --i-have-agreement. "
              "Confirm the USC DAIC data-use agreement first (user action; "
              "automation must not set this flag). Nothing was fetched.",
              file=sys.stderr)
        return 2

    # --- execute -------------------------------------------------------------
    entry_fetcher = RangeEntryFetcher(args.base_url) if args.mode == "range" else None
    zip_fetcher = FullZipFetcher(args.base_url) if args.mode == "fullzip" else None
    extractor = ParallelExtractor(
        out_root,
        cap_bytes=cap_bytes,
        workers=int(args.workers),
        mode=args.mode,
        entry_fetcher=entry_fetcher,
        zip_fetcher=zip_fetcher,
        allow_remote=bool(args.i_have_agreement) if remote else False,
        delete_wav_after_callback=bool(args.delete_wav_after_extract),
        # Streaming rule: temp zips from fullzip are deleted after each
        # participant unless --keep-zip. Local user zips are never deleted.
        delete_zip_after_callback=(args.mode == "fullzip" and not args.keep_zip),
    )
    try:
        summary = extractor.run(tasks, workers=int(args.workers))
    except PermissionError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    print("SUMMARY_JSON " + json.dumps(summary.to_dict(), sort_keys=True))
    if summary.refused_ids:
        print(f"cap refusals: {summary.refused_ids}", file=sys.stderr)
        return 2 if not summary.done_ids else 1
    if summary.error_ids:
        print(f"errors: {summary.error_ids} (see manifest JSONL)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
