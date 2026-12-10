#!/usr/bin/env python3
"""Build a <=10 GB pen-drive package with SHA256 verification (W1-A).

Package layout (under the chosen output dir)::

    features/  embeddings/  models/  manifests/  metrics/  report/
    PACKAGE_MANIFEST.json     per-file bytes+sha256, per-subdir totals
    SHA256SUMS                "<sha256>  <relpath>" per line (sha256sum -c compatible)

Verification is in-python (``sha256sum -c`` logic: re-hash every listed
file in streaming chunks and compare), so it works with no coreutils.

Rules:
  * total package bytes -- payload + PACKAGE_MANIFEST.json + SHA256SUMS
    itself -- must be ``<= --cap-gb`` (default 10, must be in (0, 10]);
    over-cap refuses before copying anything.
  * Refuses a non-empty output dir unless ``--allow-existing``.
  * Dry-run by default: without ``--execute`` prints the plan only.

Examples::

    python scripts/package_pendrive.py --out-dir /mnt/pendrive/daic-w1
    python scripts/package_pendrive.py --out-dir /mnt/pendrive/daic-w1 --execute
    python scripts/package_pendrive.py --verify-dir /mnt/pendrive/daic-w1

Exit codes: 0 ok, 1 verification/copy failure, 2 refusal (cap/exists/bad args).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

SUBDIRS = ("features", "embeddings", "models", "manifests", "metrics", "report")
SUMS_NAME = "SHA256SUMS"
MANIFEST_NAME = "PACKAGE_MANIFEST.json"
_CHUNK = 1024 * 1024


class PackageCapError(ValueError):
    """Package would exceed the byte cap."""


def sha256_file(path: Path, chunk: int = _CHUNK) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _iter_source_files(source: Path) -> list[tuple[Path, str]]:
    """(absolute path, relative path within its package subdir)."""
    source = Path(source)
    if source.is_file():
        return [(source, source.name)]
    if source.is_dir():
        out = [
            (p, p.relative_to(source).as_posix())
            for p in sorted(source.rglob("*"))
            if p.is_file()
        ]
        return out
    raise FileNotFoundError(f"source not found: {source}")


def plan_package(sources: dict[str, Path]) -> list[dict]:
    """File plan: [{subdir, src, rel (package-relative posix), bytes}]."""
    plan: list[dict] = []
    seen: set[str] = set()
    for subdir in SUBDIRS:
        src = sources.get(subdir)
        if src is None:
            continue
        for abs_path, rel_in_sub in _iter_source_files(Path(src)):
            rel = f"{subdir}/{rel_in_sub}"
            if rel in seen:
                raise ValueError(f"duplicate package path: {rel}")
            seen.add(rel)
            plan.append({
                "subdir": subdir, "src": abs_path, "rel": rel,
                "bytes": abs_path.stat().st_size,
            })
    plan.sort(key=lambda r: r["rel"])
    return plan


def _sums_estimate(plan: list[dict]) -> int:
    # SHA256SUMS: "<64 hex>  <rel>\n" per file. PACKAGE_MANIFEST.json:
    # one {"path","bytes","sha256"} entry (~len(rel)+120 B) per file.
    sums = sum(64 + 2 + len(r["rel"]) + 1 for r in plan)
    manifest = sum(len(r["rel"]) + 120 for r in plan) + 2048
    return sums + manifest


def verify_package(package_dir: Path, sums_name: str = SUMS_NAME) -> dict:
    """In-python ``sha256sum -c``: re-hash every file listed in SHA256SUMS.

    Returns {"ok": bool, "checked": int, "failures": [...], "missing": [...]}.
    """
    package_dir = Path(package_dir)
    sums_path = package_dir / sums_name
    if not sums_path.is_file():
        return {"ok": False, "checked": 0,
                "failures": [f"{sums_name} not found"], "missing": []}
    failures: list[str] = []
    missing: list[str] = []
    checked = 0
    for raw in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            failures.append(f"malformed line: {raw!r}")
            continue
        expected, rel = parts[0].lower(), parts[1].strip().lstrip("*")
        target = package_dir / rel
        if not target.is_file():
            missing.append(rel)
            continue
        checked += 1
        actual = sha256_file(target)
        if actual != expected:
            failures.append(f"{rel}: sha256 mismatch")
    return {"ok": not failures and not missing, "checked": checked,
            "failures": failures, "missing": missing}


def write_sha256sums(package_dir: Path, rel_paths: list[str] | None = None) -> Path:
    package_dir = Path(package_dir)
    if rel_paths is None:
        rel_paths = sorted(
            p.relative_to(package_dir).as_posix()
            for p in package_dir.rglob("*")
            if p.is_file() and p.name != SUMS_NAME
        )
    lines = []
    for rel in sorted(rel_paths):
        lines.append(f"{sha256_file(package_dir / rel)}  {rel}\n")
    sums_path = package_dir / SUMS_NAME
    sums_path.write_text("".join(lines), encoding="utf-8")
    return sums_path


def build_package(
    sources: dict[str, Path],
    out_dir: Path,
    *,
    cap_bytes: int = 10 * 10**9,
    dry_run: bool = False,
    allow_existing: bool = False,
) -> dict:
    """Copy *sources* (subdir -> file/dir) into *out_dir* under the cap.

    Raises PackageCapError (>cap, checked before any copy, including an
    estimate for SHA256SUMS + PACKAGE_MANIFEST.json), FileExistsError
    (non-empty out dir without allow_existing), FileNotFoundError.
    Returns a summary dict; on a real build ``verified`` is the
    post-copy in-python verification result.
    """
    out_dir = Path(out_dir)
    plan = plan_package(sources)
    total = sum(r["bytes"] for r in plan)
    estimate = total + _sums_estimate(plan)
    if estimate > cap_bytes:
        raise PackageCapError(
            f"package would exceed cap: payload {total} B + SHA256SUMS/"
            f"manifest estimate {_sums_estimate(plan)} B > cap {cap_bytes} B"
        )
    per_subdir: dict[str, dict] = {}
    for sub in SUBDIRS:
        rows = [r for r in plan if r["subdir"] == sub]
        if rows or sub in sources:
            per_subdir[sub] = {
                "files": len(rows), "bytes": sum(r["bytes"] for r in rows),
                "source": str(sources[sub]) if sub in sources else None,
            }
    summary = {
        "out_dir": str(out_dir), "dry_run": bool(dry_run),
        "cap_bytes": int(cap_bytes), "payload_bytes": int(total),
        "file_count": len(plan), "per_subdir": per_subdir,
        "files": [r["rel"] for r in plan],
    }
    if dry_run:
        return summary
    if out_dir.exists() and any(out_dir.iterdir()) and not allow_existing:
        raise FileExistsError(
            f"output dir {out_dir} exists and is non-empty "
            f"(pass --allow-existing to merge)"
        )
    for sub in SUBDIRS:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    for row in plan:
        dest = out_dir / row["rel"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(row["src"], dest)
    # Manifest (hashed into SHA256SUMS like every other file, except sums itself).
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cap_bytes": int(cap_bytes),
        "payload_bytes": int(total),
        "per_subdir": per_subdir,
        "files": [
            {"path": r["rel"], "bytes": int(r["bytes"]),
             "sha256": sha256_file(out_dir / r["rel"])}
            for r in plan
        ],
    }
    (out_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_sha256sums(out_dir)
    # Final cap check with real on-disk sizes (manifest+sums now exact).
    on_disk = sum(
        p.stat().st_size for p in out_dir.rglob("*") if p.is_file()
    )
    if on_disk > cap_bytes:
        raise PackageCapError(
            f"package on disk {on_disk} B exceeds cap {cap_bytes} B "
            f"(output left at {out_dir} for inspection)"
        )
    verification = verify_package(out_dir)
    summary.update({
        "total_bytes": int(on_disk), "verified": verification["ok"],
        "verification": verification,
        "sums_path": str(out_dir / SUMS_NAME),
        "manifest_path": str(out_dir / MANIFEST_NAME),
    })
    if not verification["ok"]:
        raise RuntimeError(f"post-copy verification failed: {verification['failures']}")
    return summary


def default_sources(input_root: Path) -> dict[str, Path]:
    """First existing candidate per subdir under *input_root*."""
    root = Path(input_root)
    candidates = {
        "features": [root / "data/processed/features", root / "features"],
        "embeddings": [root / "data/processed/embeddings", root / "embeddings"],
        "models": [root / "models", root / "data/processed/models"],
        "manifests": [root / "data/processed/manifests", root / "manifests",
                      root / "data/raw/meta"],
        "metrics": [root / "data/processed/metrics", root / "metrics"],
        "report": [root / "report", root / "report_v2",
                   root / "data/processed/report"],
    }
    out: dict[str, Path] = {}
    for sub, cands in candidates.items():
        for c in cands:
            if c.exists():
                out[sub] = c
                break
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build a <=10GB pen-drive package "
                    "(features/embeddings/models/manifests/metrics/report) "
                    "with SHA256SUMS. Dry-run by default.")
    p.add_argument("--out-dir", default=None,
                   help="package destination dir (required unless --verify-dir)")
    p.add_argument("--input-root", default=".",
                   help="project/input root scanned for subdirs (default .)")
    for sub in SUBDIRS:
        p.add_argument(f"--{sub}-dir", default=None,
                       help=f"{sub} source dir/file (overrides --input-root discovery)")
    p.add_argument("--cap-gb", type=float, default=10.0,
                   help="hard package cap in decimal GB, (0,10] (default 10)")
    p.add_argument("--execute", action="store_true",
                   help="actually copy (default is dry-run plan only)")
    p.add_argument("--dry-run", action="store_true",
                   help="plan only (the default behaviour)")
    p.add_argument("--allow-existing", action="store_true",
                   help="allow merging into a non-empty output dir")
    p.add_argument("--verify-dir", default=None,
                   help="verify an existing package dir (in-python sha256sum -c) and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not (0 < float(args.cap_gb) <= 10.0):
        print(f"REFUSED: --cap-gb must be in (0, 10], got {args.cap_gb}", file=sys.stderr)
        return 2
    cap_bytes = int(float(args.cap_gb) * 10**9)

    if args.verify_dir:
        result = verify_package(Path(args.verify_dir).expanduser())
        print("VERIFY_JSON " + json.dumps(result, sort_keys=True))
        return 0 if result["ok"] else 1

    if not args.out_dir:
        print("REFUSED: --out-dir is required (or use --verify-dir)", file=sys.stderr)
        return 2
    if args.execute and args.dry_run:
        print("REFUSED: --execute and --dry-run are mutually exclusive", file=sys.stderr)
        return 2
    dry_run = args.dry_run or not args.execute

    sources = default_sources(Path(args.input_root).expanduser())
    for sub in SUBDIRS:
        override = getattr(args, f"{sub}_dir")
        if override:
            sources[sub] = Path(override).expanduser()
    if not sources:
        print("REFUSED: no package subdirs found under "
              f"{args.input_root} (features/embeddings/models/manifests/metrics/report); "
              "pass e.g. --features-dir", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir).expanduser()
    try:
        summary = build_package(
            sources, out_dir, cap_bytes=cap_bytes, dry_run=dry_run,
            allow_existing=bool(args.allow_existing),
        )
    except PackageCapError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("pen-drive package plan:")
    for sub in SUBDIRS:
        info = summary["per_subdir"].get(sub)
        if info:
            print(f"  {sub:<11} {info['files']:>4} files  {info['bytes']:>12,} B  <- {info['source']}")
    print(f"  payload: {summary['payload_bytes']:,} B in {summary['file_count']} files; "
          f"cap {cap_bytes:,} B")
    if dry_run:
        print("DRY-RUN: nothing copied. Pass --execute to build.")
    else:
        print(f"built: {out_dir}  total {summary.get('total_bytes')} B  "
              f"verified={summary.get('verified')}")
        print(f"  sums:     {summary.get('sums_path')}")
        print(f"  manifest: {summary.get('manifest_path')}")
    print("SUMMARY_JSON " + json.dumps(
        {k: v for k, v in summary.items() if k != "files"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
