#!/usr/bin/env python3
"""Parallel windows -> features -> embeddings extractor (W1-B, Round 3).

Stages:
  1. windows    participant-only 10 s stride-5 + seeded random 5 s subcrops
  2. features   participant-sharded ProcessPool (bounded; default 8
                workers prod, pass 2 in tests), pinned numpy backend
  3. embeddings OPTIONAL single GPU process (subprocess, CUDA_VISIBLE_
                DEVICES=0, fp16, B=16).  ``--embeddings timing-only`` uses
                random-weight/stub timing ONLY (outputs meaningless,
                labelled in every meta JSON; never downloads).
                ``--embeddings pretrained`` loads local_files_only=True.

Usage (synthetic smoke; default artifacts under outputs/parallel_windows/):
    python scripts/extract_parallel.py --synthetic 6 --workers 2 \
        --out-dir outputs/parallel_windows --embeddings timing-only
Real extracted layout (post USC-agreement, W1-A output):
    python scripts/extract_parallel.py --input-dir <extracted-root> \
        --out-dir <out> --workers 8 --embeddings timing-only

Progress is appended to ``logs/extract_parallel.log`` in the repo (pass
``--log-dir`` to redirect); artifact dirs may live under /tmp for smoke
runs.  Resume is default (existing JSONL keys skipped); see
``src/features/parallel_windows.py`` for the W1-C consuming interface.

Internal: ``--embedding-worker --embedding-spec S --embedding-result R``
runs the single embedding process (spawned by this CLI, not by hand).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.parallel_windows import (  # noqa: E402
    BackendDriftError,
    DEFAULT_SEED,
    DEFAULT_WORKERS_PROD,
    EMBEDDING_BATCH,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_ID,
    ESTIMATED_GPU_WIN_PER_SEC_FP16,
    amdahl_estimate,
    assert_pinned_backend,
    build_all_windows,
    discover_sources,
    embedding_worker_main,
    extract_features_parallel,
    make_synthetic_sources,
    window_config,
    write_windows_jsonl,
)

LOG = logging.getLogger("extract_parallel")


def _setup_logging(log_dir: Path) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "extract_parallel.log"
    LOG.setLevel(logging.INFO)
    LOG.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)
    LOG.addHandler(fh)
    LOG.addHandler(sh)
    LOG.propagate = False
    return log_path


def _run_embedding_subprocess(out_dir: Path, sources, windows_by_pid,
                              args) -> dict:
    """ONE embedding process: this script re-invoked as --embedding-worker."""
    spec = {
        "out_dir": str(out_dir),
        "sources": [s.to_dict() for s in sources],
        "windows_by_pid": {str(pid): [w.to_dict() for w in ws]
                           for pid, ws in windows_by_pid.items()},
        "mode": args.embeddings, "dim": args.embedding_dim,
        "batch_size": args.embedding_batch, "model_id": args.model_id,
        "seed": args.seed, "resume": not args.no_resume,
    }
    spec_path = out_dir / "embedding_spec.json"
    result_path = out_dir / "embedding_result.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"  # single GPU process by contract
    LOG.info("embeddings stage: spawning single process (mode=%s batch=%d CUDA_VISIBLE_DEVICES=0)",
             args.embeddings, args.embedding_batch)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--embedding-worker",
         "--embedding-spec", str(spec_path), "--embedding-result", str(result_path)],
        cwd=str(PROJECT_ROOT), env=env)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"embedding worker failed (exit {proc.returncode}); see log/spec "
            f"{spec_path}. Timing-only mode never downloads weights.")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["subprocess_wall_sec"] = wall
    LOG.info("embeddings done: mode_actual=%s windows=%d compute=%.3fs wall=%.3fs",
             result.get("mode_actual"), result.get("n_windows", 0),
             result.get("compute_sec", 0.0), wall)
    return result


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Internal single-process embedding worker (spawned by the main CLI).
    if "--embedding-worker" in argv:
        p = argparse.ArgumentParser()
        p.add_argument("--embedding-worker", action="store_true")
        p.add_argument("--embedding-spec", required=True)
        p.add_argument("--embedding-result", required=True)
        a = p.parse_args(argv)
        embedding_worker_main(a.embedding_spec, a.embedding_result)
        return 0

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", type=int, metavar="N",
                       help="create N synthetic participants (9001..) under --out-dir/../synthetic_in or <input staged dir>")
    group.add_argument("--input-dir", help="extracted-layout root (see discover_sources)")
    parser.add_argument("--out-dir", default="outputs/parallel_windows",
                        help="features/embeddings output dir (default outputs/parallel_windows)")
    parser.add_argument("--synthetic-dir", default=None,
                        help="where --synthetic wavs are staged (default <out-dir>/../synthetic_in)")
    parser.add_argument("--duration-sec", type=float, default=16.0,
                        help="synthetic wav duration (default 16)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS_PROD,
                        help=f"feature ProcessPool workers 1..8 (default {DEFAULT_WORKERS_PROD} prod; tests use 2)")
    parser.add_argument("--chunksize", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--stride-sec", type=float, default=5.0)
    parser.add_argument("--subcrop-sec", type=float, default=5.0)
    parser.add_argument("--subcrops-per-window", type=int, default=1)
    parser.add_argument("--allow-librosa", action="store_true",
                        help="deliberately use the librosa backend (re-extract warning; fresh out-dir required)")
    parser.add_argument("--allow-unproven-windows", action="store_true",
                        help="DIAGNOSTICS ONLY: emit whole-file windows for transcript-less sources flagged participant_only_proven=False (excluded from training tables)")
    parser.add_argument("--bench-sequential", action="store_true",
                        help="also extract with workers=1 into <out-dir>_seqbench (fresh dir required) for a MEASURED sequential baseline")
    parser.add_argument("--force-reextract", action="store_true",
                        help="discard an existing checkpoint whose backend differs (explicit only)")
    parser.add_argument("--no-resume", action="store_true",
                        help="deprecated/no-op for features (append-only checkpoint always resumes; embedding cache may recompute)")
    parser.add_argument("--limit-participants", type=int, default=None)
    parser.add_argument("--embeddings", choices=["none", "timing-only", "pretrained"],
                        default="none",
                        help="none | timing-only (random-weight/stub, outputs meaningless) | pretrained (local cache only)")
    parser.add_argument("--embedding-batch", type=int, default=EMBEDDING_BATCH)
    parser.add_argument("--embedding-dim", type=int, default=EMBEDDING_DIM)
    parser.add_argument("--model-id", default=EMBEDDING_MODEL_ID)
    parser.add_argument("--log-dir", default=str(PROJECT_ROOT / "logs"),
                        help="progress log dir inside the repo (default <repo>/logs)")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = _setup_logging(Path(args.log_dir))
    t_all = time.perf_counter()
    LOG.info("start synthetic=%s input_dir=%s out_dir=%s workers=%d embeddings=%s log=%s",
             args.synthetic, args.input_dir, out_dir, args.workers,
             args.embeddings, log_path)
    try:
        # Backend pin FIRST: before any output file (windows.jsonl incl.)
        # is written, so a drift refusal never leaves stale artifacts.
        backend = assert_pinned_backend(args.allow_librosa)
        LOG.info("feature backend=%s (pinned=numpy; librosa refused unless --allow-librosa)", backend)
        identity = window_config(
            seed=args.seed, backend=backend, window_sec=args.window_sec,
            stride_sec=args.stride_sec, subcrop_sec=args.subcrop_sec,
            subcrops_per_window=args.subcrops_per_window)

        # Stage 0: sources. Synthetic fixture generation is timed
        # SEPARATELY from discovery IO (it must not contaminate Amdahl).
        synthetic = args.synthetic is not None
        synthetic_gen_sec, io_discover_sec = 0.0, 0.0
        t0 = time.perf_counter()
        if synthetic:
            stage_dir = Path(args.synthetic_dir) if args.synthetic_dir \
                else out_dir.parent / "synthetic_in"
            sources = make_synthetic_sources(
                args.synthetic, stage_dir, duration_sec=args.duration_sec,
                seed=args.seed)
            synthetic_gen_sec = time.perf_counter() - t0
        else:
            sources = discover_sources(args.input_dir)
            io_discover_sec = time.perf_counter() - t0
        if args.limit_participants:
            sources = sources[:args.limit_participants]
        LOG.info("sources: %d participants (synthetic_gen=%.3fs discover_io=%.3fs)",
                 len(sources), synthetic_gen_sec, io_discover_sec)
        if not sources:
            parser.error("no participant wavs found")

        # Stage 1: windows (serial, deterministic; refusals recorded)
        t0 = time.perf_counter()
        window_refusals: list[dict] = []
        windows_by_pid = build_all_windows(
            sources, seed=args.seed,
            allow_unproven=args.allow_unproven_windows,
            refusals=window_refusals, window_sec=args.window_sec,
            stride_sec=args.stride_sec, subcrop_sec=args.subcrop_sec,
            subcrops_per_window=args.subcrops_per_window)
        windows_sec = time.perf_counter() - t0
        n_windows = sum(len(v) for v in windows_by_pid.values())
        write_windows_jsonl(windows_by_pid, out_dir / "windows.jsonl",
                            config=identity, force=args.force_reextract)
        LOG.info("windows: %d windows for %d participants (%.3fs serial, %d refusals)",
                 n_windows, len(windows_by_pid), windows_sec, len(window_refusals))

        # Stage 2: features (parallel CPU pool)
        geometry = {"window_sec": args.window_sec, "stride_sec": args.stride_sec,
                    "subcrop_sec": args.subcrop_sec,
                    "subcrops_per_window": args.subcrops_per_window}
        feat = extract_features_parallel(
            sources, out_dir, windows_by_pid=windows_by_pid,
            workers=args.workers, chunksize=args.chunksize, seed=args.seed,
            allow_librosa=args.allow_librosa,
            allow_unproven_windows=args.allow_unproven_windows,
            resume=not args.no_resume, window_kw=geometry,
            force_reextract=args.force_reextract,
            progress=lambda m: LOG.info(m))
        LOG.info("features: written=%d skipped=%d backend=%s wall=%.3fs "
                 "worker_io=%.3fs worker_cpu=%.3fs",
                 feat["n_written"], feat["n_skipped_existing"], feat["backend"],
                 feat["extract_wall_sec"], feat["worker_io_sec_sum"],
                 feat["worker_compute_sec_sum"])

        # Optional MEASURED sequential baseline (features stage only).
        bench = None
        if args.bench_sequential:
            bench_out = out_dir.parent / (out_dir.name + "_seqbench")
            if (bench_out / "features.jsonl").is_file():
                raise RuntimeError(
                    f"sequential bench dir {bench_out} already has features; "
                    "remove it or choose a fresh --out-dir (bench must be fresh)")
            bench = extract_features_parallel(
                sources, bench_out, windows_by_pid=windows_by_pid,
                workers=1, chunksize=args.chunksize, seed=args.seed,
                allow_librosa=args.allow_librosa,
                allow_unproven_windows=args.allow_unproven_windows,
                window_kw=geometry)
            LOG.info("bench-sequential: wall=%.3fs written=%d (measured baseline)",
                     bench["extract_wall_sec"], bench["n_written"])

        # Stage 3: embeddings (single GPU process, optional)
        emb_result, gpu_sec, gpu_estimate = None, 0.0, None
        if args.embeddings != "none":
            emb_result = _run_embedding_subprocess(
                out_dir, sources, windows_by_pid, args)
            if emb_result.get("mode_actual") == "pretrained-cached" or \
                    (args.embeddings == "timing-only"
                     and emb_result.get("mode_actual") == "random-weight-timing"):
                gpu_sec = float(emb_result.get("compute_sec", 0.0))
            else:  # stub: its wall time is NOT GPU time; use A3/A4 estimate
                gpu_estimate = n_windows / ESTIMATED_GPU_WIN_PER_SEC_FP16
                gpu_sec = gpu_estimate
                LOG.info("embeddings stub mode: GPU stage ESTIMATE %.3fs "
                         "(%d windows / %.0f win/s fp16 B=%d, A3/A4); stub "
                         "compute %.3fs is not GPU timing",
                         gpu_estimate, n_windows,
                         ESTIMATED_GPU_WIN_PER_SEC_FP16, args.embedding_batch,
                         float(emb_result.get("compute_sec", 0.0)))

        # Amdahl report: serial = discovery-IO+windows (synthetic fixture
        # generation EXCLUDED -- it is not part of the real pipeline);
        # IO/CPU from workers; GPU single-process counts fully serial.
        if bench is not None and bench["n_written"] > 0 and feat["n_written"] > 0:
            speedup_basis = (
                f"MEASURED --bench-sequential baseline available: features "
                f"stage workers=1 {bench['extract_wall_sec']:.3f}s vs "
                f"workers={args.workers} {feat['extract_wall_sec']:.3f}s this "
                "run (measured_feature_stage_speedup); speedup_est itself "
                "remains the ASSUMED-efficiency Amdahl model")
        elif bench is not None:
            speedup_basis = ("ASSUMED efficiency=0.85 (bench/resume run "
                             "wrote no rows, so no measured baseline)")
        else:
            speedup_basis = None  # amdahl_estimate labels it ASSUMED
        # gpu estimate semantics: None = not run, True = A3/A4 estimate
        # (stub), False = measured worker compute.
        if emb_result is None:
            gpu_is_estimate, gpu_basis = None, "not_run (embeddings=none)"
        elif gpu_estimate is not None:
            gpu_is_estimate, gpu_basis = True, "A3/A4 ESTIMATE at 136 win/s fp16 B=16"
        else:
            gpu_is_estimate, gpu_basis = False, "MEASURED embedding worker compute_sec"
        report = amdahl_estimate(
            serial_sec=io_discover_sec + windows_sec,
            io_sec=feat["worker_io_sec_sum"],
            cpu_compute_sec=feat["worker_compute_sec_sum"],
            gpu_sec=gpu_sec, workers=args.workers,
            n_participants=len(windows_by_pid), speedup_basis=speedup_basis)
        report.update({
            "schema": "extract_parallel_walltime_v1",
            "measured_wall_sec_total": time.perf_counter() - t_all,
            "windows_sec": windows_sec, "discover_io_sec": io_discover_sec,
            "synthetic_generation_sec": synthetic_gen_sec,
            "synthetic_generation_in_amdahl_serial": False,
            "feature_extract_wall_sec": feat["extract_wall_sec"],
            "sequential_bench_wall_sec": (bench or {}).get("extract_wall_sec"),
            "measured_feature_stage_speedup": (
                round(bench["extract_wall_sec"] / feat["extract_wall_sec"], 3)
                if bench is not None and feat["n_written"] > 0
                and bench["n_written"] > 0 and feat["extract_wall_sec"] > 0
                else None),
            "speedup_est_basis": "ASSUMED parallel_efficiency=0.85 Amdahl model "
                                 "(not the measured bench ratio; see "
                                 "measured_feature_stage_speedup)",
            "speedup_scope": (f"this run only: {len(sources)} participants, "
                              f"{n_windows} windows, workers={args.workers} "
                              f"(synthetic={synthetic}); not a general claim"),
            "features_written": feat["n_written"],
            "features_skipped_existing": feat["n_skipped_existing"],
            "embeddings_mode": args.embeddings,
            "embeddings_actual": (emb_result or {}).get("mode_actual"),
            "gpu_sec_is_estimate": gpu_is_estimate,
            "gpu_basis": gpu_basis,
            "gpu_estimate_win_per_sec": ESTIMATED_GPU_WIN_PER_SEC_FP16
            if gpu_estimate is not None else None,
            "n_windows": n_windows,
            "note": "seq/parallel are ESTIMATES from measured stage sums "
                    "(worker CPU/IO sums are the sequential work); "
                    "efficiency=0.85 is ASSUMED unless speedup_basis says "
                    "MEASURED via --bench-sequential.",
        })
        (out_dir / "walltime_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")

        manifest = {
            "schema": "extract_parallel_run_v1", "synthetic": synthetic,
            "backend": feat["backend"], "workers": args.workers,
            "chunksize": args.chunksize, "seed": args.seed,
            "n_participants": len(sources), "n_windows": n_windows,
            "features_written": feat["n_written"],
            "features_skipped_existing": feat["n_skipped_existing"],
            "embeddings": args.embeddings,
            "embeddings_actual": (emb_result or {}).get("mode_actual"),
            "config": identity, "config_fingerprint": feat.get("config_fingerprint"),
            "refusals": window_refusals + feat.get("refusals", []),
            "allow_unproven_windows": args.allow_unproven_windows,
            "log_file": str(log_path),
            "interface_for_w1c": {
                "features_csv": "features.csv: METADATA_COLS incl synthetic+participant_only_proven + FEATURE_NAMES(119), key (participant_id,window_id,start_sec); pool submission order -- sort before use",
                "features_jsonl": "features.jsonl: {key,*METADATA_COLS,features:{119}} (resume truth)",
                "windows_jsonl": "windows.jsonl: WindowSpec dicts incl. pieces (provenance)",
                "embeddings": "embeddings/<pid>.npy float16 (n_windows,dim) + <pid>.meta.json window_ids/starts aligned row-for-row",
                "group_key": "participant_id (never split a participant's windows across folds)",
            },
        }
        (out_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        LOG.info("done total_wall=%.3fs seq_est=%.3fs parallel_est=%.3fs speedup_est=%.2fx",
                 report["measured_wall_sec_total"], report["seq_est_sec"],
                 report["parallel_est_sec"], report["speedup_est"])
        print(json.dumps({"manifest": manifest, "walltime": report}, indent=2))
        return 0
    except BackendDriftError as e:
        LOG.error("backend drift refused: %s", e)
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
