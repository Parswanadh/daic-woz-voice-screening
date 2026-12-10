# Round-3 Contract — Heavy Parallelism, Expert-Trainer Orchestration (orchestrator-owned)

**Machine reality (measured at launch):** 22 cores · 15 GB RAM, available only ~1.5 GB (desktop+Chrome+VS Code loaded) · 127 GB disk free · RTX 4070 Laptop 8 GB (903 MiB used).
**Swarm discipline (machine-resource-guard skill — hard rule):** agents run in WAVES of ≤4 concurrent. Inside each agent: ≤2 concurrent local subprocesses, worker pools ≤4 in tests, check `free` before any heavier run; if available <2 GB, do py_compile/static checks and defer execution results to orchestrator sequential verification. NEVER unbounded pools, NEVER torch.load without map_location/low_cpu, ONE GPU process at a time (`CUDA_VISIBLE_DEVICES=0`).
**Real-data gate (unchanged):** NO participant-audio download this round. Pipeline must be real-data-ready + auto-discover a user-held local copy (`$DAIC_WOZ_PATH`, deeper bounded search). All training this round = SYNTHETIC labelled runs only. User must confirm USC agreement (or supply local path) to unleash real extraction/training.

## Expert-trainer principles (apply everywhere)
1. Participant is group key; official 107/35/47; test unlabelled and LOCKED; recompute PHQ≥10; no Ellie, no gender feature, no segment-random splits.
2. Frozen SSL probe before any fine-tune; fine-tune only if probe beats classical on dev (identical splits).
3. ≥5-seed ensembles, per-budget-tier (1×5s/1×10s/3×10s/10×10s/full) calibration + uncertain bands; threshold from train-CV/dev-OOF, never 0.5-by-default, never test.
4. Pinned NumPy-fallback feature backend (librosa install = drift + pyin risk). One backend per extract→train→serve chain.
5. Idempotent append-only JSONL checkpoints (job-resume): keys `(participant_id)` extraction, `(participant_id,window_id)` features/embeddings, `(config,seed)` training cells. Resume skips done keys; never rewrite outputs.
6. Extraction hard cap ≤10 GB: whitelist `_AUDIO.wav`+`_TRANSCRIPT.csv` only; wavs transient (deleted after features/embeddings); persistent = features/embeddings/models/manifests. Final package → pen drive + SHA256 verify.

## Parallelism design (where the speed actually is)
- **Download/extract:** per-participant tasks in a bounded pool (default 8 workers, I/O-light); each: range-fetch whitelist entries → CRC32/SHA256 verify → record manifest JSONL (flush) → featurize → delete wav+zip. Network-bound stages parallelise; CPU featurize via process pool (8×~150 MB measured target).
- **Windows/features:** participant-sharded process pool; deterministic feature order = `FEATURE_NAMES` (119).
- **Embeddings:** SINGLE GPU process (8 GB VRAM), B=16 fp16 batches (A4: 136 win/s arch); CPU workers prepare wavs ahead (prefetch queue depth 2).
- **Training:** seed-ensemble cells `(model,seed)` in parallel CPU processes (LR tiny: 0.59s per 5×3 CV A4); budget-curve draws parallelised by participant-bootstrap resample; GPU fine-tune (S2, gated) is single-process only.
- **Evaluation:** metrics per fold/seed parallel; aggregation sequential.
- **Serving:** warm single process; windows streamed (hop=window) — no per-call reloads (Wave-2 fix).

## Ownership (edit ONLY your paths)
Wave 1 (now, 4 agents):
- W1-A Parallel extraction+pendrive: `src/data/parallel_extract.py`, `scripts/download_parallel.py`, `scripts/package_pendrive.py`, `tests/test_parallel_extract.py`
- W1-B Parallel windows/features/embeddings: `src/features/parallel_windows.py`, `scripts/extract_parallel.py`, `tests/test_parallel_windows.py`
- W1-C Parallel training (expert trainer): `src/models/parallel_training.py`, `scripts/train_parallel.py`, `tests/test_parallel_training.py`
- W1-D Orchestration plan + resource guard util: `analysis_v3/parallel_plan.md`, `analysis_v3/resource_budget.json`, `scripts/check_resources.py`, `tests/test_resource_guard.py`
Wave 2 (after Wave 1): UI (Streamlit green/grey), serving hygiene, e2e testing, HTML parallel section — orchestrator dispatches with Wave-1 interfaces.

## UI palette (Wave 2, locked now)
Light green+grey: paper `#F3F5F1`, surface `#FFFFFF`, ink `#1C2420`, muted `#5F6B66`, primary green `#1E7A46`, deep green `#14532D`, sage `#9DB8A6`, line `#D8DED9`. No dark theme.
