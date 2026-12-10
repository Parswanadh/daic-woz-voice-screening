# DAIC-WOZ Short-Clip End-to-End Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and serve a DAIC-WOZ PHQ-8≥10 screener that accepts 5–10 s of participant voice, maximises participant-level accuracy per pooled second, and answers warm in <1 s — ending at https://dcapswoz.ict.usc.edu/wwwdaicwoz/

**Architecture:** Confirm USC access → fetch only audio-relevant zip entries for train+dev (HTTP Range, CRC-verified; streaming full-zip fallback) → participant-only 10 s windows (stride 5 s, random 5 s subcrops) → pinned numpy-fallback 119 features + frozen mid-layer SSL embeddings (GPU fp16) → ≥5-seed logistic ensemble with per-budget calibration and mean-logit pooling → tiered predictor (contract JSON).

**Tech Stack:** Python (conda py3.13 sklearn env for classical; /usr/bin/python3 torch 2.7.1+cu118 for SSL), existing `src/data/loader.py`, `src/features/audio_features.py`, `src/models/{classical,deep_audio,text_sentiment}.py`, `src/evaluation/predictor.py`, Streamlit app. Hardware: RTX 4070 Laptop 8 GB, 127 GB disk free (measured).

**Spec:** `analysis_v2/CONTRACT2.md`; evidence: `analysis_v2/data_source.md` (A1), `short_clip_accuracy.md` (A2), `latency_benchmark.md` (A3), `training_eta.md` (A4); Round-1: `research/github_survey.md`, `research/RECOMMENDATION.md`. Human-readable report: `report_v2/index.html` (localhost).

## Global Constraints

- Participant is the group key everywhere; official splits 107 train / 35 dev / 47 test; **no segment-random splits, no Ellie features, no gender feature**.
- Recompute `y = (PHQ8 ≥ 10)` from score (ID 409 fix); official test split is unlabelled — **never train/select on test**; server `full_test_split.csv` (labelled, same 47 IDs) stays locked in `data/raw/meta/`, outside the loader root.
- **Access gating:** confirm USC DAIC agreement scope (incl. range/audio-entry extraction) before any participant-audio download. No circumvention/redistribution.
- Pin the **numpy-fallback** feature backend for extract+train+serve; do not install librosa mid-project (pyin switch: 10–100× slower, different values — A4 R3).
- Streaming disk discipline: per participant download → extract audio entries → verify (size + CRC32/SHA256) → delete zip. Peak ≈11.9 GiB; naïve keep-zips needs ~150 GiB > 127 GB free.
- **Extraction hard cap ≤10 GB:** whitelist only `_AUDIO.wav` + `_TRANSCRIPT.csv` (skip COVAREP/FORMANT/HOG in v1); wavs are transient (deleted after featurizing/embedding — persistent package is features + fp16 embeddings + joblib models, MBs). Final step copies that ≤10 GB package to a pen drive and verifies SHA256.
- Every metric labelled MEASURED vs ESTIMATE; synthetic numbers never presented as DAIC results. Expected participant AUC: 1×5 s 0.50–0.60, 1×10 s 0.53–0.63, 3×10 s 0.56–0.66, 10×10 s 0.58–0.69, full 0.55–0.68 (fetched anchor 0.578).

## Review Focus

- `full_test_split.csv` silently picked by loader glob → test leakage into training/selection. Pinned by Task 1 filenames + locked meta/ location; test in Task 1.
- Range-extracted audio entry corrupted/mismatched (n=1 fraction, CRC unverified) → silent bad training data. Pinned by Task 2 one-file full-vs-range CRC gate.
- Librosa present in serve env but not train env (or vice versa) → feature drift, garbage probabilities. Pinned by backend pin + Task 4 backend assertion.
- Single 5 s clip forced to a hard label → false confidence (F1=0 collapses in literature). Pinned by per-tier uncertain bands + Task 5 budget-curve eval.
- Predictor resolver reloads model per call / runs discarded heuristic → 85–174 ms served latency and stale-cache surprises. Pinned by Task 6 hygiene fix + latency re-benchmark.

---

### Task 1: Access, filename pinning, dataset manifest

**Files:**
- Create: `scripts/fetch_daic_smallfiles.py`, `data/raw/meta/download_manifest.tsv`
- Modify: none in `src/data/loader.py` (pin via filenames it already prefers)
- Test: `tests/test_data_features.py` (add pinned-layout case)

**Interfaces:**
- Consumes: A1 `analysis_v2/dataset_sizes.json` (`participant_zip_bytes_exact_head`, split ID lists)
- Produces: `data/raw/DAIC-WOZ/{train_split.csv,dev_split.csv,test_split.csv}` + `data/raw/meta/full_test_split.csv` (locked), manifest with per-ID expected bytes

- [ ] **Step 1: Write test** — synthetic layout with pinned names + labelled `full_test_split.csv` in `meta/`; assert loader returns test `phq8_*=None` and no train/dev/test overlap.
- [ ] **Step 2: Run test** — `pytest tests/test_data_features.py -v` → FAIL (unpinned pick) then PASS after pinning.
- [ ] **Step 3: Implement** fetcher: HEAD-verify small files (≤6.3 MB total), rename splits to pinned names, write manifest from A1 JSON. Record agreement-scope confirmation (date/text) in manifest header — **stop if not granted**.
- [ ] **Step 4: Run tests** — full `tests/test_data_features.py` PASS.
- [ ] **Step 5: Commit** — `feat(data): pinned DAIC-WOZ split layout + locked test labels`

**ETA:** minutes once access granted (issuer wait unknown — critical path).

### Task 2: Range-audio extractor with one-file CRC gate (fallback: streaming full-zip)

**Files:**
- Create: `src/data/range_extract.py`, `scripts/download_traindev.py`
- Test: `tests/test_range_extract.py`

**Interfaces:**
- Consumes: manifest (Task 1), server `206 Range` support (A1 MEASURED)
- Produces: `data/raw/DAIC-WOZ/{id}/{id}_AUDIO.wav|_TRANSCRIPT.csv|_COVAREP.csv|_FORMANT.csv`, per-file CRC32+SHA256 in manifest; `download_participant(pid, mode="range"|"full")`

- [ ] **Step 1: Write test** — build a local multi-entry zip fixture; range-extract one entry via local HTTP range server (or file-seek equivalent); assert bytes + CRC match.
- [ ] **Step 2: Run test** — FAIL (module missing) → PASS after implement.
- [ ] **Step 3: Implement** CD-tail parse → entry ranges → inflate → CRC verify; full-zip mode = download → extract audio entries only → verify → delete zip (resume via manifest).
- [ ] **Step 4: One-file gate** — participant 300 both modes; compare SHA256 of extracted entries. Mismatch → fall back to full-zip mode permanently.
- [ ] **Step 5: Commit** — `feat(data): range-audio extractor with CRC gate + streaming fallback`

**ETA:** Prototype-40 transfer ≈1.65 GB ESTIMATE (~2.2 min @100 Mbps) vs 19.70 GB full-zip (~26 min @100); train+dev ≈5.66 GB (~7.5 min) vs 67.58 GB (1.50 h). CD census step converts n=1 fraction to per-file MEASURED.

### Task 3: Participant-only window dataset (10 s stride 5 + 5 s subcrops)

**Files:**
- Create: `scripts/build_windows.py`
- Modify: none (uses `loader.participant_segments`, `audio_features.extract_features`)
- Test: `tests/test_data_features.py` (window provenance)

**Interfaces:**
- Consumes: Task 2 extraction layout; backend pin = numpy fallback (assert `LIBROSA_AVAILABLE is False` or record backend in output metadata)
- Produces: `data/processed/windows.parquet|csv` — one row per window: `participant_id, split, start, stop, y_binary(recomputed), phq8, window_sec`; feature matrix aligned to `FEATURE_NAMES` (119)

- [ ] **Step 1: Write test** — Ellie segments excluded; no participant spans splits; window ≤10 s; bad-flagged IDs (318/321/341/362…) present with `quality_flag`, not dropped silently.
- [ ] **Step 2: Run test** → FAIL → implement → PASS.
- [ ] **Step 3: Implement** slicing per A2 §5 (participant-balanced weights; per-epoch resampling hooks for Task 5).
- [ ] **Step 4: Run** on prototype-40 first (pipeline validation only — **no accuracy claim**, 13 positives), then train+dev.
- [ ] **Step 5: Commit** — `feat(data): participant-only 10s/5s window dataset`

**ETA:** features RTF 0.0149 MEASURED (A4) → ~17.8 h speech ESTIMATE ≈16 min sequential; 8-worker parallel → minutes.

### Task 4: Frozen SSL embeddings (fp16 GPU) + cache

**Files:**
- Create: `scripts/extract_embeddings.py`
- Modify: `src/models/deep_audio.py` only if `FrozenEmbeddingExtractor` needs fp16/cache hooks (keep CONTRACT `predict_audio`)
- Test: `tests/test_deep.py` (add embedding cache shape/dtype case)

**Interfaces:**
- Consumes: Task 3 windows; model id from `deep_audio` (default `facebook/wav2vec2-base`, blocks 8+10)
- Produces: `data/processed/embeddings/{pid}.npy` (fp16, per participant-window mean-pooled) + `embedding_meta.json` (model id, blocks, backend, window spec)

- [ ] **Step 1: Write test** — stub extractor → cached array shape `(n_windows, 768)` fp16; real extractor import-guarded.
- [ ] **Step 2: Run test** → FAIL → PASS.
- [ ] **Step 3: Implement** batched extraction B=16 GPU fp16 (~136 win/s arch MEASURED A4; A3 single-window fp16 4.5 ms/5 s, 9.8 ms/10 s MEASURED-random-weight).
- [ ] **Step 4: Download weights deliberately** (~360 MB, one-time) — never at import; record revision in meta.
- [ ] **Step 5: Commit** — `feat(ssl): frozen embedding extraction + fp16 cache`

**ETA:** ~6,390 windows → ≈1–3 min GPU compute + overhead (ESTIMATE); dominates nothing.

### Task 5: Heads, ensemble, per-budget calibration, dev budget-curve gate

**Files:**
- Modify: `scripts/train_classical.py`, `scripts/train_deep.py` (add `--windows`, `--embeddings`, `--seeds 5` modes if missing)
- Create: `scripts/eval_budget_curve.py`
- Test: `tests/test_classical.py`, `tests/test_deep.py` (add budget-curve smoke)

**Interfaces:**
- Consumes: Task 3 features + Task 4 embeddings; CONTRACT `predict_audio` dict
- Produces: `models/classical_real.joblib`, `models/ssl_head.joblib`, `src/models/metrics_real.json` (per-budget AUC/F1/BAc, CIs, per-gender slices, R² vs mean baseline), adoption decision record

- [ ] **Step 1: Write test** — grouped CV no-leakage + budget-curve function returns rows for 1×5/1×10/3×10/10×10/full on toy data.
- [ ] **Step 2: Run test** → FAIL → PASS.
- [ ] **Step 3: Implement** training: classical Tier-1 first; SSL probe second; ≥5 seeds; calibrators per budget tier on dev-OOF; uncertain bands 1×5 s [0.28,0.72], 1×10 s [0.32,0.68], pooled [0.35,0.65]; threshold from train-CV.
- [ ] **Step 4: Evaluate** dev budget curve (≥20 window draws × ≥5 seeds, participant-bootstrap CIs). **Gate:** SSL ships only if it beats classical on dev under identical splits; S2 fine-tune (1–3.5 h compute ESTIMATE) only if S1 passes that gate.
- [ ] **Step 5: Commit** — `feat(models): real-data heads + dev budget-curve evaluation`

**ETA:** heads+CV <1 min MEASURED-scale (A4: LR 5×3 CV = 0.59 s); evaluation draws dominate — budget 15–60 min ESTIMATE.

### Task 6: Predictor hygiene + served-path verification

**Files:**
- Modify: `src/evaluation/predictor.py` (stop `model_path=` reloads; skip double heuristic probe; explicit `trained` flag instead of name-matching — A5 risk note)
- Test: `tests/test_app_smoke.py` (add call-count + latency-budget cases)

**Interfaces:**
- Consumes: Task 5 artifacts; CONTRACT `predict_audio(wav) -> dict`
- Produces: warm served latency ≤~150 ms per 5–10 s clip MEASURED on real clips; Streamlit + `scripts/predict.py` unchanged interface

- [ ] **Step 1: Write test** — predictor loads classical joblib once across 3 calls (mocker count==1); contract keys/types/ranges on synthetic wav.
- [ ] **Step 2: Run test** → FAIL (3/3 reloads, A3 MEASURED) → fix → PASS.
- [ ] **Step 3: Implement** hygiene (A3: 0.5–1 d ESTIMATE effort, ~2.5× gain) + optional shared-STFT/thread pinning (`torch.set_num_threads(8)` probe showed best MelCNN CPU).
- [ ] **Step 4: Re-benchmark** with `scripts/bench_inference_v2.py` on real 5 s/10 s clips; record warm + cold in `metrics_real.json`.
- [ ] **Step 5: Commit** — `fix(serving): predictor cache hygiene + verified warm latency`
- [ ] **Step 6: Pen-drive package** — copy features/embeddings/models/manifests/metrics/report (≤10 GB) to pen drive; `sha256sum -c` verify; eject. Raw audio stays on this machine under the agreement.

**ETA:** S1 total wall-clock: range path ~30–75 min @100 Mbps ESTIMATE (download ~7.5 min + compute 8–45 min + eval/serving); full-zip path ~1.7–2.2 h @100 Mbps (6–6.8 h @25). S0 prototype: ~10–30 min range path.

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-12-09-daic-woz-shortclip-e2e-plan.md`. Please review the plan. Which execution approach would you prefer?

- **Subagent-driven** - A fresh subagent implements each task and a fresh reviewer checks it before the next one starts, then a whole-branch review at the end. Most thorough; costs a fresh context per task and per review.
- **Native** - I implement every task myself in this session, the way this harness runs work, then one fresh reviewer on the most capable model checks the whole branch. Cheapest and fastest; no independent review until the end. Runs well with a mid-tier session model, since the plan carries the design.

**For this plan I recommend Subagent-driven**, because Tasks 1–2 (access/filesystem safety) and Task 5 (leakage/calibration gate) are independently rejectable with expensive mistakes (test-label leakage, silent feature drift), and the tasks are already file-disjoint for parallel agents. Does the plan capture what you want, and which approach should we use?
