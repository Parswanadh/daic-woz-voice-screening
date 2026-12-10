# A4 — Training ETA (Round 2): end-to-end wall-clock on this machine

**Scope.** Bottom-up training-time estimates for DAIC-WOZ speech depression screening
(5–10 s participant clips, pooled to participant level), on this machine only.
No real data was downloaded and no real training was run (Round-2 contract).
All stage numbers are either **MEASURED** here on synthetic data of the exact
production shape, or **ESTIMATE** with the arithmetic and assumption shown.
Scenario totals combine both; the label of every input is kept so the
orchestrator can re-price any stage when A1's bandwidth table lands.

**Labels:** `MEASURED` = timed in this session on this machine (synthetic/random-weight
inputs, production shapes). `ESTIMATE` = arithmetic from stated assumptions.
`ASSUMPTION` = external input left to A1 (bandwidth) or orchestrator (zip sizes).

---

## 1. Machine + environment (all MEASURED 2026-12-09, bench time)

| Fact | Value | How measured |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4070 Laptop, 8188 MiB (7.6 GiB usable) | `nvidia-smi`, `torch.cuda.get_device_properties` |
| CPU / RAM / disk free | 22 cores; 15 GB RAM; **127 GB free** of 937 GB | `nproc`, `free -g`, `df -h` |
| Working python | `/usr/bin/python3`: torch 2.7.1+cu118, scikit-learn 1.9.0, transformers 5.13.1 | import probe |
| librosa | **Absent** in system python and in conda `gpu` env (both probed) | `ModuleNotFoundError` |
| Feature backend that will actually run | **numpy fallback** (`LIBROSA_AVAILABLE=False`) in `src/features/audio_features.py` | bench1 import |
| Conda env named `sklearn` (CONTRACT2) | **Not present** in `conda env list`; system python is the working sklearn+torch env | `conda env list` |
| HF encoder cache | Empty for wav2vec2/HuBERT/WavLM (no pretrained weights cached) | `~/.cache/huggingface/hub` listing |
| Machine load during benchmarks | loadavg ≈ 5.1 (other swarm agents active) — timings are therefore *conservative* (contended) | `/proc/loadavg` |

Code facts used (read in full): `loader.py` — official splits 107/35/47, participant-only
segments (≥1 s, no scrubbed/`xxx`), recomputed `y=(PHQ8≥10)`, group key = Participant_ID.
`audio_features.py` — 119 `FEATURE_NAMES`; librosa backend if importable else numpy
fallback with the *same names/shapes but different values* (autocorr F0 vs pyin;
see §8 risk R3). `classical.py` — pipelines (imputer→scaler→LR/SVM/RF/HGB), participant
`cross_validate_participant` (5 folds × seeds). `deep_audio.py` — frozen
wav2vec2-base/HuBERT-base/WavLM-base-plus, 10 s windows, blocks 8+10 mean-pooled →
`EmbeddingHead` (sklearn LR); `scripts/train_deep.py` MelCNN loop (batch 32, fixed T=96)
and `--embeddings` head path. Recommendation gate (RECOMMENDATION.md): fine-tune/LoRA
**only if** the frozen probe beats classical on dev under identical splits.

## 2. Global assumptions and derived quantities

### 2.1 Download sizes — ASSUMPTION (orchestrator listing, CONTRACT2)

- 189 zips ≈ 80 GB total, each 190–980 MB ⇒ average zip = 80,000/189 = **423 MB**.
- Train+dev (142 participants): 142 × 423 MB = **60.1 GB**.
- Prototype subset S0 (24 participants, §6): 24 × 423 MB = **10.2 GB** (per-file range 4.6–23.5 GB).
- Test split (47) = 19.9 GB, **excluded** from S1/S2 critical path: official test CSV has no labels,
  so test audio contributes nothing to training (it would add +33% download time for zero training gain).

Download time = size ÷ bandwidth (A1 owns the bandwidth table; scenarios here use 25/50/100/200/500 Mbps):

| Payload | 25 Mb/s | 50 Mb/s | 100 Mb/s | 200 Mb/s | 500 Mb/s |
|---|---|---|---|---|---|
| S0 subset 10.2 GB | 54 min | 27 min | 13.6 min | 6.8 min | 2.7 min |
| Train+dev 60.1 GB | 5.34 h | 2.67 h | 80 min | 40 min | 16 min |

Worked example: 60.1 GB × 8 = 480.8 Gb ÷ 0.100 Gb/s = 4,808 s = 80 min @100 Mb/s.
Per-file overhead (142–189 files) and any USC server throttling are **not** in these numbers (ESTIMATE risk, §8).

### 2.2 Participant speech volume — ESTIMATE (the main scale uncertainty)

No real audio was inspected. Derivation, stated so it can be replaced by a measured
manifest count after S0 download:

- Session timeline after dropping pre-interview researcher talk: 12–20 min, central **16 min** (ESTIMATE).
- Participant turn-sum fraction of that timeline (Ellie turns + gaps dropped by
  `participant_segments`): 0.40–0.55, central **0.47** (ESTIMATE).
- ⇒ Joined participant speech per participant: low 12×0.40 = 4.8 min; central 16×0.47 = **7.5 min (450 s)**; high 20×0.55 = 11.0 min.

| Scope | Low | Central | High |
|---|---|---|---|
| Train+dev (142) participant audio | 11.4 h (40,896 s) | **17.8 h (63,900 s)** | 26.0 h (93,720 s) |
| 10 s non-overlapping windows, train+dev | 4,090 | **6,390** | 9,372 |
| … train only (107) windows | 3,082 | **4,815** | 7,062 |
| … dev only (35) windows | 1,008 | 1,575 | 2,310 |
| S0 (24) participant audio / windows | 1.9 h / 691 | **3.0 h / 1,080** | 4.4 h / 1,584 |

50%-overlap windows (5 s hop) exactly double the window counts. All feature/SSL/FT
times below scale linearly with these counts; per-audio-hour rates are given so the
table can be rescaled the moment real durations are known from the S0 manifest.

## 3. MEASURED primitives (synthetic inputs, production shapes)

Bench scripts (this session, `/tmp/opencode/a4/bench{1,2,3}.py`, results in
`bench{1,2,3}.json`): synthetic tone+harmonic+pause clips via the project's own
`extract_features`; random-weight **config-identical** wav2vec2-base
(`Wav2Vec2Config` defaults: 94.4M params, hidden 768, 12 layers — same FLOPs as
pretrained; weights cannot change dense-transformer compute); random matrices at
production shapes for the sklearn heads.

### 3.1 Classical 119-feature extraction (numpy fallback — the backend that runs here)

| Clip | n | Mean s/clip | RTF (s per audio-s) |
|---|---|---|---|
| 3 s (project synthetic_smoke) | 12 | 0.021 | 0.0070 |
| 5 s | 20 | 0.025 (median 0.025, sd 0.003) | 0.0051 |
| 10 s | 12 | 0.065 (median 0.063) | 0.0065 |
| 60 s | 3 | 0.840 | 0.0140 |
| 300 s (one joined-participant proxy) | 1 | 4.48 | 0.0149 |

Use **RTF ≈ 0.015 for long joined participant audio** (≈54 s per audio-hour, sequential)
and **≈0.065 s per 10 s window** (15.4 clips/s) for window-level extraction. The cost is
FFT-bound and content-independent (fixed frame count per second), so tone→speech
transfer risk is low. Parallel check: 16×30 s clips took 2.71 s sequential vs 1.54 s
with an 8-process pool **including worker startup** (1.76× on this tiny job; startup
≈1 s of the 1.54 s). Sustained speedup on the full 142-participant job is ESTIMATE
3–6× with 8 workers (per-worker thread pinning required; see §7).

### 3.2 Frozen SSL encoder forward (RTX 4070, fp16, 10 s windows, seq len 499)

| Mode | s/batch | windows/s | Peak alloc |
|---|---|---|---|
| B=1, hidden-states on (current `extract()` loop) | 0.0114 | 87.7 | 0.30 GiB |
| B=8, hidden-states on | 0.0613 | 130.6 | 1.01 GiB |
| B=16, hidden-states on | 0.1176 | 136.1 | 1.82 GiB |
| B=8, hidden-states off | 0.0589 | 135.9 | 0.94 GiB |

Batching B=1→16 buys only 1.55× (the encoder is tiny for this GPU); per-window
Python/processor/wav-load overhead — not measured here, A3's domain — will dominate
the gap between 47 s of pure compute (§4.2) and real pipeline time. Budget pipeline-
effective 30–80 windows/s (ESTIMATE).

### 3.3 Fine-tune step (last-2-layers trainable, 14.18M trainable params + linear head)

| Mode | s/step | windows/s | Peak alloc |
|---|---|---|---|
| B=4, no checkpointing | 0.078 | 51.0 | 1.41 GiB |
| B=8, no checkpointing | 0.151 | 53.1 | 2.53 GiB |
| B=8, grad checkpointing | 0.227 (×1.51 cost) | 35.2 | 1.28 GiB |
| B=16, grad checkpointing | 0.452 | 35.4 | 2.27 GiB |

MelCNN-from-scratch (`train_deep.py` shape, B=32, 64×96 mel): 0.0047 s/step train
(6,750 win/s), 0.0014 s/step forward — i.e. a from-scratch MelCNN epoch over 4,815
windows is ≈3.4 s of pure compute; data loading dominates it too. (Not the S2 plan;
listed because the code path exists.)

### 3.4 Classical / probe heads (synthetic matrices at production shapes)

| Fit (task=both where CV) | MEASURED time |
|---|---|
| LR CV 5-fold × 3 seeds, n=142×119 | 0.59 s |
| LR CV 5-fold × 1 seed, n=107×119 | 0.21 s |
| SVM CV 5-fold × 1 seed, n=142 | 0.16 s |
| HistGB CV 5-fold × 1 seed, n=142 | 2.19 s |
| RF CV 5-fold × 1 seed, n=142 | 4.79 s (×3 seeds ≈ 14 s) |
| Single final fits, n=142: LR / SVM / RF / HGB | 0.02 / 0.03 / 0.83 / 0.51 s |
| `EmbeddingHead` fit, participant-mean 142×768 | 0.0075 s |
| `EmbeddingHead` fit, window-level 5,760×768 | 0.24 s |
| LR `predict_proba` via project API, 1 row | 1.3 ms (includes DataFrame coercion; raw sklearn ≈10–50 µs ESTIMATE) |
| `log_mel_spectrogram` 5 s / 10 s | 17 ms / 20 ms |

**Head training + full CV model selection across LR/SVM/RF/HGB is <1 minute**
(≈22 s of measured CV scaled to 3 seeds, plus embedding-head CV <1 s; ensemble/
calibration — isotonic/Platt on 142 OOF points — is seconds, ESTIMATE).
Even a ×10 hyperparameter sweep stays in single-digit minutes. Heads are <1% of
every scenario and must never be recomputed by re-running feature/SSL extraction.

### 3.5 Transcript slicing

`parse_transcript` + `participant_segments` on a synthetic 300-row transcript:
**1.15 ms** (×50 reps, MEASURED) ⇒ 142 participants ≈ 0.2 s total. Slicing audio to
participant segments (50 ms-pad concat in `extract_features`) is inside the §3.1 RTF.
Data-stage slicing is negligible; it is not a bottleneck at any scale here.

## 4. Stage-by-stage bottom-up estimates

### 4.1 Data stage

- **Agreement/access**: USC terms route; human latency unknown (days–weeks possible).
  Not machine time; it is on the calendar critical path before any download (§8, R1).
- **Download**: table §2.1. Resumable per-file (`wget -c`/`aria2c`), verify 142/142
  zips present (size manifest). Test split excluded (§2.1).
- **Unzip + index**: ESTIMATE effective 150–800 MB/s (inflate CPU + NVMe write;
  central 300 MB/s): S1 60.1 GB ⇒ **75–400 s (central 200 s ≈ 3 min)**; S0 10.2 GB ⇒
  13–68 s (central 34 s). `load_participants` indexing (depth≤4 walk over 142 dirs):
  seconds (ESTIMATE). ⚠ Disk: 127 GB free MEASURED vs 60.1 GB zips + unzipped
  expansion (ESTIMATE 60–120 GB; video-bearing zips make expansion uncertain, A1 to
  confirm) — keeping both copies can exceed free disk. Unzip-then-delete per
  participant (streaming) is required, §7/§8.
- **Participant-segment slicing / window index**: parse 1.15 ms/participant MEASURED;
  building the window index (pid, start, stop per 10 s window) is the same order.
  Writing sliced participant wav audio, if materialised: 17.8 h × 32 kB/s (16 kHz
  16-bit mono) = 2.05 GB written — ≈2–7 s at NVMe rates (ESTIMATE); normally not
  materialised (slicing happens in-RAM inside `extract_features` / the SSL extractor).

### 4.2 Feature stage

**Classical 119-feature (§3.1 rates applied):**

- Participant-level (Round-1 recipe: one joined call per participant, n=142 rows):
  63,900 s × 0.015 = **959 s ≈ 16 min sequential** central (range 10–23 min over §2.2
  audio range); 8-worker pool ESTIMATE 3–6× ⇒ **≈3–5 min**.
  S0: 10,800 s × 0.015 = 162 s sequential (≈30–55 s pooled).
- Window-level variant (119 feats per 10 s window, only if pooling window rows):
  6,390 × 0.065 s = **415 s ≈ 7 min sequential** (S1 central). Not needed for the
  participant-level classical model — do not pay for both (choose one).
- Storage: features.csv 142×119 ≈ 0.2 MB. Negligible.

**Frozen SSL embeddings (§3.2 rates applied, central 6,390 windows):**

- Pure encoder compute, batched B=16: 6,390 / 136 = **47 s** (B=1 loop: 6,390/88 = 73 s).
- Pipeline-effective at 30–80 win/s (ESTIMATE incl. wav slicing/load/processor):
  **80–213 s ≈ 1.3–3.6 min per encoder**; ×3 encoders (wav2vec2+HuBERT+WavLM) ≈ 4–11 min.
  S0 (1,080 windows): 8 s compute, ≈15–40 s pipeline.
- Storage per encoder: 768-dim fp32 = 3,072 B/win ⇒ **19.6 MB** (fp16 9.8 MB) for all
  of train+dev; ×3 encoders fp16 ≈ 29 MB. Participant-mean matrix (142×768) is 0.4 MB.
  Embeddings are effectively free to store — cache them per participant shard (§6).
- Pretrained weight download (once, ~1.1 GB for 3 encoders fp32: 94.4M × 4 B ≈ 378 MB
  each, MEASURED param count): at 100 Mb/s ≈ 1.5 min — inside S1's noise (ESTIMATE).

→ Feature stage total (S1, participant-level classical + 1 encoder, sequential CPU +
batched GPU): ≈16 min CPU (dominant) + ≈2–4 min GPU pipeline, overlappable; with an
8-worker CPU pool ≈ **5–9 min wall** (ESTIMATE). With all 3 encoders ≈ 8–16 min.

### 4.3 Head training (all MEASURED-scale, §3.4)

Classical CV sweep (4 model families × 5 folds × 3 seeds, both tasks) ≈ **≤1 min**;
SSL-probe `EmbeddingHead` CV on participant-mean embeddings (142×768) ≈ **seconds**
(15 fits × 0.0075 s); window-level head fit (if used) 0.24 s/fit. Ensemble + calibration
(fit on OOF predictions, n=142): seconds (ESTIMATE <60 s incl. refits). Official-dev
evaluation is one extra fit per candidate (seconds). **Budget 1 min for all of §4.3 in
every scenario** — it is three orders of magnitude below the download.

### 4.4 Optional fine-tune / LoRA (S2 only; gated)

Gate (RECOMMENDATION.md, `deep_audio.py` docstring): partial fine-tuning/LoRA only if
the frozen probe beats classical on dev under identical splits. Rationale: n=107 train
speakers (30 positives) cannot support end-to-end deep training; best official-split
published AUC ≈0.578 vs ~96% leakage numbers. Fine-tuning is a *contingent* stage whose
ETA is priced here so it can be scheduled if the gate passes.

Arithmetic (central §2.2; train-only windows 4,815; batch 8 ⇒ 602 steps/epoch;
plan 4 epochs × 3 seeds = 7,224 steps):

- Last-2-layers, no ckpt (MEASURED 0.151 s/step): 7,224 × 0.151 = 1,088 s = **18 min pure compute**.
- Last-2-layers, grad-ckpt B=8 (MEASURED 0.227 s/step): **27 min pure compute**. Ckpt is
  *not* needed for VRAM at B=8 last-2 (peak alloc 2.53 GiB MEASURED + ~0.5–1 GB CUDA
  context ⇒ ≈3.5 GiB of 7.6 GiB usable); it is needed for larger batches/full FT (below).
- LoRA r=8 (ESTIMATE step ≈ last-2 ×1.0–1.4 — backward still traverses frozen base):
  **18–25 min pure compute**; trainable ≈1–3M params (ESTIMATE).
- Full fine-tune (ESTIMATE step 0.20–0.30 s: full backward + Adam step over 94M params):
  **24–36 min pure compute**. VRAM: params fp32 0.38 GB + Adam m,v 0.76 GB + activations
  (ESTIMATE alloc 3.5–5 GiB at B=8) ⇒ fits at B=8 with little headroom; **B=16 without
  checkpointing is an OOM risk on 8 GB — use B=8, or B=16 + checkpointing** (step ×~1.5).
- Realistic overhead (ESTIMATE ×1.5–2.5 with pre-cached fp16 windows; ×3–6 if windows are
  re-sliced/decoded from the long interview wavs every epoch; + dev eval 12 s/epoch
  MEASURED-scale at B=16, + checkpoint saves §6):
  **LoRA/last-2 ≈ 0.5–1.8 h; full FT ≈ 0.6–3.0 h** for 3 seeds × 4 epochs.
  5 epochs multiplies by 1.25. A 5-fold-CV fine-tune instead of official-split ×3 seeds
  multiplies steps by ≈1.33 (5 folds × ⅘ data vs 3 seeds × full train) — not recommended
  at n=107; the official train/dev protocol exists precisely for this.
- Pre-cache for FT (one-off): train windows as fp16 memmap 4,815 × 320 KB = **1.54 GB**
  (all-train+dev 2.05 GB); writing it is minutes (ESTIMATE, mostly slicing time already
  counted in §4.2-style reads). This cache is the single biggest FT speedup (§7).

### 4.5 Inference cross-check per 5–10 s clip (warm, excl. model load and any ASR)

| Path | 5 s clip | 10 s clip | Basis |
|---|---|---|---|
| Classical (extract 119 + LR head) | 25 ms + 1.3 ms ≈ **27 ms** | 65 ms + 1.3 ms ≈ **66 ms** | MEASURED §3.1/§3.4 (extraction incl. wav load) |
| Frozen SSL (encoder B=1 + head) | ≈6 ms encoder + overhead ⇒ **30–80 ms** (ESTIMATE total) | 11.4 ms encoder + overhead ⇒ **40–100 ms** (ESTIMATE total) | Encoder MEASURED §3.2; 5 s encoder ESTIMATE ≈½ of 10 s (seq 250 vs 499); totals include processor/python ESTIMATE |
| Fused classical+SSL | **≈60–110 ms** | **≈90–150 ms** | Sum of above (ESTIMATE) |
| MelCNN path (if ever shipped) | mel 17 ms MEASURED + CNN fwd ≈1 ms | mel 20 ms MEASURED + ≈1 ms | MEASURED §3.3/§3.4 |

Head compute is negligible in every path; extraction/encoder dominate and both are
≪1 s warm. Cold start (import + load weights + first CUDA kernel) ESTIMATE 5–20 s once
per process — A3 to confirm. Pooled-participant inference (60 windows): SSL batched
60/136 ≈ 0.5 s MEASURED-scale; classical per-window 60×0.065 = 3.9 s; classical
joined-participant single call 600 s × RTF 0.015 ≈ 9 s — for latency, pool window-level
features/embeddings rather than one joined classical call. Any Whisper-ASR text branch
is outside this audio ETA (A3/text domain; historically seconds per 10 s clip on this
GPU class — ESTIMATE, verify with A3).

## 5. Scenarios

Machine time excludes download and human access latency (shown separately so A1's
bandwidth can be substituted). "Parallel" = 8 CPU workers for feature extraction +
batched GPU (ESTIMATE speedups §3.1/§4.2); "sequential" = naïve single-process.

| | S0 prototype subset (24 p.) | S1 full frozen-probe production (142 p.) | S2 = S1 + fine-tune (gated) |
|---|---|---|---|
| Contents | Classical end-to-end proof + 1-encoder frozen probe (optional but cheap) | Classical + frozen SSL probe(s), ensemble/calibration, final refit on train+dev | S1 artifacts reused + last-2/LoRA (primary) or full FT, 4 ep × 3 seeds |
| Download (60.1/10.2 GB) | 27 min @50 Mb/s (54 @25; 2.7 @500) | 80 min @100 Mb/s (5.34 h @25; 16 @500) | same as S1 |
| Unzip+index (ESTIMATE) | ≈1 min | 75–400 s (central 3 min) | same as S1 (+ windows memmap 1.54 GB, minutes) |
| Classical features | 162 s seq / ≈30–55 s pooled | 16 min seq / ≈3–5 min pooled (central) | reused from S1 |
| SSL embeddings | 1 enc: ≈15–40 s pipeline | 1 enc: 1.3–3.6 min; 3 enc: 4–11 min | reused from S1 |
| Heads/CV/calibration | <1 min | ≈1 min (budget) | + per-epoch dev eval ≈12 s (MEASURED-scale) |
| Fine-tune | — | — | LoRA/last-2 0.5–1.8 h; full FT 0.6–3.0 h (ESTIMATE w/ overhead) |
| **Machine total excl. download** | **≈3–10 min** | **sequential ≈25–45 min; pooled ≈8–20 min** (1 enc; +3–8 min for 3 enc) | **≈1–3.5 h** (pooled S1 base + FT) |
| **Wall-clock incl. download** | low ≈6 min (500 Mb/s) · central ≈20 min (100 Mb/s) · high ≈65 min (25 Mb/s) | low ≈30 min (500 Mb/s) · central ≈1.7 h (100 Mb/s) · high ≈6 h (25 Mb/s) | low ≈1.5 h (500 Mb/s + LoRA) · central ≈3–4 h (100 Mb/s) · high ≈8–9 h (25 Mb/s + full FT) |
| GPU-hours | ≈0.02 | 0.05 (1 enc compute) – 0.3 (3 enc pipeline-effective) | S1 + FT GPU-busy ≈0.5–3.0 h ⇒ **≈0.6–3.3 h total** |
| Critical path | access → download → features (minutes) | access → **download (60–90% of wall at ≤100 Mb/s)** → classical extraction if sequential | access → download → **fine-tune** (dataloader/step overhead) |

S1 sequential machine time check (central, 1 encoder): unzip 3 + classical 16 +
SSL pipeline ≈3 + heads 1 ≈ 23 min, +IO variance/uplift for 3 encoders ⇒ 25–45 min
band. S0 exists to *measure* the two ESTIMATEs that dominate S1's uncertainty
(participant-speech hours §2.2 and unzip expansion/rate) on 1/6 of the data before
committing to the 60 GB pull.

## 6. Checkpoint / resume points (per stage)

| Stage | Artifact (checkpoint) | Size | Resume semantics | Code support today |
|---|---|---|---|---|
| Download | `data/raw/zips/<pid>.zip` + size/sha256 manifest appended per file | 60.1 GB total | `wget -c`/`aria2c` per file; skip verified files; need 142/142 | external tooling (none in repo) |
| Unzip+index | `data/processed/manifest.json` (pid→wav/transcript/split/recomputed y/flags) | KBs | deterministic rebuild in seconds via `load_participants`; unzip per-participant then delete zip (disk §8) | `loader.py` ready |
| Slicing | `windows_index.json` (pid, start, stop per 10 s window) + optional fp16 window memmap | KBs / 1.54 GB (train) | rebuild from transcripts in <1 s (parse MEASURED 1.15 ms/p.); memmap written per-participant, skip-if-exists | parse ready; index writer is new-glue (training round) |
| Classical features | `features_by_participant/<pid>.npy` (119,) or rows in `features.csv` written atomically per participant | ≈0.2 MB total | skip-if-exists per pid; restart costs only missing pids (16 min seq worst case) | `extract_features_for_files` exists, **no resume** — add skip-if-exists (trivial, training round) |
| SSL embeddings | `embeddings/<model_id>/<pid>.npy` fp16 [n_windows, 768] + participant-mean row | 9.8 MB/encoder (fp16) | skip-if-exists per pid/encoder; heads never trigger re-extraction | `FrozenEmbeddingExtractor` exists (B=1 loop); batched variant + sharding is new-glue |
| Heads | `models/*.joblib` + metrics JSON per seed/fold (already written by `train_classical.py` / `train_deep.py --embeddings`) | KBs–MBs | rerun in ≤1 min by design; no checkpoint needed | ready |
| Fine-tune (S2) | `ckpt/<seed>/last.pt` + `best.pt` per epoch: model(+adapter)+optimizer+epoch+best-val | last-2 ≈170 MB (56 MB weights fp32 + Adam); LoRA ≈40 MB (ESTIMATE); full FT ≈1.13 GB — keep last+best only | resume from last.pt; 3 seeds are independent restarts | `train_deep.py --save-model` saves final MelCNN only, **no epoch/resume** — add (training round, gated) |

## 7. Bottleneck and what speeds it most (ranked)

1. **Download/network (+ human access latency) is the S1/S2 critical path** — 60–90% of
   wall-clock at ≤100 Mb/s, and the only stage that cannot be optimised by code.
   Speedups: start access request immediately; resumable multi-connection download if
   the server allows (test on one file in S0); S0-first so a stalled 60 GB pull never
   blocks pipeline proof. Excluding the 47-file test split saves 19.9 GB (25%).
2. **Pin the numpy-fallback feature backend.** If librosa gets installed, `extract_features`
   silently switches backends and `pyin` F0 on 450 s joined audio is ESTIMATE
   RTF 0.1–1.0 ⇒ 45–450 s/participant ⇒ **1.8–18 h** for 142 participants — a 10–100×
   feature-stage blowup — *and* feature values change, invalidating trained heads (§8 R3).
3. **Parallelise classical extraction** across participants (8 workers, threads pinned
   to 1–2/worker): ESTIMATE 16 min → 3–5 min (MEASURED small-job pool was startup-bound
   at 1.76×; sustained job removes startup). Cap workers by RAM: one worker on a 450 s
   joined clip holds ~0.3–0.5 GB of frame arrays (ESTIMATE from §3.1 shapes) — 8 workers
   ≈ 4 GB, OK within 15 GB but not with a concurrent torch training process.
4. **Compute embeddings once, batch B=16** (136 vs 88 win/s MEASURED = 1.55×; plus avoids
   B=1 Python overhead per window in the current extractor loop). Never re-run the encoder
   per CV fold/seed — heads cost seconds (§3.4).
5. **Pre-cache FT windows as fp16 memmap** (1.54 GB train): removes per-epoch decode/slice
   (ESTIMATE 2–3× FT wall vs re-slicing). Keep best+last checkpoints only (~170 MB last-2).
6. **Participant-mean heads** (n=142) instead of window-level ML: head cost is already
   seconds either way, but it is also the leakage-safe formulation (group = participant).

## 8. Risks

- **R1 Access/bandwidth (schedule-critical, ESTIMATE ranges may be optimistic).** USC
  agreement latency is human-timescale and unknowable here; server-side throttling or
  per-connection caps would push S1 download toward the 5.3 h (@25 Mb/s) end or beyond.
  Mitigation: S0 (24 files) first — it measures real achieved bandwidth, unzip expansion,
  and participant-speech hours, de-risking the 60 GB decision for ~17% of the bytes.
- **R2 Disk (MEASURED constraint).** 127 GB free vs 60.1 GB zips + ESTIMATE 60–120 GB
  unzipped + 1.54 GB FT cache + ~1.1 GB HF weights + checkpoints. Keeping zips and
  extracted trees simultaneously can fill the disk mid-unzip. Mitigation: per-participant
  unzip→verify→delete-zip streaming; never materialise both copies; keep ≤2 FT checkpoints/seed.
- **R3 Feature-backend consistency (highest technical risk).** librosa vs numpy fallback
  produce the same 119 names with different values (pyin vs autocorr F0; mel/MFCC scaling
  conventions differ — `audio_features.py` docstring). `extract_features` auto-selects
  librosa if importable, so an environment change silently changes the training
  distribution *and* (via pyin, ESTIMATE) multiplies extraction time 10–100×.
  Mitigation: pin and record backend+version in the manifest; run the *same* backend in
  training and inference; if librosa is adopted, re-benchmark extraction (esp. pyin on
  long joined audio — prefer per-window calls or piptrack/autocorr F0) and retrain heads.
  Same pinning for torch/transformers versions between SSL extraction and inference.
- **R4 VRAM (8 GB).** MEASURED peaks leave headroom for frozen extraction (≤1.82 GiB @B16)
  and last-2/LoRA FT @B8 (2.53 GiB). Full FT @B16 without checkpointing is the OOM corner
  (ESTIMATE alloc >6 GiB incl. fp32 master weights + Adam). Mitigation: B=8 default;
  grad-checkpointing for full FT or B≥16 (costs ×1.5 step time, MEASURED ratio); fp16 weights.
- **R5 RAM/CPU contention.** 15 GB RAM total; during this benchmark ≈13 GB was already in
  use by other agents/processes. 8 feature workers + a training process can pressure RAM.
  Mitigation: cap workers (4–8), pin threads, run FT and feature extraction sequentially.
- **R6 Scale uncertainty (§2.2).** Participant-speech hours carry a ×2.3 range (11.4–26.0 h);
  every feature/SSL/FT time scales linearly. Download time does not (fixed by zip listing).
  Mitigation: S0 manifest replaces the ESTIMATE with a count before S1 is scheduled.
- **R7 Synthetic→real transfer of timings.** Feature-extraction cost is FFT-bound
  (content-independent) and SSL/head costs are dense-algebra (content-independent), so
  transfer risk is low; the unmeasured gap is pipeline I/O overhead (wav slicing/loading
  per window), budgeted here as ESTIMATE factors (30–80 win/s SSL; ×1.5–6 FT overhead).
  A3's latency benchmark on the same synthetic clips is the cross-check for §4.5.

## 9. Reproducibility of this ETA

Benches: `/tmp/opencode/a4/bench1.py` (features/transcript/heads),
`bench2.py` (wav2vec2-arch forward + last-2 backward + MelCNN steps, RTX 4070),
`bench3.py` (300 s linearity, pool scaling, head/log-mel micro-timing);
raw outputs `bench{1,2,3}.json` in the same directory. Machine facts §1 measured
in-session. To re-price after S0: replace §2.2 durations with manifest counts and
§2.1 bandwidth with A1's measured/server values — all other rates are per-hour/
per-window and carry over unchanged.
