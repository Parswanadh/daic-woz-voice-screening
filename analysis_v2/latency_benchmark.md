# Latency benchmark — 5–10 s clips (Agent A3, Round 2)

**Question:** max accuracy at least time for 5–10 s participant clips on this
box (RTX 4070 Laptop 8 GB). **Headline: every warm tier is ≪ 1 s/clip.**
Classical ≈ 30–42 ms (5 s), frozen-SSL GPU ≈ 12–18 ms (5 s, fp16 est. served),
fused GPU ≈ 40–47 ms (5 s, ESTIMATE-sum of MEASURED components). The current
served path (`predictor.predict_audio`) is the slowest classical option
(85–109 ms / 5 s) because the resolver wastes work — fixable, verified below.
Cold start (imports + first call ≈ 1–7 s one-time) is the only latency that
can break a "<1 s" promise, and only if the process is not kept warm.

Raw numbers: `analysis_v2/benchmark_results.json` (schema
`bench_inference_v2_results_v1`). Script: `scripts/bench_inference_v2.py`
(rerun: `python scripts/bench_inference_v2.py` then
`/usr/bin/python3 scripts/bench_inference_v2.py`; second run merges).

> Research screening only — not medical diagnosis. Synthetic-clip timing
> only; no accuracy is claimed here (accuracy per tier is A2's domain).
> No training was run. No model weights were downloaded.

---

## 1. Method (read this before quoting any number)

- **Envs:** `conda_py313_sklearn` (py3.13.13, numpy 2.5.1, sklearn 1.9.0, no
  torch, no librosa) and `system_py312_torch` (py3.12.3, numpy 2.4.4,
  sklearn 1.9.0, torch 2.7.1+cu118, transformers 5.13.1, GPU RTX 4070 Laptop
  8188 MiB, torch threads=16). **librosa is absent in both envs**
  (`LIBROSA_AVAILABLE=False` in both metadata blocks) — every
  `extract_features` number below is the **numpy fallback backend**. See §6
  for why that must stay explicit (A4 risk R3).
- **Clips:** synthetic wavs from `audio_features.make_synthetic_wav`
  (220 Hz, 0.8 s tone / 0.3 s pause pattern, 16 kHz) at exactly 5 s and 10 s.
  Generation is not timed. Tones are fully-voiced fixtures: F0-heavy paths
  may cost slightly more than real speech with pauses, most paths are
  content-independent (fixed frame counts).
- **Timing:** warmup + **9 timed runs**, median reported, std = sample stdev.
  Numpy/sklearn/text tasks: interleaved round-robin rounds (equalises drift).
  Torch tasks: sequential steady-state back-to-back under
  `torch.inference_mode`, `cuda.synchronize()` around every call (true
  latency, not enqueue time). Reason for the split is a real finding (§4):
  interleaving torch-CPU after numpy work inflates the first torch op by
  ~70–120 ms of OpenMP/OpenBLAS thread-pool contention; both variants are
  reported where it matters.
- **Machine contention:** this box ran a 5-agent swarm during benchmarking
  (loadavg 5–10 recorded per env in JSON). CPU-task stds are therefore large
  (±20–35 ms on the predictor path); GPU sequential stds are tiny
  (±0.6–2.2 ms). Treat CPU medians as ±~30 % planning numbers, GPU numbers
  as tight.
- **Frozen-SSL proxy:** the real `FrozenEmbeddingExtractor` would download
  `facebook/wav2vec2-base` (378 MB fp32) — forbidden this round, and verified
  absent from the local HF cache. Instead the script builds
  `Wav2Vec2Model(Wav2Vec2Config(...))` with **random weights** (public base
  config: hidden 768, 12 layers, 12 heads, conv-stride product 320 →
  249 frames/5 s, 499/10 s; **94.4M params measured**). Compute shapes are
  identical to the real encoder, so *timing transfers*; outputs are
  meaningless. Label: `MEASURED-random-weight`.
- MelCNN numbers are `MEASURED-random-init` (same reason, tiny 0.10M CNN).

## 2. Measured results (median ± std, ms, n=9)

### (a) Agent-2 `extract_features` — numpy fallback backend (only backend available)

| task | 5 s | 10 s | RTF (10 s) |
|---|---|---|---|
| `extract_features_agent2` e2e (conda) | 31.9 ± 11.5 | 65.5 ± 18.9 | 0.0066 |
| `extract_features_agent2` e2e (torch env) | 32.9 ± 6.8 | 69.0 ± 26.0 | 0.0069 |
| `_features_numpy_direct` (no wav IO) | 25.5–32.8 | 56.7–78.0 | ~0.006–0.008 |
| wav load alone (`load_wav_stdlib` / `load_wav_mono`) | 0.2–0.3 | 0.3–0.5 | ~0.0001 |

Wav IO is negligible (<0.5 ms); extraction *compute* (STFT/mel/MFCC/chroma +
FFT-autocorrelation F0) is essentially the whole cost, and it scales
linearly 5 s → 10 s (RTF constant ≈0.0065). The librosa backend was **not**
timed (not installed; recorded as unavailable in JSON).

### (b) Classical `predict_audio` (`models/classical.joblib`, 46 KB, synthetic-trained logistic regression)

| path | 5 s | 10 s |
|---|---|---|
| direct, mtime-cached (conda / torch env) | 41.8 ± 9.1 / 30.2 ± 7.7 | 83.0 ± 21.0 / 77.6 ± 21.8 |
| direct, `model_path=` (joblib reload/call) | 36.9 ± 6.2 / 34.6 ± 7.3 | 82.1 ± 18.1 / 82.1 ± 22.8 |
| **via `predictor.predict_audio` (current served path)** | **109.2 ± 35.4 / 84.9 ± 17.7** | **173.7 ± 34.6 / 141.2 ± 37.5** |
| components: sklearn head only (preloaded) | 2.0 ± 0.3–1.1 | — |
| components: `joblib.load` alone | 1.3–1.5 | — |
| components: predictor `extract_simple_features` | 4.0–4.1 | 7.5–8.5 |
| components: deep untrained heuristic (discarded by resolver) | 14.2–20.2 **×2 per call** | 21.0–22.3 **×2** |

**Cache verdict (load-counter probe, both envs, n=3 calls/path):**
`classical` module-level *without* `model_path` → **1 load / 3 calls**
(mtime+size cache in `_load_default_classifier` works as claimed).
*With* `model_path` → **3 loads / 3 calls** (cache bypassed:
`DepressionClassifier.load` direct). The **predictor always passes
`model_path`** (`predictor._call_predict`), so **the served path reloads the
joblib on every call** — verified 3/3 loads. For *this* 46 KB logistic model
the reload costs only 1.3–1.5 ms (invisible inside ±10 ms noise), but the
same code path with a random-forest/HGB model would pay real load cost per
call. The bigger predictor waste is elsewhere: it runs the untrained deep
heuristic **twice** per call (verified by call counting: `src.models.deep_audio`
and the bare `deep_audio` module are distinct module objects, and the
resolver's candidate loop tries both; the heuristic result is then discarded
as untrained) plus simple-features extraction, then re-runs classical
extraction. Decomposition (5 s, torch env):
4.1 (simple) + 2×14.2 (heuristics) + 34.6 (classical reload-path)
≈ 67 ms of the 84.9 ms measured; remainder ≈ resolver/import/normalise
overhead. Removing the double probe + passing no `model_path` should bring
the served path to direct-classical level (~30–42 ms). Effort in §5.

### (c) Deep tiers — MelCNN and frozen wav2vec2 (random-init/weight, torch env only)

Log-mel front-end (numpy, incl. wav load + `normalize_mel`):
15.5 ± 4.7 ms (5 s, shape 64×309), 17.2–19.9 ms (10 s, 64×622).

| task (steady-state sequential) | 5 s | 10 s | RTF |
|---|---|---|---|
| MelCNN forward CPU fp32 | 2.9 ± 0.6 | 4.6 ± 0.4 | 0.0006 / 0.0005 |
| MelCNN forward CPU, **interleaved-contended** (mixed numpy process) | **108.5 ± 18.6** | — | 0.0217 |
| MelCNN forward GPU fp32 | 0.49 ± 0.11 | 0.44 ± 0.06 | ~0.0001 |
| MelCNN forward GPU fp16 | 0.79 ± 0.12 | 0.42 ± 0.05 | ~0.0001 |
| wav2vec2-rw forward GPU fp32 | 14.4 ± 1.4 | 27.2 ± 2.2 | 0.0029 / 0.0027 |
| wav2vec2-rw forward GPU **fp16** | **4.5 ± 0.6** | **9.8 ± 0.8** | 0.0009 / 0.0010 |
| wav2vec2-rw extractor core GPU fp32 (hidden 8+10 stack + mean-pool) | 10.7 ± 1.6 | 23.5 ± 2.0 | 0.0021 / 0.0024 |
| wav2vec2-rw forward GPU fp32, batch 4×5 s | 42.4 ± 2.1 total (**10.6/clip**) | — | 0.0021/clip |
| wav2vec2-rw forward CPU fp32 | 266.2 ± 68.4 | 562.5 ± 36.9 | 0.053 / 0.056 |

Notes: fp16 is 2.8–3.2× faster than fp32 on GPU here. Extractor-core
(hidden-states return + layer-8/10 averaging + pooling, mirroring
`FrozenEmbeddingExtractor`) is *not* slower than plain forward within noise
— pooling/head overhead is not a GPU bottleneck. MelCNN GPU forward is
sub-ms; its CPU log-mel front-end (15–17 ms) is 97 % of that tier's cost.

**Published cross-check (ESTIMATE, different GPU):** NVIDIA's NGC
*wav2vec 2.0 for PyTorch* performance page (fetched for this report,
https://catalog.ngc.nvidia.com/orgs/nvidia/dle/resources/wav2vec2_pyt/-/performance)
reports BS=1 avg latency **10.45 ms (BF16) / 10.31 ms (TF32) for 6.54 s**
clips on a DGX A100 80 GB (RTF ≈ 0.0016). BS=1 is launch-bound, so A100 and
RTX 4070 Laptop land in the same few-ms range — corroborating the measured
RTF order (0.001–0.003 GPU), not a substitute for the local measurement.

**Analytic cross-check (ESTIMATE):** 94.4M params (measured on the random
build). Transformer linear FLOPs/token ≈ 2·12·(4·768² + 8·768²) ≈ 170 MFLOP;
×249 tokens ≈ 42 GFLOP/5 s (+ ~2 GFLOP attention scores; conv front-end
excluded, small). At 14.4 ms (fp32 BS=1) that is ~3 TFLOP/s effective —
i.e. latency/launch-bound, nowhere near peak. Do not scale BS=1 latency by
peak FLOPS.

### (d) Text lexicon sentiment

`score_text(backend="lexicon")`: **0.06 ± 0.0 ms** (5 s-equivalent text),
0.03 ms (10 s-equiv), `predict_transcript_sentiment` over 10 utterances
0.17 ms. Negligible at any scale relevant here. (DistilBERT backend not
timed: would require a model download; lexicon is the guaranteed path and
already ~free.) **No ASR exists in this repo** and `faster_whisper` is not
installed in either env (tiny.en/base.en weights happen to sit in the local
HF cache) — any fused-with-ASR budget is an UNMEASURED ESTIMATE (§3, §5).

### Cold start (subprocess probes, median of 3, includes interpreter start)

| probe | ms |
|---|---|
| `import src.evaluation.predictor` | ~141 (both envs) |
| torch import + `build_mel_cnn()` | 1,300 |
| transformers import + random wav2vec2 build | 6,223 |
| first `predictor.predict_audio` call (single observation during probe: lazy sklearn/pandas/candidate imports) | ~917 (n=1, treat as order-of-magnitude) |

Real-checkpoint cold load adds disk read of 378 MB fp32 (ESTIMATE:
0.13–0.76 s at 0.5–3 GB/s) + HF load overhead on top of the 6.2 s import
proxy. One-time only if the process stays warm.

## 3. Latency budget table (per clip, warm process)

Sums below are **ESTIMATE-sums of MEASURED components** (arithmetic shown);
pure-component rows are MEASURED. Allowance where used: +5 ms wav
load/process +2 ms pool/head (ESTIMATE; measured head-only is ~2 ms and wav
load ~0.3 ms, so allowances are conservative). ASR excluded unless stated.

### 5 s clip

| tier | CPU | GPU |
|---|---|---|
| Classical (direct, cached, measured e2e) | **30–42 ms** (extract 31.9 + head 2.1; e2e measured) | same (sklearn is CPU-only) |
| Classical via predictor today (measured e2e) | 85–109 ms | same |
| MelCNN (log-mel 15.5 + fwd) | 18.4 ms steady-state; **~124 ms if contended** in a mixed numpy process (15.5 + 108.5) | ~16 ms (log-mel bound; fwd 0.5) |
| Frozen-SSL (wav2vec2) | ~270 ms (fwd 266.2 + ~4) | fp32 ~18 ms served-est (core 10.7 + 7); **fp16 ~12 ms** (fwd 4.5 + 7) |
| Fused classical+SSL+text | ~302 ms (31.9 + 266.2 + ~4 + 0.1) | fp32 ~47 ms (31.9 + 10.7 + ~4 + 0.1); **fp16 ~40 ms** (31.9 + 4.5 + ~4) |
| Fused + ASR | + UNMEASURED allowance 100–1000 ms → cannot promise <1 s on CPU | + same allowance; <1 s iff ASR ≲ 900 ms — **must measure post-install** |

### 10 s clip

| tier | CPU | GPU |
|---|---|---|
| Classical (direct, cached, measured e2e) | **78–83 ms** (extract 65.5 + head ~2; e2e measured) | same |
| Classical via predictor today (measured e2e) | 141–174 ms | same |
| MelCNN | ~22 ms steady (17.2 + 4.6); contended higher (fwd penalty not re-measured at 10 s interleaved) | ~18 ms |
| Frozen-SSL | ~565 ms (562.5 + ~3) | fp32 ~31 ms served-est (core 23.5 + 7); **fp16 ~17 ms** (9.8 + 7) |
| Fused classical+SSL+text | ~633 ms (65.5 + 562.5 + ~5) | fp32 ~93 ms (65.5 + 23.5 + ~4); **fp16 ~79 ms** (65.5 + 9.8 + ~4) |
| Fused + ASR | as above, UNMEASURED | as above, UNMEASURED |

RTFs: classical ≈0.007–0.008; SSL GPU fp32 ≈0.0027, fp16 ≈0.001; SSL CPU
≈0.055; MelCNN GPU fwd ≈0.0001 (front-end excluded). Pooled multi-window
participant-level inference costs ≈ (windows × per-clip) serially, or the
batched rates in §2(c) — still ≪1 s for tens of windows on GPU.

## 4. Bottlenecks (ranked)

1. **Feature extraction dominates the classical tier** (~75–80 % of e2e):
   119-feature numpy STFT/mel/MFCC/chroma/F0-autocorr at RTF 0.0065.
   Wav IO (<0.5 ms) and the sklearn head (~2 ms) are noise by comparison.
2. **Resolver waste in the served predictor path**: 2× discarded deep
   heuristic + simple-features + per-call joblib reload (cache bypass
   verified) make served-classical 2.5× direct-classical. Pure plumbing,
   no model change needed to fix.
3. **SSL forward is the whole SSL tier** (266/563 ms CPU; 14/27 ms GPU
   fp32). Everything around it (load 0.3 ms, pooling, head ~2 ms) is ≤10 %.
   GPU fp32→fp16 alone is worth ~3×.
4. **MelCNN's CPU log-mel front-end** (15–17 ms) vs 0.5 ms GPU forward —
   and in a *mixed* numpy+torch CPU process, the first torch op after
   numpy work pays a reproducible **~70–120 ms thread-pool penalty**
   (108.5 ms contended vs 2.9 ms steady for the same MelCNN-5 s forward;
   reproduced in isolation). Thread probe (MelCNN-5 s CPU, n=5, noisy):
   16 thr 6.0 ms, **8 thr 3.0 ms**, 4 thr 5.2, 2 thr 4.7, 1 thr 8.8 —
   default 16 threads on this shared 22-core box is oversubscribed.
5. **Cold start** (§2): 0.14 s (predictor import) to ~6–7 s (torch/transformers
   + checkpoint). Irrelevant warm; fatal to a naive per-call-process design.

## 5. Optimization plan to hold <1 s/clip served (warm it already is)

Ordered by value/effort. Efforts are ESTIMATE person-time (my judgement).

| # | change | expected gain (basis) | effort |
|---|---|---|---|
| 1 | Predictor hygiene: don't pass `model_path` (use mtime cache), skip deep-tier probing unless a trained deep head is configured, dedupe src/bare module double-import | served classical 85–109 → ~35–45 ms/5 s (measured components) | ~0.5–1 d incl. tests |
| 2 | Keep everything resident; warm up at startup (one dummy forward per tier) | removes 1–7 s cold costs from served latency | hours |
| 3 | fp16 GPU SSL encoder (measured 4.5/9.8 ms vs 14.4/27.2 fp32) | ~3× SSL-GPU; served SSL ~12/17 ms | small code change; **gate on dev AUC drift check** (A2/A4) |
| 4 | Feature/embedding caching keyed by (path, mtime, size) — same key discipline as the classical cache — for `extract_features`, log-mel, per-window SSL embeddings | repeated/overlapping windows ≈ free; pooling over an interview becomes incremental | ~0.5–1 d |
| 5 | Share one STFT between classical features and log-mel in the fused CPU path (today both compute their own) | saves ~15 ms/clip fused-CPU | ~0.5 d |
| 6 | Thread hygiene for any CPU torch: `torch.set_num_threads(8)` (probe-best) and/or `OMP_WAIT_POLICY=PASSIVE`/`KMP_BLOCKTIME=0`, or run torch-CPU tier in a separate process from numpy features | removes up to ~100 ms first-op penalty in mixed processes | ~0.5 d config |
| 7 | Batch windows for pooled/offline inference (GPU batch4×5 s measured 10.6 ms/clip vs 14.4 BS=1; larger batches help more — A4 B=16: 7.4 ms/win amortised) | throughput, not single-window latency | small–medium |
| 8 | GPU log-mel (torch STFT) for the MelCNN tier | MelCNN-GPU 16 ms → ~2–3 ms (front-end bound today) | ~1 d |
| 9 | ONNX export of SSL encoder | **ESTIMATE only here**: export currently impossible in torch env (`onnx` package missing) and ORT exposes CPU-only providers (no CUDA EP) — install `onnx` + `onnxruntime-gpu`, export dynamic-time encoder, expect roughly 0.7–1.3× of eager fp16 at BS=1 (launch-bound; unverified). Real value is CPU deployment + process isolation, not GPU BS=1 speed | 1–2 d + validation |
| 10 | int8 quantization (dynamic CPU int8 / ORT int8) | **ESTIMATE**: typically ~2–4× CPU linear-layer speedup, some embedding drift; unnecessary for <1 s (CPU fp32 SSL is already 266 ms/5 s, GPU fp16 ~12 ms). Only pursue for CPU-only bulk pooling, and only after dev-AUC validation of drift | 1–3 d incl. validation; **defer** |
| 11 | Streaming: non-overlapping 5 s windows (hop = window), running-mean pooled embedding updated per window from cache (item 4) → per-update latency = the §3 per-clip numbers, update every 5 s of audio. Hop 1 s on 5 s windows costs 5× compute (window/hop): GPU fp16 fine (5×4.5 ms), CPU fp32 not real-time (5×266 ms per 1 s hop) — CPU streaming must use hop ≥ window or fp16/GPU | design choice, see arithmetic | 1–2 d (buffer + running pool) |

**Fastest accurate configuration (latency side; accuracy per A2):**
SSL-only on GPU fp16 (~12 ms/5 s served-est) if A2 finds SSL-only accuracy
sufficient; otherwise fused GPU fp16 (~40 ms/5 s: classical extract 31.9 ms
CPU + SSL fp16 4.5 ms GPU + heads) — note the *classical numpy extraction
then dominates the fused GPU budget*, so item 5 / a faster extractor is the
next lever, not the encoder. CPU-only fallback: direct classical (30–42 ms)
or MelCNN steady-state (~18 ms) — both need no GPU and no downloads.

## 6. Reconciliation with Agent A4's measured primitives (training_eta.md)

Relayed by orchestrator; disagreements stated explicitly.

- **Feature extraction 10 s = 65 ms — AGREE.** Ours: 65.5 ± 18.9 ms (conda),
  69.0 ± 26.0 ms (torch env), numpy fallback backend in both (librosa absent
  in both — verified, not assumed). A4's RTF 0.0149 *on a 300 s joined clip*
  vs our per-clip RTF 0.0066: **disagree by ~2.2× for long joined clips**
  (hypothesis, not directly re-measured here: joined whole-interview
  extraction materialises frame×2048 matrices for ~9,400 frames — memory
  pressure superlinearity — whereas 5–10 s clips are linear, RTF constant
  across 5→10 s in our data). Serving uses 5–10 s clips, so per-clip RTF
  applies; recommend per-window extraction + pooling over joined extraction
  for interviews.
- **wav2vec2 single-window 11.4 ms/10 s — DISAGREE with our fp32 BS=1
  (27.2 ± 2.2 ms), AGREE with our fp16 BS=1 (9.8 ± 0.8 ms) within ~15 %.**
  Batched: A4 B=16 amortised 7.4 ms/win (136 win/s) vs ours batch4×5 s
  10.6 ms/clip amortised (fp32) — same order, ours slower (smaller batch,
  fp32). Likely causes of the fp32 gap: precision (fp16 vs fp32, worth
  2.8× here), possible SDPA/inference-mode settings, sync-per-call latency
  timing (ours) vs throughput timing, and swarm GPU/CPU contention during
  our runs (loadavg 5–10). Our fp32 BS=1 number reproduced twice (isolated
  probe 28.5 ms mean n=3; script 27.2 ms). **Planning adopts the
  conservative local BS=1 fp32 numbers** (27 ms/10 s): the <1 s conclusion
  holds under either agent's numbers (37× vs 88× headroom).
- **Warm fused ~27 ms classical (5 s) to ~60–110 ms fused — AGREE within
  band.** Ours: classical cached e2e 30.2 ms (torch env) / 41.8 ms (conda)
  at 5 s; component-sum fused GPU ≈47 ms/5 s; current predictor-as-served
  85–109 ms/5 s (top of A4's band, explained by the verified double-heuristic
  waste in §2b — after fix #1 above it should sit at ~40 ms).
- **LR CV 5×3 seeds 0.59 s** — training-side primitive; no conflict
  (head-only inference here is ~2 ms).
- **A4 risk R3 (librosa → pyin backend switch, 10–100× slower + different
  feature values): NOT hit in this benchmark** — librosa is installed in
  neither env, so no number here secretly uses pyin. It remains a live
  deployment risk: `_features_librosa` calls `librosa.pyin` (then piptrack,
  then autocorr fallback), so `pip install librosa` in a serving env would
  silently switch backend *and* feature values vs whatever the model was
  trained on. Pin the backend explicitly in training/serving configs and
  re-benchmark + re-validate AUC if librosa is ever introduced. Do not
  install it into the serving env as a drive-by.

## 7. Caveats

- Synthetic tones, not speech: absolute ms for F0-heavy paths may differ
  ±tens of % on real speech; frame-count-driven paths (FFT/mel/CNN/SSL
  forward) are content-independent.
- Random-weight SSL/MelCNN: timing transfers, outputs meaningless; real
  checkpoint load cost is ESTIMATE (§2 cold start).
- CPU numbers carry swarm-contention noise (loadavg 5–10; stds in JSON).
  Re-run on a quiet box before quoting CPU ms to ±10 %.
- ASR, ONNX-GPU, and int8 numbers are labelled ESTIMATE/unmeasured
  throughout — none were measured here, by design (no installs/downloads
  this round). Any "<1 s including ASR" claim must wait for a post-install
  measurement.
- The classical model timed is the synthetic-fixture logistic regression
  (46 KB). A future RF/HGB classical model would change head/load costs
  (extraction cost unchanged); re-time the head+load rows then.

*Files: `scripts/bench_inference_v2.py` (benchmark, both envs),
`analysis_v2/benchmark_results.json` (raw measured + labelled estimates).
Edit scope respected: only A3 paths touched. No training, no downloads.*
