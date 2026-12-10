# RECOMMENDATION for Agents 2–5 — build this, in this order (1 page)

Basis: `research/github_survey.md` (all URLs fetched 9 Dec 2026). Contract interface is
`predict_audio(wav) -> {depression_prob, depression_label, phq8_regression,
sentiment{valence,arousal,label}, confidence, model_name, disclaimer}`. Dataset may be
absent locally: auto-discover, else synthetic-wav smoke path; **never claim real metrics
on synthetic/absent data.**

## The one-paragraph decision
Ship a **participant-level classical baseline first** (aggregated librosa prosody/MFCC
functionals → regularised logistic/SVM/RF), then a **frozen-SSL-embedding probe**
(wav2vec2/HuBERT/WavLM mean-pooled windows → same classical heads), then **participant-only
text** (TF-IDF/SBERT from transcripts in training; Whisper ASR at inference). Partial
fine-tuning/LoRA only if the frozen probe beats classical on dev. Late-fuse probabilities.
Rationale: N=107 train speakers (30 positives) cannot support end-to-end deep training —
the best official-split GitHub result (SepidehNorouziMotlagh) is AUC 0.578, while famous
96% numbers use segment-random leakage (Huang) or Ellie shortcuts (Burdisso). Honest
small numbers + correct splits beat inflated ones, every time.

## Agent 2 — Data + Features (`src/data/`, `src/features/`)
- Discover: `$DAIC_WOZ_PATH` → `./data/raw` → `./data` → `~/Downloads`/`~/projects/**`
  (CONTRACT). Parse split CSVs dynamically; assert 107/35/47 if AVEC2017 files found;
  **recompute `y=(PHQ8≥10)` from score** (ID 409 binary is wrong in some copies);
  official `test_split…csv` has **no labels** — handle gracefully.
- Participant-only audio: transcript timestamps, speaker=Participant only, drop
  `scrubbed_entry`/`<1s`/near-zero, 50 ms pad; flag bad sessions 318/321/341/362
  (sync), 373/444 (interruptions), 451/458/480 (missing Ellie part).
- Outputs: per-participant wav+manifest, segment table (id,start,stop,text),
  participant feature row (MFCC/prosody/spectral/pause stats; optional eGeMAPSv02 or
  COVAREP if present — name/version recorded). Group key = Participant_ID everywhere.

## Agent 3 — Classical ML (`src/models/classical.py`) — the guaranteed deliverable
- Participant-level (n≈107) binary + PHQ regression. Logistic(balanced)/SVM/RF/
  HistGB-or-XGB-if-present; scaler+selection inside CV; repeated stratified CV + official dev.
- Report AUC, F1(positive), balanced acc, confusion, MAE/RMSE/**R² vs mean predictor**,
  mean±std over seeds; threshold from dev/inner-CV. Per-gender breakdown if gender column exists.

## Agent 4 — Deep Audio + Text (`src/models/deep_audio.py`, `text_sentiment.py`)
- Deep audio v1 = **frozen** wav2vec2-base / HuBERT-base / WavLM-base-plus, 5–10 s windows,
  mean-pool (block 8/10 if cheaply available), participant-mean → logistic/SVM head.
  Adopt only if it beats Agent 3 on dev under identical splits; then try last-2–4-block
  unfreeze or LoRA r=8, ≥3 seeds, seed-ensemble. Whisper encoder = optional diversity only.
- Text: **participant turns only** (Ellie ablation once, documented, never shipped).
  TF-IDF(1–2 word + 3–5 char) baseline; optional SBERT mean embeddings. Inference via
  Whisper ASR; ASR missing ⇒ acoustic-only + lower confidence.
- Sentiment proxy (separate head, never trained on PHQ): arousal from energy/speech-rate/
  F0-variability; valence from ASR-text lexicon else neutral/low-confidence. Label it a
  proxy — depression (2-week PHQ-8 symptoms) ≠ momentary sentiment.

## Agent 5 — App + Eval + Integration (`app/`, `src/evaluation/`)
- `predict_audio`: degrade gracefully tier-by-tier (deep→classical→acoustic heuristics);
  late-fuse calibrated probs; p∈[0.35,0.65]⇒`uncertain`; always emit disclaimer.
- Eval page shows split audit (IDs per fold, no speaker overlap), positive counts,
  per-gender metrics, mean-predictor baseline, and a leakage-ablation warning box.
- Tests: synthetic-wav smoke (contract keys/types/ranges), split-disjointness unit test,
  missing-dep import test. README states verified facts + limits from the survey §2/§7.

## Hard DON'Ts
No random segment splits · no Ellie audio/text features · no gender feature ·
no RAVDESS/CREMA-D-as-depression training · no LLM-summary stack in v1 ·
no test metrics without legitimate local labels · no clinical/diagnostic claims ·
no dataset download-circumvention (USC agreement route only).

## Acceptance
`predict_audio(synthetic.wav)` returns valid contract dict offline; on real data,
identical participant splits across classical/deep/text, dev metrics with CIs/seeds,
and a written leakage sanity check. That — not a headline % — is success.
