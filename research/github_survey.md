# DAIC-WOZ Speech Depression — GitHub & Literature Survey (Agent 1, RESEARCH ONLY)

Fetched/verified this session: **9 Dec 2026** (system date). Every URL in §9 was fetched
this session (webfetch, except the USC documentation PDF: `curl` + `pdftotext`). Metrics are
quoted **only** where they appear on the fetched page/paper and are labelled
`(README-claimed)`, `(paper, Table …)`, etc. Stars/forks/commits are as shown on the fetched
GitHub page that day. No models or app code were built by Agent 1.

---

## 1. Executive takeaways

1. **Trust the honest negative result over the 96% headlines.** The most credible recent
   GitHub experiment with official participant-disjoint splits (SepidehNorouziMotlagh, §4.2)
   gets best test **AUC 0.578 / F1 0.400** with wav2vec2/Whisper — and says so plainly.
   The famous 0.9649 accuracy (Huang et al. 2024) comes from a **random 6:2:2 re-split of
   merged audio segments**, not a speaker-disjoint split (paper, §"Redivision of dataset"),
   so segments of the same speaker appear in train and test.
2. **Participant-only is non-negotiable.** Ellie's prompts alone can reach macro-F1 ≈0.88–0.90
   on dev (Burdisso et al. 2024; idiap repo) — a shortcut, not a screening signal. The same
   warning applies to audio: cut segments by **Participant** transcript timestamps only.
3. **Leakage inflates validation, then test collapses.** Danylenko & Unold (2026, fetched
   full text + code repo): with utterance-level leakage, audio validation R² −0.25 → +0.26
   and MAE 4.98 → 3.60, while held-out test got *worse*. Without leakage their model was
   worse than a mean predictor (negative R²). Report R²/MAE **against a mean-predictor
   baseline**, repeated seeds, participant-level folds — or the numbers mean nothing.
4. **Frozen SSL embeddings + a classical head is the right-sized deep model for N≈107 train
   speakers.** Wu et al. (2023, fetched HTML) show mid/late layers (WavLM block 8, HuBERT
   block 10, wav2vec2 block 6–8) carry the signal; full fine-tuning on 107 speakers mostly
   overfits (SepidehNorouziMotlagh runs 4–9 all predict "not depressed" at threshold 0.5).
5. **Text helps, but only participant text, and ASR text is usable.** Wu et al.: RoBERTa on
   ASR hypotheses F1-avg 0.599 vs 0.635 on reference transcripts (dev, paper Table 3);
   concatenating ASR text with speech SSL beats either alone (0.756 avg, Table 4).
   This justifies a Whisper-ASR text branch behind graceful degradation — not an LLM stack.

---

## 2. DAIC-WOZ — verified facts

Sources verified this session: USC project site `dcapswoz.ict.usc.edu`, the official
`DAICWOZDepression_Documentation.pdf` (curl+pdftotext), Lau et al. 2023 (PMC10308283),
Huang et al. 2024 (PMC11637030), Danylenko & Unold 2026 (MDPI full text).

| Fact | Verified value | Source |
|---|---|---|
| Interviews | 189 sessions, IDs 300–492, excluded 342, 394, 398, 460 for technical reasons | Official PDF; Huang Table 2 |
| Session length | 7–33 min, average 16 min | USC site |
| Interviewer | Animated virtual interviewer "Ellie", Wizard-of-Oz (human-controlled from another room) | USC site + PDF + papers |
| Audio | `XXX_AUDIO.wav`, 16 kHz, headset mic (Sennheiser HSP 4-EW-3), **scrubbed** (identifiable spans zeroed); may contain Ellie bleed-over → use transcript timestamps to keep participant speech | Official PDF §2 |
| Transcript | `XXX_TRANSCRIPT.csv`, **tab-separated** `start, stop, speaker, value`; `xxx` = unrecognisable; `scrubbed_entry` = redacted (zeroed in audio/features); `<peop>` = cut-off annotation; speech overlap = overlapping timestamps; Ellie utterances after ID 363 have generated IDs like `yeah3 (yeah)` | Official PDF §3; Huang Table 3 (example rows) |
| Pre-extracted audio features | `XXX_COVAREP.csv` at 100 Hz (every 10 ms): F0, VUV, NAQ, QOQ, H1H2, PSP, MDQ, peakSlope, Rd, Rd_conf, MCEP_0–24, HMPDM_0–24, HMPDD_0–12. **VUV=0 ⇒ F0/glottal values must not be used.** Scrubbed entries = 0. `XXX_FORMANT.csv`: first 5 formants | Official PDF §4 |
| Visual features (ignore for this audio project) | `XXX_CLNF_*` OpenFace outputs (68 landmarks, AUs, gaze, pose, HOG) | Official PDF §1 |
| PHQ-8 target | 8 items × 0–3, total **0–24**; severity cutpoints 5/10/15/20; **binary label = PHQ8 ≥ 10** | Lau §2.1; Official PDF (split-file description) |
| Sex counts (189) | Male 102, Female 87 | Huang Table 2 |
| **Official splits** | **train 107 / dev 35 / test 47 = 189**, participant-disjoint | Lau §2.1 ("57%, 19%, 25%"); Huang Table 2; Danylenko §3 ("standard DAIC-WOZ split … 107/35/47") |
| Split CSVs | `train_split_Depression_AVEC2017.csv` and `dev_…csv`: Participant_ID, PHQ8 binary, PHQ8 score, gender, per-item PHQ-8 responses. **`test_split_Depression_AVEC2017.csv`: Participant_ID + gender only — no PHQ labels in the official test file** | Official PDF |
| Train/dev positives | Train 30/107 depressed, dev 12/35 depressed (Wu et al. §2.2, fetched HTML). SepidehNorouziMotlagh (fetched README): test 47 = 14 depressed / 33 not. Binaries in some community copies contain an error: ID 409 has PHQ-8=10 but binary 0 (Bailey `daic_woz_process` README) → **recompute binary from PHQ8 score, don't trust the column blindly** | Wu; Sepideh README; Bailey README |
| Known bad/problem sessions | 373 interruption ~5:52–7:00; 444 phone interruption ~4:46–6:27; 451/458/480 missing Ellie transcript part (participant still present); 402 video cut ~2 min early (Official PDF). Bailey repo adds: pre-interview researcher interaction in every file to remove; 318/321/341/362 transcripts out of sync with audio | Official PDF; Bailey README |
| Questionnaires beyond PHQ-8 | Participants completed PHQ-8, PTSD Checklist, PANAS, STAI etc. (Danylenko §4.1, fetched). **But the AVEC2017 depression split CSVs per the official PDF contain PHQ-8 + gender only** — Agent 2 must discover columns at runtime, not hard-code a PTSD label | Danylenko §4.1 vs Official PDF |
| E-DAIC (extended) | USC site (fetched): extended version used for **AVEC 2019**, available on request; site says its detailed documentation was still being created. Do not assume DAIC-WOZ split files apply to E-DAIC | USC site |
| Access / licence | **Restricted. Official route only:** USC ICT "Apply Now" — complete/sign/submit form; academics & non-profit researchers only; academic email only (USC site). SepidehNorouziMotlagh README (fetched): non-commercial research only, no redistribution, own EULA authorisation required, dataset/derived files excluded from repos. **This survey gives no download-circumvention instructions.** | USC site; Sepideh README |

**Split-count discrepancy resolved:** some secondary snippets say test=56 (that mixes the
189-session DAIC-WOZ with the 275-session E-DAIC). Every primary source fetched here agrees
on **107/35/47 for DAIC-WOZ**. Agent 2 should still read the local split CSVs and assert.

---

## 3. Comparison table — GitHub repos (all fetched this session)

Legend: Metrics column shows only numbers actually on the fetched page, with source.
"split?" = whether the fetched page proves participant-disjoint evaluation.

| Repo (stars/forks/commits) | Approach / features / model | Metrics on page (source-labelled) | Licence (visible) | Runnable / modern? |
|---|---|---|---|---|
| **SepidehNorouziMotlagh/daic-depression** (0★, 0 forks, 2 commits) | Participant-only concatenated audio (transcript timestamps, scrubbed dropped, ≥1 s, 50 ms pad); wav2vec2-Base & Whisper-Small; 9 configs: full/partial FT, frozen probe, layer aggregation, LoRA r=8; 10 s windows/5 s stride; official AVEC2017 splits | Test (47; 14+/33−): best **AUC 0.578** (frozen wav2vec2), best **F1 0.400** (aggregated linear probe), best Whisper AUC 0.541 (LoRA); runs 4–9 F1=0 at 0.5 (all-negative) — `(README results table)` | None visible; README states research/EULA terms, dataset excluded | **Most trustworthy deep-audio repo here.** `requirements.txt`, `src/`, `training/`; needs own authorised data + `.env` paths. Code-review target #1 |
| **adbailey1/DepAudioNet_reproduction** (82★, 16 forks, 37 commits) | DepAudioNet (Ma et al. AVEC2016): mel-spectrogram or raw audio → CNN-LSTM; gender-aware configs from EUSIPCO'21 gender-bias paper | Validation set: mel F1-avg **0.627–0.634**, raw **0.648–0.658** (README results tables, lr-factor variants) | None visible | Old but real: Ubuntu 18.04, conda `environment.yml`. Use for **ideas/configs**, don't paste deps. Pairs with `daic_woz_process` |
| **adbailey1/daic_woz_process** (73★, 20 forks, 28 commits) | Pre-processing framework: cleans known DAIC errors (§2), extracts raw/log-mel/power/MFCC/Word2Vec to HDF5 + `summary.pickle`/`meta_data.npy` | No headline metrics (preprocessing only) | None visible | Ubuntu 18.04-era; still the best public checklist of DAIC data errors. Agent 2: follow its error list, write fresh code |
| **vijaysumaravi/USSD-depression** (8★, 0 forks, 8 commits) | Speaker-disentanglement (AAAI-ML4CMH'24) built on DepAudioNet framework: **ComparE16** (openSMILE) participant features + Word2Vec text; fusion notebook. Pretrained weights via external Google Drive link in README (**not fetched → unverified**) | **No metrics on fetched README** — do not quote numbers for this repo | **CC0-1.0** | Needs openSMILE + DepAudioNet prep; `python -m run` in `daic_woz_data_prep`. Conceptually valuable (privacy/speaker leakage), heavy to port |
| **chanjunweimy/FYP_Submission** (37★, 5 forks, 22 commits) | AVEC2016 classical: pyAudioAnalysis features (mean ZCR, energy entropy, spectral spread/entropy, MFCC, chroma deviation) + AdaBoost etc.; classification + PHQ regression | README abstract: *"mean F1 of 0.82 and RMSE of 6.43"* on dev, vs baselines F1 0.5 / RMSE 6.74 `(README-claimed)` | None visible | **Not modern:** Python 2.7.12, Windows batch scripts, SoX/FFmpeg. Historical baseline design only |
| **Sowmyamaakam/Speech-Based-Depression-Detection** (0★, 0 forks, 3 commits) | Reproduction of Huang et al. 2024: wav2vec2-Base, frozen encoder, adaptive avg-pool, dropout 0.1, linear head; merges 5 participant segments; **6:2:2 random split** (README Data Processing) | README claims *"~96.49% accuracy and 0.9313 F1"* — **traced to Huang's segment-random split (§5.1); not a speaker-generalisation estimate. Dropped as evidence** | None visible ("as-is, research/educational") | Modern-ish (torch cu118, HF transformers). Single script; reuse structure, **replace the split** |
| **HXS572/Depression_Recognition** `@Code` branch (0★, 2 watching, 2 commits) | Original authors' code for Huang et al. 2024 (`Model training code/`, `Preprocessing code/`) | No README/metrics/licence on fetched Code-branch page | None visible | Code exists (fetched tree listing); no runnable documentation visible. Cite the paper, not this repo's numbers |
| **laraibfiroz/multimodal-depression-detection** (0★, 0 forks, 22 commits) | RoBERTa-base (text) + wav2vec2-base (audio), 768→256 projection, element-wise-add fusion, mostly-frozen encoders, weighted BCE, 3-fold stratified CV | README *"Final Results: Accuracy 88.8%, F1 83.6%, ROC-AUC 91.6%"* `(README-claimed)` — **participant-disjointness and Ellie inclusion not specified on page → unverified protocol. Dropped as benchmark evidence** | **MIT** | PyTorch/HF/librosa, Python 3.8+; single script `multimodal_depression_detection.py`. Architecture sketch is reusable; metrics are not |
| **mohima-mimino11/nlp-daicWoz-depression-detection** (2★, 0 forks, 8 commits) | Text-only notebooks: TF-IDF (word+char) ± SBERT `all-MiniLM-L6-v2` (SVD→200) + behavioural features (TextBlob polarity/subjectivity, speech rate…); SVM/XGBoost/BERT-focal/ensembles; **Participant and Ellie analysed separately** | **No numeric results in fetched README** (outputs are PNGs/`summary.txt` artifacts in repo layout) | None visible ("research purposes"; dataset needs USC licence) | Jupyter notebooks, NLTK; feature recipes reusable, needs rewrite into `src/` |
| **idiap/bias_in_daic-woz** (20★, 1 fork, 31 commits) | InducT-GCN text models (NAACL ClinicalNLP'24 companion); Ellie-only vs Participant-only ablations; checkpoints + Optuna DBs shipped | Dev (35; 23 neg/12 pos): Ellie-only macro-F1 **87.76%**, Participant-only **84.93%**, ensemble **90.29%** `(README eval output)` — deliberately exploiting Ellie bias to prove the point | **Apache-2.0** | Conda env; niche GCN. **Do not replicate Ellie-half; cite as the leakage proof** |
| **querodormir/HuBERT_Depression_Detection** (1★, 0 forks, 3 commits) | **E-DAIC** (not 189-DAIC-WOZ) + CMDC: HuBERT-base layers 6–9 mean-pooled → LogisticRegression (balanced); 3 s sliding windows, downsampled segments | README table L6: EN **F1 0.74 / Acc 0.803 / AUC 0.883**; MIX 0.801/0.833/0.919 `(README-claimed)`. Overview also claims ">90% accuracy … zero-shot" — inconsistent with its own EN table; **segment-level splitting proof absent → treat as unverified** | None visible | Modular scripts (extract/classify/preprocess); A100 used, ≥8 GB VRAM suggested. Layer-choice idea (L6) is useful; numbers are not DAIC-WOZ-comparable |
| **MishaSadeghi/cross-corpus-llm-speech-depression-detection** (1★, 0 forks, 14 commits) | German 252-participant corpus + E-DAIC: XLSR-53 audio (6144-D) + openSMILE eGeMAPSv02 (200-D); text = Llama summary + 11 targeted Q&A → DepRoBERTa probs = 14-D vector; nested CV; pyannote diarisation for its German set | **No metrics on fetched README** | None visible | Modern stack (torch≥2, transformers≥4.35, xgboost/lightgbm/catboost/shap) but every script needs `CONFIGURE_ME/…` paths replaced; gated pyannote/HF models. **LLM-summary branch = stretch goal only (§6)** |
| **takeisika/daic-woz-trimodal-model** (4★, 0 forks, 23 commits) | wav2vec2 audio + OpenFace CLNF vision + OpenAI o1-pro LLM text classification; notebooks only | No metrics table on fetched README; README describes `huang2024_vocal_only_leakage_check.ipynb` claiming Huang-style accuracy *"collapse from 96–100% to ≈60%"* without speaker leakage `(README-claimed, notebook not executed here)` | **MIT** | Notebooks; needs OpenAI API + OpenFace. Leakage-check pattern is valuable; trimodal stack is out of scope for this project |
| **Kowd-PauUh/ml-in-depression-estimation** (4★, 0 forks, 458 commits) | Official code for Danylenko & Unold 2026 systematic review: leakage vs no-leakage experiments (audio/text/combined), mean-predictor baseline, Docker/MLflow | Paper numbers in §5 (fetched MDPI full text) | None visible on fetched page (see `CITATION.cff` in tree) | Dockerised reproduction scripts exist (layout fetched). **Do not use its data-download scripts** — dataset via USC agreement only (§2) |
| **Hein-HtetSan/depression-analysis-model** (4★, 1 fork, 45 commits) | openSMILE eGeMAPSv02 functionals (88) → XGBoost, Streamlit app | README: AUC 0.90 / Acc 85% — **on RAVDESS acted emotions labelled as "depression", NOT DAIC-WOZ. Dropped as depression evidence** (§8) | None visible | Working app pattern (joblib pickle + librosa/openSMILE inference). Cite only as a cautionary example of emotion≠depression |
| **NoumanAfzal54/Depressiondetectionsystem** (1★, 0 forks, 12 commits) | MFCC/spectral (librosa) + 20 video frames → DenseNet201 (Keras), Gradio/HF Space; claims DAIC-WOZ fine-tuning | **No metrics on fetched README** | **Apache-2.0** | `.keras`/`.h5` weights + `scaler.pkl` in repo. Video/DenseNet path not recommended for an audio-first project |

No fetched repo has both (a) modern runnable code and (b) a trustworthy participant-disjoint
benchmark number — except SepidehNorouziMotlagh on (b). That gap defines this project's job:
ship a clean, correctly-split pipeline and report whatever it honestly gets.

---

## 4. Per-project notes (grouped)

### 4.1 Classical audio (Agent 3's ancestors)
- **DepAudioNet reproduction (Bailey)** is the canonical CNN-LSTM-on-mel/raw baseline
  (Ma et al., AVEC 2016). Its README tables (validation F1-avg 0.627–0.658) are the honest
  scale for segment CNNs. Its companion paper is the gender-bias analysis
  (Bailey & Plumbley, arXiv:2010.15120, fetched abstract: gender bias in DAIC-WOZ can lead
  to over-reported performance; redistribution/raw-audio mitigation helps). **Lesson for
  Agent 3/5: always report metrics by gender when the split CSV provides it; never feed
  gender as a feature and call the result acoustic.**
- **FYP_Submission (Chan)** shows the pre-deep recipe — aggregated MFCC/prosody functionals +
  AdaBoost/RF/SVM feature selection — and targets PHQ-8 *regression* (RMSE) alongside F1.
  The stack is Python 2.7/Windows; the *design* (participant-level aggregated functionals,
  regression + classification heads) is exactly Agent 3's Tier 1.
- **USSD-depression (Ravi et al.)** extracts openSMILE **ComparE16** features for participant
  audio only and fuses with a Word2Vec text model — the principled pre-SSL fusion pattern.
  Its speaker-disentanglement framing also motivates Dumpala's speaker-embedding result (§5).

### 4.2 Deep audio — SSL fine-tuning / probing (Agent 4's ancestors)
- **SepidehNorouziMotlagh/daic-depression** is the calibration anchor: participant-only
  concatenation (scrubbed removed, <1 s dropped, 50 ms padding, near-zero-energy filtered,
  ≈2.6 GB / 188 participants / 2–10 min per person per README), official splits,
  10 s/5 s windows, class-weighted and LoRA variants — best test AUC **0.578**. Runs that
  look "trained" can still collapse to all-negative at threshold 0.5 on 14 positives.
  **Agent 4 must tune/report threshold on dev, report AUC + F1 + confusion matrix, and
  average ≥3 seeds.** Its preprocessing (`src/preprocess.py` described in README) is the
  template for Agent 2's participant-audio extraction.
- **Sowmyamaakam + HXS572 (Huang et al. 2024)** wav2vec2-base frozen-encoder recipe is
  simple and modern, but the paper's own §"Redivision of dataset" randomly re-splits
  6,545 merged segments 6:2:2 (seed 103) — same speakers in train/test. Binary accuracy
  0.9649 / multi-class 0.9481 (paper Table 5) therefore measures speaker recognition as
  much as depression. Reuse the *architecture* (frozen encoder → pooling → dropout → linear),
  replace the split with official participant splits.
- **querodormir HuBERT repo**: frozen layer embeddings + logistic regression is the cheapest
  deep probe; its L6 peak echoes Wu et al.'s block-wise analysis. But it is E-DAIC + CMDC,
  segment-downsampled, with no participant-split proof on the page — borrow the recipe,
  not the numbers.

### 4.3 Text (Agent 4's text branch ancestors)
- **mohima-mimino11 notebooks**: TF-IDF±SBERT+behavioural features, SVM/XGB/BERT-focal
  ensembles — a useful feature menu (incl. speech-rate/response-time from timestamps), but
  it analyses Ellie text too. Under Burdisso, Ellie-half results must be quarantined as an
  ablation, never fused into the shipped model.
- **idiap/bias_in_daic-woz**: the definitive Ellie-shortcut demonstration (Ellie-only
  87.76% > Participant-only 84.93% macro-F1 on dev-35, ensemble 90.29%). Also ships real
  text-only checkpoints — still do not ship Ellie features in `predict_audio`, which has
  no Ellie at inference anyway.
- **Lau et al. 2023 (paper, §5.4)**: text-only dual encoder (prefix-tuned RoBERTa +
  frozen sentence-transformer, BiLSTM-attention over question–response pairs) reports test
  RMSE 4.67 / MAE 3.80 — but its units are QR pairs (question included). Danylenko's review
  notes all three included text studies incorporate interviewer prompts. Treat Lau's number
  as an upper bound contaminated by the same shortcut, not a target to chase.

### 4.4 Multimodal / LLM (Agent 5 fusion ancestors — mostly stretch)
- **laraibfiroz**: clean RoBERTa+wav2vec2 add-fusion sketch, MIT licence, but page metrics
  lack protocol proof. Borrow only the "project both to 256-D, add, small head, weighted
  BCE, freeze most layers" shape.
- **MishaSadeghi**: the most modern multimodal pipeline (XLSR-53 + eGeMAPSv02 + LLM
  summary/Q&A → DepRoBERTa, nested CV done right — DepRoBERTa fine-tuned *inside* each
  fold). Also the heaviest: LLM serving, gated diarisation, placeholder paths everywhere.
  For this project: copy its **eGeMAPSv02 + XLSR embedding extraction** idea; defer LLM.
- **takeisika trimodal**: wav2vec2 + OpenFace + o1-pro. Out of scope (video + paid LLM),
  except its leakage-check notebook pattern — Agent 5 should include an equivalent
  "segment-random vs participant-split" sanity ablation in evaluation docs.

### 4.5 Cautionary / excluded as evidence
- **Hein-HtetSan**: RAVDESS acted emotions relabelled depressed/not — emotion ≠ depression.
  Its openSMILE→XGBoost app skeleton is fine engineering; its AUC 0.90 says nothing about
  PHQ-8 screening.
- **NoumanAfzal54**: DenseNet201 audio-video fusion with no metrics/protocol on page;
  CREMA-D pretraining mention conflates emotion corpora with clinical labels.

---

## 5. Key papers & methods (fetched full texts / abstracts)

### 5.1 Handcrafted features: eGeMAPS / COVAREP / ComparE
- **COVAREP** ships *inside* DAIC-WOZ (`XXX_COVAREP.csv`, §2) — free features, but respect
  VUV masking and scrubbed zeros. Dumpala et al. compress COVAREP to 444-D statistics
  (mean/max/min/std/skew/kurtosis) and openSMILE IS09 to 384-D (paper Methods, fetched).
- **eGeMAPS** (openSMILE): Hein-HtetSan uses eGeMAPSv02 functionals (88 features, README);
  MishaSadeghi uses eGeMAPSv02 LLDs aggregated to 200-D (README). These are *different*
  representations — Agent 2 must pick one, name it precisely, and never mix feature names.
- **ComparE16** (USSD repo) is the AVEC-era large feature set DepAudioNet-style models used.
  For a first release, librosa functionals (MFCC/prosody/spectral) + optional precomputed
  COVAREP are enough; openSMILE is an optional dependency (contract: graceful import-fail).

### 5.2 wav2vec2 / HuBERT / WavLM representations (Wu et al., ICASSP'23; arXiv:2305.12263, fetched HTML)
- Base models (12 blocks, 768-D, ~95M): `facebook/wav2vec2-base`, `facebook/hubert-base-ls960`,
  `microsoft/wavlm-base-plus` (footnotes in fetched HTML). Utterance mean-pool → 2×128-D
  Transformer depression block (0.3M params).
- **Block matters**: frozen-SSL dev F1-avg peaks at WavLM block 8 (0.700), HuBERT block 10
  (0.667), wav2vec2 block 8 (0.627) (Table 1). Emotion-recognition (AER) fine-tuning shifts
  peaks later and helps (WavLM-AER block 10: 0.720 avg / 0.769 max).
- **ASR transfer is real**: wav2vec2-ASR WER on DAIC-WOZ = **40.9%** (paper §4) — modern
  Whisper will differ, but expect noisy transcripts. ASR-text RoBERTa alone: F1-avg 0.599
  vs 0.635 reference; ASR-text + wav2vec2-ASR layer-6 concat: 0.648 (Table 3).
- **Ensembles**: speech-only 3-model vote F1-avg 0.800; +AER +ASR-text ensemble **0.829
  avg / 0.886 max on dev** (Tables 5–6; dev = 35, so ±2 participants ≈ ±6 F1 points).
  Sub-dialogue-shuffle augmentation (M⁺=500) is their anti-sparsity trick (Table 2).
  All dev-set numbers — no test-set claim. Quote them as dev numbers, always.

### 5.3 Speaker embeddings (Dumpala et al., Sci. Rep. 2023; fetched)
- ECAPA-TDNN/x-vector/d-vector speaker embeddings (pretrained, **not** fine-tuned on
  DAIC-WOZ) + openSMILE/COVAREP, LSTM/MK-CNN heads, 5-fold CV *"no speaker overlap between
  folds"* (Methods), 5–6 s participant segments, majority vote / mean score per interview.
- Abstract (fetched): ECAPA+OpenSMILE RMSE **6.01** (DAIC-WOZ) vs acoustic-only worse;
  balanced accuracy **66%** DAIC-WOZ (64% VocalMind). Modest, honest scale.
- Caveat: the fetched Methods text describes DAIC-WOZ as *"219 clinical interviews (154
  healthy, 65 depressed)"* — that count does not match the official 189 (§2). Treat its
  absolute numbers as indicative; the *method lesson* (speaker embeddings carry
  depression-relevant identity-adjacent cues; gender-only baseline far worse: F1(D) 0.16
  vs 0.34) is the durable part. Also longitudinal result: speaker-verification EER rises
  as MADRS difference grows — depression shifts the voiceprint itself.

### 5.4 Text severity regression (Lau et al., Front. Psychiatry 2023; fetched PMC full text)
- 107/35/47 splits (§2), PHQ-8 regression target, QR-pair encoding: prefix-tuned RoBERTa
  (415K tuned params) + frozen `all-mpnet-base-v2` sentence-transformer fused (average,
  warm-start), BiLSTM+attention interview encoder.
- Test (paper Table 4): dual-encoder warm-start **RMSE 4.67 / MAE 3.80**; prefix-only
  5.02/4.17; ST-only 5.32/4.37; AVEC2017 baseline (audio-video) 7.05/5.66 *as tabulated by
  Lau*. Dev numbers are far better (RMSE 3.56) — another dev/test gap warning.
- Pitfall carried forward: QR pairs include Ellie's question. For this project, participant
  responses only, and run the Ellie-ablation once to document the shortcut size.

### 5.5 Bias & leakage literature (the papers that should govern Agents 2–5)
- **Bailey & Plumbley 2021** (arXiv:2010.15120 abstract fetched): gender bias in DAIC-WOZ
  inflates reported performance; redistribution + raw-audio features mitigate.
- **Burdisso et al. 2024** (arXiv:2404.14463 abstract fetched): Ellie-prompt models focus
  on the past-mental-health-history segment and exploit it as a shortcut; intentionally
  exploiting it yields F1 ≈ 0.90 text-only — the highest "result" is the artefact.
- **Danylenko & Unold 2026** (MDPI full text + code repo fetched): systematic review
  (536 → 66 assessed → **5 included**; 92.4% failed ≥1 reproducibility criterion; only
  15.2% had code; 42.4% used interviewer turns; ≥9.1% had subject leakage). Empirical
  demonstration (their Table 2): utterance-level leakage flips audio validation
  R² −0.248→+0.256, MAE 4.978→3.595, while held-out test degrades (R² −0.058→−0.250).
  Their leakage-free MAEs ≈5.0 ≈ the dataset SD (train 5.46) — i.e. **beat-the-mean is
  the bar**, and MAE ≈5 on a 0–24 scale is >20% of range. Adopt their reporting rules:
  repeated runs, test-set (or participant-CV) numbers, R² vs mean predictor, exact
  split/preprocessing disclosure.

---

## 6. Recommended architecture for THIS project

Design constraint (CONTRACT): single entry `predict_audio(wav_path)`, participant speech
only at inference, optional deps must import-fail gracefully, synthetic-wav smoke fallback,
never claim real-data metrics without real data. RTX 4070 Laptop available but **N is
tiny — compute is not the bottleneck; participant count is**.

### Tier 0 — Data & features (Agent 2) — build first, everything keys off it
1. Auto-discover dataset (`$DAIC_WOZ_PATH`, `./data/raw`, … per CONTRACT); parse split CSVs
   dynamically (ID, PHQ8 score, gender if present); recompute `y = PHQ8 ≥ 10`; assert
   official 107/35/47 when those files are found; group key = Participant_ID everywhere.
2. Participant-only segmentation from `XXX_TRANSCRIPT.csv` (tab-separated; drop
   `scrubbed_entry`, `xxx`-only turns, <1 s turns, near-zero energy; 50 ms pad;
   also drop pre-interview researcher talk per Bailey). Emit per-participant concatenated
   wav *and* per-segment manifest (participant, start, stop, text).
3. Flag known-bad sessions (§2) in metadata; never silently train on 318/321/341/362
   sync-suspect alignments without a note.
4. Features (all participant-aggregated: mean/std/p10/p50/p90 over segments):
   - **Core (librosa, always available):** MFCC 1–13 + Δ, log-mel stats, F0 (voiced-only
     via VUV/probability), energy/RMS, ZCR, spectral centroid/rolloff/contrast, pause
     rate & mean pause duration, voiced fraction, speech rate (words/sec from transcript
     during training; from ASR at inference).
   - **Optional (openSMILE eGeMAPSv02 functionals)** if installed — version-name stored
     with features; **optional COVAREP** functionals if `XXX_COVAREP.csv` present.
   - Store one row per participant for classical models + one row per segment for deep models.

### Tier 1 — Classical baseline (Agent 3) — the ship-or-nothing model
- Participant-level matrix (n≈107 train), targets: binary PHQ≥10 **and** PHQ regression.
- Pipelines (scaler/feature-selection **inside** CV): LogisticRegression(balanced),
  SVM-RBF, RandomForest, HistGradientBoosting/XGBoost-if-present. Few, regularised,
  compared on identical folds — no 40-model bake-off on 107 rows.
- Evaluation: official train→dev; plus repeated StratifiedKFold (participant = row) and
  a leakage sanity ablation (segment-random split) reported *as a warning*, per
  Danylenko/takeisika. Report AUC, F1(depressed), balanced accuracy, confusion matrix,
  and for regression MAE/RMSE/**R² vs mean predictor**. Threshold chosen on dev/inner-CV.
- This tier alone satisfies the CONTRACT interface and is the fallback in the app.

### Tier 2 — Deep audio (Agent 4) — frozen SSL probe first, fine-tune second
1. **Frozen embeddings:** wav2vec2-base, HuBERT-base, WavLM-base-plus (HF ids per Wu §5.2);
   extract utterance/window (5–10 s) mean-pooled vectors. Prefer last hidden state for
   v1 simplicity; if the HF API in use exposes hidden states cheaply, also pool block 8
   (WavLM/wav2vec2) / block 10 (HuBERT) per Wu. Aggregate to participant (mean) → Tier-1
   style logistic/SVM head. Expect Sepideh-scale results (AUC ~0.55–0.65); that's fine.
2. **Partial fine-tune (only if Tier-2.1 beats Tier 1 on dev):** unfreeze last 2–4 blocks
   *or* LoRA r=8 (Sepideh runs 6/9 pattern), weighted BCE, dev early-stopping, ≥3 seeds,
   seed-ensemble probabilities. Whisper encoder embeddings are an optional diversity
   member, not the main model (Sepideh Whisper best AUC 0.541).
3. Deep model is adopted only if it beats Tier 1 on the *dev* set under identical splits;
   otherwise the app ships Tier 1 (+text) and documents the negative result.

### Tier 3 — Text & sentiment proxy (Agent 4) — participant voice becomes words
1. **Training text:** participant turns only from provided transcripts. Baseline:
   TF-IDF word(1,2)+char(3,5) → Logistic/SVM (participant-level), per mohima feature menu
   minus Ellie. Optional SBERT (`all-MiniLM-L6-v2`) sentence embeddings averaged per
   participant → same classical head.
2. **Inference text:** `predict_audio` has no transcript → Whisper (base/small, if
   installed) ASR → same text features. ASR failure ⇒ acoustic-only path, lower confidence.
   (Wu's 40.9% WER is the cautionary reference; Whisper should be better, still noisy.)
3. **Sentiment proxy ≠ depression.** Implement a transparent acoustic+lexical proxy:
   - arousal ≈ normalised energy + speech rate + F0 variability (prosodic activation);
   - valence ≈ ASR-text lexicon sentiment if ASR ran, else neutral 0.5 with low confidence;
   - label thresholds are display-only. Depression speech cues (flat affect, slow rate,
   long pauses, low arousal) *overlap* with low-arousal acoustics but PHQ-8 measures
   2-week symptoms (sleep, appetite, concentration…) that a valence score cannot see.
   Never train the sentiment head on PHQ labels; label it "speech sentiment proxy" with
   confidence ≤ the depression head's.

### Fusion & app contract (Agent 5)
- Late fusion: average calibrated probabilities (Tier1, Tier2-probe/FT, Tier3-text-if-ASR);
  weights/threshold fixed on dev, frozen before any test look-in. Probability in
  [0.35, 0.65] ⇒ `"uncertain"` (tune band on dev; document it).
- Missing artifact/dep ⇒ degrade gracefully to the next tier; synthetic-wav smoke path
  always returns the CONTRACT dict with disclaimer `"Research screening only — not medical diagnosis."`
- Evaluation page must show: split sizes, positive counts, per-gender metrics (if available),
  mean-predictor baseline, and the leakage-ablation warning. No clinical claims anywhere.

---

## 7. Pitfalls checklist (mapped to owners)

| # | Pitfall | Evidence (fetched) | Owner / guard |
|---|---|---|---|
| 1 | Segment/row-random splits ⇒ speaker leakage, +0.5 R² phantom | Danylenko Table 2; Huang §Redivision | Agent 2: group=Participant_ID; Agent 5: print split audit |
| 2 | Ellie prompt/turn shortcut (text & audio bleed) | Burdisso; idiap repo; Danylenko 42.4% | Agents 2–4: participant turns only; one Ellie-ablation documented |
| 3 | Tiny N (107 train, 30 positives; dev 35, test 47) ⇒ seed variance swamps model diffs | Wu (20 seeds, F1-std); Sepideh (F1=0 runs) | Agents 3–4: repeated seeds/CV, report mean±std, AUC not just F1@0.5 |
| 4 | Class imbalance 28% positive (train) | Wu §2.2; Sepideh test 14/47 | Balanced weights / weighted BCE; report balanced accuracy + per-class F1 |
| 5 | PHQ≥10 is a screening cutpoint, not diagnosis; borderline 9↔10 flips labels | Lau §2.1 cutpoints; Bailey ID-409 label error | Agent 2: recompute binary from score; Agent 5: "uncertain" band + disclaimer |
| 6 | Gender/speaker-identity shortcuts in embeddings | Bailey & Plumbley; Dumpala gender-baseline | Agent 3/5: per-gender metrics; no gender feature; speaker-disjoint folds |
| 7 | Dev-set overfitting (model selection on 35 people) | Danylenko: only 30.3% report held-out test; Lau dev/test gap | Agents 3–5: freeze choices on dev, report CV + dev, test only if labels legitimately present (`full_test_split.csv` provenance checked) |
| 8 | Official test CSV has **no labels** | Official PDF | Agent 2: handle missing PHQ in test; Agent 5: never fabricate test metrics |
| 9 | Scrubbed/sync/broken sessions corrupt features | Official PDF notes; Bailey error list | Agent 2: drop/flag per §6 Tier 0 |
| 10 | Emotion corpora (RAVDESS/CREMA-D) ≠ depression | Hein-HtetSan, NoumanAfzal pages | All: no acted-emotion training data presented as clinical evidence |
| 11 | Depression ≠ sentiment | §6 Tier 3 reasoning; contract | Agent 4: separate heads, separate confidence |
| 12 | LLM/DepRoBERTa leakage if fine-tuned outside folds | MishaSadeghi README (nested-CV warning) | Agent 4: inside-fold only — or skip LLM in v1 |

---

## 8. Dropped / unverifiable claims (explicitly NOT used as evidence)

| Claim seen in search snippets or READMEs | Why dropped / downgraded |
|---|---|
| "wav2vec2 reaches 96.49% accuracy / F1 0.9313" (Sowmyamaakam README; Huang abstract) | Traced in fetched paper to **random segment re-split** (6:2:2, seed 103). Valid only as leakage demonstration. |
| "Multimodal RoBERTa+wav2vec2: Acc 88.8%, F1 83.6%, AUC 91.6%" (laraibfiroz README) | On fetched page, but participant-disjointness & Ellie handling unspecified ⇒ protocol unverifiable. Architecture reused, number dropped. |
| ">90% zero-shot cross-lingual accuracy" (querodormir overview) | Inconsistent with its own fetched results table (EN L6: Acc 0.803); E-DAIC segment protocol unproven. Dropped. |
| "AUC 0.90 / Acc 85% depression detection" (Hein-HtetSan) | Fetched page shows **RAVDESS acted emotions**, not clinical depression. Dropped as depression evidence. |
| E-DAIC "275 sessions, 163/56/56 splits" | Appeared only in search snippets; primary USC page (fetched) says extended-DAIC documentation was still being created and gives no split counts. **Not asserted in §2.** |
| 2026 Konvens WavLM F1 0.641 / partial-FT claims; Nature multimodal-fusion F1 96.66% | Search-snippet only; pages not fetched this session. Dropped per contract rule. |
| USSD pretrained weights (external Drive link in README) | Link target not fetched ⇒ weights' existence/provenance unverified. Repo architecture cited, weights not. |
| Any AVEC "leaderboard" numbers beyond those tabulated in fetched Lau Table 4 | Original AVEC2016/2017/2019 result pages not fetched; Lau's tabulation is the fetched source used here. |
| takeisika "96–100% → ≈60% collapse" | README claim about an unexecuted notebook; direction corroborated by fetched Danylenko experiments, exact ≈60% not asserted. |

---

## 9. References — only URLs fetched this session

**Dataset & documentation**
- USC DAIC-WOZ project site — https://dcapswoz.ict.usc.edu
- DAIC-WOZ Depression Database documentation (PDF, fetched via curl) — https://dcapswoz.ict.usc.edu/wp-content/uploads/2022/02/DAICWOZDepression_Documentation.pdf

**GitHub repos (fetched)**
- https://github.com/SepidehNorouziMotlagh/daic-depression
- https://github.com/adbailey1/DepAudioNet_reproduction
- https://github.com/adbailey1/daic_woz_process
- https://github.com/vijaysumaravi/USSD-depression
- https://github.com/chanjunweimy/FYP_Submission
- https://github.com/Sowmyamaakam/Speech-Based-Depression-Detection
- https://github.com/HXS572/Depression_Recognition/tree/Code
- https://github.com/laraibfiroz/multimodal-depression-detection
- https://github.com/mohima-mimino11/nlp-daicWoz-depression-detection
- https://github.com/idiap/bias_in_daic-woz
- https://github.com/querodormir/HuBERT_Depression_Detection
- https://github.com/MishaSadeghi/cross-corpus-llm-speech-depression-detection
- https://github.com/takeisika/daic-woz-trimodal-model
- https://github.com/Kowd-PauUh/ml-in-depression-estimation
- https://github.com/Hein-HtetSan/depression-analysis-model
- https://github.com/NoumanAfzal54/Depressiondetectionsystem

**Papers (fetched)**
- Huang et al. 2024, Sci. Rep. — https://pmc.ncbi.nlm.nih.gov/articles/PMC11637030/
- Lau et al. 2023, Front. Psychiatry — https://pmc.ncbi.nlm.nih.gov/articles/PMC10308283/
- Wu, Zhang & Woodland 2023 (arXiv:2305.12263) — https://arxiv.org/abs/2305.12263 · full HTML: https://arxiv.org/html/2305.12263v2
- Burdisso et al. 2024 (arXiv:2404.14463) — https://arxiv.org/abs/2404.14463
- Bailey & Plumbley 2021 (arXiv:2010.15120, EUSIPCO gender-bias) — https://arxiv.org/abs/2010.15120
- Dumpala et al. 2023, Sci. Rep. (speaker embeddings) — https://www.nature.com/articles/s41598-023-35184-7
- Danylenko & Unold 2026, Appl. Sci. 16(1):422 (pitfalls systematic review) — https://www.mdpi.com/2076-3417/16/1/422

*Method note:* GitHub pages were fetched with webfetch (README + repo sidebar: stars/forks/
commits/licence as displayed). The USC PDF returned "unsupported content type" via webfetch,
so it was downloaded with `curl` to `/tmp/opencode/daic/` and text-extracted with
`pdftotext` — see §10 verification performed by Agent 1 before writing Agent 2's files.
