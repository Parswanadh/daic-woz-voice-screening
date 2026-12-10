# Short-Clip (5–10 s) Accuracy — Agent A2, Round 2

**Question:** user supplies 5–10 s of voice; maximise accuracy, minimise time.
**Constraints honoured:** no code, no training, no participant downloads this round.
Every URL cited below was fetched with `webfetch` this session (9 Dec 2026);
numbers are labelled by source and separated into **(fetched)** vs
**(A2 extrapolation / A2 calculation)**. Prior-round facts are only reused where
re-fetched here (Sepideh repo, Wu et al., Dumpala et al., Lau et al.).
Official splits and the full-interview anchor are from Round 1
(`research/github_survey.md`, `research/RECOMMENDATION.md`) and re-verified here
via the Sepideh README and Wu §2.2.

---

## 1. TL;DR — the honest answer first

1. **A single 5–10 s clip is a weak measurement by construction.** PHQ-8 asks
   about symptom frequency **over the past 2 weeks** (Tomitaka et al. 2017,
   fetched: “self-rate the frequency of various depressive symptoms over the
   past 2 weeks”). A 5 s clip is ~10–13 words (A2 estimate at ~120–160 wpm;
   fewer if speech is slow/retarded). Most PHQ-8 items — sleep, appetite,
   concentration, self-blame — are not observable in voice at all in 10 s.
   Only psychomotor/prosodic correlates (rate, pauses, monotone pitch,
   low energy) are even in principle visible, and their *distributions*
   cannot be estimated from ~10 words.
2. **Even the full interview barely works on official DAIC-WOZ splits.**
   Best official-split GitHub result (SepidehNorouziMotlagh, fetched README):
   **test AUC 0.578** (frozen wav2vec2 + MLP head, F1 = 0.000 at threshold 0.5;
   best F1 0.400 from a different run), best-of-9 runs, test n = 47 (14+/33−).
   That run pools 10 s windows over **2–10 min of participant speech per person**.
   A single 10 s clip cannot beat that anchor; it can only approach it.
3. **Duration helps monotonically, with a knee well above 10 s.** Large-cohort
   evidence (Lin et al., *Nat Commun* 2026, N = 1,816, fetched): performance
   “improved as speech duration increased and began to plateau after 80 s …
   at least 80 s … to capture stable acoustic signals.” Chen et al. 2024
   (fetched, N = 270, participant-disjoint): 5 s → 10 s improves in all
   conditions; 10 s → 15 s helps most when only **one** segment is used and
   much less with 3–5 segments — i.e. **pooling clips substitutes for clip
   length**. Rutowski et al. 2019 (fetched abstract, >1,400 h): a minimum-length
   threshold exists, then saturation; past saturation a *new question* beats a
   longer answer. All three point the same way: **total pooled voiced seconds
   is the biggest accuracy lever; 5–10 s sits on the steep, low part of the curve.**
4. **Recommended expected participant-level AUC on official DAIC-WOZ**
   (A2 extrapolation, §6 for derivation): single 5 s ≈ **0.50–0.60**,
   single 10 s ≈ **0.53–0.63**, 3×10 s pooled ≈ **0.56–0.66**,
   10×10 s / full ≈ **0.55–0.68** (anchor 0.578). On dev (n = 35, 12 positives)
   the 95% CI on any of these is roughly **±0.20** (A2 Hanley–McNeil calc, §6) —
   so the dev set alone cannot certify a 0.03 AUC difference. The protocol in
   §7 is designed around that fact.
5. **Design consequence:** train on many short windows matched to the inference
   budget, pool opportunistically if the user supplies more audio, calibrate
   *per budget tier*, widen the “uncertain” band for a single short clip, and
   never force a label from one 5 s clip. The scheme in §5 does exactly that.
   **Biggest lever within a fixed 10 s budget:** window-matched training +
   mid-layer frozen SSL (WavLM block 8 / HuBERT block 10), worth more than
   TTA or fusion tuning (§5.4). Biggest lever overall: pooled seconds.

---

## 2. Evidence base — every number labelled

| # | Source (fetched this session) | Population / label / protocol | What was actually measured | Usable here as |
|---|---|---|---|---|
| S1 | SepidehNorouziMotlagh/daic-depression README (GitHub, fetched) | **DAIC-WOZ official AVEC2017 splits**, participant-only concatenated audio (2–10 min/person), test 47 = 14+/33− | 10 s windows / 5 s stride (run 5: 7 s non-overlap); best test **AUC 0.578** frozen wav2vec2+MLP (F1@0.5 = 0.000, all-negative); best F1 **0.400** aggregated linear probe (AUC 0.526); Whisper-LoRA AUC 0.541; runs 4–9 all predict not-depressed at 0.5 | **The DAIC full-interview anchor.** Best-of-9 ⇒ upward-biased. |
| S2 | Wu et al. 2023, arXiv:2305.12263v2 (fetched HTML) | DAIC-WOZ, **dev only** (35; 12/35 depressed), full-dialogue utterance sequences | Frozen SSL block-wise dev F1-avg: **WavLM-8 0.700**, HuBERT-10 0.667, wav2vec2-8 0.627, wav2vec2-12 0.519 (Table 1); sub-dialogue augmentation M⁺ 100→500→1000: F1-avg 0.451→0.647→0.679 (Table 2, WavLM-12); speech+ASR-text concat 0.756; 3-model ensembles 0.800–0.829 avg dev F1 (Tables 4–5); wav2vec2-ASR WER on DAIC-WOZ **40.9%** (§4) | Block choice + augmentation *shape*. Dev n=35, full dialogue (Ellie handling not stated in fetched §2), F1 not AUC ⇒ optimistic upper bound for a participant-only 10 s clip. |
| S3 | Dumpala et al. 2023, *Sci Rep* PMC10333314 (fetched) | DAIC-WOZ as reported there (219 interviews — **count mismatches official 189**, treat absolute numbers as indicative), 5-fold CV “no speaker overlap”; participant speech mean 8.75 min (their Table 1) | Participant speech → non-overlapping **5–6 s segments** (15,710 segments); models use **context of 16 contiguous segments** (~80–96 s), **majority vote / mean score per interview**; ECAPA+OpenSMILE LSTM: BAc **0.66**, F1(D) 0.50, RMSE 6.01; ECAPA alone BAc 0.63; OpenSMILE alone 0.56; wav2vec2-LSTM BAc 0.55 (their Tables 2, 4) | Direct proof that 5–6 s units only work through heavy pooling. Segment-level ≠ participant-level. |
| S4 | Chen et al. 2024, arXiv:2406.03510v2 (fetched HTML) | N=270, MINI-diagnosed MDD (152) vs screened healthy (118), Peking Univ. Sixth Hospital; **5-fold CV partitioned by participant** (§2.4); psychiatric interview / chatbot / reading | Duration×count ablation (Table 2 + §4): HuBERT interview 5 s×5 acc .909 → 10 s×5 .915; chatbot 5 s×5 .933, 5 s×11 .934, 10 s×5 .941; reading 5 s×5 .813 → 10 s×5 .841; eGeMAPS chatbot 10 s×5 .792 vs HuBERT .941. §4 text: 5→10 s improves all conditions; 10→15 s “significantly enhances” single-segment, less at 3–5 segments; 20 s mixed; more segments help overall but non-linearly (dip at N=7, 5 s) | **Best fetched duration×count ablation.** But: clinical MDD vs super-healthy controls (56% prevalence) is much easier than PHQ-8≥10 screening; depressed participants also spoke far longer (interview 242.6 s vs 72.1 s, their Table 1) — duration confound possible. Use for *relative shape*, not absolute DAIC AUC. |
| S5 | Lin et al. 2026, *Nat Commun* s41467-026-74122-9 (fetched) | N=1,816 (910 MDD / 906 HC), multicentre; internal validation n=333, external n=160 | Whisper-Emb **AUC 0.932 internal / 0.879 external** (sens 82.5% / spec 83.8% external); demographics-only AUC 0.647/0.711; **duration analysis 20–120 s: improves, plateau after ~80 s** (Results, “Subgroup and sensitivity analyses”); open vs closed questions AUC 0.831 vs 0.848 | Strongest evidence the knee is ≫10 s. MDD-vs-HC spectrum bias + long elicitation ⇒ **do not transfer 0.88–0.93 to a 10 s DAIC clip**. Per-duration AUC values are in a figure, not quoted here. |
| S6 | Aloshban et al. 2020, ICMI, DOI 10.1145/3382507.3418875 (DOI record fetched; ACM page 403, full text not retrieved — downgraded) | Small Italian corpus; Fisher et al. review table (PMC12668124, fetched): N=59 (29 depressed / 30 not), psychiatrist diagnosis, 5-fold CV | Publisher abstract: ≤10 s achieves **recall ≈70%**, similar to using the entire interview (mean 242.2 s) | Existence proof that *recall at a chosen threshold* can saturate early in a tiny clinical corpus. Recall ≠ AUC; threshold and prevalence do the work. Not DAIC evidence. |
| S7 | Rutowski et al. 2019, Interspeech, ISCA archive page (fetched abstract) | >1,400 h human–machine health screening, speaker-independent | Performance depends on natural length, elapsed length, ordering; shared **minimum-length threshold**, saturation threshold higher for the better system; at saturation, pose a new question rather than continue | Qualitative: below-minimum inputs are unreliable; diversity (new prompt) beats sheer length past saturation. Numeric word thresholds **not** in fetched abstract ⇒ not quoted. |
| S8 | Pattanayak et al. 2026 (DEPOOL), arXiv:2607.02904v2 (fetched HTML) | E-DAIC subset re-split speaker-independent (122 participants; test 23 = 6+/17−) + MODMA; **3 s clips**, 1.5 s stride, frozen SSL, all segments pooled per interview | E-DAIC mean AUC by backbone: WavLM-Base-Plus **0.676**, WavLM-Large 0.673, HuBERT-Large 0.582; by architecture 0.577–0.662 (their Tables I–II); **24/72 configurations (33%) collapse** to single-class; authors flag grid metrics as optimistic upper bounds (test-F1 epoch selection) | Even pooling *every* 3 s segment of E-DAIC gives ~0.6–0.68 and frequent collapse. Single-clip expectations must be lower. |
| S9 | Tomitaka et al. 2017, PMC5705613 (fetched) + Lau et al. 2023, PMC10308283 (fetched) | PHQ-8 psychometrics; DAIC-WOZ 107/35/47 splits, PHQ-8 0–24, cutpoints 5/10/15/20 (Lau §2.1) | PHQ-8 = 8 items × 0–3, frequency **over past 2 weeks**; binary label PHQ-8 ≥ 10 | Defines the target: a 2-week symptom-frequency state, not a momentary vocal trait. |

**Dropped as evidence (per Round-1 survey, carried forward):** Huang et al.
segment-random 96.49% accuracy; any pooled AUC/F1 from non-participant-disjoint
splits; Ellie-inclusive text/audio numbers (Burdisso shortcut); emotion-corpus
(RAVDESS/CREMA-D) numbers.

---

## 3. What the duration evidence actually says (synthesis)

1. **Longer is better until ~80 s, then flat** (S5, fetched) — and Chen (S4)
   shows the same slope compressed: 5 s → 10 s gains everywhere (+0.6 to
   +2.8 accuracy points at N=5 in their Table 2; larger at N=1 per their §4
   text), 10 s → 15 s gains mainly for single segments, 20 s stops helping.
   A2 reading: at N=1 the curve is steepest; pooling K clips moves you along
   the same total-seconds axis.
2. **Segment count substitutes for segment length** (S4 §4; S3's 16-segment
   context; S8's all-segment pooling). Practical translation for this project:
   1×10 s ≪ 3×10 s < 10×10 s ≈ full, with diminishing returns after roughly
   60–100 pooled seconds (A2 extrapolation from S4+S5 shapes; exact knee on
   DAIC is unmeasured — §7 measures it).
3. **Elicitation matters as much as seconds.** Chen reading-task results are
   8–13 points below chatbot/interview at identical clip budgets (S4 Table 2);
   Rutowski: ordering and prompt matter (S7); Lin: open vs closed questions
   AUC 0.831 vs 0.848 (S5). DAIC windows are *answers to Ellie’s questions*.
   A user’s arbitrary 10 s (voicemail, reading aloud, answering a different
   prompt) is a distribution shift on top of the duration penalty — dev
   window results will overestimate that setting (§7.4).
4. **Frozen mid-layer SSL ≫ classical acoustics, in non-DAIC cohorts.**
   Chen: HuBERT 0.941 vs eGeMAPS 0.792 accuracy at 10 s×5 chatbot (S4).
   Wu (DAIC dev): WavLM-8 F1-avg 0.700 vs wav2vec2-12 0.519 (S2).
   Dumpala (DAIC CV): wav2vec2 BAc 0.55, ECAPA 0.63, ECAPA+OpenSMILE 0.66 (S3).
   Direction agrees everywhere; magnitudes do not transfer to DAIC test.
5. **Collapse is the norm, not the exception, at this sample size.**
   Sepideh runs 4–9: F1 = 0 at 0.5 (S1). DEPOOL: 33% of configs collapse (S8).
   Wu low-augmentation runs: F1-std 0.131 (S2). Any short-clip design must budget
   for seed/head averaging and threshold tuning on dev — and report AUC, not
   F1@0.5 alone.

---

## 4. Why 5–10 s is weak by construction (trait vs state)

- **Target mismatch.** PHQ-8 ≥ 10 is a 2-week frequency sum (S9). Of its 8 items,
  at most psychomotor slowing/agitation and (indirectly) energy/fatigue have a
  vocal signature; sleep, appetite, concentration, anhedonia-as-content and
  self-blame do not appear in 10 s of acoustics. The model can only ever see
  correlates of correlates.
- **Trait is easy in 5 s; state is not.** Speaker-identity cues (timbre, habitual
  pitch, gender, age) are measurable in a few seconds — Dumpala’s ECAPA vectors
  classify speakers at EER ~1.1% (their analysis section, fetched) and improve
  depression BAc from 0.56 (OpenSMILE) to 0.66 combined (S3). But trait ≠ state:
  a short-clip model can silently become a demographics/voice-type classifier
  that happens to correlate with PHQ-8 in 107 training speakers. Dumpala’s
  longitudinal result (fetched) cuts both ways: as MADRS difference grows,
  same-speaker embedding similarity falls and verification EER rises — depression
  *does* shift the voiceprint, but with one clip and no speaker baseline you
  cannot separate “habitually flat voice” from “currently flattened voice.”
  Guard: no gender feature, per-gender metrics, and treat ECAPA-style members
  as ablate-able diversity, not core (§5).
- **Sampling variance of the state cues.** Speech rate, pause fraction, F0
  variability, energy dynamics are *distributional* features. In 5 s you get
  ~10 words / a few dozen phonemes / maybe 1–3 pauses: means are noisy,
  p10/p90/skew/kurtosis are meaningless, and a single cough, laugh, or “um”
  swings the estimate. This is why Dumpala needed 16-segment contexts (S3) and
  why Chen’s 5 s×7 dip appears (S4 §4: brief segments may miss “consistent
  vocal biomarkers”). Features for short windows must therefore be **means and
  coarse spreads only**, with uncertainty widened by effective voiced seconds.
- **Content starvation.** Wu’s ensemble gains lean on full-interview ASR text
  (S2); at 40.9% WER on DAIC (S2 §4) and ~10–25 words per clip, a text branch
  sees a handful of possibly mis-recognised words. Text cannot rescue a 5 s clip;
  gate it (§5.3).

---

## 5. Accuracy-maximising scheme for a 5–10 s budget

### 5.1 Training window sampling (the core fix)

- **Participant-only audio first** (Round-1 Tier 0: transcript timestamps,
  drop scrubbed/<1 s/near-zero, 50 ms pad). Concatenate per participant
  (Sepideh: 2–10 min retained per person, S1), then sample windows.
- **Primary window = 10 s, training crops = 5 s.** From each participant draw
  many 10 s windows (stride 5 s for extraction; A2 arithmetic from S1’s
  2–10 min/person: ~12–60 non-overlap or ~24–120 half-overlap windows per
  participant; ×107 train ≈ low-thousands of windows, **effective N still
  107 participants / 30 positives**). Each training step also crops a random
  5 s sub-window — this is the short-clip analogue of Wu’s sub-dialogue
  shuffling, which lifted dev F1-avg 0.451 → 0.647 as augmented sub-dialogues
  per positive went 100 → 500 (S2 Table 2). Label noise is real (a random
  window may show no symptoms): mitigate by training the *head* at participant
  level (below), not by trusting window labels.
- **Participant-balanced weighting:** each window’s loss weight ∝
  1/(windows_from_that_participant) × class weight, so verbose speakers and
  the majority class cannot dominate.
- **Window quality gate (train and inference):** drop/flag windows with
  <50% voiced speech or near-zero energy; record *voiced seconds* per window
  as the true budget variable.

### 5.2 Representations and heads (frozen-first, per Round-1 recommendation)

- **SSL member:** frozen WavLM-Base-Plus (block 8; optionally learned layer
  weights over blocks 6–10 fitted on train-CV only) + HuBERT-Base (block 10)
  + wav2vec2-Base (block 8) — Wu’s peaks (S2 Table 1). Frame-mean-pool per
  window → PCA (fit inside CV) → logistic regression (balanced) / shrinkage LDA.
  *Participant-level training:* per epoch, resample K windows per participant,
  mean-pool embeddings (+ std if K ≥ 3), train head on participant label.
  Window-resampling each epoch = augmentation matched to inference pooling.
- **Classical member:** per-window *stable* functionals only — voiced-mean F0,
  F0 IQR, voiced fraction, log-energy mean/std, syllable/word rate proxy,
  pause fraction, MFCC 1–13 means, spectral centroid/rolloff means.
  (eGeMAPS/COVAREP aggregates over full interviews are *not* valid at 5 s;
  recompute per window.) Same participant-level head.
- **Text member (gated):** Whisper ASR → TF-IDF/SBERT only if ≥ ~20 recognised
  words and ASR succeeds; else weight 0. At 5 s it will usually be off — that
  is correct.
- **Seeds:** ≥5 head seeds (bagged window resamples), average probabilities.
  This directly counters S1/S8 collapse.

### 5.3 Fusion, calibration, uncertain band — all fitted on dev only

- Late fusion of *calibrated* probabilities: p = w_SSL·p_SSL + w_cl·p_cl
  (+ w_txt·p_txt if gated on). Start at equal weights; fit simplex weights on
  **dev out-of-fold participant predictions** with shrinkage toward equal
  weights (n=35 dev cannot support free weight fitting). Freeze before any
  test look-in (test labels are not locally available anyway, Round 1).
- **Per-tier calibration** (Platt or isotonic on dev-OOF at that exact budget:
  1×5 s, 1×10 s, 3×10 s, 10×10 s each get their own calibrator). A calibrator
  fitted on full interviews will be over-confident on one 5 s clip.
- **Uncertain band by tier** (starting defaults, then refit on dev-OOF so the
  band covers the region where dev accuracy is near chance):
  single 5 s **[0.28, 0.72]**; single 10 s **[0.32, 0.68]**;
  3×10 s **[0.35, 0.65]**; ≥10 windows **[0.35, 0.65]** with confidence also
  scaled by inter-window disagreement and total voiced seconds.
  Output `uncertain` instead of a forced label inside the band; output
  “insufficient voiced audio” if voiced time < ~2.5 s (A2 design choice).
- **Threshold** for the forced label: chosen on train-CV OOF (frozen), *not*
  0.5 (S1 runs 4–9 are the cautionary tale) and not dev-optimal (that would
  leak dev into its own evaluation; dev-optimal reported only as secondary).

### 5.4 Inference pooling and TTA

- Accept any duration ≥5 s. Slice into 10 s windows (non-overlap; final
  partial window ≥5 s kept, <5 s merged/dropped by voiced-time rule).
  Pool by **mean logit** of calibrated window probs (validate vs mean-prob /
  mean-embedding on dev, §7). More audio supplied → strictly better tier,
  no retraining. This “opportunistic pooling” is legitimate participant-level
  aggregation (Round-2 contract) and must be reported separately from
  single-clip numbers.
- **TTA (deterministic, validated not assumed):** full 10 s + left/right 5 s
  halves + centre 5 s crop, loudness-normalised, silence-trimmed; average.
  Expected gain small (+0.00–0.02 AUC, A2 extrapolation) — keep only if dev
  ablation (§7) shows it helps; boundary-variance reduction is the rationale.
- **Biggest levers, ranked (A2 judgement from §2):**
  1. **Pooled voiced seconds** (1×10 s → 10×10 s): +0.05–0.10 AUC class (S4/S5 shapes).
  2. **Window-matched training + mid-layer frozen SSL** (vs last-layer wav2vec2 /
     full-interview-trained head): Wu block spread is 0.519→0.700 dev F1 (S2);
     Chen HuBERT-vs-eGeMAPS gap is even larger in-cohort (S4). Within a fixed
     10 s budget this is lever #1.
  3. Multi-seed ensembling + dev threshold/calibration: prevents F1 = 0 collapses (S1, S8).
  4. Fusion weights / TTA: ±0.01–0.03 at best; do not over-tune on n=35.

---

## 6. Expected performance ranges (labelled)

**Anchors (fetched):** full-interview DAIC official test AUC **0.578** (S1,
best-of-9); pooled-all-segments E-DAIC AUC ~**0.58–0.68** by backbone/architecture
(S8, optimistic grid); DAIC 5-fold-CV pooled BAc 0.63–0.66 for best combos (S3,
count mismatch noted). **A2 synthesis for full/pooled DAIC: AUC ≈ 0.55–0.68.**
**Penalties (A2 extrapolation from S4 shape + S5 slope + S3 aggregation gap):**
full → 1×10 s: −0.03…−0.08; 1×10 s → 1×5 s: a further −0.02…−0.05;
adding windows recovers most of the penalty by ~10×10 s.

| Budget (participant-level, official splits) | Expected AUC (A2 range) | Central guess | Expected F1(D) at frozen threshold | Label |
|---|---|---|---|---|
| 1 × 5 s (≈10 words) | **0.50 – 0.60** | ~0.55 | 0.00 – 0.35 (0 is common, S1) | Extrapolation |
| 1 × 10 s | **0.53 – 0.63** | ~0.58 | 0.10 – 0.40 | Extrapolation |
| 3 × 10 s pooled (30 s) | **0.56 – 0.66** | ~0.61 | 0.25 – 0.50 | Extrapolation |
| 10 × 10 s pooled (100 s) | **0.58 – 0.69** | ~0.63 | 0.30 – 0.55 | Extrapolation, near S5 knee |
| Full participant audio (2–10 min, S1) | **0.55 – 0.68** | ~0.60 | 0.00 – 0.40 @0.5; tuned-threshold higher | **Anchor fetched: 0.578 (S1)** |

**Uncertainty arithmetic (A2 calculation, Hanley–McNeil approx):** dev n = 35
(12+/23−, S2): SE(AUC≈0.6) ≈ 0.10 → 95% CI ≈ **±0.20**. Test n = 47 (14+/33−,
S1): SE ≈ 0.09 → **±0.18**. Consequences: (a) 5 s vs 10 s differences
(0.02–0.05) are *invisible* on a single dev evaluation; (b) repeated window
draws shrink window-sampling variance but **not** participant-sampling
variance; (c) any claim needs the §7 repeated-draw + CV design, and even then
effect claims should be limited to “likely above chance / ordering of budgets.”

**What not to expect:** DAIC single-clip AUC ≥ 0.75. No fetched
participant-disjoint DAIC evidence supports it; the ≥0.85 numbers in the wider
literature come from MDD-vs-healthy cohorts (S4, S5), dev-only F1 with full
dialogues and text ensembles (S2), or leaked segment/Ellie protocols (Round 1).

---

## 7. Evaluation protocol to prove short-clip performance on dev

### 7.1 Splits and leakage guards

- Official **train 107 / dev 35 / test 47**, participant-disjoint (Lau §2.1, S9;
  Wu counts S2; Sepideh test counts S1). Recompute y = PHQ8 ≥ 10 (Round 1).
  Group key = Participant_ID for *every* window; assert zero ID overlap and
  print the audit. Participant-only audio/windows only (no Ellie turns).
- Primary proof = **train → dev** (fit on train, tune/calibrate/fuse/threshold
  as in §5.3, evaluate once on dev). Secondary = repeated StratifiedGroupKFold
  (5 folds × 3 repeats) on train+dev for curve stability. Test set: **no local
  labels** (official test CSV) ⇒ no test metrics claimed.
- One documented **segment-random-split ablation** as a leakage warning only
  (expected: inflated), never as a headline.

### 7.2 Window-count ablation (the core experiment)

Budgets: **1×5 s, 1×10 s, 3×10 s, 10×10 s, full** (secondary: 1×3 s, 1×15 s,
5×5 s to locate the knee). For each budget and each dev participant:

- Draw windows **R = 20 repeats** with different seeds (random start over
  participant-only speech, quality-gated per §5.1; for K > 1, non-overlapping
  draws where audio allows). Pool with the frozen rule (§5.4).
- Models: ≥5 head seeds × window draws. Report per budget: **mean AUC across
  (draw × seed)**, SD across draws, and participant-bootstrap 95% CI
  (1,000 resamples of *participants*, percentile interval) for AUC, F1(D) at the
  frozen threshold, balanced accuracy, sensitivity/specificity, Brier/ECE.
- Plot AUC vs mean pooled voiced seconds (the budget curve) with CI ribbon.
  Pre-registered reads: (i) 1×10 s AUC > 0.55 point estimate; (ii) non-inferiority
  of 3×10 s vs full within margin 0.07 AUC (paired bootstrap on participants);
  (iii) monotonic budget ordering. Anything smaller is noise at n=35 (§6).

### 7.3 Ablations (each on identical folds)

Backbone/block (WavLM-8 vs HuBERT-10 vs wav2vec2-8 vs last-layer) · SSL vs
classical vs fusion · ECAPA member in/out · pooling (mean-logit vs mean-prob vs
mean-embedding vs majority vote) · TTA on/off · text gate on/off · per-gender
AUC/F1 (counts reported; wide CIs expected). Report collapse rate
(fraction of seeds with F1(D)=0 or single-class predictions) per config — S8 shows
this is a first-class outcome.

### 7.4 Robustness slices

Window position (first/middle/last third of interview) · voiced-seconds
stratification · “user-like” slice: windows from a single continuous answer
(not stitched across the interview) to approximate a real 10 s user recording.
State plainly that even this is optimistic vs arbitrary-world audio (S4/S7
elicitation effects).

### 7.5 Reporting checklist

Split audit (IDs per fold, positives per fold) · per-budget table exactly as
§6 format but with measured values · calibration curves per tier · mean-predictor
baseline for any PHQ regression · CIs on every headline number · no clinical claims.

---

## 8. Caveats that could change the conclusion

- If dev ablation (§7.2) shows 1×10 s AUC < 0.55 with CI including 0.5, the
  honest product answer is “10 s is a screening *prompt* that usually returns
  `uncertain` and asks for more audio,” not a label. The uncertain-band design
  (§5.3) already supports that behaviour.
- S4/S5 magnitudes (0.88–0.94) must never be quoted as DAIC expectations:
  different labels (MINI/MDD diagnosis vs PHQ-8 ≥ 10), spectrum bias, longer
  audio, different languages/tasks.
- DAIC-trained windows are answers to a virtual interviewer’s questions.
  Transfer to free-form user clips is unproven by any fetched source.
- E-DAIC (S8) is a cousin corpus with re-split participants; its ~0.6–0.68
  pooled AUC is supportive context, not a DAIC-WOZ official-split result.

## References — only URLs fetched this session (9 Dec 2026)

- SepidehNorouziMotlagh/daic-depression (GitHub README, official-split anchor) — https://github.com/SepidehNorouziMotlagh/daic-depression
- Wu, Zhang & Woodland 2023, arXiv:2305.12263 (abstract + v2 HTML) — https://arxiv.org/abs/2305.12263 · https://arxiv.org/html/2305.12263v2
- Dumpala et al. 2023, *Sci Rep* (PMC10333314) — https://pmc.ncbi.nlm.nih.gov/articles/PMC10333314/
- Chen et al. 2024, arXiv:2406.03510v2 (HTML) — https://arxiv.org/html/2406.03510
- Lin et al. 2026, *Nat Commun* (s41467-026-74122-9) — https://www.nature.com/articles/s41467-026-74122-9
- Aloshban, Esposito & Vinciarelli 2020, ICMI (DOI record fetched; ACM full text 403/not retrieved, recall figure downgraded to abstract-level) — https://doi.org/10.1145/3382507.3418875
- Rutowski et al. 2019, Interspeech (ISCA abstract page) — https://www.isca-archive.org/interspeech_2019/rutowski19_interspeech.html
- Pattanayak et al. 2026 (DEPOOL), arXiv:2607.02904v2 (HTML) — https://arxiv.org/html/2607.02904v2
- Tomitaka et al. 2017, *Front Psychiatry* (PMC5705613, PHQ-8 2-week frame) — https://pmc.ncbi.nlm.nih.gov/articles/PMC5705613/
- Lau et al. 2023, *Front Psychiatry* (PMC10308283, DAIC splits/PHQ-8) — https://pmc.ncbi.nlm.nih.gov/articles/PMC10308283/
- Fisher et al. 2025 review/preprint (PMC12668124; Aloshban corpus row only) — https://pmc.ncbi.nlm.nih.gov/articles/PMC12668124/
- Harati et al. 2024, arXiv:2412.16900 (abstract; large-corpus contrast, not used for duration claims) — https://arxiv.org/abs/2412.16900

*Method note:* PDF-only and 403/429 pages encountered during search
(ACM DL, publisher PDFs, secondary summaries) are **not cited** above; every
cited URL returned content via `webfetch` this session.
