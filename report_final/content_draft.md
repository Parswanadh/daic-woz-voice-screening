<!-- R2 content draft. Builder: strip all HTML comments. Headings map in order to the reference skeleton in REPORT_CONTRACT.md. Course line is a bracketed placeholder for the title page; no course code is asserted in this body. -->

## Abstract—

Depression screening from a few seconds of voice is attractive because speech is easy to record, but it is a weak measurement by construction: PHQ-8 asks about symptoms over the past two weeks, whereas a 5 s clip contains only a handful of words and only psychomotor and prosodic correlates are potentially visible. This project studies that setting on DAIC-WOZ, the USC-ICT distress-interview corpus with the virtual interviewer Ellie, using only participant speech. The pen-drive subset used contains 33 participants (29 train and 4 dev; no test), of whom 10 meet PHQ-8 ≥ 10 after recomputing the label. Participant-only 10 s windows (stride 5 s, with 5 s subcrops; 4,736 windows) were represented by 119 pinned NumPy acoustic and transcript-timing features. Participant-aggregated logistic regression under participant-grouped cross-validation gave CV AUC 0.655 ± 0.252 and OOF AUC 0.744, while PHQ-8 regression failed (OOF R² −0.969 versus −0.026 for a mean baseline). In a window seed-ensemble budget curve on the 29 train participants, AUC was 0.654 for 1×5 s, 0.621 for 1×10 s, 0.646 for 3×10 s, 0.679 for 10×10 s and 0.683 for the full budget, with wide participant-bootstrap intervals. Short clips are therefore supported only as an uncertain screening prompt that should ask for more audio, not as a diagnosis.
<!-- SRC: REPORT_CONTRACT.md lines 14-20; budget_curve.json rows; metrics_classical.json -->

**Keywords—** depression screening; DAIC-WOZ; speech acoustics; short clips; participant-level pooling; leakage-free evaluation

## Introduction

Depression imposes a substantial personal and public-health burden, yet structured assessment is unevenly accessed and is usually met first through brief self-report rather than a clinical interview. The PHQ-8 scores eight symptoms, each 0–3 over the past two weeks, to a total of 0–24 [13]; ≥ 10 is the usual screening cut-point [6][13]. A system predicting that cut-point from speech is therefore predicting agreement with a two-week self-report label, not detecting momentary emotion — and it is a research screening prompt, never a diagnosis.

Speech remains an attractive signal for a low-cost prompt: depression may involve psychomotor slowing or agitation, flattened pitch and energy variation, longer pauses, and slower rate [5][9][10], all recordable without specialised hardware. A short clip is also the easiest input a user can supply. That convenience is why its limits must be stated first. Five seconds is roughly ten words; sleep, appetite, concentration and self-blame are not observable in voice at all [9][13]. Only a few prosodic correlates are visible, estimated from very few phonemes and pauses, so one laugh, cough, or expressive sentence can swing a single-clip estimate [9][10].

This project measures how far a leakage-free, participant-level classical pipeline goes in that unfavourable setting, and reports results at the honest scale the literature predicts. The corpus is DAIC-WOZ (USC Institute for Creative Technologies), where participants talk to “Ellie”, a Wizard-of-Oz virtual interviewer [1]. The full corpus has 189 sessions and official splits of 107 train / 35 dev / 47 test [1][6]. The subset actually available here, on the supplied pen drive, is 33 participants — 29 train and 4 dev, no test — and only participant speech from those sessions is used. Every headline number is therefore a 33-participant (budget curve: 29-train-participant) result unless labelled otherwise. The official test file contains no PHQ labels [1] and test participants are locked and unused. Earlier synthetic-fixture models were replaced by models trained on this real subset; no synthetic number is reported as evidence.

Two commitments follow from the literature. First, the participant is the evaluation unit: no speaker crosses a fold boundary, Ellie’s turns are never features, and gender is never a model input [7][8][11]. Second, duration is an experimental variable. Outside DAIC-WOZ, performance rises with duration and plateaus only after about 80 s [9], and pooling several short segments partly substitutes for longer segments [10]. We therefore train on budget-matched windows (10 s with 5 s subcrops), pool to one probability per participant, calibrate and threshold per budget tier, and return an explicit “uncertain” band for the shortest clips [9][10].

The remainder of this paper is organised as follows. The Problem Statement defines the task and objectives. Related Work summarises the literature and research gaps. Dataset describes sources, labels, splits, sampling and class distribution. Methodology covers features, models, pooling, budgets and the parallel protocol. Results and Analysis compares models, reports per-budget performance, behaviour, complementarity, errors and limitations. Conclusion and Future Work states what was established and what comes next.

## Problem Statement

The task is to predict, for one participant, whether PHQ-8 ≥ 10, given only that participant’s own short speech clip — nominally 5–10 s at serving time — using any additional supplied audio opportunistically, without retraining. The target is *y* = 1(PHQ8 ≥ 10), recomputed from the score for every participant [1][6]. Output is a screening probability with an uncertain region, a separate sentiment proxy when a transcript is supplied, and a disclaimer. Because PHQ-8 summarises two weeks of symptoms [13] while a clip is a momentary prosodic sample [9], the task is weak by construction; honest uncertainty is part of the objective, not an apology for it.

The objectives are:

(1) To build a leakage-free participant-speech pipeline for DAIC-WOZ — whitelist extraction, participant-turn slicing, label recomputation, participant-disjoint evaluation — reproducible on modest student hardware without redistributing the restricted dataset [1][11].

(2) To quantify participant-level performance by audio budget (1×5 s, 1×10 s, 3×10 s, 10×10 s, full), with per-tier calibration, thresholds and uncertain bands, so single-clip, pooled and full-interview results are never confused [9][10].

(3) To implement and honestly evaluate a right-sized classical model — 119 pinned features, regularised participant-level classifiers, regression judged against a mean baseline — with parallel checkpoint-resumable training and graceful degradation to “uncertain” or “no model” instead of an invented probability [2][5][11].

Binding constraints: participant turns only (Ellie prompts are a shortcut [7][8][11]); participant-grouped folds (segment-random splits leak speaker identity [11][12]); and tiny participant counts, so spread and interval width are reported with every estimate [3][9].

## Related Work

### Summary of the Literature

**Segment models and pooling.** DepAudioNet (Ma et al., AVEC 2016), a CNN–LSTM over mel or raw-audio segments, is the canonical early DAIC-WOZ deep model; its public reproduction reports validation F1-averages of 0.627–0.658 [3]. Its lasting lesson is that segments are training units and a participant decision always needs an aggregation rule. Dumpala et al. pool explicitly: 5–6 s participant segments are grouped into 16-segment contexts (~80–96 s) and combined per interview, reaching balanced accuracy 0.66 with ECAPA speaker embeddings plus OpenSMILE, versus 0.56 (OpenSMILE) and 0.55 (wav2vec2-LSTM) [5]. Their interview count differs from the official documentation [1][5], so magnitudes are indicative only; the durable point is that 5–6 s units work only through heavy pooling, and speaker embeddings mix trait voice identity with state [5].

**Official-split self-supervised audio.** The strongest public anchor under official splits is SepidehNorouziMotlagh’s `daic-depression`: participant-only concatenated audio (minutes per person), 10 s windows / 5 s stride, frozen and fine-tuned wav2vec2/Whisper variants. Best official test AUC (47 participants, 14 positive) is **0.578** (frozen wav2vec2); best F1 0.400 comes from a different run, and several runs collapse to all-negative at threshold 0.5 [2]. Wu et al. report dev-only (35 participants, full dialogues) frozen-SSL block results: WavLM block 8 F1-avg 0.700, HuBERT block 10 0.667, wav2vec2 block 8 0.627, wav2vec2 block 12 0.519; sub-dialogue augmentation lifts F1-avg 0.451 → 0.647 → 0.679 (100 → 500 → 1,000 per positive), speech+ASR-text concatenation reaches 0.756, and their wav2vec2 ASR word-error rate on DAIC-WOZ is 40.9% [4]. These are dev F1s on full dialogues, not single-clip test AUCs; the transferable lessons are mid-layer choice, window-matched augmentation, and designing against 0.5-threshold collapse [2][4][9].

**Duration evidence.** Lin et al. (2026, N = 1,816) find performance improves with duration and plateaus after ~80 s [9]. Chen et al. (2024, N = 270, participant-disjoint) find 5 s → 10 s helps in all conditions, 10 s → 15 s helps mainly for a single segment, and pooling substitutes partly for length [10]. DEPOOL pools every 3 s segment of an extended DAIC variant yet reaches only mean AUC ~0.58–0.68, with a third of configurations collapsing to one class [14]. Together: a 5–10 s clip sits on the steep low end of the curve, returns diminish after roughly a minute pooled, and elicitation (interview answer vs reading vs voicemail) shifts the distribution further [9][10]. Magnitudes from clinical-diagnosis cohorts must not be transferred to PHQ-8 ≥ 10 screening [9][10].

**Text.** Lau et al. encode question–response pairs with a dual text encoder (prefix-tuned RoBERTa + frozen sentence transformer), reporting test RMSE 4.67 / MAE 3.80 for PHQ-8 regression [6]. Each unit includes Ellie’s question, and reviews note the included text studies used interviewer prompts [6][11], so this is a contaminated upper bound, not a target. Participant text still has a legitimate narrow role — timing aggregates and a sentiment proxy — and ASR text adds to speech on dev despite high WER [4]. This project claims no trained text depression classifier.

**Leakage and ~96% claims.** Huang et al.’s 0.9649 binary accuracy follows a random 6:2:2 re-split of merged segments: the same speaker is in train and test [12]. Ellie-only text reaches dev macro-F1 87.76%, above participant-only 84.93% (ensemble 90.29%) [7][8]. Danylenko & Unold (2026) find pervasive reproducibility failures, frequent interviewer-turn use and subject leakage, and show experimentally that utterance leakage flips validation R² from negative to positive while held-out test worsens [11]. Gender/speaker shortcuts add a third leak family [5][8]. Hence our guards: participant turns only, grouped folds, no gender feature, recomputed labels, per-gender counts as metadata, mean-baseline regression checks [7][8][11].

### Research Gaps

**First**, a short-clip evidence gap: most DAIC-WOZ work pools minutes [2][4][5]; duration curves come from other labels and cohorts [9][10]. We measure the DAIC budget curve directly rather than borrowing magnitudes.

**Second**, leakage is the default failure mode — segment-random splits, Ellie features, identity shortcuts [7][8][11][12]. Our contribution here is methodological: routes closed by construction, split audits printed with evaluations.

**Third**, per-budget participant-level pooling, calibration and thresholding are rarely reported together, despite routine single-class collapse at 0.5 [2][14]. We define pooling rule, calibrator, frozen threshold and uncertain band per tier, with participant-bootstrap intervals.

**Fourth**, reproducible parallel training on student hardware is undersupplied: lost runs, backend drift and unrecorded seeds lose projects as often as model choice. We address this with CRC-verified capped extraction, a pinned backend, checkpoint resume and seed ensembling [1][11].

## Dataset

### Source and Labels

DAIC-WOZ is distributed by USC-ICT under a restricted agreement; this project does not redistribute the dataset or derived per-participant files [1]. Sessions pair a participant with “Ellie”, an animated Wizard-of-Oz virtual interviewer [1]. The full corpus has 189 sessions (IDs 300–492, excluding 342, 394, 398, 460), 7–33 min each [1]. Audio is 16 kHz headset recording with identifiable spans scrubbed to silence; transcripts are tab-separated start/stop/speaker/text files [1]. Participant speech is delimited by Participant-speaker timestamps — Ellie audio bleed is excluded [1][7].

PHQ-8 comprises eight items (no interest, depressed mood, sleep, tiredness, appetite, failure feelings, concentration, psychomotor change), each 0–3 over two weeks, total 0–24, cut-points 5/10/15/20 [6][13]. The target is PHQ-8 ≥ 10, **recomputed from the score** for every participant [1][6]. Recomputation matters: in the full official train file, ID 409 has score 10 but supplied binary 0 [1]. No used-subset participant shows such a disagreement, but the rule is applied uniformly. The official test file has ID + gender only, no PHQ labels [1]: test is locked, unused, and no test metric is claimed.

<!-- SRC: header/ID409 check over data/raw/DAIC-WOZ/train_split.csv + dev_split.csv -->

### Splits and Sampling

Official splits are participant-disjoint: 107 train / 35 dev / 47 test [1][6], with 30/107 train and 12/35 dev positives in the supplied binary columns [4][6] (31 train positives on recomputation from score, owing to ID 409). The pen-drive subset used here is 29 train participants (303, 304, 305, 310, 312, 313, 315, 316, 317, 318, 319, 320, 321, 322, 324, 325, 326, 327, 328, 330, 333, 336, 338, 339, 340, 341, 343, 344, 345) and 4 dev participants (302, 307, 331, 335); zero test. Table I prevents any full-corpus misreading.

**Table I.** Official splits versus subset used. Test is unlabelled in the official file [1] and unused here.

| Split | Official n | Official positives | Used n | Used positives (recomputed ≥ 10) |
|---|---:|---:|---:|---:|
| Train | 107 | 30 supplied binary (31 recomputed) | 29 | 9 |
| Dev | 35 | 12 | 4 | 1 |
| Test | 47 | not labelled | 0 | — |

Participant turns are sliced by transcript timestamps (50 ms pad; scrubbed/near-zero dropped), supplying 10 s windows at 5 s stride plus one random 5 s subcrop per window, under a recorded seed/fingerprint [1]. This yields 4,736 windows (4,018 train + 718 dev), each with participant-only provenance. Effective sample size is still participants, not windows: evaluation pools to one score per participant, and participant weighting stops verbose speakers dominating window training [9][10].

### Class Distribution

10 of 33 used participants (30.3%) are PHQ-8 ≥ 10: 9/29 train, 1/4 dev. Dev is thus a four-person sanity instrument, not a certifier of small differences. Gender codes in the split files (1 = male, 0 = female, consistent with full-corpus 102 male / 87 female [1][12]) give 22 male / 11 female in the subset. Gender is a slice descriptor only, never a feature [8][11].

**Table II.** Used subset by split × gender × recomputed label, computed from `train_split.csv`/`dev_split.csv` × subset IDs.

| Split | Gender | PHQ-8 < 10 | PHQ-8 ≥ 10 | Total |
|---|---|---:|---:|---:|
| Train | Female (0) | 4 | 5 | 9 |
| Train | Male (1) | 16 | 4 | 20 |
| Dev | Female (0) | 1 | 1 | 2 |
| Dev | Male (1) | 2 | 0 | 2 |
| Total | Female (0) | 5 | 6 | 11 |
| Total | Male (1) | 18 | 4 | 22 |

[Fig. 1. Class distribution of the used subset — grouped stacked bars by split (train/dev/total), split by gender code and recomputed label. Data: Train F 4−/5+, M 16−/4+; Dev F 1−/1+, M 2−/0+; totals F 5−/6+, M 18−/4+ (Table II). Caption: gender is never a model feature.]

<!-- SRC: scripted counts over data/raw/DAIC-WOZ/*_split.csv; code1=male mapping inferred from 102M/87F full totals [1][12] — builder to confirm against corpus documentation -->

## Methodology

Five stages: (A) whitelist extraction; (B) participant-only slicing to 10 s windows + 5 s subcrops; (C) pinned 119-feature extraction; (D) participant/window classical modelling with per-budget calibration; (E) gated serving with pooling over supplied audio. Stages A–C run in parallel pools with checkpoint resume; stage E refuses to let an unevaluated tier shadow a trained one.

[Fig. 2. Methodology diagram — boxes left→right, arrows labelled: (A) “Pen-drive packages” → “whitelist _AUDIO.wav + _TRANSCRIPT.csv only; CRC/SHA manifest; 10 GB cap” → (B) “Participant-only slicing (transcript timestamps; drop Ellie/scrubbed/near-zero)” → “10 s windows, 5 s stride + 5 s subcrops” → (C) “119 pinned NumPy features (2-worker pool; checkpoint resume)” → two arrows: upper “window seed ensemble → mean-logit pooling → per-budget Platt calibration + threshold + uncertain band” and lower “participant-aggregated features → LR/SVM/RF/HistGB under participant GroupKFold” → (D) “fusion gate: classical_only if deep/SSL unevaluated” → (E) “serving: short clip / whole-file warning / graceful no_model; disclaimer always”. Side note on (B): “no Ellie · no gender feature · label = PHQ-8 ≥ 10 recomputed”.]

### Acoustic Features

Each window has a fixed 119-feature schema in fixed order, computed with one pinned NumPy backend (Table III). Energy/spectral/mel/MFCC/chroma groups target prosodic flattening and reduced variation [5][9][10]; pitch/voicing/pause groups target rate and pause structure — noisy in 5 s, stabler pooled [9]; transcript-timing aggregates (participant turns only) add words/sec and pause timing without claiming a text classifier [4][6].

**Table III.** 119-feature schema (fixed order). Metadata (IDs, split, PHQ, slices) is never a feature.

| Group | Contents | n |
|---|---|---:|
| Duration/sampling | duration, sample rate | 2 |
| Energy/ZCR | RMS mean/std/max, energy mean, ZCR mean/std | 6 |
| Spectral shape | centroid/rolloff/bandwidth mean+std, flux mean | 7 |
| Mel | band means 16 + stds 16 | 32 |
| MFCC | means 13 + stds 13 | 26 |
| Chroma | means 12 + stds 12 | 24 |
| Pitch/voicing/pause | F0 median/mean/std/IQR/p10/p90, jitter proxy, voiced ratio, shimmer proxy, pause/speech ratios, pause counts/durations/rates | 15 |
| Transcript timing | availability + participant-only flags, segment/word counts, words/sec, mean utterance chars, mean turn pause | 7 |
| Total | | 119 |

Pinning matters because alternative backends produce same-named features with different values: train and serve must share one backend or every trained head is silently invalidated [1]. The NumPy fallback is pinned throughout, runs without optional audio libraries, and is reproducible from the recorded fingerprint. Self-supervised embeddings (WavLM/HuBERT/wav2vec2 mid-layers [4][9][10]) have a reserved per-window slot but **none were trained** for the reported results (embeddings = none); the evaluated system is classical, and the SSL probe is future work.

### Classical Models

Heads are small and regularised: logistic regression, SVM, random forest and histogram gradient boosting are supported over the 119 schema with scaling inside each fold. The headline participant-aggregated model and the window ensemble use logistic regression, the best-behaved head at this size; no other head’s metrics are quoted, because none are needed for the conclusions and inventing a comparison table would breach the reporting rules of [11].

Evaluation is participant-grouped. Participant-aggregated LR: one row per participant, repeated grouped CV (5 folds × 3 seeds = 15 folds) plus pooled out-of-fold (OOF) predictions [11]. Window ensemble: folds over participants, window probabilities pooled to one per participant, *then* AUC/balanced accuracy/F1/calibration. Thresholds are frozen from train-CV OOF in calibrated space, never tuned on the evaluated fold and never defaulted to 0.5 — the collapse point in published runs [2]. Platt calibration is per budget tier; in the reported parallel run calibrators were fitted on train-CV OOF, which the run metadata warns makes same-OOF calibration metrics optimistic (dev-OOF is the official path) [11]. Probabilities inside a tier’s uncertain band return “uncertain”, not a forced label [9].

### Window Pooling and Short-Clip Budgets

Training matches serving: 10 s windows (5 s stride) plus one random 5 s subcrop each, so both serving units are seen in training [9][10]. At inference, ≥ 5 s of audio is windowed, scored, and pooled by **mean logit** of calibrated window probabilities to one participant probability — more audio moves the participant up a tier with no retraining (opportunistic pooling [10]). Windows are never independent participants in any metric.

Tiers: 1×5 s, 1×10 s, 3×10 s, 10×10 s, full. Effective seconds = unique windows × window length (never nominal); full records mean unique windows, no effective-seconds figure. Bands: 1×5 s [0.28, 0.72]; 1×10 s [0.32, 0.68]; 3×10 s / 10×10 s / full [0.35, 0.65]. The curve uses 20 repeated draws per participant per tier (1 for full) and 1,000 participant-bootstrap resamples, separating window-sampling from participant-sampling variance [9].

### Parallel Training Protocol

Extraction takes only `*_AUDIO.wav` + `*_TRANSCRIPT.csv` under a hard 10 GB cap, CRC-verifies each file and records SHA-256 per participant: 917,024,487 bytes, 33/33 verified, ≈ 7.4 s locally. Feature extraction is a 2-worker pool over 4,736 windows (pinned backend, fingerprinted config) appending to a JSONL resume log, so interruptions resume by checkpoint. Training is a logistic seed ensemble (seeds 42–46); each cell writes model + OOF + checkpoint line with feature/label/group hashes. A fusion gate then selects the shipped head on recorded OOF bases: for this run, **`classical_only`** (deep/SSL not evaluated, not shipped) — a recorded decision, not a default.

## Results and Analysis

### Overall Comparison

Table IV mixes three labelled bases that must not be subtracted naively: repeated grouped CV over 33 participants; pooled OOF (stored row = first-seed OOF, seed 42); official train→dev transfer (29 → 4); window-ensemble train-CV OOF over 29 train participants.

**Table IV.** Participant-aggregated LR, official-dev transfer, window-ensemble full budget (distinct protocol), and PHQ-8 regression vs mean baseline.

| Basis | n | AUC | Bal. acc. | F1+ | Acc. | Confusion TN,FP,FN,TP |
|---|---:|---:|---:|---:|---:|---|
| Participant LR, CV mean±SD (15 folds) | 33 | 0.655±0.252 | 0.612±0.226 | 0.453±0.329 | 0.660±0.210 | — |
| Participant LR, OOF pooled | 33 (10+) | 0.744 | 0.591 | 0.421 | 0.667 | 18, 5, 6, 4 |
| Participant LR, official dev | 4 (1+) | 0.667 | 0.333 | 0.000 | 0.500 | 2, 1, 1, 0 |
| Window ensemble, train-CV OOF full | 29 (9+) | 0.683 | 0.700 | 0.600 | — | — |
| PHQ-8 regression OOF | 33 | R² −0.969 (mean −0.026); MAE 5.00 (3.69) | — | — | — | — |

<!-- SRC: metrics_classical.json (cv means, oof tn18/fp5/fn6/tp4, official_dev, regression); window-full row: budget_curve.json -->

Ranking is above chance on average, but spread dominates: 15 folds over 33 participants swing from failure to perfection. The OOF matrix [[18, 5], [6, 4]] (Fig. 4) is concrete — 18/23 negatives cleared, 5 false alarms, but only **4/10 positives caught** at the frozen threshold. As a screening prompt that operating point is not deployable, and is not presented as one. Dev (AUC 0.667, TP = 0, TN2/FP1/FN1/TP0) shows only that four participants cannot certify anything. Regression fails plainly: learned R² −0.969 / MAE 5.00 versus mean-predictor −0.026 / 3.69 (dev MAE 6.71 vs baseline 3.00). Ranking signal exists at the ≥10 cut-point; score regression at n = 33 does not, and must first beat the mean baseline it loses to [11].

[Fig. 4. Confusion matrix, participant LR pooled OOF (n = 33, 10 positive). Data: [[18, 5], [6, 4]] (rows true −/+). Caption: frozen threshold; 6/10 positives missed.]

### Per-Budget Performance

Table V / Fig. 3: window seed ensemble, train-CV OOF, 29 train participants (9+), 20 draws/tier (full: 1), 1,000 participant bootstraps, frozen calibrated threshold, zero collapsed tiers. ECE is train-CV-OOF-calibrated and therefore optimistic for calibration (ranking/AUC comparisons are the purpose of the curve).

**Table V.** Budget curve (train-CV OOF, n = 29). Intervals: participant-bootstrap 95%.

| Budget | Effective s (measured) | AUC mean±SD | AUC 95% CI | F1 | Bal.acc | ECE | Band |
|---|---:|---:|---:|---:|---:|---:|---|
| 1×5 s | 5 | 0.654±0.065 | [0.479, 0.884] | 0.516 | 0.618 | 0.170 | [0.28, 0.72] |
| 1×10 s | 10 | 0.621±0.067 | [0.404, 0.858] | 0.473 | 0.580 | 0.158 | [0.32, 0.68] |
| 3×10 s | 30 | 0.646±0.035 | [0.433, 0.864] | 0.505 | 0.599 | 0.127 | [0.35, 0.65] |
| 10×10 s | 100 | 0.679±0.029 | [0.461, 0.868] | 0.537 | 0.631 | 0.139 | [0.35, 0.65] |
| Full | mean 138.6 windows; no eff.-s figure | 0.683±0.000 | [0.465, 0.870] | 0.600 | 0.700 | 0.108 | [0.35, 0.65] |

<!-- SRC: budget_curve.json rows (verified: 1x5 .654, 1x10 .621, 3x10 .646, 10x10 .679, full .683; threshold .226; collapse 0) -->

[Fig. 3. Budget AUC chart — AUC vs measured effective seconds (log x), CI whiskers, chance line 0.5. Data: (5, .654, .479–.884), (10, .621, .404–.858), (30, .646, .433–.864), (100, .679, .461–.868), (full = cat. tick at right, .683, .465–.870). Caption: train-CV OOF, n = 29; all intervals overlap.]

Shape matches theory within noise: 1×10 s (0.621) → 3×10 s (0.646) → 10×10 s (0.679) → full (0.683) — pooling helps modestly, then saturates, consistent with [9][10]. The 1×5 s point (0.654) above 1×10 s is not “shorter is better”: draw SDs ≈ 0.065 and CIs nearly coincide; with 9 positives one rank swing reorders tiers. Defensible claim: single-clip below pooled/full; hundredths-level differences are invisible here. Hence the wide [0.28, 0.72] single-5 s band and “supply more audio” as the main serving advice [9][10].

### Training Behaviour

**Table VI.** Measured timings (this run). Research screening only.

| Stage | Time | Scale |
|---|---:|---|
| Whitelist extraction (CRC/SHA, 917 MB) | ≈ 7.4 s | 33 participants |
| Window discovery | ≈ 0.10 s | 4,736 windows |
| Feature extraction (NumPy, 2 workers, checkpointed) | 239.6 s stage / 239.8 s total wall | 4,736 windows |
| Seed-ensemble training (5 logistic cells) | 2.07 s wall (0.37–0.46 s/cell) | 4,018 train windows |
| Full parallel CLI (ensemble+calibration+curve+gate) | 6.72 s | train run |
| Serving, 5 s clip | ≈ 52 ms median | deployed predictor |
| Serving, whole file | ≈ 21 s + warning | deployed predictor |

<!-- SRC: extraction_manifest.jsonl (917,024,487 B, ~7.36 s span); walltime_report.json (239.58/239.79 s, 2 workers, 4736; speedup 1.71x is Amdahl estimate @ assumed eff. 0.85, NOT measured); parallel metrics.json (2.07 s, 6.72 s); contract serving line -->

Timings are this run’s, not scaling claims. The recorded 1.71× “speedup” is an Amdahl estimate under assumed 0.85 efficiency, not a measured sequential-vs-parallel ratio, and is not claimed as measured. Parallelism pays in feature extraction (the long stage); sub-second logistic cells are pool-startup-bound. The protocol’s real value is resumability: JSONL resume-truth per window and hash-recorded checkpoint per cell let an interrupted laptop run resume by fingerprint, and every number traces to its feature table and seed. The codebase test suite passes (251 passed, 1 skipped, controller run), including zero-overlap participant split audits. Serving (≈ 52 ms/5 s clip; ≈ 21 s whole file with warning) sets the intended gradient toward short-clip-plus-pooling.

### Complementarity of the Modalities

Modalities do different jobs and are kept separate. Acoustics (incl. transcript-timing features) carry the screening probability — the only tier trained on PHQ-8 ≥ 10 and the gate’s selected head. Transcript-derived signals contribute timing aggregates inside the 119 schema and, at serving, a sentiment proxy shown *alongside* — never averaged into — the screening score. No text depression classifier was trained, so no text AUC exists; literature speech+text gains (e.g. Wu dev 0.756 [4]) motivate future work, not present results.

Gate outcome: **`classical_only`**, deep not shipped because not evaluated (no embeddings produced). Complementarity is thus potentially real (participant text + mid-layer SSL [4][6][9]) but undemonstrated here — and Ellie-text “complementarity” is an artefact to exclude [7][11]. The gate requires any future SSL/fused tier to beat classical on an identical participant basis before spending fusion weight.

### Error Analysis

Three real-input failures define the system’s edges. (1) A laughter-dominated segment from participant 330 (positive, PHQ-8 12) scored ≈ 0.0002 — confidently negative, wrong at participant level, but explained: laugh carries almost none of the rate/pause/prosody information the features estimate. Window scores must never be read as participant labels; pooling and wide single-clip bands exist for exactly this [9][10]. (2) Participant 307’s whole file (negative, PHQ-8 4, dev) scored 1.0 — confidently positive, wrong — *with* an explicit unreliability warning. Whole-file aggregates violate the 5–10 s training distribution and saturate the linear head; the warning mitigates but does not fix this (see Future Work). (3) Non-WAV/unloadable inputs degrade gracefully to `no_model`: null probability, features where computable, disclaimer always. Only (3) is acceptable final behaviour; (1) is mitigated, (2) is an open defect with a known fix.

### Limitations

Sample: 33 used participants (29+4+0), not the full 142 labelled (107+35) [1][6]; 10 positives, single-digit gender slices (Table II), fold AUC swings of tenths, bootstrap intervals ≈ 0.40 wide. Dev has 4 participants / 1 positive: AUC 0.667 with TP = 0 certifies nothing either way. Stored OOF is first-seed only (other seeds 0.609, 0.743 in metadata); repeated-CV 0.655 ± 0.252 is the defensible headline. Budget-curve calibration is train-CV-OOF-fitted (ECE optimistic); dev-OOF calibration is not yet run.

Representation: no SSL embeddings trained (embeddings = none; reserved slot/timing only), so the strongest literature direction [2][4][9] is untested and `classical_only` records absence, not deep-model defeat. Whole-interview mode is unreliable without transcript-guided slicing. Training speech is answers to Ellie in a controlled interview [1]; transfer to arbitrary user audio (elicitation, microphone, setting) is unproven and likely optimistic [9][10]. Earlier synthetic-fixture models showed plumbing only and were replaced; no synthetic-era number is evidence. PHQ-8 regression failure is a real-model failure at n = 33. This is a research screening prompt, not a diagnosis.

## Conclusion and Future Work

A few seconds of voice carry detectable but weak ranking signal for PHQ-8 ≥ 10 — participant CV AUC 0.655 ± 0.252 (OOF 0.744, 6/10 positives missed at threshold) — and no supportable score regression (R² −0.969 vs −0.026 mean baseline). Pooling helps modestly (budget AUC 0.621 at 1×10 s → 0.683 full, n = 29, overlapping intervals). Short clips are therefore an uncertain prompt to supply more audio, which the per-tier bands and opportunistic pooling implement. Around those numbers the project delivers a leakage-free, checkpoint-resumable, student-hardware pipeline: 33/33 CRC-verified extraction (≈ 7.4 s, 917 MB), pinned features, frozen per-tier thresholds, a gate refusing unevaluated tiers, and serving that says “uncertain”/“no model” instead of inventing certainty.

Next, in order: (i) scale the identical pipeline to the full 142 labelled participants (107+35), using dev for calibration/thresholding; (ii) train the reserved frozen-SSL probe (WavLM-8 / HuBERT-10 / wav2vec2-8, ≥ 5 seeds, participant-level head [2][4][9]), admitted only if it beats classical identically-based; (iii) add transcript-guided slicing for whole-interview mode; (iv) recalibrate per tier on dev-OOF and refit bands, then revisit regression against the mean baseline. Reporting discipline stays: participant-disjoint audits, intervals on headlines, slice counts, no clinical claims for a research prototype.

## References

[1] University of Southern California, Institute for Creative Technologies. DAIC-WOZ Depression Database documentation and project description (189 sessions; Ellie interviewer; 107/35/47 splits; unlabelled test file). USC-ICT.

[2] SepidehNorouziMotlagh. daic-depression (GitHub): participant-only audio, frozen/fine-tuned wav2vec2/Whisper, official AVEC2017 splits, 10 s/5 s windows; best test AUC 0.578.

[3] Ma, et al. DepAudioNet (AVEC 2016), mel/raw CNN–LSTM; public reproduction adbailey1/DepAudioNet_reproduction reports validation F1-avg 0.627–0.658.

[4] Wu, C., Zhang, R., and Woodland, P. C. Frozen self-supervised speech representations for DAIC-WOZ depression detection: block-wise dev F1, sub-dialogue augmentation, ASR-text fusion, 40.9% ASR WER. arXiv:2305.12263, 2023.

[5] Dumpala, S., et al. Speaker embeddings (ECAPA + OpenSMILE) with 5–6 s segments and 16-segment pooling; balanced accuracy 0.66. Scientific Reports, 2023.

[6] Lau, T., et al. Text dual-encoder PHQ-8 regression on question–response pairs (test RMSE 4.67 / MAE 3.80); PHQ-8 cut-points, 107/35/47 splits. Frontiers in Psychiatry, 2023.

[7] Burdisso, S., et al. Ellie-prompt shortcut learning in DAIC-WOZ text depression models. arXiv:2404.14463, 2024.

[8] Bailey, J., and Plumbley, M. D. Gender bias in DAIC-WOZ depression detection (EUSIPCO 2021). arXiv:2010.15120; see idiap/bias_in_daic-woz (Ellie-only dev macro-F1 87.76% vs participant-only 84.93%).

[9] Lin, et al. Speech duration and depression detection (N = 1,816): plateau after ~80 s. Nature Communications, 2026.

[10] Chen, et al. Duration × segment-count ablation for speech MDD detection (5→10 s gains; pooling substitutes for length). arXiv:2406.03510, 2024.

[11] Danylenko, I., and Unold, O. Leakage/pitfalls in DAIC-WOZ depression estimation: systematic review and leakage experiments; mean-baseline reporting. Applied Sciences 16(1):422, 2026.

[12] Huang, et al. wav2vec2 depression recognition, 0.9649 accuracy under random 6:2:2 segment re-split (leakage archetype). Scientific Reports, 2024.

[13] Tomitaka, S., et al. PHQ-8 psychometrics: two-week symptom-frequency items, 0–24 total. Frontiers in Psychiatry, 2017.

[14] Pattanayak, A., et al. DEPOOL: pooled 3 s frozen-SSL clips, extended DAIC (AUC ~0.58–0.68; frequent collapse). arXiv:2607.02904, 2026.
