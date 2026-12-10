# DAIC-WOZ Speech Depression Screening + Speech Sentiment Proxy

**Research screening only — not medical diagnosis.** This project predicts a
*PHQ-8 proxy*: the probability that a speaker's PHQ-8 score is ≥ 10 (the usual
screening cut-point), plus a separate speech **sentiment proxy**
(valence/arousal). It never diagnoses depression, and it must not be used for
clinical decisions. If you or someone you know is in distress, please contact
local support services or a clinician.

> **Current status (verified in this environment):** real DAIC-WOZ data was
> **not found** locally (auto-discovery checked `$DAIC_WOZ_PATH`, `data/raw`,
> `data/`, `~/Downloads`, `~/projects/**/DAIC-WOZ*`; Agent 2's discovery also
> returned nothing). Everything verified below therefore ran on **synthetic
> fixtures only**, labelled `SYNTHETIC`. There are **no real-data metrics** in
> this repository yet, and none are claimed.

---

## Verified DAIC-WOZ facts (Agent 1 research, fetched 9 Dec 2026)

From `research/github_survey.md` §2 (USC site + official documentation PDF +
papers fetched that session; see §9 there for the URL list):

- **189 sessions**, Participant IDs **300–492**, excluding 342, 394, 398, 460
  (technical reasons). Session length 7–33 min (avg 16 min). Interviewer:
  animated virtual interviewer **"Ellie"** (Wizard-of-Oz).
- **Official splits: train 107 / dev 35 / test 47 = 189**, participant-disjoint.
  Train positives 30/107, dev 12/35 (Wu et al.).
- **The official `test_split_Depression_AVEC2017.csv` contains Participant_ID +
  gender only — no PHQ labels.** Never fabricate test metrics from it;
  evaluate on dev or participant-level CV.
- Binary target is **PHQ-8 ≥ 10** (score 0–24). **Recompute
  `y = (PHQ8 >= 10)` from the score** — some community copies mislabel **ID 409**
  (PHQ8 = 10 but binary 0). Agent 2's loader does this recomputation.
- Sex counts (189): Male 102, Female 87. Gender is an **evaluation slice
  only — never a model feature**.
- **Best official-split GitHub result: AUC 0.578** (SepidehNorouziMotlagh
  `daic-depression`, frozen wav2vec2, official test 47 = 14 pos / 33 neg;
  best F1 0.400). That honest, small number is the scale to expect.
- **~96% claims are leakage.** Huang et al.'s 0.9649 accuracy comes from a
  random 6:2:2 re-split of merged audio *segments* — the same speaker appears
  in train and test. Segment-random splits are banned in this project.
- **Ellie is a shortcut, not a signal.** Burdisso et al. show Ellie-only text
  reaches macro-F1 ≈ 0.88–0.90 on dev by exploiting prompt history. Only
  **participant** speech/text may be used — never Ellie turns or audio bleed.
- **Access: USC restricted route only.** DAIC-WOZ is distributed by USC ICT
  under a signed agreement (academics/non-profit researchers, academic email).
  **No download circumvention, no redistribution** of the dataset or derived
  per-participant files. This repo contains no dataset copies.

### Hard rules enforced by this codebase

No random segment splits · participant speech only (no Ellie features) · no
gender feature · PHQ≥10 recomputed from score · disclaimer on every
prediction · `p ∈ [0.35, 0.65] ⇒ "uncertain"` · synthetic results always
labelled `SYNTHETIC`.

---

## Quickstart

### 1. Environment

```bash
cd daic-woz-speech-depression
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Core deps: numpy, pandas, scikit-learn, joblib, soundfile, librosa, streamlit,
pytest. Optional extras (deep models / boosting) are commented in
`requirements.txt` and available as pyproject extras: `pip install -e ".[deep]"`,
`pip install -e ".[xgboost]"`, `pip install -e ".[dev]"`. The prediction code
imports all optional deps defensively and degrades gracefully without them.

> Verification host note: in the session that built this, the working
> interpreter was conda Python 3.13 (`python` there) with numpy/scikit-learn/
> pandas/pytest present; librosa, soundfile, streamlit and torch were **not**
> installed, and the app/predictor were verified to work (fallback backends +
> guarded imports) in exactly that state. `python3` on that box was Homebrew
> 3.14 without numpy — use the venv/interpreter that has the requirements.

### 2. Synthetic smoke (works with no dataset, no GPU, no downloads)

```bash
python scripts/train_all.py --synthetic   # trains models/synthetic_fallback.joblib (FIXTURE tones)
python scripts/predict.py data/synthetic_smoke/synthetic_ctl_00_P.wav
```

`predict.py` prints the CONTRACT JSON (see below). If a trained classical
model (`models/classical.joblib`, Agent 3) is present it is used first —
in this repo it was trained on Agent 3's **synthetic feature table** and its
`model_name` says `[trained_on=SYNTHETIC]`; probabilities on fixture tones
are plumbing checks, not evidence about depression.

### 3. Real DAIC-WOZ training (restricted dataset required)

Place the dataset per §Dataset access below, then:

```bash
export DAIC_WOZ_PATH=/path/to/DAIC-WOZ        # or use data/raw/ layout
python scripts/train_all.py --real            # eda_and_features.py -> train_classical.py -> models/classical.joblib
python scripts/predict.py path/to/300_P.wav   # or any participant wav
```

`train_all.py` (auto mode by default) discovers real data if present and
otherwise runs the synthetic plumbing path with a loud note. `--real` refuses
to fabricate results when data is absent (exit 2).

### 4. Streamlit app

```bash
streamlit run app/streamlit_app.py
```

Upload or record a `.wav`, optionally paste a transcript (sentiment only),
press **Run screening**. With no trained model the app shows the honest
yellow state — *"no trained model loaded — run training"* — and acoustic
features only; it never invents a probability. Without streamlit installed,
importing/running the module prints install instructions instead of crashing.

---

## Dataset access & placement

DAIC-WOZ is **restricted** (USC agreement route above — see Agent 1's survey
for the official description). Once you legitimately have it, either:

- set **`$DAIC_WOZ_PATH=/path/to/DAIC-WOZ`**, or
- place it at **`data/raw/`** (this directory is git-ignored):

```
data/raw/
  train_split_Depression_AVEC2017.csv
  dev_split_Depression_AVEC2017.csv
  test_split_Depression_AVEC2017.csv      # ID + gender only, NO labels
  300_AUDIO.wav (or 300_P.wav / 300_D.wav / 300_R.wav) ...
  300_TRANSCRIPT.csv                       # tab-separated start,stop,speaker,value
  300_COVAREP.csv ...
```

Discovery order (Agent 2 canonical `src/data/loader.discover_daic_woz_root`,
reused by `train_all.py`): explicit arg → `$DAIC_WOZ_PATH` → `./data/raw` →
`./data` → `~/Downloads/**` → `~/projects/**/DAIC-WOZ*` (bounded walk).
Expect official counts **107/35/47**; labels are recomputed as PHQ8 ≥ 10
(ID 409 guard); the label-less test CSV yields `None` labels, never invented
ones. Known-bad sessions are flagged by Agent 2 (318/321/341/362 sync-suspect,
373/444 interruptions, 451/458/480 missing-Ellie-part; officially excluded
342/394/398/460 skipped).

---

## Prediction contract & tier degradation

`predict_audio(wav_path) -> dict` (see `docs/CONTRACT.md`):

```json
{
  "depression_prob": 0.42,
  "depression_label": "uncertain",
  "phq8_regression": null,
  "sentiment": {"valence": 0.1, "arousal": 0.3, "label": "neutral"},
  "confidence": 0.58,
  "model_name": "...",
  "disclaimer": "Research screening only — not medical diagnosis."
}
```

`src/evaluation/predictor.py` degrades tier-by-tier (Agent 1 recommendation):

1. **Deep tier** (`src.models.deep_audio`, Agent 4) — fitted mel-CNN →
   frozen SSL embedding head (wav2vec2/HuBERT/WavLM blocks 8/10) → mel-stats
   head → *untrained heuristic (confidence capped 0.35)*. The resolver
   detects the untrained heuristic and **ignores it** — it never shadows a
   trained model.
2. **Classical tier** (`src.models.classical`, Agent 3) — participant-level
   aggregated features → regularised classifier (+ optional PHQ regression).
   If both trained tiers answer, probabilities are late-fused (simple average,
   confidence reduced on disagreement; fix weights on dev before trusting).
3. **Text sentiment** (`src.models.text_sentiment`, Agent 4) — fills only the
   sentiment proxy when a transcript is supplied (participant turns only).
4. **Joblib bundles** in `models/` (incl. the synthetic fallback) on stdlib
   acoustic features — works without librosa.
5. **Honest no-model tier** — `status="no_model"`, `depression_prob=null`,
   acoustic features shown, disclaimer always present.

`depression_label`: p > 0.65 `likely_depressed`, p < 0.35
`likely_not_depressed`, otherwise (incl. boundaries) `uncertain`. A trained
classical tier may apply its own dev-tuned uncertainty band.

**Depression ≠ sentiment.** Valence/arousal describe how speech *sounds*
(flat/low-arousal can accompany depression, tiredness, illness, concentration…).
PHQ-8 measures two weeks of symptoms (sleep, appetite, concentration…) that a
momentary valence score cannot see. The app always shows them as separate
signals.

### Feature backend consistency (important)

- Agent 2 canonical features: **`src.features.audio_features.FEATURE_NAMES`
  (119 features, fixed order)** — model input `X` must be exactly these
  columns. Metadata columns (`gender`, `ptsd`, `quality_flag`, `phq8_*`, …)
  in `features.csv` are **never features**.
- Two extraction backends produce identical feature *names* (librosa-backed
  preferred; numpy/stdlib fallback works without librosa), but **train and
  serve must use one consistent backend per model** — don't train on librosa
  features and serve with the fallback (or vice versa) without re-validating.
- Agent 3's *synthetic* classical model uses its own 25-feature synthetic
  schema (`make_synthetic_features`); its real-data path enforces Agent 2's
  119 `FEATURE_NAMES` (`canonical_feature_names_applied`).
- Agent 5's synthetic fallback (`models/synthetic_fallback.joblib`) uses its
  own 10 stdlib features, consistently for its train and serve paths.
- Never feed gender (or `ptsd`) to a model; gender is reported only as an
  evaluation slice (`fairness_by_gender`).

### Known deep/text gaps (honest, Agent 4)

- **No HF download was attempted** in this environment (~360 MB for
  wav2vec2-base). The app never auto-downloads models; without a supplied
  fitted head/checkpoint the deep tier degrades to the (resolver-ignored)
  heuristic → classical tier. Enabling SSL embeddings requires an explicit,
  deliberate download + fitted head.
- **No Whisper ASR** is wired: missing ASR ⇒ acoustic-only prediction;
  transcripts are optional manual input (sentiment only).
- **No TF-IDF/SBERT text depression classifier exists** (Tier-3 gap): text
  contributes *sentiment* only (lexicon, optional DistilBERT). The depression
  probability comes from the audio tiers. Do not claim otherwise.

---

## Results — SYNTHETIC only (verified, plumbing proof)

Verified 9 Dec 2026 in this environment. **No real-data training or evaluation
has run** (dataset not found — see status note above). Numbers below are from
`python scripts/train_all.py --synthetic` (Agent 5 fallback: deterministic
fixture tones — quiet/monotone/pause-heavy vs bright/lively — 24 synthetic
"participants", participant-disjoint split, overlap = 0):

| Split (SYNTHETIC fixtures) | n participants | Accuracy | Balanced acc | F1 | ROC-AUC | Confusion |
|---|---|---|---|---|---|---|
| Train | 18 (9+/9−) | 1.000 | 1.000 | 1.000 | 1.000 | [[9,0],[0,9]] |
| Held-out | 6 (3+/3−) | 1.000 | 1.000 | 1.000 | 1.000 | [[3,0],[0,3]] |

The fixture classes are separable **by construction** (amplitude/pitch/pause
design), so 1.000 proves only that wav → features → train → predict works
end-to-end. It says nothing about real speech or depression. Agent 3's
`models/classical.joblib` + `src/models/metrics_classical.json` are likewise
`dataset_kind: SYNTHETIC` (its own synthetic feature table). Real-data results
must be recomputed after legitimate dataset placement and will very likely
land near the honest literature scale (best official-split GitHub AUC 0.578),
**not** near 96%.

Evaluation helpers (`src/evaluation/metrics.py`): classification
(acc/balanced-acc/F1/ROC-AUC/confusion), PHQ regression (MAE/RMSE/R²) **vs a
mean-predictor baseline** (R² ≤ 0 vs mean = no measurable skill), calibration
ECE + bins, participant-level split audit (IDs per fold, positive counts,
overlap check), and per-gender slices. The audit also carries the standing
leakage warning (no segment-random splits, no Ellie, no gender feature) and
the test-CSV-no-labels note.

---

## Project layout

```
app/streamlit_app.py            # Streamlit UI (guarded import; headless-testable helpers)
src/data/loader.py              # Agent 2: discovery, splits, transcripts, participant segments
src/features/audio_features.py  # Agent 2: 119 canonical FEATURE_NAMES, extract_features
src/models/classical.py         # Agent 3: DepressionClassifier, participant CV, predict_audio
src/models/deep_audio.py        # Agent 4: mel CNN / frozen-SSL heads / heuristic tier
src/models/text_sentiment.py    # Agent 4: participant-only text sentiment (lexicon/DistilBERT)
src/models/__init__.py          # package marker (Agent 5 integration seam)
src/evaluation/metrics.py       # Agent 5: metrics, calibration, split audit, fairness slices
src/evaluation/predictor.py     # Agent 5: CONTRACT resolver (deep -> classical -> bundles -> honest)
scripts/eda_and_features.py     # Agent 2: raw -> data/processed/features.csv
scripts/train_classical.py      # Agent 3: classical training (synthetic or features.csv)
scripts/train_deep.py           # Agent 4: deep training (mel/embeddings .npz; synthetic smoke)
scripts/train_all.py            # Agent 5: end-to-end orchestration (synthetic or real)
scripts/predict.py              # Agent 5: CLI, prints CONTRACT JSON
tests/test_app_smoke.py         # Agent 5 tests (metrics/splits/predictor/CLI/app/README/gitignore)
tests/test_data_features.py     # Agent 2 tests
tests/test_classical.py         # Agent 3 tests
tests/test_deep.py              # Agent 4 tests
research/RECOMMENDATION.md      # Agent 1: build order + acceptance criteria
research/github_survey.md       # Agent 1: fetched survey (facts, benchmarks, pitfalls)
data/raw/                       # you place restricted DAIC-WOZ here (git-ignored)
data/processed/features.csv     # Agent 2 output (synthetic until real data is extracted)
models/                         # trained bundles (git-ignored): classical.joblib, synthetic_fallback.joblib
```

## Agent map (ownership — `docs/CONTRACT.md`)

| Agent | Domain | Owns |
|---|---|---|
| 1 | Research | `research/` (survey + recommendation) |
| 2 | Data + Features | `src/data/`, `src/features/`, `scripts/eda_and_features.py`, `tests/test_data_features.py` |
| 3 | Classical ML | `src/models/classical.py`, `scripts/train_classical.py`, `tests/test_classical.py` |
| 4 | Deep Audio + Text | `src/models/deep_audio.py`, `src/models/text_sentiment.py`, `scripts/train_deep.py`, `tests/test_deep.py` |
| 5 | App + Eval + Integration | `app/`, `src/evaluation/`, `scripts/train_all.py`, `scripts/predict.py`, `README.md`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `tests/test_app_smoke.py` (+ `src/models/__init__.py` seam) |

Canonical imports for integrators:

```python
from src.data.loader import discover_daic_woz_root, load_splits, load_participants, parse_transcript, participant_segments
from src.features.audio_features import FEATURE_NAMES, extract_features, make_synthetic_wav, LIBROSA_AVAILABLE
from src.models.classical import DepressionClassifier, predict_audio        # needs classifier/model_path
from src.models.deep_audio import predict_audio, DeepAudioPredictor          # untrained default = heuristic
from src.evaluation.predictor import predict_audio                           # CONTRACT resolver (app/CLI use this)
from src.evaluation.metrics import classification_metrics, audit_participant_splits, mean_predictor_baseline
```

## Limitations & ethics

- **Screening proxy, not diagnosis.** PHQ-8 ≥ 10 is a cut-point on a
  self-report questionnaire; borderline scores (9 vs 10) flip labels.
  `uncertain` band exists precisely for this. No clinical claim anywhere.
- **Tiny N.** 107 train / 35 dev participants — seed variance swamps model
  differences; report AUC + repeated-seed/CV spread, not a single %.
  Expect honest AUCs near the literature (≈0.58 best official-split GitHub),
  not leaderboard numbers.
- **Leakage is the default failure mode** (segment-random splits → fake ~96%;
  Ellie prompts → fake ~0.90 F1). Participant-only audio/text, participant-
  disjoint folds, split audit printed with every evaluation.
- **Bias.** Gender (and speaker identity) can shortcut embeddings; we report
  per-gender slices and never train on gender. Small slices ⇒ noisy gaps —
  always report counts. The dataset's demographics (US volunteers, 2014–2019
  era) limit generalisation; acted-emotion corpora (RAVDESS/CREMA-D) are
  **not** depression evidence and are not used.
- **Privacy & access.** DAIC-WOZ audio is scrubbed but still sensitive,
  restricted-access research data: USC agreement route only, no redistribution,
  no circumvention. Trained bundles in `models/` are git-ignored.
- **Sentiment ≠ depression** (see above); the sentiment head is a proxy with
  its own uncertainty, never trained on PHQ labels.
- **Synthetic ≠ real.** Every number in this README's Results section is from
  fixture tones / synthetic feature tables and proves plumbing only.

## Tests

```bash
python -m pytest tests/test_app_smoke.py -v     # Agent 5 (metrics, splits, predictor, CLI, app import, README, gitignore)
python -m pytest tests/ -v                      # full suite (Agents 2-4 test files included)
python -m py_compile app/streamlit_app.py src/evaluation/metrics.py src/evaluation/predictor.py scripts/predict.py scripts/train_all.py
```

Research basis: `research/RECOMMENDATION.md` and `research/github_survey.md`
(all URLs fetched 9 Dec 2026; metrics quoted only where they appear on the
fetched page/paper). Dataset: USC DAIC-WOZ (restricted — official route only).
