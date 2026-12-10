# Testing evidence — DAIC-WOZ voice-screening UI and API (Round 3, real-data clips)

**Role:** R3 testing agent (fleet of 3). **Date:** 10 December 2026.
**Scope of this file:** fresh browser-UI test, fresh API clip batch, and error/edge
checks run this session against the already-running servers. This file is the
standalone testing-evidence source for the report's Testing section;
`analysis_v3/test_report.md` was deliberately **not** rewritten.
**Facts baseline:** `report_final/REPORT_CONTRACT.md`; UI structure from
`app_html/index.html`; API behaviour from `app_html/server.py`.

## Environment and method

- HTML UI server already running, not restarted: `http://127.0.0.1:8501/`
  (pid 2235127 from `logs/html-ui.pid`,
  `python app_html/server.py --port 8501`).
- Report server already running: `http://127.0.0.1:8765/index.html` returned HTTP 200.
- Pre-test health: `GET /api/healthz` → `{"ok": true}`;
  `GET /api/status` → `predictor_imported: true`, classical route available,
  deep route unavailable (no trained artifact, fail-safe skip),
  RAM available 1.16 GB at that moment.
- No new servers started, nothing installed. All API calls were **sequential**
  (single inline Python `urllib` script per phase) per the RAM rule.
- True labels re-verified this session from `data/raw/DAIC-WOZ/dev_split.csv` /
  `train_split.csv` (PHQ8_Score): 335→12, 302→4, 330→12, 303→0, 307→4.
  A clip is called **correct** below only if the returned label is
  `likely_depressed` for PHQ-8 ≥ 10 or `likely_not_depressed` for PHQ-8 < 10;
  `uncertain` is recorded as **inconclusive**, the opposite label as **wrong**.
- "ms" in the batch table is the server-reported `_server.ms`
  (feature extraction + prediction), not client wall time, unless stated.

## (a) Browser UI test — real clip through the web page

Steps performed with the browse tools on a new background tab at
`http://127.0.0.1:8501/` (HTTP 200, title "DAIC-WOZ voice screening —
5–10 second clip"):

1. Snapshot before upload: heading "Test a 5–10 second voice clip",
   "Analyse clip" button disabled, backend status loading.
2. Upload to `#file-input`. **Tooling note:** the browse uploader only accepts
   files under its file roots (`/tmp`) whose parent directories are not
   group/world-writable, so both the instructed project path
   (`app_html/test_clip_335.wav`) and `/tmp/opencode/real-clips/335_pos_clip.wav`
   were rejected. A byte-identical copy was placed at
   `/tmp/r3-ui-test/test_clip_335.wav` (md5 `b04e4476e27ccfa9dd17d4c91024199c`,
   identical to both `app_html/test_clip_335.wav` and
   `/tmp/opencode/real-clips/335_pos_clip.wav`) and uploaded successfully
   (`via: copy`, filename `test_clip_335.wav`).
3. After upload the page showed the audio player (0:00 / 0:09) and file meta
   "test_clip_335.wav · 9.5 s · 297 KB"; "Analyse clip" became enabled.
4. Clicked `#predict-btn`; `#result-body` became visible.
5. Result rendered (snapshot + DOM eval + screenshot all agree). Verbatim
   values shown on the page:

   - Probability: **85%** (API value 0.8528218559023731)
   - Label: **likely depressed**
   - Confidence: **0.853**
   - PHQ-8 regression: **18.1**
   - Model: `classical_logistic_regression [features: agent2:src.features.audio_features]`
   - Server time: **158 ms** (158 ms in the UI run; 161.5 ms for the same clip
     in the API batch below — consistent)
   - Gauge: 1x10s display tier, uncertain band [0.32, 0.68],
     caption "predictor label is authoritative … band_source=predictor_label"
   - Speech sentiment proxy (audio only, no transcript supplied):
     valence **0.13**, arousal **0.35**, label **low_arousal_flat**
   - Acoustic features table present with 12 rows:
     `duration_s 9.5000`, `low_energy_ratio 0.8737`, `mean_abs 0.0041`,
     `n_channels 1.0000`, `peak 0.0790`, `rms 0.0068`,
     `sample_rate 16000.0000`, `silence_ratio 0.5526`,
     `spectral_bandwidth 1669.1805`, `spectral_centroid 1485.4530`,
     `spectral_rolloff85 2936.8421`, `zcr 0.0423`
   - System status card: backend "Connected", trained tiers "classical",
     RAM 1.18 GB, and the hard-coded "251 ✓ Tests passed, 1 skipped
     (full suite, controller-run)" card (a display string in `index.html`,
     not live evidence — see section (d)).

**Screenshot: SUCCESS.** Saved to `report_final/assets/ui_result_335.png`
(2036 × 1760 px full-page PNG, obtained via the `/tmp` copy above because the
screenshot path must also be inside the browse file roots, then copied into
`report_final/assets/`). The image was read back and visually verified: the
result panel shows 85% / "likely depressed", gauge, confidence 0.853,
PHQ-8 regression 18.1, model name, 158 ms, sentiment bars (0.13 / 0.35,
`low_arousal_flat`), the collapsed "Acoustic features used" section, and the
"Research screening only" callout. The features details element is collapsed
in the screenshot; its 12 rows were verified via snapshot/DOM eval instead.

![UI result state for the 335 clip](assets/ui_result_335.png)

*Figure: Browser result state after uploading the 9.5 s participant clip from
participant 335 (dev, PHQ-8 = 12). Full-page screenshot, 10 Dec 2026.*

Interpretation: clip 335 is a true PHQ-8 ≥ 10 participant (PHQ 12), and the
end-to-end UI path — upload → WAV decode in browser → POST → feature
extraction → probability/label/sentiment/features render — works. This is a
plumbing/sanity result, not a held-out accuracy claim (see (e)).

## (b) API clip batch (fresh, sequential, this session)

`POST /api/predict` with raw WAV bytes (`Content-Type: audio/wav`), Python
`urllib`, one clip at a time. All six clips returned HTTP 200 with
`model_name = classical_logistic_regression [features: agent2:src.features.audio_features]`
and 12 features each, unless noted.

| Clip | Split / true PHQ-8 | Duration | Depression prob. | Label | Verdict | Server ms |
|---|---|---:|---:|---|---|---:|
| 335_pos (`335_pos_clip.wav`; byte-identical to `app_html/test_clip_335.wav`) | dev, PHQ 12 (pos) | 9.50 s | 0.852822 | likely_depressed | **correct** | 161.5 |
| 302_neg (`302_neg_clip.wav`) | dev, PHQ 4 (neg) | 8.27 s | 0.000023 | likely_not_depressed | **correct** | 73.3 |
| 330_speech (`330_speech.wav`) | train, PHQ 12 (pos) | 4.80 s | 0.989465 | likely_depressed | **correct** | 26.1 |
| 303_train_neg (`303_train_neg.wav`) | train, PHQ 0 (neg) | 13.46 s | 0.371440 | uncertain | **inconclusive** | 155.8 |
| 307 whole file (`307_AUDIO.wav`) | dev, PHQ 4 (neg) | 1238.80 s | 1.000000 | likely_depressed | **wrong** | 17140.3 |
| 9001 synthetic tone (`9001_P.wav`) | synthetic, no true label | 3.00 s | 0.999975 | likely_depressed | **n/a — meaningless by construction** | 43.1 |

Per-clip regression/confidence values (same responses): 335 PHQ-reg 18.11,
conf 0.853; 302 PHQ-reg 9.18, conf 0.99998; 330 PHQ-reg 15.09, conf 0.989;
303 PHQ-reg 7.62, conf 0.629 (= 1 − prob on the negative side);
307 PHQ-reg 0.0 despite prob 1.0; 9001 PHQ-reg 24.0.
Client wall time for 307 was 17185 ms (server 17140.3 ms) — the whole-file
request is accepted and processed, just slowly.

Honest notes on clip selection and outcome:

- **330 selection method.** `330_speech.wav` already existed, so it was not
  regenerated. Its provenance was re-verified against
  `data/raw/DAIC-WOZ/330_P/330_TRANSCRIPT.csv`: the Participant segment
  maximising duration × word-count is 424.93–429.73 s (4.80 s, score 76.8),
  "takes me a little while to fall asleep but once i'm asleep it's it's
  reasonably okay" — duration exactly matching the 4.80 s file. So the
  speech-segment clip used here is that best-segment participant speech.
- **330 laughter contrast (supplementary fresh run).** The only other 330
  clip on disk, `330_train_pos.wav`, is the 0.76 s `<laughter>` segment
  (33.07–33.83 s). Re-run fresh this session it returned prob **0.000222**,
  `likely_not_depressed`, PHQ-reg 21.78, server 34.0 ms — confirming the
  earlier-batch value (≈0.0002) and showing it is **wrong** for a PHQ-12
  participant. Same participant, same model: speech segment → 0.989
  `likely_depressed`; laughter segment → 0.0002 `likely_not_depressed`.
  Single-clip segment choice can flip the answer completely.
- **303 is inconclusive, not correct.** Prob 0.371 sits in the uncertain
  band; directionally below 0.5 for a PHQ-0 participant, but the honest
  label returned is `uncertain`. Counting only the four short real
  participant clips: 3 directional-correct (335, 302, 330-speech),
  1 inconclusive (303), 0 directional-wrong. With n = 4 hand-picked clips
  this is a sanity count, **not** an accuracy estimate.
- **307 whole file is wrong, and flagged.** The server returned the
  >60 s warning verbatim ("Whole-file analysis (>60 s): features include
  interviewer (Ellie) speech and long silences … treat this result as
  unreliable. Upload a 5–10 s participant-only clip instead.") alongside
  prob 1.0 `likely_depressed` for a PHQ-4 participant. The warning works;
  the number must not be trusted for whole interviews — exactly the
  documented limitation.
- **9001 synthetic tone is meaningless by construction — and revealing.**
  A 3 s synthetic tone (no speaker, no PHQ) returns prob 0.999975
  `likely_depressed`, PHQ-reg 24.0. There is no speech-presence or
  minimum-duration gate at the API label level: sub-5 s non-speech audio
  can still receive a confident label. (The web page warns under 4 s at
  file-select time, and the 0.76 s laughter clip above likewise got a
  confident label, conf 0.99978, while its own PHQ regression said 21.8 —
  probability label and regression can disagree sharply on very short or
  non-speech input.)

## (c) Error and edge cases

Sequential `urllib` checks against the same running server, in order:

| Case | Request | Result | Verdict |
|---|---|---|---|
| Empty body | POST `/api/predict` with zero-length body | HTTP **400**, `{"error": "empty body — POST raw WAV bytes"}` | **PASS** — rejected cleanly with a clear error |
| Non-WAV bytes | POST 63 bytes of plain text as the body | HTTP **200** JSON with `status: "no_model"`, `depression_prob: null`, `depression_label: "uncertain"`, `confidence: 0.0`, `features: null`, and `attempt_errors` reporting the deep probe was skipped (fail-safe) and `classical … ValueError: Could not read wav file … File format b'this' not understood. Only 'RIFF', 'RIFX', and 'RF64' supported.` Server time 8.2 ms | **GRACEFUL but misleading (failure found)** — valid JSON, no crash, but malformed input is signalled as a 200 "no model" payload, not an HTTP 4xx; in the UI this renders as "— / uncertain" with "No features returned (no-model state)" instead of the error banner |
| Transcript isolation | 335 clip bytes + `?transcript=` with a sad transcript ("I feel sad and hopeless … I cry every day, I have no energy, and I feel empty and worthless.") | HTTP 200; `sentiment_source: "text_lexicon"`, sentiment valence −0.925848, arousal 0.316667, label `negative` (audio-only was valence 0.127 / `low_arousal_flat`). **Depression prob bit-identical to the no-transcript run: 0.8528218559023731**, label and PHQ-reg 18.106 unchanged | **PASS** — transcript changes sentiment only, never the depression score |
| Health after errors | `GET /api/healthz`, `GET /api/status` after the above | `{"ok": true}`; status still `predictor_imported: true`, classical route available. Report server on :8765 also still HTTP 200 | **PASS** — server survives bad input; no restart needed |

Failures found, summarised: (1) non-WAV input returns HTTP 200
`no_model`/null-prob rather than a 4xx error (minor API-semantics issue);
(2) whole-file (≈21 min) input returns a confident wrong label, mitigated
only by the warning string; (3) very short / non-speech audio (0.76 s
laughter, 3 s synthetic tone) receives confident labels with no
minimum-duration or speech-presence gate.

## (d) Full-suite context — provenance of every number

- **CONTROLLER-VERIFIED, not re-run by R3:** the full test suite result
  **251 passed / 1 skipped** (`tests/`), and **v3 shards 199**, as recorded
  in `REPORT_CONTRACT.md` ("Tests: full suite 251 passed 1 skipped
  (controller run); v3 shards 199"). R3 did **not** re-run the full suite
  (RAM STOP rule: sequential spot checks only on this machine).
  The "251 ✓" card hardcoded in `index.html` is a display of that
  controller result, not independent evidence.
- **Spot-run by R3 this session (fresh):**
  `~/miniconda3/bin/python -m pytest tests/test_e2e_parallel.py -q`
  → **15 passed, 50 warnings in 5.95 s**. This module is the synthetic
  end-to-end parallel-pipeline test (8 synthetic participants, workers ≤ 2,
  no GPU/downloads/network by design); the warnings are fork-safety and
  NumPy-2.5 `shape` deprecation notices, none failing. It confirms the
  parallel extract→features→train→predictor-contract path still runs
  end-to-end, but it is a 15-test subset and says nothing by itself about
  the other 236 tests in the controller's 251.
- Everything in sections (a)–(c) above **is** fresh R3 evidence from this
  session against the live servers.

## (e) Limitations to carry into the report's Testing section

1. **Tiny, hand-picked clip set.** Six API clips plus one supplementary
   laughter clip, all from participants in the 33-participant project
   subset (29 train + 4 dev). Directional agreement on 335/302/330-speech
   demonstrates end-to-end plumbing and sanity, **not** held-out accuracy;
   held-out performance is the participant-level CV/OOF evidence in the
   contract (CV AUC 0.655 ± 0.252, OOF AUC 0.744, official dev n = 4 with
   TP = 0 at threshold), which this testing did not re-measure.
2. **Clip ≠ participant.** The model was characterised at participant level
   (aggregated windows), but the UI predicts from a single 5–10 s clip.
   The 330 pair (speech 0.989 vs laughter 0.0002, same PHQ-12 participant)
   shows single-segment choice can dominate the answer; pooled windows
   from the same interview are the reliable unit, as the UI itself states.
3. **Whole-file upload is unreliable by construction.** A full
   20.6 min interview (307) includes interviewer ("Ellie") speech and long
   silences unlike the participant-only training windows; it returned a
   confident wrong label (prob 1.0, PHQ 4) plus the >60 s warning, in
   ≈17.1 s. Report it as a known limitation, never as a result.
4. **No input-quality gate.** Sub-5 s and non-speech audio (0.76 s
   laughter; 3 s synthetic tone) receive confident labels (prob 0.0002 /
   0.99998) and a PHQ regression that can flatly contradict the label.
   Malformed (non-WAV) input degrades gracefully to a null-prob
   `no_model` payload but with HTTP 200 rather than a 4xx.
5. **Single-run, single-browser, loaded-machine timings.** Browser test
   used one tab/browser via the upload path only — the in-page microphone
   recorder was not exercised (no mic-permission run). Clip timings
   (26–162 ms server time for 4.8–13.5 s clips; 17.1 s whole-file) are
   single runs on a machine with only ≈1.2–2.4 GB RAM available; treat
   them as order-of-magnitude responsiveness evidence, not benchmarks.
   No concurrency/load testing was done (sequential-only RAM rule), so
   behaviour under simultaneous users is untested.
6. **Transcript behaviour is by design, and verified.** Supplying a
   transcript changes only the sentiment proxy (`text_lexicon` source,
   valence −0.93 / `negative` for the sad test text) and leaves the
   depression probability bit-identical — report users must not read the
   sentiment bars as part of the depression score.

### Suggested one-paragraph Testing summary for the report

> The web UI and JSON API were exercised end-to-end with real DAIC-WOZ
> participant clips of known PHQ-8 label (dev 335/PHQ 12 → 0.853
> `likely_depressed`; dev 302/PHQ 4 → 0.00002 `likely_not_depressed`;
> train 330/PHQ 12 speech segment → 0.989 `likely_depressed`; train
> 303/PHQ 0 → 0.371 `uncertain`) through both the browser (screenshot
> evidence, `ui_result_335.png`) and direct API calls (26–162 ms server
> time per short clip). A whole-interview upload (307, PHQ 4) returned a
> confident wrong label with an explicit >60 s unreliability warning in
> 17.1 s, a 0.76 s laughter segment from the same PHQ-12 participant
> flipped the prediction to 0.0002, and a 3 s synthetic tone scored 0.99998,
> showing that single-clip segment choice and non-speech input dominate
> individual results. Edge cases behaved as designed except that non-WAV
> input returns a graceful HTTP-200 null-probability payload rather than a
> 4xx error, and a supplied transcript changed sentiment only (probability
> bit-identical). The full suite stands at 251 passed / 1 skipped
> (controller-run; v3 shards 199), with an independent R3 spot-run of the
> synthetic parallel end-to-end tests passing 15/15. These clip checks are
> plumbing and robustness evidence on a handful of known-label clips, not
> a held-out accuracy estimate.

## Artefacts and cleanup

- `report_final/assets/ui_result_335.png` — full-page browser screenshot of
  the 335 result state (section (a)).
- Raw API responses from this session were captured to `/tmp` during the
  run; every number above is transcribed from those responses and from the
  browser snapshot/DOM values, and PHQ labels from the split CSVs.
- The temporary copy `app_html/test_clip_335.wav` was deleted after testing
  as instructed; the canonical copy remains at
  `/tmp/opencode/real-clips/335_pos_clip.wav` (md5
  `b04e4476e27ccfa9dd17d4c91024199c`).
- No other project files were modified by R3 testing.
