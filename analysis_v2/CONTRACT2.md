# Round-2 Contract (orchestrator-owned — agents do NOT edit)

Goal: End-to-end plan + training ETA + max-accuracy/min-latency design for
DAIC-WOZ speech depression screening from **5–10 seconds of participant voice**,
ending at the dataset at https://dcapswoz.ict.usc.edu/wwwdaicwoz/
Deliverable: light-themed HTML report, served on localhost by orchestrator.

Existing project (Round 1, verified): /home/parshu/projects/exp/daic-woz-speech-depression/
- src/data/loader.py (discovery, recomputed PHQ>=10, participant-only), src/features/audio_features.py (119 FEATURE_NAMES, librosa+numpy fallback)
- src/models/classical.py (DepressionClassifier, synthetic-trained joblib exists), src/models/deep_audio.py (MelCNN, frozen wav2vec2/HuBERT/WavLM blocks 8+10, EmbeddingHead), src/models/text_sentiment.py
- src/evaluation/predictor.py (tiered resolver, p∈[.35,.65]=uncertain), app/streamlit_app.py
- Tests: 68 passed, 1 skipped (conda py3.13 numpy/sklearn, no librosa/streamlit/torch there)
- Envs: /usr/bin/python3 = torch 2.7.1+cu118; RTX 4070 Laptop 8GB; conda = sklearn env
- Research verdicts (research/github_survey.md, RECOMMENDATION.md): official splits 107/35/47,
  test CSV has NO labels, best official-split GitHub AUC 0.578, ~96% claims = leakage,
  NEVER Ellie/gender features, NO segment-random splits, participant is group key.

## Round-2 hard constraints
- NO full training this round. NO downloading participant zips (each ~190–980 MB,
  189 files ≈ 80+ GB total per directory listing fetched by orchestrator).
  Small files only OK: split CSVs (≤3 KB), documentation PDF (92 KB), documents.zip if needed.
- Benchmarks allowed: inference/feature timing on synthetic clips, stub/random-weight models.
- Accuracy claims must distinguish: (a) single 5–10s clip, (b) pooled multiple 5–10s windows
  from one interview (participant-level) — the latter is legitimate and far more accurate.
- Respect USC access terms: plan must include agreement/access check, NO circumvention,
  resumable subset download (train+dev first, prototype subset option).
- Every ETA must show arithmetic (size ÷ bandwidth, clips × per-clip time, epochs × steps)
  and label MEASURED vs ESTIMATE. Never present synthetic metrics as real.

## Ownership (edit ONLY your paths)
- A1 Data-source: analysis_v2/data_source.md, analysis_v2/dataset_sizes.json
- A2 Short-clip accuracy: analysis_v2/short_clip_accuracy.md
- A3 Latency benchmark: analysis_v2/latency_benchmark.md, analysis_v2/benchmark_results.json, scripts/bench_inference_v2.py
- A4 Training ETA: analysis_v2/training_eta.md, analysis_v2/eta_calculation.json
- A5 HTML shell: report_v2/index.template.html, report_v2/build_report.py, report_v2/report_data.schema.json
  (orchestrator fills final data + serves localhost/index.html after integration)
