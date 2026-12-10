# Final whole-branch review package — Round 3 (heavy parallelism)
BASE: 93ae5cb (master). No commits this round (ledger ruling: untracked project folder, parallel agents instructed not to commit). Review by file list + test evidence below; read files directly.

## New Round-3 files (daic-woz-speech-depression/)
Extraction: src/data/parallel_extract.py (1659 lines), scripts/download_parallel.py, scripts/package_pendrive.py, tests/test_parallel_extract.py (17)
Windows/features/embeddings: src/features/parallel_windows.py (1363), scripts/extract_parallel.py, tests/test_parallel_windows.py (20)
Training: src/models/parallel_training.py (2003), scripts/train_parallel.py, tests/test_parallel_training.py (30)
Guard/DAG: scripts/check_resources.py, analysis_v3/parallel_plan.md, analysis_v3/resource_budget.json, tests/test_resource_guard.py (30)
Serving: src/evaluation/predictor.py (hygiene fix), tests/test_predictor_hygiene.py (17), analysis_v3/serving_benchmark.md
UI: app/streamlit_app.py (815), app/ui_theme.py (1029), app/.streamlit/config.toml, tests/test_ui_theme.py (38)
Tests/e2e: tests/test_e2e_parallel.py (15), scripts/run_tests_v3.py, analysis_v3/test_report.md, tests/test_run_tests_v3.py (W2-C fix, pending)
HTML: report_v2/index.template.html + report_data.json + index.html (Frameworks + Parallelism sections, green/grey tokens), analysis_v3/html_parallel_notes.md
Docs: analysis_v3/CONTRACT3.md, docs/superpowers/plans/2026-12-09-daic-woz-shortclip-e2e-plan.md (updated: 10GB cap, pendrive)

## Controller-verified evidence (re-run by orchestrator)
- test_parallel_extract+data_features: 32 passed (post-fix)
- test_parallel_windows: 20 passed
- test_parallel_training+e2e: 45 passed; F1 repro now 119 canonical exact
- test_resource_guard: 30 passed; checker live STOP (RAM ~1.3-1.7GB) exit3
- test_predictor_hygiene+app_smoke: 34 passed
- test_ui_theme+app_smoke: 55 passed; headless streamlit exit2 (absent)
- test_e2e_parallel: 15 passed (controller run)
- Full shard totals (W2-C claim, pre-fix): 191 passed/0 failed 21.3s sequential — TO BE RE-RUN at final integration after W2-C fix
- HTML served http://127.0.0.1:8765/index.html 200, headings present, PLACEHOLDER 0 (re-verify at integration after W2-D fix)

## Controller final integration (orchestrator-run after all tasks complete)
- `pytest tests/ -q` (single process, sequential): **251 passed, 1 skipped, 216 warnings in 32.49s**
- HTML: curl localhost:8765 → 200, 134492 bytes (post W2-D fix)
- Resource guard at integration: STOP (RAM 1.759 GiB available) — all runs sequential tiny/forced, no OOM

## Task verdicts (all reviewed)
W1-A extraction complete (re-review clean) · W1-B windows complete (PASS) · W1-C training complete (PASS + F1 PASS) · W1-D guard complete (PASS) · W2-A UI complete (PASS r2+r3) · W2-B serving complete (PASS) · W2-C e2e Approved w/ 2 Important → fix round1 IN FLIGHT · W2-D HTML Changes→fix round1 DONE controller-verified served, re-review IN FLIGHT

## Deferred minors inventory (triage at final review)
W1-A: nested-only discovery depth0. W1-B: windows.jsonl rewrite-before-refusal on deleted rerun; --workers validation timing; WindowSpec.from_dict legacy proven-default; RMS parity; torch timing split; librosa worker test. W1-C NB1-NB9 (threshold_source label, manifest helper default loud, partial-calibrator edge, one-direction predictor check, RF test theatre, non-gate JSON NaN, dropped recording (partially fixed F1), fingerprint scope doc, _draw_once docstring) + camelCase fallback leak. W1-D: wall-clock nits, DAG S2 edge (W2-D addressed in HTML), CLI coverage gaps, argparse exit2, partial-GPU semantics documented. W2-B: marker doc inconsistency, bundle cache collision/unbounded, opaque-callable transcript, grep self-ref. W2-A: live render cannot-verify, max-float display string cosmetic. W2-C: fixture isolation, streamlit substring check (pending fix round).

## Gates still closed (by design)
Real participant download/training: USC agreement confirmation PENDING user. SSL weights download deferred (RAM). Live Streamlit render deferred (package absent). S2 fine-tune gated on dev evidence that doesn't exist yet (no real data).
Ruling for integration: SeedEnsemblePredictor must NOT route through predictor.normalize_prediction (pooled band would overwrite per-tier bands) without tier-aware handling.
