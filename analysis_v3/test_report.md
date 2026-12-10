# Round-3 v3 test report (W2-C shard runner)

- Generated: 2026-12-09T18:59:22.340431+00:00
- Python: `/home/parshu/miniconda3/bin/python`
- Resource guard verdict: **STOP — forced under STOP (--force-under-stop)** (RAM available 1.785 GiB; reasons: ['RAM available 1.79 GiB < 2.00 GiB floor'])
- Method: sequential single-process pytest shards, workers<=2 in e2e (<=4 in Wave-1 suites), synthetic data only, no GPU, no downloads.
- Interpreter: `/home/parshu/miniconda3/bin/python` (Python 3.13.13, pytest 9.1.1). Core deps present: numpy, pandas, sklearn, joblib; optional heavy deps: torch absent, librosa absent, streamlit absent — e2e never requires them (pure ui_theme, pinned-backend detection, no embeddings stage).
- Resource guard checks: 9 (at invocation + re-checked before each shard; verdicts: STOP x9). On STOP, shards run only under explicit --force-under-stop (CONTRACT3: <2 GiB defers); without it the runner aborts with exit 3 before any shard.

## Verification sequence

- This run: resource guard checked at invocation and re-checked before each requested shard (9 checks: STOP x9); exit code 0; forced_under_stop=True.
- Each requested shard ran as a separate sequential pytest subprocess (never xdist/concurrent); canonical totals are the generated table below.
- Historical: Direct `pytest tests/test_e2e_parallel.py -v` → **15 passed in 5.38s** (pytest wall; 6.3s process wall) [W2-C initial run, 2026-12-10].
- Historical: Per-shard `--shard` invocations all passed in the initial run; canonical full run via `--write-report` (all 8 shards sequential, exit 0) — see the generated shard table for the current run's verbatim counts.
- Historical: Fix Round 1: report template now owns all curated sections; partial --write-report refused (exit 2) unless --allow-partial-report; STOP enforced by default (exit 3) with per-shard rechecks, proceeding only under explicit --force-under-stop. Guard/render logic unit-tested in tests/test_run_tests_v3.py (render-only + mocked guard, no shard runs): **16 passed in 0.04s**. E2E direct re-run: **15 passed in 4.83s**. Runner `--shard e2e_parallel` without force under STOP: **exit 3, 0 shards run**; with --force-under-stop: **exit 0, 15 passed, predict median 0.0238s**, recheck recorded before the shard.

## Shard results

| Shard | Status | Passed | Failed | Skipped | Errors | Xfailed | Exit | Wall (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| resource_guard | pass | 30 | 0 | 0 | 0 | 0 | 0 | 0.558 |
| data_features | pass | 15 | 0 | 0 | 0 | 0 | 0 | 0.801 |
| parallel_extract | pass | 17 | 0 | 0 | 0 | 0 | 0 | 1.77 |
| parallel_windows | pass | 20 | 0 | 0 | 0 | 0 | 0 | 2.966 |
| parallel_training | pass | 30 | 0 | 0 | 0 | 0 | 0 | 5.171 |
| predictor_hygiene | pass | 17 | 0 | 0 | 0 | 0 | 0 | 1.895 |
| ui_theme_app_smoke | pass | 55 | 0 | 0 | 0 | 0 | 0 | 2.772 |
| e2e_parallel | pass | 15 | 0 | 0 | 0 | 0 | 0 | 5.07 |

**Totals (run shards): 199 passed, 0 failed, 0 skipped, 0 errors, 0 xfailed; wall 21.003s; shards passed 8/8 run.**

## Baseline comparison

- Round-1 baseline: 68 passed, 1 skipped. Round-1 baseline (pre-Round-3 parallel suites); v3 shards add new suites, so totals are compared as additions, not 1:1 replacements.
- This run: 199 passed, 0 failed, 0 skipped across the v3 shards above.
- Arithmetic delta vs Round-1: +131 passed, -1 skipped, 0 failed. Caveat: the v3 shard list adds the Round-3 suites (parallel_extract/windows/training, resource_guard, predictor_hygiene, ui_theme_app_smoke, e2e_parallel) that did not exist in Round 1, so the delta is mostly new coverage, not a like-for-like recount. No previously-passing behaviour in the listed shards regressed (0 failed above). `tests/test_classical.py` and `tests/test_deep.py` are **not** in the brief's v3 shard list and were not run here — they remain outside this comparison. `tests/test_run_tests_v3.py` (this runner's own unit tests) is likewise not a shard and was not run by the shards it describes. Count arithmetic at this regeneration (`pytest --collect-only`): full `tests/` collects 252 tests = 199 in the v3 shards + 19 (`test_classical.py`) + 18 (`test_deep.py`) + 16 (`test_run_tests_v3.py`); the shard/full difference is exactly those three excluded suites (recount if suites grow).

## Deferred / not run

- (none; all 8 requested shards ran)

## Latency sanity (warm predictor, synthetic wav)

- Warm `predict_audio` median of 3 synthetic calls in e2e shard: **0.023s** (test asserts <2.0s; measured 0.023–0.04s across W2-C runs — ~50x headroom, still anti-flake).
- Cross-checks (historical, W2-C initial run): direct `-s -k latency` median **0.040s** (samples 0.038/0.043/0.040s); earlier `--shard e2e_parallel` run median 0.027s. All ≪1s target. Predictor tier in these runs is the existing `models/classical.joblib` (synthetic-old bundle accepted per brief; CONTRACT keys/types/disclaimer asserted, tier not pinned).

## Failures (evidence tails)

- (none)

## Findings (F1 FIXED in W1-C fix round 2; F2/notes reported — `src/*` is owned by other agents)

- **FIXED (W1-C fix round 2): BOOKKEEPING_COLS + canonical_119 branch (parallel_training.py:335-341,551-554); `prepare_table` (raw W1-B `features.csv`) now yields exactly 119 canonical `FEATURE_NAMES`; bookkeeping recorded dropped. E2E manual restriction now redundant.** Historical context: before the fix, a CSV round-trip of a canonical `METADATA_COLS + FEATURE_NAMES` table through `prepare_table` yielded 125 feature columns (119 acoustic + `start_sec`, `end_sec`, `orig_start_sec`, `participant_weight`, `synthetic`, `participant_only_proven`), so the e2e test manually restricted the training frame to `participant_id/split/phq8_score/phq8_binary + FEATURE_NAMES`; that restriction is now redundant (harmless if kept).
- **F2 (minor, warnings only):** the direct e2e run emitted 50 warnings — multiprocessing `fork()` DeprecationWarning from the features/training pools in a process that previously ran extraction threads, and a joblib/NumPy-2.5 `array.shape` DeprecationWarning. No failures; noted because fork-after-threads is the documented hazard the bounded pools try to avoid (`forkserver` is used for training; features use `fork`).
- **Concurrency note (not a failure):** `tests/test_predictor_hygiene.py` grew from 12 to 17 tests during the initial W2-C session (concurrent W2-B work). The per-shard pre-run collected 12 (pass), the canonical full run collected **17 (pass)** — shard tables use each run's own count.
- **Count-parsing fragility (deferred minor):** passed/failed/skipped/errors are regex-parsed from the pytest `-q` summary line (`_parse_counts`); a future pytest wording change can drift counts. Per-shard `evidence_tail` is retained in the JSON summary for audit.
- **Fixture isolation (deferred minor, accepted trade-off):** the e2e module-scoped fixture runs the pipeline once and shares artifacts across stage tests (fast, <60s target); a per-test isolation refactor is deferred.

## Not covered / deferred by design (not RAM-blocked shards)

- Real remote range/full-zip fetch: **not exercised** (no network, no agreement). E2E asserts the fail-closed gate instead: `ParallelExtractor` with a `range` task and no `allow_remote` raises `PermissionError`, and a 10-byte cap refuses every participant (`refused_cap`).
- GPU/SSL embeddings: not in the e2e path (torch absent). The `parallel_windows` shard covers the stub timing mode only.
- librosa backend path: librosa absent in this env, so e2e ran the pinned `numpy` backend (recorded backend asserted per-row). If librosa is installed later, e2e passes `allow_librosa=True` explicitly via `detect_backend()` rather than silently drifting.
- Live Streamlit server: streamlit absent; UI coverage is the pure `app/ui_theme.py` helpers (gauge edges incl. predictor-authoritative precedence) plus the headless `test_app_smoke` shard.
- `tests/test_classical.py`, `tests/test_deep.py`, `tests/test_run_tests_v3.py`: outside the brief's v3 shard list; not run by the shards (see Baseline caveat for the count arithmetic).
