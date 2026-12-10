# Serving benchmark — predictor hygiene fix (W2-B, Round 3)

**Question:** does the served path (`src.evaluation.predictor.predict_audio`)
still pay A3's three wastes — per-call joblib reload, 2× discarded deep
heuristic calls via canonical+bare module twins — after the W2-B fix?

**Headline: yes, fixed and measured.** On the same minimal timing script,
same synthetic 5 s wav, warm median-of-5:

| path (5 s wav) | BEFORE (medians) | AFTER run 1 | AFTER run 2 |
|---|---|---|---|
| `predictor.predict_audio` (served) | **105.50 ms** | **51.91 ms** | **52.86 ms** |
| direct classical, mtime-cached (reference) | 31.61 ms | 34.43 ms | 40.28 ms |
| `DepressionClassifier.load` count / 3 predictor calls | **3 / 3** | **1 / 3** | **1 / 3** |
| deep `predict_audio` calls / 1 predictor call | 1 canonical + bare twin loaded (=2, per A3 probe) | **0** | **0** |
| bare `deep_audio` as separate module object | present | absent | absent |

A3 baseline for reference (`analysis_v2/latency_benchmark.md`, 9-run
interleaved medians, both envs): predictor 84.9–109.2 ms/5 s, direct cached
classical 30.2–41.8 ms/5 s. This session's BEFORE run (105.5 ms, load-count
3/3) reproduces A3; AFTER lands at ~52 ms on a contended box (see caveats) —
roughly half the BEFORE latency, with the reload and both heuristic calls
eliminated by construction (counts, not just timing).

> Research screening only — not medical diagnosis. Synthetic-clip timing
> only; no accuracy claimed. No training, no downloads.

---

## 1. Method and resource state

- **Resource guard:** `scripts/check_resources.py --json` returned **STOP**
  throughout (RAM available 1.22 → 1.17 → 1.09 GiB, < 2 GiB floor; loadavg
  5–9 from parallel swarm agents). Per CONTRACT3 discipline only light,
  sequential, synthetic-wav runs were executed (≤1 worker process at a time).
- **Full `scripts/bench_inference_v2.py` was NOT re-run**: its torch /
  random-weight wav2vec2 sections are heavy and irrelevant to this fix.
  Instead a minimal script (kept at `/tmp/opencode/w2b_bench.py` during the
  session; not a repo path) timed exactly the A3 classical/predictor
  sections:
  - wav: `audio_features.make_synthetic_wav` 220 Hz, tone 0.8 s / pause
    0.3 s, exactly 5 s, 16 kHz (same generator settings as A3);
  - timing: 1 warmup + 5 timed runs per path, `perf_counter`, median
    reported, sequential per path (direct cached classical, then predictor);
  - load counter: `DepressionClassifier.load` wrapped with a counter and
    classical `_MODEL_CACHE` cleared, then 3 predictor calls (the A3 probe);
  - deep counter: canonical `src.models.deep_audio.predict_audio` wrapped,
    1 predictor call counted; bare-twin presence checked in `sys.modules`.
- **Env:** conda `python` (CPython 3.13.13, numpy 2.5.1, scikit-learn 1.9.0,
  pandas 3.0.5, no librosa — numpy fallback backend, as in A3's conda env).
- Raw runs:
  - BEFORE: direct `[32.83, 31.62, 31.61, 30.79, 31.02]`;
    predictor `[105.5, 111.76, 112.33, 96.16, 83.63]`.
  - AFTER run 1: direct `[35.95, 33.38, 33.36, 34.92, 34.43]`;
    predictor `[55.85, 51.92, 51.91, 48.35, 40.69]`.
  - AFTER run 2 (loadavg 9.36 at start): direct `[51.49, 49.45, 39.43, 40.28, 31.41]`;
    predictor `[57.79, 50.9, 50.57, 53.26, 52.86]`.
    Note direct inflated +27 % vs run 1 while predictor held ~52 ms —
    CPU medians on this box carry ±30 % contention noise (A3 §1); the
    load/call **counts** (1/3 loads, 0 deep calls) are the robust evidence.

## 2. What was wrong (code evidence) and what changed

All changes in `src/evaluation/predictor.py` only (plus tests + this doc).

1. **Per-call reload bypassing the mtime cache.** `_call_predict` used to
   inject `model_path=<models/classical.joblib>` whenever the callee had a
   `model_path` parameter defaulting to None. In
   `src/models/classical.py:1422-1425`, a non-None `model_path` goes straight
   to `DepressionClassifier.load` and never touches `_MODEL_CACHE`
   (`_load_default_classifier`, keyed by path+mtime+size, lines 1396–1409).
   A3's probe: 3 loads/3 calls with `model_path`, 1/3 without.
   **Fix:** `_call_predict` (predictor.py:566) never passes `model_path`;
   classical is called as `predict_audio(wav)` and uses its cached default
   loader. Verified: 1 load/3 calls, before and after, in the timing script
   and in `tests/test_predictor_hygiene.py` (mocked + real joblib).
2. **Discarded deep heuristic, twice per call.** The candidate list tried
   `src.models.deep_audio`, `models.deep_audio`, and bare `deep_audio`.
   With `src/models` on `sys.path` (scripts do this), bare `deep_audio` is a
   *second module object* for the same file, so the loop called the
   heuristic via both objects and then discarded both results as untrained.
   **Fix:** one canonical candidate list (`src.models.*` only,
   predictor.py:80); `_resolve_canonical_module` returns the single
   canonical object. Adoption order (corrected in fix round 1 — the
   original wording here claimed bare-twin adoption that the code did not
   yet do): already-loaded canonical wins; otherwise an already-loaded
   bare twin is checked **first** and adopted as the canonical object
   (aliased in `sys.modules`, no import); only when neither is loaded is
   the canonical module imported, then aliased under the bare name so a
   later bare import reuses it. The predict loop also dedupes by module
   identity and allows at most one attempt per tier (`attempted_kinds`).
3. **Heuristic probe ran at all.** There is no trained deep artifact in
   `models/` and `deep_audio` has no trained flag/loader: its module-level
   `predict_audio(wav)` with no fitted objects always returns the untrained
   heuristic (`model_name="deep_audio/heuristic-untrained-fallback"`).
   **Fix:** `_deep_trained_status` (line 473) is evaluated **once, before
   any predict call**: probe allowed only on an explicit module trained
   marker (`TRAINED`/`MODEL_TRAINED`/`IS_TRAINED`/`HAS_TRAINED_MODEL`/
   `TRAINED_MODEL_LOADED` or `has_trained_model()`/`is_trained()` = True —
   checked defensively since deep_audio defines none today) or a deep
   artifact file under `models/` (`_find_deep_artifacts`, line 430;
   `classical.joblib`/`synthetic_fallback.joblib` explicitly excluded).
   No marker + no artifact ⇒ unknown ⇒ untrained (fail-safe): the heuristic
   is **never called** (0 calls measured). An explicit marker False vetoes
   artifacts.
4. **String-matching untrained detection.** `_is_untrained_heuristic`
   (line 617) now honours an explicit trained flag on the raw payload
   (`trained`/`is_trained`/`model_trained`/`trained_model` bools, or a
   `backend`/`source` naming a heuristic) before falling back to the legacy
   `model_name` check. Deep results additionally pass
   `_deep_result_is_trained` (line 637): explicit flag decides; heuristic
   indicators reject; otherwise accepted only if the pre-call gate allowed
   the probe. Unknown ⇒ untrained, never shipped as a prediction.

Not changed (deliberate): the CONTRACT dict, disclaimer, uncertain band,
fusion math, and `SeedEnsemblePredictor` (`src/models/parallel_training.py`,
W1-C's module — untouched). The bundle fallback's *selection/scoring logic*
is unchanged; only its loading is now cached (fix round 1, §6).

## 3. Interface-unchanged confirmation

- `predict_audio(wav_path, transcript=None) -> dict` signature unchanged;
  `__all__` unchanged. Return keys unchanged: the 7 CONTRACT keys
  (`depression_prob`, `depression_label`, `phq8_regression`, `sentiment`,
  `confidence`, `model_name`, `disclaimer`) plus the pre-existing additive
  extras (`status`, `features`, `message`/`attempt_errors` on no-model,
  `fusion` on fused results). Types unchanged (prob `float` in [0,1] when a
  trained tier answers, `None` only on the honest no-model tier).
- Uncertain band preserved: `label_for_prob` still maps p ∈ [0.35, 0.65]
  (inclusive) to `"uncertain"` (pooled default; no tier argument exists on
  this resolver, and none was added).
- `normalize_prediction` signature unchanged. `_is_untrained_heuristic`
  gained an optional second parameter (`raw=None`) — backward compatible
  (existing callers/tests pass one argument). `_call_predict` gained a
  default for `transcript` — backward compatible.
- `model_availability()` top-level keys unchanged (`routes`,
  `joblib_bundles`, `any_available`); route dicts keep
  `route/module/available/function/reason` (+ deep-only additive
  `caveat/trained_marker/deep_artifacts/probe_allowed`). One visible
  change: 3 canonical routes instead of 9 alias rows, and the deep route
  now reports `available=False` when only the heuristic exists (truthful;
  `any_available` still True via classical/bundles). The app iterates
  routes generically, so this is display-safe.
- `src/evaluation/__init__.py` re-exports unchanged and still valid.

## 4. Tests

`tests/test_predictor_hygiene.py` (12 tests, all passing, ~1 s, mocked
except one real-joblib test that skips cleanly if `models/classical.joblib`
or sklearn is absent):

- cache: mocked classical replicating real cache semantics — 1 load over
  3 predicts and `model_path` seen as `None` on every call; plus a direct
  `_call_predict` unit test; plus the real-joblib load-counter test (==1).
- deep gate: 0 heuristic calls with no artifact; exactly 1 canonical call
  (bare twin 0) with an artifact + explicit `trained=True` (fusion result);
  artifact present but heuristic-named result still discarded.
- trained-flag branches: marker True/False veto/callable, artifact-only,
  classical-only dir, explicit-flag wins over name both ways, unknown
  fail-safe, legacy helper compatibility.
- contract/band: keys/types/disclaimer on synthetic wav (fake and real
  classical), inclusive [0.35, 0.65] boundaries via `label_for_prob`,
  `normalize_prediction`, and end-to-end fake-classical predict.

Existing suite re-run after the fix: `tests/test_app_smoke.py` — **17
passed** (includes predictor contract, CLI subprocess, app import).
`py_compile` clean on both edited/created Python files.

## 5. Honest residuals and caveats

- **Remaining predictor-vs-direct gap (~12–17 ms median on this contended
  box):** the resolver still extracts its 10 simple features up front
  (A3 measured 4.0–4.1 ms/5 s) because the returned `features` extra and the
  bundle/no-model fallbacks use them; the rest is resolver/normalize overhead
  inside ±30 % swarm-contention noise. A3's quiet-box expectation after this
  fix was ~35–45 ms/5 s served; re-measure on a quiet box before quoting
  tighter numbers. Deferring simple-feature extraction until a fallback
  needs it was considered and rejected for this change: it would alter the
  returned `features` payload on the classical path for ~4 ms.
- **Bundle fallback loading (updated fix round 1):** bundle loads are now
  cached by (resolved path, mtime, size) via `_load_bundle_cached`, the
  same discipline as the classical loader — see §6. It remains unreachable
  on the normal served path (classical tier answers first), but can no
  longer regress into a per-call reload if it becomes the serving path.
- **Deep tier stays gated off until a trained deep loader exists.** That is
  the intended fail-safe: when the parallel C-fix (or a future trainer)
  lands a deep artifact loader, it should also set an explicit trained
  marker (`TRAINED = True` / result `trained=True`) — this resolver will
  then probe deep exactly once via the canonical module. Artifact presence
  alone already allows one probe, but a heuristic-named result is still
  discarded post-hoc.
- Timing is synthetic-tone only, conda numpy-fallback backend, 46 KB
  synthetic-trained logistic joblib (as A3). A larger (RF/HGB) classical
  model would make the eliminated per-call reload worth more, not less.

*Files: `src/evaluation/predictor.py` (fix), `tests/test_predictor_hygiene.py`
(tests), this doc. No edits to `src/models/*`, `app/*`, or `report_v2/`.*

---

## 6. Fix round 1 report (per finding, file:line + verbatim counts)

Resource state at fix time: `check_resources.py` verdict **STOP** (RAM
available 1.44 GiB). Light sequential conda-python runs only; timing
re-measurement skipped as non-trivial under STOP — call/load **counts**
below are the evidence, per review instruction.

**IMPORTANT — bare-twin adoption order.** `src/evaluation/predictor.py:383`
`_resolve_canonical_module` now checks `sys.modules` for the bare twin
*before* any import: already-loaded canonical → return it (alias bare if
absent); else already-loaded bare → adopted as
`sys.modules["src.models.<kind>"]` with **no import**; only when neither
is loaded is canonical imported. §2 item 2 above corrected to match.
Test `tests/test_predictor_hygiene.py:291`
`test_bare_twin_adopted_first_without_import`: verbatim counts —
import-counter calls `[]` (0 imports), `got is bare` True, canonical alias
present. PASSED.

**Minor — dead code removed.** `_default_classical_bundle` deleted
(formerly predictor.py:560-563); repo-wide source grep
`grep -rn --include="*.py" --include="*.md" "_default_classical_bundle"
src tests app scripts analysis_v3 analysis_v2 docs` → `source-grep exit:1`
(0 source hits; only a stale `__pycache__/predictor.cpython-312.pyc`
binary still contains the old code object, invalidated by mtime on use).
Unreachable text check (former predictor.py:813) deleted — guarded earlier
by the `text_sentiment and transcript is None` continue. Duplicated
CONTRACT paragraph (former lines 30-34) deduped to one accurate paragraph
at predictor.py:30-31.

**Minor — marker parsing.** `_parse_trained_marker` (predictor.py:466):
string-safe (`"false"/"0"/"no"` → False, `"true"/"1"/"yes"` → True,
case/space-insensitive); present `None` → False **veto** (documented;
missing marker stays unknown/None). Applied at module-marker parsing
(predictor.py:488 `_module_trained_marker`) and payload flags
(predictor.py:633 `_explicit_trained_flag`, formerly bare `bool()` at
:609). Artifact-prefix brittleness documented in `_find_deep_artifacts`
(predictor.py:436): prefixes are guessed conventions, fail-safe direction
(miss ⇒ classical serves; false positive ⇒ ≤1 wasted probe, result still
trained-checked). Test `tests/test_predictor_hygiene.py:315`
`test_marker_string_parsing_and_none_veto` PASSED (incl. string-False
vetoing a present artifact).

**Minor — `_call_predict` blind retry removed.** predictor.py:602 now
decides transcript acceptance from `inspect.signature` (explicit param or
`**kwargs`) and calls `fn` **exactly once**; internal `TypeError`
propagates. Test `tests/test_predictor_hygiene.py:340`
`test_call_predict_transcript_once_and_internal_typeerror_not_retried`:
verbatim counts — transcript fn calls `1` (transcript received), `**kwargs`
fn calls `1`, raising fn calls `1` with `TypeError: inside fn` propagated.
PASSED.

**Minor — bundle fallback cache.** `_load_bundle_cached`
(predictor.py:723) + `_BUNDLE_CACHE` (predictor.py:720), keyed by
(resolved path, mtime, size); `_predict_with_bundle` uses it
(predictor.py:742). Test `tests/test_predictor_hygiene.py:373`
`test_bundle_cache_loads_once_and_reloads_on_change`: verbatim counts —
joblib loads over 3 `_predict_with_bundle` calls `1`, prob `0.8` each;
after size-changing rewrite loads `2`. PASSED.

**Minor — tier-label trust.** `normalize_prediction` (predictor.py:287)
now always derives `depression_label` via `label_for_prob(prob_f)`
(predictor.py:328): the predictor's pooled [0.35, 0.65] band is
authoritative over a tier's own band (classical defaults to (0.4, 0.6),
classical.py:976/1281-1283, and could emit `likely_*` inside the pooled
band). CONTRACT keys checked (`docs/CONTRACT.md` interface block lists the
exact 7 keys): **no key added** — label corrected only, no debug field.
Test `tests/test_predictor_hygiene.py:399`
`test_tier_label_corrected_to_pooled_band`: p=0.5+`likely_depressed` →
`uncertain` (unit and end-to-end), p=0.9+`uncertain` → `likely_depressed`,
p=0.38+`likely_not_depressed` → `uncertain`, key set unchanged. PASSED.

**Re-verification (verbatim):** `python -m py_compile
src/evaluation/predictor.py tests/test_predictor_hygiene.py` → clean.
`python -m pytest tests/test_predictor_hygiene.py tests/test_app_smoke.py
-v -p no:xdist` → **34 passed** (17 hygiene incl. 5 new fix-round tests +
17 app-smoke), `16 warnings` (pre-existing joblib/numpy DeprecationWarning
in real-classical test). No timing spot-check re-run (RAM STOP; counts
above are the evidence per instruction).
