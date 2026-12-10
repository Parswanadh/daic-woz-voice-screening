# W2-D HTML parallelism section — change notes (Round-3)

**Agent:** W2-D (Wave 2) · **Scope honoured:** edited only `report_v2/index.template.html`,
`report_v2/report_data.json`, rebuilt `report_v2/index.html`, and this notes file.
`report_v2/build_report.py` was **not** changed — the new section is static template HTML in the
Frameworks pattern, so no builder/schema churn was needed. No `app/`, `src/`, `scripts/` edits.
No servers started (orchestrator owns `localhost:8765`); no test suites run (RAM ~1.6 GiB available —
grep/static checks only).

> Path note: the brief's relative paths resolve under `daic-woz-speech-depression/` (the session cwd is
> the parent `exp/`). The orchestrator's server serves `report_v2/` as its root (`/index.html` → 200).

## Section inventory (new `<section id="parallelism">`, nav link after Frameworks)

Heading: **"Heavy parallelism — how the work is fanned out"**, placed Frameworks → Parallelism → Accuracy.

| # | Brief item | Where it landed |
|---|---|---|
| 1 | DAG diagram (inline SVG, existing teal/paper tokens) | `figure.chart` SVG `viewBox 1080×505`: access gate → CD census ∥8 IO → range download ∥8 IO → windows → features (8 prod / 4 half-tier) ∥ embeddings (1 GPU, B=16 fp16, prefetch 2) → per-participant join (wav deleted) → seed heads ∥≤4 ∥ budget draws ≤4 → calibration freeze + adoption gate (deep-green SERIAL) → serving fix (dashed plumbing) → UI/tests → pendrive ★. Legend inside SVG: teal-tint = parallel pool; hatched = serial bottleneck (GPU/human/write); deep green = serial decision; dashed = plumbing that may overlap. |
| 2 | Worker-budget table (stage \| workers \| RAM class \| why \| checkpoint key) | 12-row table + tier-rule callout: STOP <2 GiB → `pool_tier "none"`/0; CAUTION <6 GiB (max(6, floor), or any caution dimension) → `"half"` (download 4, features 4, seeds 2, draws 2, prefetch 1); GO ≥6 GiB → `"full"`. GPU allowances documented: `--ignore-pid <embeddings_pid>` (repeatable; usurper pid still STOPs), `--allow-gpu-process`, `--cpu-only`. |
| 3 | Amdahl ETA table (S0/S1/S2, range vs full-zip) | 6-row table: S1 range @100 ~10–14 min; full-zip @100 ~95–120 min; S1 range @25 ~40–46 min; S0 range 3–5 / full-zip 19–24 min; S2 range 0.8–2.2 h / full-zip 2.3–3.7 h; machine-only speedup 1.8–2.5×. MEASURED primitives vs ESTIMATE composition labelled per row + primitives note. |
| 4 | Checkpoint/resume box | Callout: `(participant_id)` download/census; `(participant_id, window_id)` windows/features (+`encoder`); `(config, seed)`+hashes training (+`epoch` FT); `(budget, draw, seed)` draws; `(budget_tier)` calibrators; `(package_manifest)` pendrive. Append-only/flush/skip-done/truncate-tail; synthetic resume tests named by file+test. |
| 5 | Deliberately NOT parallelised | Four risk-cards: GPU encoder sequence/FT seeds; calibration freeze/adoption gate/threshold; final test verification; pendrive copy — plus dev-CI (±0.20, n=35) note. |
| 6 | ≤10 GB cap + pendrive cross-reference | Reconciled callout: 67.577 GB full MEASURED vs 5.66 GB range ESTIMATE; 10.96 GiB cumulative; ~11.9 GiB peak incl. one transient zip **if wavs kept (over cap)**; cap-compliant join-delete peak ≤~4 GiB ESTIMATE; links to Frameworks box. Frameworks callout peak sentence also corrected (see inconsistencies). |
| 7 | Live status strip (honest) | Top callout: built + synthetic-tested, no participant audio downloaded, real training gated on USC agreement confirmation (or `$DAIC_WOZ_PATH`); suites named, only in-repo-documented counts cited (resource_guard 30 per plan §2; predictor_hygiene 12 per serving doc §4); serving BEFORE 105.50 ms → AFTER 51.91/52.86 ms phrased as "resolver-side single candidate, no per-call reload", explicitly **no** process-wide single-object guarantee. |

Style: existing classes only (`figure.chart`, `table-scroll`, `callout`, `risk-list`/`risk`, `note`,
`basis` pills); no new CSS, no palette change (report keeps its light teal/paper theme).

## Numbers — sources

- Worker budgets, tiers, GPU allowances, checkpoint keys, disk transients: `analysis_v3/parallel_plan.md`
  §1–§3 + Fix-Round-1/5 appendix; `analysis_v3/resource_budget.json` (`guard_thresholds`,
  `pool_sizing_rule`, `per_stage_budgets`).
- Amdahl inputs/totals: parallel_plan §4.0–§4.4; resource_budget.json (`amdahl_inputs`,
  `wall_clock_model_est`). MEASURED primitives: classical 0.065 s/10 s window; SSL B=16 136 win/s
  (B=8 131, B=1 88); LR CV 5×3 0.59 s; FT step (B=8 last-2) 0.151 s. ESTIMATEs: 6,390 S1 windows,
  feature-pool adopted 4× (ceiling 6.6×, s=0.03/p=8), range fraction 0.08372 (n=1, ID 300).
- Sizes: train+dev 67.577 GB (62.936 GiB) MEASURED (A1 via report_data dataset block); range transfer
  5.66 GB ESTIMATE; cumulative audio 10.96 GiB / peak ~11.9 GiB incl. transient zip (W1-D corrected).
- Serving: `analysis_v3/serving_benchmark.md` headline table + §1–§2 (BEFORE 105.50 ms; AFTER
  51.91/52.86 ms; 1 load/3 calls; 0 deep-heuristic calls; contended-box caveat). Wording follows the
  brief's corrected phrasing — the benchmark doc's own "single canonical object" language is **not**
  repeated as a process-wide guarantee.
- Test/resume claims: test names grepped (light) in `tests/test_parallel_extract.py`,
  `test_parallel_windows.py`, `test_parallel_training.py`; counts cited only where a read doc states
  them (see inconsistencies (f)).

## `report_data.json` minimal edits (builder-validated)

1. Hero ETA `~30–75 min` → `~10–14 min` (Round-3 parallel plan; full-zip 95–120; speedup 1.8–2.5×).
2. Latency tier "Predictor as-served today" (85 ms, pre-fix waste note) → post-fix ~52 ms tier with
   W2-B basis/note; pipeline step-6 tag/detail updated to match.
3. Training-ETA scenario `total_display`s (S0/S1/S2) → W1-D ranges; S2 arithmetic compute phrase updated.
4. Disk-peak strings corrected in 4 places (training footnote, Recommended download why, fallback note,
   Risks disk detail): "peaks ~11.9 GiB" → ≤~4 GiB cap-compliant streaming (10.96 cumulative /
   ~11.9 incl. transient zip if kept).
5. Recommended "Serving hygiene" why → measured post-fix ~52 ms wording. In the template, the Frameworks
   serving-diagram caption (85–109 ms) and extraction-cap bullet (~11.9 GiB "respected") were corrected likewise.

## Inconsistencies found (reported; fixed only where listed above)

- **(a) Stale ETAs vs W1-D §4 — FIXED in totals, residual in arithmetic strings.** Hero + scenario
  totals updated; the S1 arithmetic string still carries the Round-2 joined-call figure
  ("features RTF 0.0149 ≈16 min sequential") whereas the parallel plan's per-window design prices
  sequential features at 415 s (6.9 min) and calls the joined path a rejected alternative. Left as-is
  to keep edits minimal — orchestrator may want the arithmetic rewritten.
- **(b) Pre-fix serving numbers in existing sections — FIXED.** Latency tier, pipeline tag, Recommended
  why, and the Frameworks caption previously quoted 85–109 ms as current.
- **(c) "~11.9 GiB peak, cap respected" — FIXED** everywhere in my files (template + 4 JSON strings)
  to the W1-D corrected reading: 11.9 GiB is the if-kept peak **over** the cap; ≤~4 GiB is the
  streaming-delete peak.
- **(d) Meta banner still Round-2.** `meta.date_label`/`data_status`/`footer_note` still describe the
  "Round-2 swarm final (A1–A5)" report. Left untouched (orchestrator integration owns meta) — the new
  section is explicitly labelled Round-3/W2-D.
- **(e) Agent map still Round-2 only.** `agents.rows` lists A1–A5 + Orchestrator; no W1-A…D / W2-A…D rows.
  Not added (not requested; avoids implying ownership I cannot verify for parallel agents).
- **(f) Test-count mismatch (minor).** parallel_plan §2 cites `test_resource_guard.py` "30 passed";
  a light grep counts 22 `def test_` functions (parametrisation presumably accounts for the rest).
  The section cites "30 passed (parallel_plan §2)" with attribution rather than asserting it directly.
- **(g) Ordering tension (minor).** The plan DAG fits calibrators (stage 6) before budget-curve eval
  (stage 7); the brief's diagram order is heads ∥ draws → calibration/gate. The diagram follows the
  brief; the table notes calibrators fit ≤4 tiers ∥ then freeze serially. No numbers affected.
- **(h) Checkpoint-key naming (minor).** Brief item 4 says "model+seed+hashes"; CONTRACT3 +
  resource_budget.json say `(config, seed)`. Section uses `(config, seed)` + hashes-in-record.
- **(i) Fused ~40 ms target unchanged.** Still labelled ESTIMATE (A3 measured parts) in Latency/
  Frameworks — now distinct from the measured ~52 ms classical-only post-fix serving. Not a
  contradiction, but readers must not conflate the two; the captions say so.

## Verification (light, this session)

- Builder: `built .../report_v2/index.html ... (125697 bytes, no placeholders left)` — exit 0.
- `grep -c PLACEHOLDER` on built HTML → **0**; no `{{...}}` placeholders remain.
- `curl http://127.0.0.1:8765/index.html` → **200**; heading "Heavy parallelism — how the work is
  fanned out" present in served bytes; section order frameworks (line 228) → parallelism (346) →
  accuracy (572) in served HTML.
- Spot-greps in served bytes confirm: tiers/`pool_tier`, `--ignore-pid`, `B=16 fp16`, `1.82 GiB`,
  `10.96 GiB`, `67.577 GB`, `5.66 GB`, `10–14 min`, `95–120 min`, `1.8–2.5`,
  "resolver-side single candidate, no per-call reload", `105.50 ms`, checkpoint keys, NOT-parallelised list.
- No heavy suites run, no server started, RAM respected (~1.6 GiB available at last `free`).

---

Status: DONE_WITH_CONCERNS

## Fix Round 1/5 report (W2-D)

Concerns (HTML/template itself is consistent; residuals are in other agents' docs):
(1) `analysis_v3/serving_benchmark.md` §4 prose still says "12 tests" for `test_predictor_hygiene.py`
while the file now greps 17 `def test_` (and the reviewer's §6 figure is 17) — the report uses 17 per
the reviewer instruction and a light grep count; the stale "12" is W2-B's doc to amend.
(2) S2 fine-tune `epoch` in the checkpoint key is design-level only: `grep epoch
src/models/parallel_training.py` returns nothing, so the report labels it "Design: heads code key +
epoch (gated S2 scope)" instead of presenting it as implemented.
(3) Reviewer cite `parallel_training.py:562-566` did not contain the key on re-read; the training key
was verified at the module docstring (`parallel_training.py:16-18`) instead.

Per-finding fixes (owned files only; `build_report.py` untouched):

- **IMPORTANT 1 — S1 arithmetic:** `report_data.json:257` (scenario arithmetic) and `:383`
  (next-steps item 4) now read per-window `6,390×0.065 s = 415 s ≈6.9 min sequential (parallel ~104 s
  at adopted 4×)` per parallel_plan §4.0. Sweep: `grep "16 min"` over template+JSON → **0 hits**;
  `grep "16 min sequential"` on built HTML → **0**.
- **IMPORTANT 2 — hero serving note:** `report_data.json:22` now "Predictor post-fix (W2-B):
  51.91/52.86 ms measured … resolver-side single candidate, no per-call reload". Latency
  `total_display` (`:238`) upper bound swept: `~0.03–0.05 s … post-fix; 10 s ≈0.08–0.17 s pre-fix
  predictor range (post-fix 10 s unmeasured)`. Sweep: `grep "85–109"` over template+JSON → **0**.
- **SPEC checkpoint keys (verified against code by light grep/sed):**
  windows/features → `(participant_id, window_id, start_sec)` (`parallel_windows.py:27,247-248,311`)
  in worker table rows 3/4a (`index.template.html:485-486`) and checkpoint box (`:537`);
  embeddings → implemented per-participant `.npy`/`.meta.json` resume (`parallel_windows.py:1171,1202-1213`),
  plan design key `(participant_id, window_id, encoder)` labelled as design-only (table `:487`, box `:537`);
  training → `(model, seed, features_hash, labels_hash, groups_hash, n_splits, subsample_frac)`
  full in table (`:488`) and box (`:538`), shorthand `(model,seed,+hashes)` in DAG (`:402`) and table
  workers cell; `(config, seed)` / "data/code hashes" phrasing removed (`grep "config, seed"` → **0**).
- **MINOR meta:** `report_data.json:5` date_label → "10 Dec 2026 — Round-3 final (W1/W2 waves
  integrated)"; `data_status` rewritten Round-3 (W1 primitives/W2-B serving, synthetic-only caveat
  kept); `footer_note` sources extended with W1-D/W2-B docs. Template banner has no hardcoded text
  (it renders `{{DATA_STATUS}} · {{DATE_LABEL}}`), so no template change was needed there.
- **MINOR agent map:** `report_data.json` agents intro updated + 8 rows appended (W1-A/B/C/D,
  W2-A/B/C/D; 14 rows total, Orchestrator last); template caption → "Round-2 + Round-3 ownership"
  (`index.template.html:713`).
- **MINOR DAG ordering:** Row 3 redrawn as the sequential chain heads (5) → calibrators ∥≤4 tiers →
  serial freeze (6) → budget draws (7) → adoption gate (8), arrows + aria-label + figcaption updated
  (`index.template.html:360,402-410` region); worker table stage 6 and 7 split into separate ordered
  rows. **S2 box added:** hatched "S2 · Fine-tune (gated branch) ★ 1 GPU" box under the gate with a
  "pass →" arrow (`:434` region; viewBox height 505→562, legend moved to y=528).
- **MINOR access-gate hatch:** access box now `fill="url(#par-hatch)"` + deep stroke (was dashed
  white), matching the legend's hatched = serial bottleneck.
- **MINOR stale strings:** Recommended intro `8–45 min` → Round-3 ranges (compute 8–20 pooled /
  25–45 sequential per A4; wall ~10–14 min @100 range); next-step S2 keeps `1–3.5 h compute ESTIMATE`
  with Round-3 total `~0.8–2.2 h @100 range` appended; hygiene count 12 → 17
  (`index.template.html:351`; grep-counted 17 `def test_` in `tests/test_predictor_hygiene.py`).
- **MINOR palette:** CONTRACT3 green/grey applied to every hex occurrence in
  `index.template.html` (CSS tokens + comments + SVG fills/strokes + JS chart colours):
  `#0E7C7B→#1E7A46` (56), `#0A5E5D→#14532D` (17), `#E2EFEC→#E4F0E7` (15), `#D9E2DD→#D8DED9` (3),
  `#1D2A29→#1C2420` (30), `#5A6B67→#5F6B66` (51), `#FAFAF8→#F3F5F1` (6) — 178 replacements.
  Post-fix grep of all seven old hexes in template **and** built HTML → **0** each; `#FFFFFF`/`#F2F5F3`
  (surface/status text) intentionally retained.

Verification (Fix Round 1, light):
- Builder exit 0: `built .../index.html (132985 bytes, no placeholders left)`; `grep -c PLACEHOLDER` built → **0**.
- Old-hex grep (template + built) → **0** for all 7; new-hex counts in template: `#1E7A46`=57,
  `#14532D`=20, `#E4F0E7`=16, `#D8DED9`=3, `#1C2420`=33, `#5F6B66`=51, `#F3F5F1`=6.
- `curl http://127.0.0.1:8765/index.html` → **200** (134492 bytes); served greps confirm "Round-3 final",
  W1-A/W2-D rows, `51.91/52.86 ms`, `415 s`, `(participant_id, window_id, start_sec)`, `features_hash`,
  "Fine-tune (gated branch)", new hexes; section order intact in served bytes:
  frameworks (228) → parallelism (346) → accuracy (584).
- No suites run, no server started (RAM ~1.4 GiB available at `free` this round).
