# Round-3 parallel plan — heavy parallelism, expert-trainer orchestration (W1-D)

**Role of this document:** the single end-to-end DAG, worker budgets, wall-clock
model and stop conditions the Wave-1/2 agents and the orchestrator run against.
Machine-readable twin: `analysis_v3/resource_budget.json`. Guard tool:
`scripts/check_resources.py` (stdlib only; other agents call it — see §2).

**Live snapshot at writing (MEASURED by W1-D, 2026-12-10):** 22 CPUs · RAM
available **~1.4–1.5 GiB** (`free -h`; checker live runs 1.58→1.38 GiB across
Round 3, swap 18/26 GiB used) ·
RTX 4070 Laptop 8188 MiB total / 905 MiB used / 6878 MiB free, **0 compute
processes** · disk **127 GB free** (126.7 GiB) · loadavg ≈3.3/3.3/3.9.
**Checker verdict right now: `STOP`, exit 3 — RAM only** (`<2 GiB` floor).
GPU, disk and load dimensions are all GO. No heavy pool may launch on this
box until desktop/Chrome/VS Code pressure drops or those apps are closed;
until then: `py_compile`/static checks only (CONTRACT3 swarm discipline).

**Labels:** `MEASURED` = timed/observed on this machine (Round-2 A1/A3/A4 or
W1-D live check). `ESTIMATE` = arithmetic from stated assumptions. Sources:
A1 `analysis_v2/data_source.md` (exact zip bytes MEASURED by HEAD),
A3 `analysis_v2/latency_benchmark.md`, A4 `analysis_v2/training_eta.md`,
A2 `analysis_v2/short_clip_accuracy.md` (budget-curve protocol, dev CI).

---

## 1. DAG of all stages

Legend: `∥` parallel edge (independent work, may overlap) · `★` serial
bottleneck · checkpoint keys are append-only JSONL, resume skips done keys,
outputs are never rewritten (CONTRACT3 principle 5).

```
[0 ACCESS GATE ★human] ──► [1 CD CENSUS ∥8 tail fetches] ──► [2 RANGE DOWNLOAD ∥8 IO]
   USC agreement           per-file MEASURED entry sizes        │ inflate+CRC per pid ∥
   (days, calendar) ───────┘ (replaces A1 n=1 estimate)         ▼
                                              [3 WINDOWS per pid (transcripts)] ──┬──► [4a FEATURES ∥8 CPU procs]
                                                                                   └──► [4b EMBEDDINGS ★1 GPU, B=16 fp16, prefetch×2]
                                              wav+transcript deleted per pid ◄── JOIN (both 4a and 4b done for that pid)
                                                                                   │
        [5 HEADS ∥≤4 seed cells] classical ∥ SSL-probe (text gated) ◄────────────┘
                              │
        [6 CALIBRATORS per budget tier ∥≤4 tiers] ──► [7 BUDGET-CURVE EVAL ∥≤4 draws/bootstrap]
                              │                                │
                              └──────────────► [8 ADOPTION GATE ★serial decision] ──► (probe ≤ classical ⇒ STOP: no fine-tune)
                                                                                          │ pass
        [9 PREDICTOR FIX ∥can overlap 4–8] ──┐                                            ▼
        [10 UI ∥Wave-2 agents] ─────────────┼──► [11 PENDRIVE PACKAGE ★serial write+hash] ──► [12 TESTS sequential shards]
        [9/10 plumbing only; final model/backend lock waits for 8]                            (synthetic shards may run earlier, §6)
                                              [S2 branch after 8: FINE-TUNE ★1 GPU, seeds sequential]
```

| # | Stage | In → Out (checkpoint/resume key) | Parallelism | Serial bottleneck |
|---|---|---|---|---|
| 0 | Access gate | USC agreement confirmed (or local `$DAIC_WOZ_PATH`) → recorded go/no-go in manifest | none — human | ★ calendar days; dominates everything if slow (A1 §0) |
| 1 | CD census | HEAD bytes (A1 JSON) + tail-range GET → per-file entry manifest JSONL `(participant_id)` | 8 IO threads, ≤70 KB fetch each (A1 MEASURED tail ≈631 B CD for ID 300 +overhead) | server latency per fetch; total ≤10 MB (142 × ≤70 KB ESTIMATE) |
| 2 | Range download | CD offsets → `_AUDIO.wav`+`_TRANSCRIPT.csv`(+COVAREP/FORMANT if used) entries only → inflate → CRC32+SHA256+byte-length verify, manifest JSONL flush per file `(participant_id)` | 8 IO threads (ceiling; §3 ramp rule); inflate/CRC per participant ∥ with other downloads | ★ network line rate — parallelism hides latency, cannot beat bytes×8/goodput |
| 3 | Windows | transcript → `windows_index` (pid,start,stop,voiced_s) `(participant_id,window_id)` | trivial CPU; per-participant shards ∥ stage 2/4 | none (parse 1.15 ms/pid MEASURED, A4 §3.5) |
| 4a | Classical features | wav window → 119-feature row, pinned numpy-fallback backend `(participant_id,window_id)` | 8 CPU processes, participant-sharded (§2) | RAM pool size (§2 formula); join alignment |
| 4b | Frozen SSL embeddings | wav window → 768-d fp16 embedding/encoder `(participant_id,window_id,encoder)` | CPU prefetch queue depth 2 ahead of GPU | ★ **single GPU** — encoders run sequentially; B=1→16 buys only 1.55× (A4 MEASURED) |
| 4a∩4b | Transient-wav join | per-pid refcount: delete wav+zip only after **both** 4a and 4b ack that pid | — | enforces ≤10 GB extraction cap (§3) |
| 5 | Heads | features/embeddings → per-seed-per-fold models+metrics `(config,seed)` | ≤4 CPU procs over `(model,seed)` cells; classical ∥ SSL-probe branches | aggregation after all cells (leak-safe ordering) |
| 6 | Calibrators | OOF predictions → per-tier Platt/isotonic + thresholds `(budget_tier)` for 1×5s/1×10s/3×10s/10×10s/full | ≤4 tiers ∥ | fit source is train-CV/dev-OOF only; **never test, never 0.5-by-default** |
| 7 | Budget-curve eval | frozen probs → A2 protocol: R=20 draws × ≥5 seeds × 5 budgets, participant-bootstrap CIs `(budget,draw,seed)` | ≤4 draw/bootstrap workers, independent RNG streams per key | ★ **dev statistics**: n=35 (12+) ⇒ AUC CI ≈±0.20 (A2 Hanley–McNeil); parallel draws shrink window variance, **not** participant variance |
| 8 | Adoption gate | dev table (identical splits) → decision record | none | ★ serial decision: fine-tune (S2) only if frozen probe beats classical on dev (CONTRACT3 principle 2) |
| 9 | Predictor fix | resolver hygiene (A3 §5.1: no `model_path=` reload, skip discarded deep heuristic ×2, dedupe modules) | plumbing ∥ stages 4–8 (synthetic-verifiable) | final backend/model lock waits for stage 8 |
| 10 | UI (Wave 2) | Streamlit green/grey per CONTRACT3 palette; warm single serving process, hop=window streaming | parallel *agents*, one serving *process* | browser/serve verification serial per agent (§6) |
| 11 | Pendrive package | models+features+embeddings+manifests+checker+weights → copy → SHA256 verify `(package_manifest)` | hashing files ∥≤4; copy itself | ★ pen-drive write speed; freeze source tree during copy |
| 12 | Tests | synthetic unit/e2e shards, then final sequential verification | **shards sequential** (§2) | orchestrator's final sequential run is the gate |

Full-zip fallback (if range extraction is not permitted by the agreement):
stage 2 becomes whole-zip download → selective entry extraction → CRC →
delete zip, **≤4 concurrent** (transient-disk arithmetic in §3). Everything
downstream is identical. Naive keep-zips+full-extract is FORBIDDEN
(150.0 GiB ESTIMATE for train+dev > 127 GB free, A1 §9).

---

## 2. Resource guard — `scripts/check_resources.py`

Stdlib-only checker; prints JSON `{ram_available_gb, cpus, gpu_free_mib,
disk_free_gb, loadavg, verdict}` (+ used/total GPU, process count, reasons,
thresholds). RAM from `/proc/meminfo` MemAvailable (fallback `free -h`),
GPU from `nvidia-smi`, disk from `shutil.disk_usage`, load from
`os.getloadavg()`. Light CPU only — safe to poll between shards.

```bash
python scripts/check_resources.py --json            # exit 0 GO / 2 CAUTION / 3 STOP
python scripts/check_resources.py --json --min-available-gb 6   # heavy stage: STOP if <6 GiB
python scripts/check_resources.py --json --require-gpu          # STOP if GPU status unknown
# Re-poll DURING the planned features∥embeddings overlap (our own GPU stream
# must not false-STOP; a different pid still does):
python scripts/check_resources.py --json --ignore-pid <our_embeddings_pid>
```

**ONE tier rule (checker is source of truth; this section mirrors it):**
**STOP** RAM < `--min-available-gb` (default 2 GiB) → pool_tier `"none"`;
**CAUTION** RAM < max(6 GiB, floor) → pool_tier `"half"` (download 4,
features 4, seeds 2, draws 2, prefetch 1); **GO** otherwise → pool_tier
`"full"` (the §3 GO-state budgets). At 5 GiB the answer is therefore
unambiguous: CAUTION/half, features = 4, never 8. Any non-RAM CAUTION
(disk <2× floor, load ≥ CPUs, unknown/partial GPU) also drops pool_tier
to `"half"`; the JSON report carries explicit `ram_tier` + `pool_tier`
fields so no operator has to re-derive this.
**GPU:** strict mode (default) refuses launch if another compute process
exists or GPU used >6144 MiB (6 GiB). Allowances for *our own* stream:
`--ignore-pid PID` (repeatable; the embeddings pid recorded at launch —
use this on every mid-run re-poll during 4a∥4b overlap), `--allow-gpu-process`
(blanket process-ignore; >6 GiB-used STOP still applies; only when the
caller owns the GPU stream), `--cpu-only` (ignore the GPU dimension
entirely; pure-CPU gates; mutually exclusive with `--require-gpu`).
Partial/unknown GPU query results ⇒ CAUTION (STOP under `--require-gpu`).
**STOP** disk free < `--min-disk-free-gb` (default 10 GiB = extraction cap).
**Orchestrator discipline:** call it before launching *each* pool/stage
(and re-poll every ~10 participants / 60 s during long stages, with
`--ignore-pid <embeddings_pid>` while 4b is running). STOP ⇒ pause new
tasks (in-flight tasks drain to their JSONL checkpoint), never
kill-and-rewrite. CAUTION ⇒ half pools per the tier rule above.

Live run by W1-D (this machine, right now):

```json
{"ram_available_gb": 1.38, "cpus": 22, "gpu_free_mib": 6874, "gpu_used_mib": 909,
 "gpu_total_mib": 8188, "gpu_process_count": 0, "gpu_other_process_count": 0,
 "gpu_mode": "strict", "disk_free_gb": 126.705,
 "loadavg": [4.96, 4.88, 4.40], "verdict": "STOP", "ram_tier": "STOP",
 "pool_tier": "none",
 "reasons": ["RAM available 1.38 GiB < 2.00 GiB floor"]}
```
(exit 3; re-run at Fix Round 1/5 — RAM drifted 1.58→1.38 GiB, verdict
unchanged). Fixture tests: `tests/test_resource_guard.py`, 30 passed.

---

## 3. Per-stage worker budgets + the RAM formula

GO-state budgets (checker GO / pool_tier `"full"`; CAUTION/`"half"` ⇒
halve every pool — download 4, features 4, seeds 2, draws 2, prefetch 1).
The pools are *ceilings inside one
orchestrated script*, not independent agents: exactly **one heavy CPU pool
and/or the single GPU stream** runs at a time (the 4b prefetch exception
below). Never launch `download_parallel` + `extract_parallel` +
`train_parallel` as three simultaneous pools.

| Stage | Workers (GO) | RAM budget | GPU | Disk/transient |
|---|---|---|---|---|
| CD census (1) | 8 IO threads | negligible | — | ≤10 MB transfer |
| Range download (2) | **8 IO threads** | ~50–100 MB/thread ESTIMATE (streaming inflate; measure on S0) | — | in-flight only: 8 × ~79 MiB wav ESTIMATE ≈0.62 GiB (§4; S1-mean zip basis) |
| Full-zip fallback (2′) | **≤4 concurrent** (not 8) | as above | — | 4 × max zip 0.935 GiB MEASURED ≈3.7 GiB worst case |
| Windows (3) | piggybacks on download/extract shard | negligible | — | index KBs |
| Features (4a) | **8 CPU processes**, BLAS/OMP threads pinned 1/worker | **8 × ~150 MB ESTIMATE = 1.2 GiB** (assumption, see below) | — | rows KBs; wavs transient |
| Embeddings (4b) | **1 GPU process, B=16 fp16**, CPU prefetch queue depth 2 | prefetch ≤2 helpers ≈0.3 GiB ESTIMATE; **GPU peak 1.82 GiB MEASURED** (A4 B=16) | ★ exclusive (`CUDA_VISIBLE_DEVICES=0`) | embeddings fp16 ≈9.8 MB/encoder S1 (A4) |
| Heads/seeds (5) | ≤4 CPU processes over `(model,seed)` cells | small (142×119 / 142×768 matrices) | — | KBs–MBs |
| Calibrators (6) | ≤4 tiers ∥, then serial freeze | negligible | — | KBs |
| Budget draws (7) | ≤4 workers | cached probs only, ≪0.5 GiB ESTIMATE | — | KBs |
| Fine-tune S2 (8-pass) | 1 GPU process; ≤2 dataloader helpers | memmap 1.54 GB on disk (train, A4 MEASURED-scale) | ★ exclusive; B=8 default | ≤2 ckpts/seed |
| Tests (12) | **sequential shards, 1 test process at a time** (pools ≤4 *inside* a shard) | shard-bound | only synthetic smoke | — |

**~150 MB/worker is an ESTIMATE, not measured** (per-window workers hold one
10 s clip, unlike A4's joined-clip workers at 0.3–0.5 GiB ESTIMATE).
Contract on S0: measure RSS of the first 2 feature workers before scaling;
replace 0.150 GiB in `resource_budget.json` with the measured value and
re-derive pool size. Do not scale on the estimate alone.

**Pool-size formula (re-evaluate at every checker call):**

```
workers = 0                                  if pool_tier == "none"  (STOP: RAM < floor)
workers = min(budget, budget//2)             if pool_tier == "half"  (CAUTION: RAM < max(6, floor), or any caution dimension)
                                               # download 4, features 4, seeds 2, draws 2, prefetch 1
workers = budget (8/8/4/4…)                  if pool_tier == "full"  (GO: RAM ≥ max(6, floor) and no caution dimension)
  subject to: workers × rss_est ≤ ram_available − 3.0 GiB reserve (orchestrator+desktop)
```
(`pool_tier`/`ram_tier` are checker JSON fields — read them, don't recompute.)

Worked now: available 1.38 GiB → STOP/`"none"` → 0 workers. At 5 GiB:
CAUTION/`"half"` → features 4 (by RAM alone (5−3)/0.150 = 13 would allow
more; the tier cap binds — intentionally, while the desktop is loaded).
At ≥6 GiB GO with measured 150 MB workers: (6−3)/0.15 = 20 ⇒ budget cap
8 binds first. **Download ramp rule:** start 4 threads; ramp to 8 only if
achieved goodput <80% of line rate on the S0 probe *and* zero 429/5xx —
8 threads cannot beat the line-rate cap (§4).

Weights during 4a∥4b overlap: feature pool 8→**4** while embeddings run
(2 prefetch helpers + 4a shards share 22 cores and the same RAM budget);
the GPU stream is the bottleneck there anyway, so this costs ~nothing.
Every mid-run re-poll in this window uses
`check_resources.py --json --ignore-pid <embeddings_pid>` (§2): our own
GPU process must not false-STOP the CPU pool, while any *other* new GPU
pid (a usurper) still STOPs new launches.

---

## 4. Amdahl wall-clock model (S0 / S1 / S2)

### 4.0 Inputs (all rates MEASURED unless tagged)

| Input | Value | Source |
|---|---|---|
| Train+dev bytes (142) | 67,576,573,673 B MEASURED (62.936 GiB) | A1 §2 HEAD |
| S0-24 bytes | 12,533,392,438 B MEASURED (11.673 GiB) | A1 §9 |
| Range-audio fraction | 0.08372 of zip bytes (**n=1, ID 300 MEASURED → bulk ESTIMATE** until stage 1) | A1 §3/§4 |
| S1 range transfer ESTIMATE | 5.66 GB → 30.2 min @25 / 7.5 @100 / 1.5 @500 Mbps (line rate) | A1 §4 |
| Participant speech, S1 central | 17.8 h = 63,900 s → **6,390** 10-s windows (low 4,090 / high 9,372) | A4 §2.2 ESTIMATE |
| S0 windows central | 1,080 (691–1,584) | A4 §2.2 ESTIMATE |
| Classical/window (10 s) | 0.065 s MEASURED (A4 median 0.063; A3 65.5 ms) | A4 §3.1, A3 §2a |
| Feature pool 8-proc sustained | ESTIMATE **3–6×** (A4); tiny-job MEASURED 1.76× incl ~1 s startup | A4 §3.1 |
| SSL B=16 fp16 pure compute | 136 win/s MEASURED; B=8 131 win/s; B=1 88 win/s | A4 §3.2 |
| SSL pipeline-effective | 30–80 win/s ESTIMATE (slicing/processor/python overhead unmeasured) | A4 §3.2 |
| Heads: LR CV 5×3 seeds | 0.59 s MEASURED; full sweep+calibration budget ≤60 s ESTIMATE | A4 §3.4/§4.3 |
| Budget-curve eval | ESTIMATE 30–120 s sequential (71k participant-draws over cached probs + 1,000-resample bootstrap; §1 stage 7) | A2 protocol arithmetic |
| Fine-tune step B=8 last-2 | 0.151 s MEASURED; 4,815 train win ⇒ 602 steps/ep; 4 ep × 3 seeds = 7,224 steps ⇒ 18 min pure | A4 §3.3/§4.4 |
| Disk, S1 audio-extracted cumulative | **10.96 GiB** ESTIMATE (0.1741 × 62.936 GiB zip bytes); +one transient zip (≤0.935 GiB) ⇒ **≈11.9 GiB peak if wavs kept — over the ≤10 GB cap; cap path must stream-delete** (below) | A1 §9 |

Feature work, sequential (per-window path, the Round-3 design):
S1: 6,390 × 0.065 s = **415 s (6.9 min)** · S0: 1,080 × 0.065 = **70 s**.
(Rejected alternative: one joined call/participant at RTF 0.015 MEASURED
⇒ 959 s S1 — A3 measured per-clip RTF 0.0066 and flags joined-call
superlinearity; per-window extraction + pooling avoids it and matches the
5–10 s-clip product. Do not pay for both.)

Amdahl ceiling for the feature pool alone, serial fraction s=0.03
ESTIMATE (manifest merge, shard imbalance), p=8:
speedup = 1/(0.03 + 0.97/8) = 1/0.151 = **6.6× ceiling**; planning adopts
A4's sustained **3–6×, central 4×** (startup, thread contention, RAM tiers).
Pooled feature wall: S1 415/4 = **104 s (69–138 s)**; S0 70/4 = **18 s (12–23 s)**.

Embeddings wall (single GPU, per encoder): pure compute S1 6,390/136 = 47 s;
pipeline ESTIMATE 6,390/80 … 6,390/30 = **80–213 s**; S0 8 s pure,
**14–36 s** pipeline. Prefetch/batching can only recover the gap down to
the 47 s GPU floor — they cannot parallelise the GPU itself.

### 4.1 S1 (142 participants, 1 encoder unless noted) — machine time excl. network & access gate

Sequential same-scope baseline (per-window features serial, embeddings
serial, no overlap): features 415 s + embeddings 80–213 s + heads/calibration
≤60 s + budget eval 30–120 s + census/index/misc ≈60 s ESTIMATE
= **645–868 s ≈ 11–14.5 min**. (A4's Round-2 *sequential* band was 25–45 min
because it priced the joined-call classical path (959 s), unzip ≈3 min, and
up to 3 encoders; the same-scope recompute above is the honest comparator
for the per-window design.)

Parallel plan (features ∥ embeddings pipeline per participant shard;
join = max(CPU wall, GPU wall) + fill/drain ≈30–60 s ESTIMATE):

| Component | Sequential | Parallel plan |
|---|---|---|
| Features (8-proc, 4× adopted) | 415 s | 104 s (69–138) |
| Embeddings ×1 encoder (★GPU serial) | 80–213 s | 80–213 s (unchanged floor; overlapped) |
| Heads+calibrators+budget eval | 90–180 s | 90–180 s (≤4-way saves ≲30 s; aggregation serial — kept conservative) |
| Census/index/misc | ≈60 s | ≈60 s (overlapped with download) |
| **Machine wall (1 enc)** | **≈11–14.5 min** | **max(104, 80–213)+fill +150–240 ≈ 4.5–8.5 min** |
| Machine wall (3 encoders) | ≈11–14.5 + 2×(80–213) ≈ 14–21 min | GPU-bound: 240–639 + fill + heads ≈ **7.5–15 min** |

Machine-only speedup ≈ **1.8–2.5× (1 enc)** — bounded by the GPU-serial
embeddings and the serial heads/eval tail, exactly as Amdahl predicts:
parallel fraction ≈ (415+overlap-recoverable) / 645–868 ≈ 0.55–0.75.

### 4.2 End-to-end wall: range path vs full-zip fallback

Network floor (ESTIMATE at sustained goodput; ×1.25 at 80% goodput, A1 §4):
`T_net = bytes × 8 / goodput`. Parallelism cannot go below this floor —
8 IO threads only approach it (latency hiding + per-connection limits).

| Scope | Path | @25 Mbps | @100 Mbps | @500 Mbps |
|---|---|---|---|---|
| S1 | Range (5.66 GB EST) | 30.2 min (37.7 @80%) | **7.5 min (9.4)** | 1.5 min (1.9) |
| S1 | Full-zip (67.58 GB MEASURED) | 360 min (451) | **90 min (113)** | 18 min (22.5) |
| S0 | Range (1.05 GB EST) | 5.6 min (7.0) | **1.4 min (1.7)** | 0.3 min |
| S0 | Full-zip (12.53 GB MEASURED) | 67 min (84) | **16.7 min (20.9)** | 3.3 min (4.2) |

**S1 end-to-end (excl. access gate), parallel plan, 1 encoder:**
range @100 Mbps ≈ max(network 9.4, machine 4.5–8.5 overlapped) + serial
tail (heads/eval already in machine wall; adoption gate is a decision, not
compute) ≈ **10–14 min**. Full-zip @100 ≈ **95–120 min** (network-bound).
Range @25 ≈ **40–46 min**. 3 encoders add ≲ (240–639 s − overlap) ≈ +3–8 min.

**S0 end-to-end:** range @100 ≈ **3–5 min** (machine 1–2 min: features 18 s
pooled + embeddings 14–36 s + heads/eval ≈60–180 s budget-dominated);
full-zip @100 ≈ **19–24 min**. S0's job is to *measure* the two ESTIMATEs
(speech hours, range fraction) before S1 is committed — its wall-clock is
not the optimization target.

**10 GB extraction-cap path (mandatory streaming):** audio-extracted
cumulative is 10.96 GiB ESTIMATE for S1 (A1 §9; peak incl. one transient
zip ≈11.9 GiB) — **over the 10 GB cap if wavs are retained**.
Cap-compliant execution: per participant, wav lives only until the 4a∩4b
join acks, then is deleted. In-flight wav bytes ≤ workers-in-flight ×
~79 MiB ESTIMATE (uncompressed audio entries per participant, S1-mean
basis: 0.1741 × 475,891,364 B mean S1 zip = 67,576,573,673/142;
note 486,462,720 B is the *all-189* mean — different denominator)
≈ 0.62 GiB at 8-wide range download; full-zip fallback transient ≤
4 × 0.935 GiB (largest zip MEASURED) ≈ 3.7 GiB + in-flight audio 0.3 GiB.
Persistent: features+embeddings+manifests ≪2 GiB. Peak stays ≤ ~4 GiB
ESTIMATE on both paths — inside the cap with the checker's 10 GiB disk
floor as backstop. Delete-before-next-batch is enforced by the join
refcount, not by operator discipline.

### 4.3 S2 (gated fine-tune) — why parallelism barely helps

Pure compute MEASURED-rate: 7,224 steps × 0.151 s = 1,091 s ≈ **18 min**
(last-2/LoRA-class, B=8). Realistic wall with pre-cached fp16 memmap
(1.54 GB train): A4 ESTIMATE **0.5–1.8 h** (LoRA/last-2), 0.6–3.0 h full-FT.
Seeds **cannot** be parallelised on one 8 GB GPU without halving each
job's batch/memory headroom and multiplying contention; the dataloader
helpers (≤2) are the only parallel win, worth an ESTIMATE ×1.5–2.5
overhead reduction vs re-slicing per epoch (pre-cached memmap is the
bigger lever). S2 wall @100 Mbps range-path ≈ S1 (10–14 min) + FT
(30–108 min) + final heads/eval ≈ **0.8–2.2 h**; full-zip ≈ **2.3–3.7 h**.
Round-2 A4 central was 3–4 h @100 Mbps — most of the remaining time is
GPU-serial fine-tuning and (fallback) network, neither parallelisable.

### 4.4 Versus the Round-2 sequential estimate (honest decomposition)

A4 §5 sequential S1 @100 Mbps = download 80 min (its assumed 60.1 GB;
rescaled ×1.124 by A1's exact bytes ⇒ 90 min) + sequential machine
25–45 min ⇒ **115–135 min** rescaled (A4's printed central 1.7 h used the
assumed bytes and its pooled-machine row). Parallel plan full-zip path:
95–120 min ⇒ **only ~1.1–1.3×**
faster end-to-end at 100 Mbps (network floor dominates; machine savings
are real but hidden under the download). The range path's 10–14 min is
**mostly a byte reduction (8.4% of zip bytes), not parallelism** — credit
it to CD-census-guided extraction, with parallelism contributing the
machine-side ~2× and latency hiding. At 500 Mbps full-zip the same plan
gives ~25–30 min vs sequential ~40–65 min (~1.8×): the faster the network,
the more the CPU/GPU serial tails matter.

---

## 5. Failure modes + stop conditions (quantitative)

| Failure | Detection | Threshold / action |
|---|---|---|
| **RAM OOM / swap thrash** | `check_resources.py` before each pool launch + every ~10 pids/60 s; RSS sampled on S0 workers | available <2 GiB (or < `--min-available-gb` for stage) ⇒ **STOP new tasks**, drain to checkpoint. 2–<6 GiB ⇒ CAUTION/`"half"` pools (§2–§3). Worker RSS >2× the 150 MB ESTIMATE ⇒ halve pool, update `resource_budget.json`, resume. (Live box: ~1.4–1.6 GiB ⇒ STOP now; swap already 18/26 GiB.) |
| **Disk >10 GB extraction cap** | in-flight ledger (bytes of transient wavs+zips) + checker disk floor | projected transient >10 GiB ⇒ pause downloads until join deletes drained. disk free <10 GiB ⇒ checker STOP. Never retain zips; regression tripwire = any `*_P.zip` older than its participant's join ack. |
| **CRC/SHA mismatch** | per entry: CRC32 vs CD + byte length vs HEAD/CD + SHA256 recorded (server publishes no checksums, A1 MEASURED) | 1 mismatch ⇒ quarantine pid, retry once (range→full). **Rate >2% over ≥20 files, or ≥3 consecutive ⇒ STOP bulk**, diagnose (CD parsing/server) — silently skipping biases splits. |
| **GPU OOM at B=16 fp16** | pre-launch: checker GPU (other proc / >6 GiB used ⇒ refuse); runtime CUDA OOM | fallback ladder **B=16→B=8** (MEASURED 131 win/s, 1.01 GiB — only ~4% slower, A4) →B=4→B=1. Frozen-extraction B=16 peak 1.82 GiB MEASURED leaves headroom on an idle 8 GB card; **fine-tune is B=8 by default** (full-FT B=16-no-ckpt is the OOM corner, A4 R4; grad-ckpt costs ×1.51 MEASURED if needed). |
| **Backend drift** | at extract/train/serve start: assert pinned backend record `{backend:"numpy_fallback", librosa_available:false, numpy/torch/transformers versions, FEATURE_NAMES order hash}` in run manifest; extract↔train↔serve manifests must match | any mismatch (e.g. librosa appears ⇒ pyin switch, 10–100× slower + different values, A3/A4) ⇒ **STOP chain**, re-extract + re-benchmark + retrain. Never mix feature rows across backends. |
| **Test-label leak alarm** | split audit at every eval: pinned label-free `test_split.csv` in data root; `full_test_split.csv` quarantined in `meta/`; assert 107/35/47 IDs, zero overlap, test labels `None` | any test label loaded, overlap ≠0, or loader selects `full_test*` ⇒ **STOP eval, quarantine results**, fix pinning before any number is reported (A1 §2 trap). |
| Network/server distress | per-thread status ledger | 429/5xx rate >5% over a rolling 20 files or goodput <50% line rate for 3 consecutive files ⇒ drop IO threads 8→4→2; persistent ⇒ STOP download stage, resume later (manifest is the checkpoint). |
| Scale surprise | S0 manifest: measured speech-hours & extracted ratio vs ESTIMATE | deviation >20% from A4 §2.2 central / A1 0.1741 ratio ⇒ re-price §4 before bulk (A1 step 5 rule). |
| GPU usurper mid-run | checker re-poll with `--ignore-pid <our_gpu_pid>` (§2) | a *new* pid ≠ ours appears ⇒ finish current batch, do not launch next encoder/FT seed until it clears. Our own recorded pid never false-STOPs the overlap; `--allow-gpu-process`/`--cpu-only` per §2 semantics. |
| Checkpoint corruption | JSONL append + flush per key; partial last line on resume | truncate partial tail line only; never rewrite completed keys; SHA mismatch on load ⇒ re-extract that `(pid,window)` key only. |

**Stages deliberately NOT parallelised** (see also return summary):
(1) **GPU stages** (embeddings encoders, FT seeds) — one GPU, sequential by
physics; parallelism = contention + OOM risk, gain ≈0. (2) **Aggregation,
calibration freeze, adoption gate, threshold choice** — serial by
statistics/leakage rules; parallel draws feed them, never replace them.
(3) **Budget-curve *inference*** — dev n=35 CI is participant-variance-bound;
more draw-workers cannot narrow it. (4) **Test shards** — sequential to
keep RAM/I-O deterministic and the final verification trustworthy.
(5) **Pendrive copy** — USB-bound; parallel copies to one device contend.

---

## 6. Wave-2 plan (after Wave 1) — file ownership to avoid conflicts

Wave cap: ≤4 concurrent agents; ≤2 local subprocesses per agent; heavy
execution only under checker GO/CAUTION tiers, final verification
sequential by the orchestrator. Each agent edits **only** its listed paths.

| Agent | Owns (edit ONLY) | Depends on | Explicitly must NOT touch |
|---|---|---|---|
| W2-A UI | `app/streamlit_app.py` (green/grey palette per CONTRACT3; warm-process streaming UI, uncertain-band display per tier) | stage-9 predictor interface (stable API agreed in Wave 1) | `src/evaluation/predictor.py`, models, report |
| W2-B Serving hygiene | `src/evaluation/predictor.py` + its unit tests in its own new test file (A3 §5.1 fixes; mtime-cached classical load, no discarded-heuristic probing, backend assert from §5) | A3 measurements; Wave-1 `check_resources.py` contract | `app/`, `src/models/*` training code |
| W2-C E2E tests | **new** files `tests/test_e2e_synthetic.py`, `tests/test_serving_hygiene.py` (synthetic only; shards sequential) | W1-A/B/C interfaces + W2-B | any `src/` or `app/` file (report failures to owner agent) |
| W2-D HTML parallel section | `report_v2/build_report.py`, `report_v2/index.template.html`, `report_v2/report_data.*.json` (parallel-plan section rendered from `analysis_v3/resource_budget.json`; no duplicated numbers hand-typed) | this plan + budget JSON (frozen at Wave-1 end) | `analysis_v3/*` (read-only input), `app/` |

Sequencing inside Wave 2: W2-B's predictor API freeze is the only hard
edge into W2-A/W2-C; W2-D can start immediately on the frozen Wave-1 JSON.
Orchestrator runs the final sequential verification (all test shards +
checker + synthetic smoke) after all four land — that run is stage 12.

---

## 7. Bottleneck ranking (where wall-clock actually goes)

1. **Access gate (human, calendar)** — days if the USC agreement is slow;
   zero machine parallelism applies. Start first, in parallel with all
   synthetic Wave-1/2 work.
2. **Network** — full-zip floor @100 Mbps is 90 min line-rate (113 @80%);
   range path cuts bytes to 8.4% (ESTIMATE, n=1 until census). IO-thread
   parallelism only approaches the floor.
3. **Single GPU** — embeddings pipeline 80–213 s/encoder (S1, ESTIMATE)
   and, in S2, fine-tuning 0.5–1.8 h realistic (A4 ESTIMATE-band). Serial
   by hardware.
4. **CPU feature extraction** — 415 s sequential S1 (MEASURED rate ×
   ESTIMATE windows); pool to ~104 s at adopted 4×, gated by RAM tiers —
   on the *current* box this stage is STOP-gated by ~1.4 GiB available.
5. **Serial statistics tail** — heads/calibrators/budget-eval/adoption:
   minutes of compute, but the dev-CI wall (±0.20 AUC) cannot be
   parallelised away; do not buy more draw-workers, buy pooled seconds.
6. **Serving cold start / resolver waste** — latency only (A3): warm
   process + predictor fix ≈85–109 ms → ~35–45 ms/5 s ESTIMATE; irrelevant
   to bulk wall-clock, critical to the <1 s/clip promise.

*Companion: `analysis_v3/resource_budget.json` (machine snapshot,
thresholds, per-stage budgets, Amdahl inputs — numbers identical to this
file). No downloads or training were run for this plan; real-data stages
remain gated on stage 0.*

---

## Appendix — Fix Round 1/5 report (W1-D, task review findings)

**IMPORTANT 1 — pool-tier contradiction: FIXED (one rule everywhere).**
Checker is source of truth: STOP (`pool_tier "none"`) RAM < floor
(default 2 GiB); CAUTION (`"half"`) RAM < max(6 GiB, floor) *or any other
caution dimension*; GO (`"full"`) otherwise. `RAM_CAUTION_GIB` 4→6;
report JSON now carries explicit `ram_tier` + `pool_tier` fields. §2/§3/§5
of this plan and `guard_thresholds`/`pool_sizing_rule.tiers` in the JSON
rewritten to match. At 5 GiB: CAUTION/`"half"` ⇒ features 4, download 4,
seeds 2 — unambiguous (test `test_pool_tier_field_at_5gib_is_half_not_full`).

**IMPORTANT 2 — GPU STOP vs planned overlap: FIXED (pid allowance).**
New checker mechanisms (default strict behaviour unchanged): `--ignore-pid PID`
(repeatable) — our own embeddings pid, recorded at launch, does not count
as "another process" on re-poll; `--allow-gpu-process` — blanket
process-ignore when caller owns the GPU stream (>6 GiB-used STOP still
applies); `--cpu-only` — GPU dimension ignored entirely (mutually
exclusive with `--require-gpu`). `collect_snapshot` now returns the parsed
`gpu_processes` pid list; report adds `gpu_other_process_count`, `gpu_mode`,
`ignored_gpu_pids`. Plan §2/§3/§5 + JSON `gpu_allowances`/poll cadence/embeddings
budget updated: overlap re-polls use `--ignore-pid <embeddings_pid>`; a
genuinely new (usurper) pid still STOPs (tests
`test_gpu_ignore_own_pid_allows_planned_overlap`,
`test_gpu_allow_process_and_cpu_only_modes`, `test_main_gpu_allowance_flags`).

**Minors FIXED:** zip-mean denominators labelled everywhere (S1 mean
475,891,364 B = 67,576,573,673/142 vs all-189 mean 486,462,720 B; in-flight
wav math re-based to S1 mean ⇒ ~79 MiB/participant, 0.62 GiB @8) · GiB
consistency (S1 audio-extracted cumulative **10.96 GiB**; ≈11.9 GiB only as
peak incl. one transient zip if wavs kept — in §4 table, §4.2 text, JSON
`disk_streaming_peak_gib_est` split fields) · CD census unified to
**≤10 MB** (142 × ≤70 KB) in DAG table, §3 table, JSON · `_human_to_gib`
suffix handling (Gi/Mi/Ki binary; GB/MB/KB decimal via 10ⁿ/2³⁰; legacy
G/M/K binary; longest-suffix-first) + tests · `parse_gpu_memory` skips
header/non-numeric lines to first ≥3-numeric-field line + test · unguarded
`float(loadavg)` (old l.217 rounding) replaced by `_safe_float/_safe_round`
also applied to RAM/disk/load verdict paths + junk-loadavg test.

**DEFERRED (ledger, per reviewer marking — not fixed this round):**
wall-clock range reproducibility nits · DAG S2 return edge + pendrive arrow
drawing · Wave-2 test-file naming coordination (W2-B/W2-C) · remaining CLI
test-coverage gaps (live `collect_snapshot` path, `--path`, pretty-print
branch) beyond the new flag tests added here · argparse exit-2 collision
with CAUTION (**documented** in checker docstring: read JSON `verdict`, not
exit code alone) · partial-GPU semantics (**documented**: partial/unknown
GPU query ⇒ CAUTION, STOP under `--require-gpu`, ignored under `--cpu-only`).

**Re-verification:** `pytest tests/test_resource_guard.py` (conda python) —
30 passed (was 22; +8). Live checker re-run: verdict STOP/pool_tier none,
RAM drifting 1.58→1.38→~1.1 GiB across Round-3 runs (swarm neighbours),
GPU 0 processes. No
downloads, no training; edits confined to the four W1-D owned files.
