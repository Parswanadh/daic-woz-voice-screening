# A1 — Data-source audit: DAIC-WOZ at dcapswoz.ict.usc.edu

**Scope of this audit (Round 2):** no participant zip was downloaded. Sources used:
the directory listing at <https://dcapswoz.ict.usc.edu/wwwdaicwoz/>, the four small
split CSVs, `DAICWOZDepression_Documentation_AVEC2017.pdf` (extracted with
`pdftotext`), `documents.zip` (6 MB, listing + keyword search only), HTTP `HEAD`
for all 189 zips, and — for ID 300 only — an HTTP `Range` GET of the last 1,000
bytes of the zip (end-of-central-directory + central directory = file names,
sizes, CRCs, offsets; **no audio/entry content was fetched**).

**Labelling:** every number below is tagged **MEASURED** (directly fetched) or
**ESTIMATE** (arithmetic conditional on a stated bandwidth, or extrapolation of
the single ID-300 central-directory probe). Machine-readable twin:
`analysis_v2/dataset_sizes.json` (includes exact byte length for every participant zip).

## 0. Blocker first: access / licence terms — NOT FOUND in fetched sources

- **MEASURED:** the listing page (`index.php`) is only a file index ending
  "Downloads only. This page does not accept uploads or edits." It states no terms.
- **MEASURED:** the AVEC2017 documentation PDF (94,469 bytes fetched) contains
  **no** licence, agreement, redistribution, or access terms (full text extracted
  and searched).
- **MEASURED:** `documents.zip` (8 PDFs: COVAREP/gratch/cummins/scherer×3/
  stratou/transcription-manual/PHQ8) likewise contains no dataset data-use
  agreement (keyword hits are the papers' own consent descriptions and a
  COVAREP *code* licence discussion).
- **MEASURED:** the server nevertheless serves files over HTTPS without
  credentials from this host (189/189 HEADs → 200, `Accept-Ranges: bytes`,
  Cloudflare-cached). Browser-UA `curl`/`urllib` worked; this round's single
  no-UA `curl` CSV probe also returned 200.

**Public HTTP access is not a licence to use or redistribute clinical interview
audio.** Gating action before *any* participant-audio download: obtain/confirm
the USC DAIC data-use agreement and its permitted scope (download, retention,
redistribution, publication). Agreement turnaround is unknown and plausibly
days — it can dominate the entire transfer budget below (bulk train+dev is
only ~1.5 h at 100 Mbps). Everything after §0 is a plan conditional on that
agreement permitting it, using only the same public URLs. No circumvention is
proposed anywhere in this document.

## 1. What the server actually hosts (MEASURED, listing fetched 2026-12-09)

| Item | Count / size | Label |
|---|---|---|
| Participant zips `300_P.zip … 492_P.zip` | **189 files** | MEASURED (listing + 189 HEADs) |
| Missing IDs in 300–492 | 342, 394, 398, 460 (exactly the PDF's excluded sessions and `loader.EXCLUDED_PARTICIPANT_IDS`) | MEASURED |
| Small files | `train_split_Depression_AVEC2017.csv` 3,074 B; `dev_…csv` 1,112 B; `test_…csv` 304 B; `full_test_split.csv` 620 B; documentation PDF 94,469 B; `documents.zip` 6,111,757 B; `util.zip` 1,214 B; `index.php` 39,644 B | MEASURED (local stat of fetched files) |
| Audio-only download on server | **None.** Only whole-session `_P.zip` per participant; no `_AUDIO.zip`/separate audio archive exists in the listing | MEASURED |

Cross-check: 193 IDs in 300–492 minus 4 excluded = 189. The union of the three
official split CSVs is exactly those 189 IDs, with **zero overlap** between
splits (MEASURED from the fetched CSVs).

## 2. Exact sizes (MEASURED: HTTP HEAD `Content-Length`, 189/189 = 200)

Listing sizes are KiB to 0.1 (≈±51 B/file); summed exact HEAD lengths are used
for all GB figures (they agree with the listing total to ~200 bytes overall).

| Scope | n | Exact bytes | GiB (bytes/2³⁰) | GB decimal (bytes/10⁹) | Mean MB/file |
|---|---|---|---|---|---|
| Train (`train_split_…csv`) | 107 | 49,460,488,782 | **46.064** | 49.460 | 462.2 |
| Dev (`dev_split_…csv`) | 35 | 18,116,084,891 | **16.872** | 18.116 | 517.6 |
| Test (47 zips) | 47 | 24,364,880,453 | **22.692** | 24.365 | 518.4 |
| **Train+dev** | **142** | **67,576,573,673** | **62.936** | **67.577** | 475.9 |
| **All 189** | **189** | **91,941,454,126** | **85.627** | **91.941** | 486.5 |
| Prototype-40 (§5) | 40 | 19,702,606,893 | 18.350 | 19.703 | 492.6 |

Per-zip distribution (MEASURED): min ID 357 = 195,637,296 B (186.6 MiB);
median = 464,352,870 B (442.8 MiB); mean = 486,462,720 B; max ID 380 =
1,003,461,895 B (957.0 MiB). Exact per-ID byte lengths (the download-verification
manifest) are in `dataset_sizes.json:participant_zip_bytes_exact_head`.

Splits contain (MEASURED from fetched CSVs; binary recomputed as PHQ8 ≥ 10):

| Split | n | Positives (CSV binary) | Positives (recomputed ≥10) | Gender 0/1 |
|---|---|---|---|---|
| Train | 107 | 30 | **31** | 44 / 63 |
| Dev | 35 | 12 | 12 | 19 / 16 |
| Test (`test_split_…csv`) | 47 | — (no label columns) | — | 24 / 23 |
| Test (`full_test_split.csv`) | 47 (same IDs) | 14 | 14 | 24 / 23 |

The single train mismatch is ID 409 (score 10, CSV binary 0 → recomputed 1) —
exactly the case `src/data/loader.py` already handles by recomputing. Train+dev
labelled pool: **142 participants, 43 positives recomputed** (MEASURED).

### ⚠ Test-label trap (MEASURED, locally verified against the loader)

`full_test_split.csv` on this server carries `PHQ_Binary, PHQ_Score, Gender` for
the same 47 test IDs that `test_split_Depression_AVEC2017.csv` lists label-free.
`loader._find_split_file` falls back to a recursive `*test*split*.csv` search when
no root `test_split.csv` exists; in a local layout test with all four
server-named CSVs in one directory, `load_splits()` selected
**`full_test_split.csv`** (test scores non-`None`), filesystem-order dependent.
**Pin the filenames on arrival** (§6): rename to `train_split.csv` /
`dev_split.csv` / `test_split.csv` (direct match wins), and keep
`full_test_split.csv` outside the data root until a locked, documented decision
is made to use its labels for a final test evaluation. Never tune on test either way.

## 3. What is inside a `_P.zip`? (documentation PDF + central-directory probe)

PDF (MEASURED, all sessions described identically): each session folder contains
`XXX_AUDIO.wav` (scrubbed), `XXX_TRANSCRIPT.csv`, `XXX_COVAREP.csv`,
`XXX_FORMANT.csv`, and six OpenFace/CLNF visual-feature files
(`_features`, `_features3D`, `_gaze`, `_hog`, `_pose`, `_AUs`); plus shared
`util/` MATLAB HOG readers. No raw video file is listed.

Central-directory probe of ID 300 (MEASURED for ID 300; metadata only):

| Entry (300) | Compressed B | Uncompressed B |
|---|---|---|
| `300_AUDIO.wav` | 13,698,038 | 20,752,044 |
| `300_TRANSCRIPT.csv` | 3,495 | 8,655 |
| `300_COVAREP.csv` | 14,114,044 | 36,816,180 |
| `300_FORMANT.csv` | 911,019 | 2,149,725 |
| **Audio-relevant subtotal (4 files)** | **28,726,596 (8.37% of zip)** | 59,726,604 |
| `300_CLNF_hog.txt` | 288,404,558 (**84.1% of zip**) | 347,753,376 |
| Other 5 CLNF files | 25,991,211 | 67,403,668 |
| **Zip total / extracted total** | 343,123,649 | 474,856,876 (ratio 1.384× zip bytes) |

Notes (MEASURED unless tagged): no `.mp4/.avi/.mov` — the visual modality is
pre-computed CLNF/OpenFace features only (landmarks, AUs, gaze, pose, HOG);
entries sit at the zip root with deflate (method 8). Actual ID-300 names differ
slightly from the PDF (`_hog.txt` not `_hog.bin`; `_AUs.txt` not `_AUs.csv`).
Audio facts from the PDF: head-mounted Sennheiser HSP 4-EW-3 at **16 kHz**
(channels/bit-depth not stated in the extracted text); small Ellie bleed-over —
mask with the transcript; identifiable utterances are zeroed and flagged
`scrubbed_entry` (also zeroed in COVAREP/FORMANT). Transcript is tab-separated
`start/stop/speaker/value`, `xxx` = unrecognizable; Ellie turns above ID 363 are
auto-transcribed. COVAREP v1.3.2 features at 100 Hz (F0, VUV, NAQ, …, MCEP
0–24); **VUV=0 rows must not be used for F0/glottal features**. FORMANT = first
5 formants. The AVEC PDF states **no interview duration**; inside `documents.zip`,
Gratch et al. 2014 describes Wizard-of-Oz interviews of 5–20 min and Scherer et
al. 2015 reports mean conversation 18.76 min (subset-dependent) — both MEASURED
as statements in those PDFs, ESTIMATE as a duration prior for this corpus.
Conditional estimate for ID 300: 20,752,044 B ÷ 32,000 B/s (16 kHz mono 16-bit
**assumption**) = 648.5 s ≈ 10.8 min (ESTIMATE).

**Headline consequence:** ~84% of every zip (ID-300 MEASURED) is face-HOG text
irrelevant to a speech model, and there is no audio-only archive — audio-only
transfer requires either extracting-selectively from the full zip locally, or
the HTTP-range entry extraction in §5.

## 4. Download ETA at line rate (ESTIMATE conditional on sustaining the rate)

Formula (shown once, used for every cell):
`seconds = bytes × 8 / (Mbps × 10⁶)`; `hours = seconds / 3600`.
Example, train+dev at 100 Mbps: 67,576,573,673 × 8 / 10⁸ = 5,406.1 s = 1.502 h.
At 80% sustained goodput (TLS/TCP/disk/Cloudflare), multiply all times by 1.25.
Exact byte counts are MEASURED (§2); the *times* are ESTIMATES at nominal rates.

| Scope (bytes, MEASURED) | 25 Mbps | 50 | 100 | 200 | 500 | 1 Gbps |
|---|---|---|---|---|---|---|
| Prototype-40 (19.70 GB) | 1.75 h | 52.5 min | 26.3 min | 13.1 min | 5.3 min | 2.6 min |
| Dev-35 (18.12 GB) | 1.61 h | 48.3 min | 24.2 min | 12.1 min | 4.8 min | 2.4 min |
| Test-47 (24.36 GB) | 2.17 h | 65.0 min | 32.5 min | 16.2 min | 6.5 min | 3.2 min |
| Train-107 (49.46 GB) | 4.40 h | 2.20 h | 1.10 h | 33.0 min | 13.2 min | 6.6 min |
| **Train+dev-142 (67.58 GB)** | **6.01 h** | **3.00 h** | **1.50 h** | **45.1 min** | **18.0 min** | **9.0 min** |
| All-189 (91.94 GB) | 8.17 h | 4.09 h | 2.04 h | 1.02 h | 24.5 min | 12.3 min |

(Per-scope seconds for every bandwidth are in `dataset_sizes.json:eta_line_rate_hours`.)

### Accelerated variant: HTTP-range audio-entry extraction (ESTIMATE, n=1 basis)

The server returns `206` for `Range` requests and `Accept-Ranges: bytes` on all
189 HEADs (MEASURED). A zip's end-of-central-directory + central directory lives
at the file tail (631-byte CD for ID 300, MEASURED), listing every entry's
offset/compressed size/CRC. So per file: fetch the tail (~≤70 KB window) →
parse CD → fetch only `_AUDIO.wav`, `_TRANSCRIPT.csv`, `_COVAREP.csv`,
`_FORMANT.csv` entry ranges → inflate (deflate) → verify entry CRC32.
ID-300 audio-entry compressed fraction = 28,726,596 / 343,123,649 = **0.08372**
(MEASURED n=1). Extrapolated transfer (ESTIMATE — re-measure per file in the
CD-census step, §6, before bulk use):

| Scope | Est. transfer | 25 Mbps | 100 Mbps | 500 Mbps |
|---|---|---|---|---|
| Prototype-40 | 1.65 GB (1.54 GiB) | 8.8 min | 2.2 min | 0.4 min |
| Train+dev-142 | 5.66 GB (5.27 GiB) | 30.2 min | 7.5 min | 1.5 min |
| All-189 | 7.70 GB (7.17 GiB) | 41.1 min | 10.3 min | 2.1 min |

Caveats: fraction validated on n=1 only (entry mix may vary by participant);
tail-fetch overhead (~70 KB × 189 ≈ 13 MB) is negligible but excluded above;
this uses the same permitted URLs/files — confirm the agreement does not require
whole-record handling before using it, and validate entry CRCs against one
full-downloaded file first. After this step, transfer is *not* the bottleneck
at ≥25 Mbps; agreement wait, extraction, and feature computation are.

## 5. Prototype subset (40) vs full train+dev (142)

**Prototype-40 rule (deterministic, reproducible):** pool = train+dev minus the
`BAD_SESSION_FLAGS` IDs in that pool {318, 321, 341, 362, 373, 444, 451, 458}
(480 is test) = 134; stratify by (split × recomputed PHQ8≥10 × Gender) = 8
strata; allocate 40 proportionally by largest remainder (train 30 / dev 10);
within a stratum take evenly spaced sorted IDs at positions `floor(j·n/k)`.
Result (MEASURED counts): 30 train + 10 dev, **13 positives**, Gender 17/23,
exact 19,702,606,893 B = 18.350 GiB. IDs:
302, 303, 305, 307, 313, 317, 319, 320, 328, 335, 340, 344, 345, 351, 360, 363,
367, 368, 372, 379, 380, 388, 390, 392, 393, 402, 406, 413, 416, 419, 426, 434,
445, 446, 455, 464, 472, 474, 476, 486 (stratum detail in the JSON).

Tradeoff, plainly: the prototype's job is **pipeline validation** (loader →
extraction → features → a smoke fit), not measurement. With 13 positives
(train part 9, dev part 4) any AUC from it has a very wide confidence interval —
do not report prototype accuracy as a result. Full train+dev (142 speakers,
43 positives) is the smallest corpus on which dev metrics are even arguable,
and per-participant pooling (multiple 5–10 s windows per interview) is
legitimate there in a way it cannot rescue n=40. Cost of going straight to
full train+dev vs prototype-first: +44.6 GiB / +47.9 GB transfer (at 100 Mbps
≈ +64 min full-zip, or ≈ +5 min range-audio ESTIMATE) — cheap, which is why
the prototype is a *staged first checkpoint*, not an alternative endpoint:
run §6 steps on the 40, verify, then resume the remaining 102.

## 6. Minimal viable path (fastest legitimate), alignment with `src/data/loader.py`

**Layout** (loader alignment verified by reading `loader.py` and running it on
a synthetic layout copy, MEASURED):

```
data/raw/DAIC-WOZ/                <- DAIC_WOZ_PATH / canonical root (loader candidate-roots include ./data/raw/DAIC-WOZ)
  train_split.csv                 <- renamed from train_split_Depression_AVEC2017.csv (pin it: direct match wins)
  dev_split.csv                   <- renamed from dev_split_Depression_AVEC2017.csv
  test_split.csv                  <- renamed from test_split_Depression_AVEC2017.csv  (label-free!)
  300_P/300_AUDIO.wav  300_P/300_TRANSCRIPT.csv  300_P/300_COVAREP.csv  300_P/300_FORMANT.csv
  … (one subdir per participant; loader indexes recursively to depth 4)
data/raw/daic-zips/               <- downloaded zips retained here, OUTSIDE the loader root
data/raw/meta/                    <- full_test_split.csv (original name), download_manifest.tsv
data/processed/                   <- features/embeddings (never write derived data into raw/)
```

Why this works unchanged (loader facts, read from source): `_WAV_RE` accepts
`300_AUDIO.wav` (channel `AUDIO`; `primary_wav` prefers `_P` then `_AUDIO`, so
audio-only extraction needs no code change); `_TRANSCRIPT_RE`/`_COVAREP_RE`
match the server names; `parse_transcript` handles tab-separated official
transcripts and `participant_segments()` is the sanctioned filter; binary is
recomputed from score; excluded 342/394/398/460 simply never appear. Expected,
do-not-"fix" warnings: with only prototype zips present,
`split_count_warnings` will report train=30/dev=10 vs official 107/35 (correct
behaviour — do not edit CSVs to silence it).

**Steps:**

0. **Agreement check (gating, §0).** Confirm USC DAIC terms permit the intended
   download/retention/analysis. Nothing below proceeds on participant audio until then.
1. **Small files first (minutes).** Listing, 4 split CSVs, documentation PDF,
   `documents.zip`, `util.zip` (≈6.2 MB total, MEASURED). Rename/pin CSVs per
   layout above; stash `full_test_split.csv` in `data/raw/meta/`.
2. **CD census (ESTIMATE ≈ minutes, ≤10 MB transfer).** For train+dev (142):
   HEAD (exact length + ETag — values already in the JSON) + tail-range GET;
   parse each CD. Converts §4's n=1 audio-fraction and §7's extracted-size
   ratios into **per-file MEASURED** entry sizes, and catches any naming
   variation beyond ID 300 before committing bandwidth.
3. **Prototype-40 extraction**, resumable, sequential, polite (≤4 connections):
   - Range-audio path (if terms permit, §4): tail → CD → entry ranges → inflate → CRC-verify.
   - Fallback full-zip path, per file, skipping already-verified files:
     `curl --fail -L -C - --retry 5 --retry-delay 10 -A "$UA" -o 300_P.zip <url>`
     (or `aria2c -c -x4 -s4 -k1M --file-allocation=none …`), then extract
     *selectively* — never materialise the HOG/CLNF bulk:
     `unzip -o 300_P.zip "300_AUDIO.wav" "300_TRANSCRIPT.csv" "300_COVAREP.csv" "300_FORMANT.csv" -d data/raw/DAIC-WOZ/300_P/`
   then **delete the .zip before the next file** — streaming is mandatory, not
   optional: only 127 GB is free on this disk and keep-zips+full-extract for
   train+dev peaks at 150.0 GiB ESTIMATE (§9). Peak with streaming: S0-24
   ≈3.0 GiB, S1 train+dev ≈11.9 GiB (ESTIMATE).
4. **Verify each file before marking done** (manifest state machine
   pending → downloaded → extracted → crc-ok → zip-deleted): byte length == HEAD length
   (§2/JSON); zip/entry CRC32 passes (`unzip -t` / `ZipFile.testzip()`, or CD
   CRCs on the range path); locally computed SHA256 recorded in
   `data/raw/meta/download_manifest.tsv` (server publishes **no** checksums —
   MEASURED: none in the listing). Resume = re-run the loop; verified files are
   skipped by size+CRC, partials resume with `curl -C -` / `aria2c -c`.
5. **Pipeline smoke on the first subset (MEASURED checkpoint).** `load_splits` counts and
   zero overlap; `load_participants` finds wav+transcript+COVAREP per ID;
   record *measured* wav durations/sample-rates and the *measured*
   extracted-per-zip ratio; extract features; one smoke fit. **Pin the
   numpy-fallback feature backend** (record backend/version in the manifest;
   installing librosa switches extractor + values — §9). Re-estimate §7
   from these measurements before bulk.
6. **Bulk train+dev remainder (102 participants, exact 47.9 GB MEASURED =
   train+dev minus prototype)**, same loop. Extract audio entries only; delete
   zips only if retention policy allows (manifest SHA256 preserves provenance).
7. **Test-47 last**, only after model/threshold are locked, and only under the
   §2 filename pin with an explicit, recorded decision on `full_test_split.csv`.

## 7. Disk needs (zip MEASURED; extracted/features ESTIMATE from ID-300 ratios)

Ratios (ID-300 MEASURED, extrapolated = ESTIMATE): full extracted =
1.384× zip bytes; audio-entries-only extracted = 0.174× zip bytes.

| Plan | Train+dev-142 | All-189 | Label |
|---|---|---|---|
| Naïve: keep zips + fully extract everything | 150.0 GiB in use → reserve ≥170 GiB | 204.1 GiB → reserve ≥225 GiB | ESTIMATE |
| Recommended (full-zip download → extract audio-only → delete zip after CRC): peak ≈ audio-extracted + largest transient zip (0.94 GiB) | 11.0 + ~0.9 ≈ **11.9 GiB → reserve 20 GiB** | 14.9 + ~0.9 → reserve 25 GiB | ESTIMATE |
| Recommended, zips retained for provenance | 73.9 GiB → reserve 85 GiB | 100.5 GiB → reserve 110 GiB | ESTIMATE |
| Range-audio only (no zip retained) | **11.0 GiB → reserve 15 GiB** | 14.9 GiB → reserve 20 GiB | ESTIMATE |
| Range-audio prototype-40 only | 3.2 GiB → reserve 6 GiB | — | ESTIMATE |

Features allowance (ESTIMATE): <2 GiB either way — participant-level feature
rows are KBs/person; even caching 768-d float32 embeddings for 180 windows ×
189 people ≈ 104 MB. Do not cache frame-level mel/SSL for every window.
Re-measure the extracted ratio at step 5 of §6; if it differs from 1.384× /
0.174× by more than ~20%, rescale this table before bulk extraction.

## 8. Blockers & risks (summary)

1. **Access terms (gating, §0):** no licence/agreement text exists in any fetched
   source. Confirm USC DAIC agreement scope before downloading participant audio.
2. **Test-label ambiguity (§2):** two test CSVs, one labelled; loader choice is
   order-dependent unless filenames are pinned. Freeze the choice pre-evaluation.
3. **No server-side audio-only archive (§1/§3):** ~84% of representative zip
   bytes are speech-irrelevant HOG (MEASURED n=1); audio-only transfer needs the
   §4 range extraction (terms permitting) or local selective extraction.
4. **No published checksums:** verify by exact HEAD byte-lengths (JSON manifest)
   + CRC32; record local SHA256 at download time.
5. **n=1 extrapolation:** extracted-size and range-transfer estimates rest on the
   ID-300 central directory; the §6 CD census (step 2) replaces them with
   per-file MEASURED values for ~142 tiny tail fetches.
6. **Prototype metrics are not results (§5):** 40 participants / 13 positives
   support pipeline validation only.

## 9. Reconciliation with A4 (training ETA) + the 127 GB disk cap — orchestrator relay, 2026-12-09

A4 priced downloads from **`ASSUMPTION`** inputs (80 GB total, 423 MB avg,
60.1 GB train+dev, 19.9 GB test, 10.2 GB for its 24-participant "S0").
Exact replacements from §2 (MEASURED HEAD bytes over the fetched split IDs;
A4 times rescale by the byte ratio):

| Quantity | A4 assumed | **Exact (MEASURED)** | Rescale A4's download times by |
|---|---|---|---|
| All 189 zips | 80 GB | **91,941,454,126 B = 91.941 GB / 85.627 GiB** | ×1.149 |
| Average zip | 423 MB | **486.5 MB** (median 464.4 MB; range 195.6–1,003.5 MB) | ×1.150 |
| Train+dev (142) = A4 "S1" | 60.1 GB | **67,576,573,673 B = 67.577 GB / 62.936 GiB** (train 49.460 GB + dev 18.116 GB) | ×1.124 |
| Test alone (47) | 19.9 GB | **24,364,880,453 B = 24.365 GB / 22.692 GiB** | ×1.224 |
| S0 prototype (24) | 10.2 GB | see below: **12.533 GB / 11.673 GiB** for the concrete stratified-24 set | ×1.228 |

**S0-24 made concrete (A1 rule, same as §5 with n=24):** pool = train+dev minus
bad-flagged (134), strata (split × recomputed PHQ8≥10 × Gender), proportional
largest-remainder → train 18 / dev 6, 7 positives recomputed. IDs: 302, 303,
305, 307, 316, 319, 320, 328, 335, 350, 358, 367, 370, 376, 380, 385, 391, 420,
425, 429, 439, 445, 456, 468 — exact 12,533,392,438 B (MEASURED sum; stratum
detail in `dataset_sizes.json:a4_reconciliation_exact_measured`). Note S0-24 is
**not** a subset of A1's §5 prototype-40: adopt one as stage 1 (S0-24 if A4's
scenario naming is kept), not both as separate downloads.

**Disk: 127 GB free is a hard cap** (MEASURED by orchestrator `df`, re-checked
locally: 127G avail of 937G, 86% used). The §6 loop is therefore **mandatory
streaming, sequential per participant**: download one zip → extract needed
entries only → verify size+CRC, record SHA256 → **delete the zip** → next file.
Never retain the zip corpus; never fully extract (HOG alone would be
~73 GiB for train+dev at the ID-300 ratio). Peak disk (ESTIMATE —
audio-extracted at the ID-300 ratio 0.1741× zip bytes, plus one transient zip):

| Stage | Audio-extracted (cum.) | + transient zip | **Streaming peak** | Naïve keep-both (FORBIDDEN) |
|---|---|---|---|---|
| S0-24 (12.533 GB zips) | 2.03 GiB | 0.935 GiB (ID 380) | **≈3.0 GiB** | 27.8 GiB |
| Prototype-40 (19.703 GB) | 3.19 GiB | 0.935 GiB | **≈4.1 GiB** | 43.7 GiB |
| S1 train+dev-142 (67.577 GB) | 10.96 GiB | 0.935 GiB | **≈11.9 GiB** | **150.0 GiB > 127 GB — overflows** |

Adding downstream allowances (features/embeddings <2 GiB ESTIMATE here; A4's
FT window memmap 1.54 GB + ~1.1 GB encoder weights + ≤2 checkpoints/seed,
relayed ESTIMATES) keeps S1 peak ≈17 GiB — over 100 GiB of headroom remains.
Range-audio extraction (§4) peaks at the same 10.96 GiB minus the transient zip.
Even at 2× the ID-300 audio ratio the S1 streaming peak (~23 GiB) stays safe;
the binding rule is simply *never hold zips + extracted trees together*.

**Feature-backend pin (A4 relayed risk, not re-measured by A1):** pin the
numpy-fallback backend A4 benchmarked (librosa is absent in the working
python). Installing librosa silently switches `extract_features` to the
librosa/pyin path — different values for the same 119 feature names
(invalidates trained heads) and, per A4's ESTIMATE, 10–100× slower F0 on long
joined audio. Record backend + version in the run manifest (§6 step 5); train
and inference must use the identical backend; switching requires re-benchmark
+ retrain.

*Companion machine-readable file: `analysis_v2/dataset_sizes.json` (exact
per-participant byte lengths, split ID lists and label counts, prototype rule
and IDs, ID-300 entry table, ETA tables per bandwidth, disk plans, loader
alignment notes, A4 reconciliation + 127 GB streaming budget).* 
