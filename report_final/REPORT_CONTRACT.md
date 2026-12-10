# Report Contract (orchestrator-owned)
Reference: /home/parshu/Downloads/Group 8_Project_Report.docx (581K, 371 paras, 6 tables, 7 images)
Format (verified by orchestrator parse): Title page (title caps, "A PROJECT REPORT", Submitted by, Team No, roll/name lines, course line, AMRITA SCHOOL OF COMPUTING BENGALURU / AMRITA VISHWA VIDYAPEETHAM / BENGALURU 560 035, December 2026) → title+authors+dept → Abstract— / Keywords— → numbered sections (ListParagraph auto-numbering): Introduction · Problem Statement · Related Work (Summary of the Literature, Research Gaps) · Dataset (Source and Labels, Splits and Sampling, Class Distribution) · Methodology (Text Models, Image Models, Late Fusion → adapt: Acoustic Features, Classical Models, Window Pooling, Parallel Training Protocol) · Results and Analysis (Overall Comparison, Per-Class Reports → Per-Budget Performance, Training Behaviour, Complementarity of the Modalities, Error Analysis, Limitations) · Conclusion and Future Work · References [n]. Tables "Table I…" roman, Figures "Fig. 1." captions.

Team (from user image, use EXACTLY):
- BL.SC.U4CSE24104 — B. Sampreeth — bl.sc.u4cse24104@bl.students.amrita.edu
- BL.SC.U4CSE24105 — B. Charan — bl.sc.u4cse24105@bl.students.amrita.edu
- BL.SC.U4CSE24111 — D. Surya Suhaas — bl.sc.u4cse24111@bl.students.amrita.edu
Team No: Group 8 (as reference). Course line: use placeholder "[Course Code : Course Name]" bracketed — user to fill (do NOT invent 23CSE473 unless reference format agent finds it generic; flag in notes).

Project title: "Depression Screening from Short Voice Clips: Acoustic Features and Participant-Level Machine Learning on DAIC-WOZ" (builder may adjust caps style to match reference title case).

Verified facts ONLY (no invented metrics):
- DAIC-WOZ USC-ICT distress corpus; full corpus 189 sessions, official splits 107/35/47, test unlabelled (locked, not used).
- Pen-drive subset actually used: 33 participants (29 train + 4 dev, 0 test), 10 PHQ>=10 positives (9 train + 1 dev) recomputed from score.
- Extraction: whitelist _AUDIO.wav+_TRANSCRIPT.csv only, 917MB, 33/33 verified CRC/SHA, 7.4s local.
- Features: 4,736 participant-only 10s windows (stride 5s + 5s subcrops), 119 features, NumPy pinned backend.
- Classical participant-aggregated LR: CV AUC 0.655±0.252 (15 folds), OOF AUC 0.744, balacc 0.612 CV / 0.591 OOF, F1 OOF 0.421, confusion OOF [[18,5],[6,4]]; PHQ regression OOF R2 -0.969 vs mean-baseline -0.026 (regression fails at n=33 — state plainly). Official dev n=4: AUC 0.667, TP=0 at threshold.
- Window ensemble budget curve (train-CV, n=29 train participants): 1x5s AUC 0.654, 1x10s 0.621, 3x10s 0.646, 10x10s 0.679, full 0.683 (from outputs/parallel_training/budget_curve.json — verify before citing).
- Serving: predictor ~52ms median per 5s clip post-fix (counts verified, timing pre-fix-round), whole-file 21s with warning; UI clip results in testing evidence.
- Tests: full suite 251 passed 1 skipped (controller run); v3 shards 199.
- Literature anchors (verified Round1/2): SepidehNorouziMotlagh official test AUC 0.578; leakage/Ellie warnings; Lin 2026 ~80s plateau; Wu SSL blocks.
- Limitations: n=33 subset (not full 142), dev n=4, no SSL embeddings trained yet (embeddings=none; stub/timing only), whole-interview upload unreliable without participant slicing, synthetic-model history replaced.

Ownership: R1 format_spec.md · R2 content_draft.md · R3 testing_evidence.md + assets/ui_*.png · R4 (later) build_final_report.py + Group8_DAICWOZ_Report.docx + PDF render check.
