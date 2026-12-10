# Build notes — R4 final report (Group8_DAICWOZ_Report)

Builder: `report_final/build_final_report.py`
Run with the TTS conda env python (has both python-docx 1.2.0 and matplotlib 3.10.9;
no installs were needed and none were made):

```
~/miniconda3/envs/TTS/bin/python report_final/build_final_report.py
soffice --headless --convert-to pdf --outdir report_final report_final/Group8_DAICWOZ_Report.docx
```

Inputs read: `REPORT_CONTRACT.md`, `format_spec.md`, `content_draft.md`,
`testing_evidence.md`, `assets/ui_result_335.png`,
`outputs/parallel_training/budget_curve.json` (values verified in-script:
1×5 s AUC 0.6536 [0.4789, 0.8842], 1×10 s 0.6208 [0.4040, 0.8578],
3×10 s 0.6456 [0.4332, 0.8638], 10×10 s 0.6792 [0.4610, 0.8677],
full 0.6833 [0.4646, 0.8701]; threshold 0.2260, collapse 0, n = 29), and
reference `word/media/image1.png` (logo only) from
`/home/parshu/Downloads/Group 8_Project_Report.docx`. No test suites were re-run.

## Files created

| File | Size |
|---|---:|
| `report_final/build_final_report.py` | 46,551 B |
| `report_final/Group8_DAICWOZ_Report.docx` | 436,668 B |
| `report_final/Group8_DAICWOZ_Report.pdf` | 591,862 B (9 pages, LibreOffice render check) |
| `report_final/assets/fig1_class_distribution.png` | 47,862 B |
| `report_final/assets/fig2_methodology.png` | 166,876 B |
| `report_final/assets/fig3_budget_auc.png` | 74,490 B |
| `report_final/assets/fig4_confusion_matrix.png` | 32,319 B |
| `report_final/assets/logo_amrita.png` | 24,915 B (extracted reference logo — see deviations) |
| `report_final/build_notes.md` | this file |

## What was built (faithful to format_spec)

- Title page: US Letter, 1 in margins, Title Case bold 16 pt title,
  `A PROJECT REPORT` 12 pt, `Submitted by` bold-italic 14 pt,
  `Team No: Group 8` bold 14 pt, borderless roll|name table 12 pt with exactly
  BL.SC.U4CSE24104 B. Sampreeth / BL.SC.U4CSE24105 B. Charan /
  BL.SC.U4CSE24111 D. Surya Suhaas, course line placeholder exactly
  `[Course Code : Course Name]` bold 16 pt, 2 spacer paragraphs, logo at
  2.29 in (spec §1.2), then `AMRITA SCHOOL OF COMPUTING, BENGALURU` /
  `AMRITA VISHWA VIDYAPEETHAM` / `BENGALURU 560 035` / `December 2026` 12 pt.
- Body: A4, margins top 1000 / sides 893 / bottom 1300 twips; repeated title
  22 pt; author blocks (name/roll/dept/school/university/city 9 pt, lines 3–4
  italic) plus email line; Abstract— / Keywords— bold 9 pt blocks.
  Normal style set to Times New Roman 10 pt explicitly (spec §4.8 — the
  reference omission is not copied). Body: TNR 10 pt justified, first-line
  0.2 in, space-after 5 pt, line spacing 0.95.
- All `content_draft.md` sections in order, HTML comments stripped, markdown
  inline bold/italic/code rendered as runs. Tables I–VI with roman captions
  (`TABLE I.  ` regular 8 pt + smallCaps title, above the table), single
  borders, header shading E6E6E6, bold 7.5 pt headers, 7.5 pt centered body.
  References [1]–[14], hanging indent 0.25 in, 8 pt.
- Figures (matplotlib, serif, 300 dpi): Fig. 1 class distribution (Table II
  data, gender-code labels); Fig. 2 methodology box/arrow diagram; budget AUC
  range bars with 0.578 anchor (asset `fig3_budget_auc.png`); confusion-matrix
  heatmap OOF [[18,5],[6,4]] (asset `fig4_confusion_matrix.png`); Fig. 5 UI
  screenshot crop in the new Testing Evidence subsection.
- Testing evidence incorporated: 251 passed / 1 skipped (controller run),
  v3 shards 199, R3 spot-run 15/15, UI 335 result, API clip-batch summary
  (Table VII), edge cases, clip≠participant limitation. Feature-extraction
  time uses the measured 239.6 s (Table VI, already corrected in the draft).

## Deviations from format_spec / draft (explicit)

1. **Numbering: real Word numbering** (preferred route, not manual prefixes).
   `ensure_numbering()` injects an `abstractNum` (L0 upperRoman `%1.`,
   L1 upperLetter `%2.` with `lvlRestart`, hybridMultilevel) + `numId=14`
   into `word/numbering.xml`; headings carry direct `numPr` and number-free
   text. Verified in the PDF text layer: `I. Introduction`, `A. Summary…`.
   Minor: headings do **not** carry the reference's `pStyle=ListParagraph`
   (direct `numPr` only) — visually identical, avoids default-template
   ListParagraph indents. References heading is unnumbered, centered smallCaps.
2. **Columns: faithful, not simplified.** Seven-section architecture as spec
   §1.1: Letter 1-col title → A4 1-col title (nextPage) → A4 3-col authors
   (column breaks) → A4 2-col body (`space=360`) → 1-col wide spans for
   Tables IV, V (+ following Fig. 4) and VII. Toggle `USE_COLUMNS=False` in
   the script would fall back to 1-column body; it was not needed.
   No TOC, headers/footers, or page numbers (none in the reference).
3. **Logo:** extracted from the reference docx (`word/media/image1.png`) to
   `assets/logo_amrita.png` by the builder script and embedded at 2.29 in on
   the title page, per spec §1.2. This asset file is additional to the four
   named figure assets.
4. **Email line:** contract amrita.edu addresses added as the 6th author line
   (reference pattern). Because a 38-char address cannot fit the ≈2.0 in
   3-column author block at 9 pt, each email is deliberately broken after
   `@bl.students.` (second visual line `amrita.edu`) instead of splitting
   mid-word (`…amrita.e / du`), as in the first render.
5. **Gender mapping caveat:** Table II and the Class Distribution paragraph
   use code-based labels only (`Gender code 0` / `Gender code 1`); no M/F
   assertion is made. The caveat (“mapping as inferred — verify against
   corpus documentation”) appears as a 7 pt note paragraph under Table II,
   in the Fig. 1 caption, and as a footnote line inside the Fig. 1 PNG.
   It is a note paragraph, **not** a true Word footnote (python-docx
   footnote XML was judged too fragile for the gain).
6. **Figure renumbering by appearance:** the draft labels the confusion
   matrix “Fig. 4” and the budget chart “Fig. 3”, although the confusion
   matrix appears first. In the document they are renumbered by appearance
   (confusion = Fig. 3, budget = Fig. 4) and the two in-text references were
   updated (`(Fig. 3)`, `Table V / Fig. 4:`). Asset filenames are unchanged
   per the task file list (`fig3_budget_auc.png`, `fig4_confusion_matrix.png`),
   so for these two assets the filename number differs from the caption number.
7. **Fig. 2 simplified** to the brief's vertical chain (Voice clip →
   Participant slicing → [119 features ∥ frozen SSL (design, dashed)] →
   Classical heads → Calibration+pooling → Screening output) instead of the
   draft's detailed A–E left-to-right boxes; the draft's side-note content is
   kept as small italic lines inside the figure.
8. **Fig. 3 (budget) redrawn as horizontal range bars** (lo–mean–hi per
   budget) with dashed 0.578 anchor line and dotted 0.5 chance line, per the
   brief, instead of the draft's AUC-vs-log-seconds chart. Values are read
   from `budget_curve.json` at build time.
9. **Testing Evidence subsection added** (Results §F, pushing Limitations to
   §G) with a new **Table VII** (API clip batch) — neither is in
   `content_draft.md`; added per build requirement 6 from
   `testing_evidence.md`. Fig. 5 is an in-memory PIL crop
   `(1015, 340, 1555, 1050)` of `assets/ui_result_335.png` (result panel
   through the sentiment label / “Acoustic features used” header), embedded
   at 3.0 in wide; no separate cropped file is written.
10. **References:** a space is inserted after `[n]` (the reference XML has
    none / uses tabs; `[1]University` was unreadable in the first render).
    Venue italics are applied to the unambiguous journal/arXiv/organisation
    phrases only; draft title text is otherwise kept verbatim (no added
    curly quotes).
11. **Small text-spacing repairs:** backticks inside bold runs stripped
    (`` `classical_only` `` → `classical_only`); backticks stripped from
    Table II caption; Table VI cell `(ensemble+calibration+curve+gate)`
    respaced to `(ensemble + calibration + curve + gate)` so it wraps at
    `+` instead of mid-word in the narrow column. Table IV column fractions
    widened (Acc. column) so `0.660±0.210` stays on one line.

## Verification

- DOCX integrity: `zipfile.testzip()` → `None` (OK); 6 embedded media images
  (logo + 5 figures). PDF: `pdfinfo` → **9 pages**, 591,862 B.
- Render: LibreOffice headless DOCX→PDF; `pdftoppm` at 110 dpi; pages
  1–9 read as images (final renders of 1, 2, 4, 6, 7, 8, 9 inspected after
  the last build; 3 and 5 inspected in the identical-layout previous build).
  - p.1 title page: **PASS** — logo present, spacing/institute lines correct.
  - p.2 title + 3-col authors + Abstract/Keywords + §I: **PASS** — numbering
    shows; emails break cleanly at `students.`
  - p.3 (§II–III): **PASS** — numbering, subsections, justified columns clean.
  - p.4 (Tables I–II, Fig. 1): **PASS** — gender-code labels, note, figure legible.
  - p.5 (Fig. 2, Table III): **PASS** — diagram boxes/arrows inside bounds.
  - p.6 (Table IV wide, Fig. 3 confusion, Table V wide): **PASS with note** —
    bottom ≈20% of the page is white because the wide-span break pushes
    Fig. 4 to p.7 (reference tables behave the same way); no overflow.
  - p.7 (Fig. 4 budget top, Table VI): **PASS** — range bars, 0.578 anchor,
    239.6 s row all legible.
  - p.8 (Testing Evidence, Fig. 5, Table VII): **PASS** — UI crop shows
    85% / likely depressed / 0.853 / 18.1 / 158 ms; bottom edge of the crop
    ends at the “Acoustic features used” header (minor crop edge).
  - p.9 (Conclusion tail + References): **PASS** — hanging indents and
    italic venues render; `[1] University…` spacing fixed.
- `pdftotext` spot-checks: real numbering present; `Gender code 0/1` in
  Table II; `251 passed / 1 skipped`, `v3 shards 199`; `classical_only`
  with no backticks; `0.660±0.210` on one line.

## Remaining placeholders / user checks

- **[Course Code : Course Name]** on the title page — the only remaining
  placeholder; the user must fill in the real course code/name (no code was
  invented, per contract).
- Verify the gender-code 1/0 → male/female mapping against DAIC-WOZ corpus
  documentation if the report's slice labels are to be named (currently
  deliberately code-based, flagged in the report itself).
- Nothing else is outstanding from R4's scope; no other files were edited.
