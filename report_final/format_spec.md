# Format specification — reverse-engineered from the Group 8 reference report

Reference: `/home/parshu/Downloads/Group 8_Project_Report.docx` (581K).
Method: stdlib-only parse (`zipfile` + `xml.etree`) of `word/document.xml`, `word/styles.xml`,
`word/numbering.xml`, `word/settings.xml`, `word/_rels/document.xml.rels`, plus PIL image dims
and a LibreOffice headless PDF render (6 pages; Times New Roman substituted by Liberation Serif).
Every value below cites `file:location`. Units: spacing/indents in twips (dxa) unless noted —
÷20 = pt, ÷1440 = inch. Font sizes `w:sz` are in half-points — ÷2 = pt. EMU ÷914400 = inch.
Paragraph numbers `Pnnn` = 1-based index among direct body `w:p`; `TBLn` = 1-based among body `w:tbl`
(interleaving in §3). Body has 125 direct paragraphs + 6 tables (the "371 paras" count includes
table-cell paragraphs).

> ⚠ Two contract-vs-reference discrepancies for the orchestrator (see §5): the reference title is
> **Title Case, not all-caps**, and its course line contains a specific course
> (`23CSE473 : Neural Networks and Deep Learning`), not a bracketed placeholder.

---

## 1. Page setup, title page, author blocks

### 1.1 Sections — there are SEVEN `w:sectPr` (the doc is a patchwork of continuous sections)

`word/document.xml` — a `w:sectPr` inside a paragraph's `w:pPr` terminates that section; the final
body-level `w:sectPr` terminates the last. In document order:

| # | Section span | `w:pgSz` (twips → in) | `w:pgMar` top/right/bottom/left, header/footer | `w:cols` | `w:type` |
|---|---|---|---|---|---|
| 1 | P001–P013 (title page) — `w:sectPr` in empty P013 | `12240×15840` → **8.5×11 in (US Letter)** | `1440/1440/1440/1440` (1 in all), hdr/ftr `708` | `w:space=720`, no `w:num` → 1 col | absent → nextPage |
| 2 | P014 only (repeated title) — sectPr in empty P015 | `11906×16838` → **8.27×11.69 in (A4)** | `1000/893/1300/893` (0.69/0.62/0.90/0.62 in), hdr/ftr `500` | `w:space=720` (1 col) | absent → nextPage |
| 3 | P016–P021 (author columns) — sectPr in empty P021 | A4 as above | as above | **`w:num=3`, `w:space=720`** | `continuous` |
| 4 | P022–P036 (Abstract, Keywords, I–III headings) — sectPr in empty P036 | A4 | as above | **`w:num=2`, `w:space=360`** (0.25 in gutter) | `continuous` |
| 5 | P037–P074 (III.A → Table II) — sectPr in empty P074 | A4 | as above | `w:num=2`, `w:space=360` | `continuous` |
| 6 | P075–P080 (Tables III–V block) — sectPr in empty P080 | A4 | as above | `w:space=720` only → **1 column (full-width span)** | `continuous` |
| 7 | P081–P125 (VI → end, References) — final body `w:sectPr` | A4 | as above | `w:num=2`, `w:space=360` | `continuous` |

All sections also carry `w:docGrid w:linePitch=360`. **No section contains `w:headerReference` or
`w:footerReference` (count in `document.xml` = 0/0), and there are no `word/header*.xml` /
`word/footer*.xml` parts** — so: no running header, no footer, **no page numbers anywhere**.
Text width in A4 sections: 8.27 − 0.62 − 0.62 = 7.03 in; 2-col column ≈ (7.03−0.25)/2 = **3.39 in**.

Page-break reality (verified in render): page 1 = Letter title page; page 2 = A4 title (P014),
3-across authors, then Abstract/Keywords in the *left* 2-col column with §I heading below them;
Tables III–V span full width on their own page(s) before §VI. There are **no** `w:br w:type="page"`
in the document (count 0); the only breaks are the two nextPage section breaks above and two
`w:type="column"` breaks between author blocks (P017, P019).

### 1.2 Title page (section 1), line-by-line — exact strings, order, formatting

All paras are direct-formatted (`w:style` absent): `word/document.xml:P001–P012`.
Font face for everything not otherwise specified comes from `word/styles.xml:w:docDefaults`
(`w:rFonts ascii/hAnsi/eastAsia/cs="Times New Roman"`) — see §2.1.

| Para | Exact text | Align / spacing (twips) | Run formatting |
|---|---|---|---|
| P001 | `Multimodal Fake News Detection on Fakeddit Using Text, Image and Late-Fusion Neural Models` | center; before 1200 (60 pt), after 240 (12 pt) | bold, `w:sz=32` (**16 pt**) |
| P002 | `A PROJECT REPORT` | center; before 240, after 480 (24 pt) | `w:sz=24` (12 pt) |
| P003 | `Submitted by` | center; before 240, after 360 (18 pt) | bold+italic, `w:sz=28` (14 pt) |
| P004 | `Team No: Group 8` (two runs: `Team No: ` + `Group 8`) | center; after 120 (6 pt) | bold, `w:sz=28` (14 pt) |
| — | **TBL1** (§2.5, borderless roll/name table) sits here, between P004 and P005 | | |
| P005 | `23CSE473 : Neural Networks and Deep Learning` (space-colon-space) | center; before 480 (24 pt), after 240 | bold, `w:sz=32` (16 pt) |
| P006, P007 | *(empty, no runs, no spacing — spacer paragraphs)* | — | — |
| P008 | *(logo image only)* `word/media/image1.png`, docPr name `logo`; display extent `2095500×581025` EMU = **2.29×0.64 in** (native 220×61 px, aspect 3.61 — undistorted) | center; before 120, after 360 | run carries `w:noProof` |
| P009 | `AMRITA SCHOOL OF COMPUTING, BENGALURU` ← **note the comma** (contract skeleton omits it) | center; before 120, after 240 | `w:sz=24` (12 pt) |
| P010 | `AMRITA VISHWA VIDYAPEETHAM` | center; before 120, after 240 | 12 pt |
| P011 | `BENGALURU 560 035` | center; before 120, after 240 | 12 pt |
| P012 | `December 2026` | center; before 120, after 240 | 12 pt |
| P013 | *(empty; carries section-1 sectPr)* | | |

### 1.3 Page-2 title + author blocks

- **P014** repeats the title verbatim (`Multimodal Fake News Detection on Fakeddit Using Text, Image
  and Late-Fusion Neural Models`), centered, before 60 (3 pt) / after 120 (6 pt), single run
  **`w:sz=44` (22 pt), not bold**. It is the sole paragraph of section 2 (1-col A4) — i.e. a
  nextPage break follows it (sectPr in empty P015), putting title + authors + abstract together
  at the top of page 2 in the render.
- **Author blocks P016, P018, P020** (section 3, 3 columns): each author is **one paragraph**
  (centered; before 120 / after 40) whose 6 lines are separate runs joined by `w:br` (plain line
  break, no `w:type`) — *not* separate paragraphs and *not* tabs:

  ```
  Ballani Sampreeth                                   ← run, w:sz=18 (9 pt) regular
  <w:br/>
  BL.SC.U4CSE24104                                    ← run, 9 pt regular
  <w:br/>
  Dept. of Computer Science and Engineering           ← run, 9 pt italic
  <w:br/>
  Amrita School of Computing, Amrita Vishwa Vidyapeetham  ← run, 9 pt italic
  <w:br/>
  Bengaluru, India                                    ← run, 9 pt regular
  <w:br/>
  ballanisampreeth@gmail.com                          ← run, 9 pt regular
  ```

  Between author paragraphs sit P017 and P019 — empty paragraphs carrying a single run
  `w:br w:type="column"` — which is what advances to columns 2 and 3. (Text extraction therefore
  shows the run-together string `Ballani SampreethBL.SC.U4CSE24104Dept.…`; in the rendered page
  each `<w:br/>` is a line break within its column.) The other two authors follow the identical
  6-line pattern: `Jaswanth Kumar / BL.SC.U4CSE24130 / … / munipallejaswanth@gmail.com` and
  `Siddharth Natarajan / BL.SC.U4CSE24148 / … / siddharth.natarajan2010@hotmail.com`.
  For our report the names/rolls/emails come from `REPORT_CONTRACT.md` (B. Sampreeth
  BL.SC.U4CSE24104, B. Charan BL.SC.U4CSE24105, D. Surya Suhaas BL.SC.U4CSE24111, amrita.edu
  addresses) — reference names/emails must **not** be copied.
- **TBL1 (title page, after `Team No:`)** is the roll/name index: 3 rows × 2 cols, grid `3600/4400` dxa,
  `w:tblW=8000`, `w:jc=center`; every border `w:val="none" w:color="FFFFFF"`; cell margins
  left/right 10 dxa; cell text 12 pt (`w:sz=24`), left-aligned in cells, rows centered in table:
  `BL.SC.U4CSE24104 | Ballani Sampreeth`, `BL.SC.U4CSE24130 | Jaswanth Kumar`,
  `BL.SC.U4CSE24148 | Siddharth Natarajan`.

---

## 2. Styles

### 2.1 `word/styles.xml` defaults — the named styles are (mostly) unused decoration

- `w:docDefaults/w:rPrDefault/w:rPr`: `w:rFonts` = **Times New Roman** (ascii/hAnsi/eastAsia/cs),
  `w:lang en-IN`. **No `w:sz` anywhere in docDefaults.**
- Style `Normal` (`w:type="paragraph" w:default="1"`): contains only `w:name` + `w:qFormat` —
  **no font size, no spacing, no justification**. `ListParagraph` likewise has no `w:pPr`/`w:rPr`;
  `Title` is `w:sz=56` (28 pt) only. The built-in `Heading1–6` styles exist (blue `2E74B5`,
  16/13/12 pt…) but **no paragraph in the document uses them** — all formatting is direct
  (paragraph `w:pPr` + run `w:rPr`). A builder who applies Word `Heading 1/2` styles will get the
  blue look — wrong. Replicate direct formatting instead.
- Consequence: **body/headings carry no explicit size in the XML** (135 of 137 body runs in
  P025–P105 have no `w:sz`; heading runs likewise). LibreOffice renders the unspecified size as
  **10 pt**, which agrees with the numbering definitions (`w:sz=20` = 10 pt, §2.2) and with
  `w:line=228` (11.4 pt). In MS Word the same unspecified inheritance would fall back to the
  application default (11 pt) — **latent ambiguity**. Builder instruction: set Normal =
  Times New Roman **10 pt explicitly** (see §4); do not copy the omission.

Effective formats (direct formatting in `document.xml`), all Times New Roman:

| Element | Size | Other run props | Paragraph props |
|---|---|---|---|
| Body text (P025…) | 10 pt (inherited, §above) | — | `jc=both` (justified), `w:spacing after=100` (5 pt), `w:line=228 lineRule=auto` (11.4 pt ≈ 0.95 multiple), `w:ind firstLine=288` (**0.20 in**) |
| §-level heading (L0) | 10 pt | `w:smallCaps` (number from numbering def: roman, regular) | `jc=center`, before 160 (8 pt), after 80 (4 pt), `keepNext`+`keepLines` |
| Sub-heading (L1) | 10 pt | italic (number italic too) | left (no `jc`), before 120 (6 pt), after 60 (3 pt), `keepNext`+`keepLines` |
| Abstract (P022) | 9 pt (`w:sz=18`) | **entire paragraph bold**; lead-in `Abstract` bold+italic | `jc=both`, firstLine 272 (0.19 in), line 228, after 160 (8 pt) |
| Keywords (P023) | 9 pt | **entire paragraph bold**; lead-in `Keywords` bold+italic | `jc=both`, firstLine 272, line 228, after 120 (6 pt) |
| Table caption | 8 pt (`w:sz=16`) | `TABLE I.␣␣` regular; title text `w:smallCaps` | `jc=center`, before 140 (7 pt), after 80 (4 pt), `keepNext` |
| Figure caption | 8 pt | regular | `jc=both` (justified — renders left-ish), before 60 (3 pt), after 160 (8 pt) |
| Table note (P076 only) | 7 pt (`w:sz=14`) | regular | after 60 |
| References body | 8 pt (`w:sz=16`) | journal/conf. italic (see §2.4) | hanging indent below, line 216 (10.8 pt), after 40 (2 pt), `jc=both` |
| Equation paras (P066, P070) | 10 pt inherited | italic variables, subscript `T`/`I` | tab stops: center 2440, right 4880; before 40 / after 100; number `(1)`, `(2)` is literal text after right tab |

### 2.2 Heading numbering — real Word numbering (`word/numbering.xml`), numbers NOT in the text

Headings are paragraphs with `w:pStyle=ListParagraph` + direct `w:numPr` (`numId=2` → `w:num`
→ `abstractNumId=1`). The heading text in `document.xml` contains **no number**
(e.g. P024 text is just `Introduction`); the number is generated:

- `abstractNumId=1`, `w:lvl ilvl=0`: `w:numFmt=upperRoman`, `w:lvlText="%1."`, `w:start=1`,
  `w:pPr/w:ind left=0 firstLine=0`, `w:rPr` = Times New Roman `w:sz=20` (10 pt).
  Renders `I.`, `II.`, … (centered with the heading text; LibreOffice shows `I.` + smallCaps text).
- `abstractNumId=1`, `w:lvl ilvl=1`: `w:numFmt=upperLetter`, `w:lvlText="%2."`, `start=1`,
  rPr = italic 10 pt. Renders `A.`, `B.`, … restarting under each §-heading (hybridMultilevel).
- Levels 2–8 of that abstract are empty decimals (unused). The other abstract (`abstractNumId=0`,
  `numId=1`, bullets ●○■) is used nowhere in headings — ignore it.
- **References (P106) is the exception**: no `pStyle`, no `numPr` — just centered smallCaps text
  `References` with L0 spacing (before 160/after 80, `keepNext`). No auto number (would be VIII).
- Abstract/Keywords (P022/P023) also have no numbering — lead-ins are literal bold-italic runs
  `Abstract` / `Keywords` followed by a bold em-dash run `— ` (U+2014 + space), then bold body text.

### 2.3 Captions

- **Tables**: literal text, manual roman numerals — `TABLE I.␣␣Dataset splits and sample sizes (number of posts)`,
  `TABLE II.␣␣Model configurations`, `TABLE III.␣␣Overall test performance of all models (best value per column in bold)`,
  `TABLE IV.␣␣…`, `TABLE V.␣␣…` (two spaces after the period; title part smallCaps 8 pt, `TABLE n.`
  part regular 8 pt). Caption paragraph **precedes** its table, has `keepNext`.
- **Figures**: literal text — `Fig. 1. Class distribution … .`, … `Fig. 6. …` (single space after
  period, 8 pt regular, ends with a period). Caption **follows** its image.
- Neither caption type uses a Word caption field or SEQ field (no `w:instrText`/`w:fldChar`
  anywhere in the document — counts 0). Renumbering is manual.

### 2.4 Reference list (P107–P124 = refs [1]–[18])

- Each entry is a manual paragraph: literal `[n]` in its own run (no space after `]` in the XML),
  then authors + `“Title,”` + a `w:tab` + italic venue + `, vol.…` tail. Entries with no italic
  venue ([8], [13]) end with a stray trailing `w:tab`. Do not copy the stray tabs; do keep the
  pattern `[n]Authors, “Title,” *Venue*, vol. …` with curly quotes.
- Paragraph: `jc=both`, **hanging indent `w:ind left=360 hanging=360`** (0.25 in), tab stop
  `w:tab left pos=360`, `w:spacing after=40 line=216 lineRule=auto`.
- Runs: all 8 pt; venue run bold? No — venue is **italic only** (`w:i`+`w:iCs`); the `et al.`
  run is italic in entries that split it out ([4],[15],[16],[18]).

### 2.5 Data tables (TBL2–TBL6; TBL1 is the §1.3 author table)

Verified on TBL2 (Table I) and confirmed identical in structure on TBL3–TBL6:

- `w:tblPr`: `w:tblW` (dxa: TBL2 4880; TBL3 4880; TBL4 11470 — full text width, in the 1-col
  span section), `w:jc=center`, **all borders `w:val="single" w:sz="4"` (0.5 pt)**, color `auto`
  at table level / `000000` per cell, `w:tblCellMar left/right=10` dxa, `w:tblLook firstRow=1 …`.
- Header row: `w:trPr/w:tblHeader` (repeat-on-each-page) + `jc=center`; header cells
  `w:shd val="clear" color="auto" **fill="E6E6E6"**` (only shading fill in the whole document),
  `w:vAlign=center`, cell margins top/bottom 25 dxa, left/right 55 dxa; header text **bold
  7.5 pt** (`w:sz=15`), centered, line 220.
- Body cells: same borders/margins/vAlign, no shading; text regular 7.5 pt, centered, line 220.
  (In Table III the best value per column is additionally bold, per its caption.)
- All cells single-paragraph. Multi-line headers wrap naturally (e.g. TBL2 `Available (paired image)`).

---

## 3. Structure inventory (document order)

Word count (direct body paras + table cells, whitespace split): **≈3,717 words** total
(3,565 in body paragraphs incl. headings/captions/references ≈520 words; 152 in tables).
Excluding front matter and references, ≈3,000 words of body. Render: 6 pages (LibreOffice).

### 3.1 Headings in order (rendered number ← `document.xml` para, level from `w:ilvl`)

```
P022  Abstract— …            (unnumbered, bold 9 pt paragraph — not a heading)
P023  Keywords— …             (unnumbered)
I.    Introduction                                    P024  L0
II.   Problem Statement                               P030  L0
III.  Related Work                                    P034  L0
  A.  Summary of the Literature                       P037  L1
  B.  Research Gaps                                   P042  L1
IV.   Dataset                                         P045  L0
  A.  Source and Labels                               P046  L1
  B.  Splits and Sampling                             P048  L1   → TABLE I caption P050 → TBL2
  C.  Class Distribution                              P052  L1   → Fig. 1 (para P054/P055)
V.    Methodology                                     P056  L0   → Fig. 2 (P058/P059) before subheads
  A.  Text Models                                     P060  L1
  B.  Image Models                                    P062  L1
  C.  Late Fusion                                     P064  L1   → Eq. (1) P066
  D.  Training and Evaluation Protocol                P068  L1   → Eq. (2) P070 → TABLE II P072 → TBL3
      [TABLE III P075 → TBL4 · TABLE IV P077 → TBL5 · TABLE V P078 → TBL6 — full-width 1-col
       section, still physically BEFORE the Results heading] + Table-III note P076 (7 pt)
VI.   Results and Analysis                            P081  L0
  A.  Overall Comparison                              P082  L1   → Fig. 3 (P084/P085)
  B.  Per-Class Reports                               P087  L1   (its tables sit above, §V end)
  C.  Training Behaviour                              P089  L1   → Fig. 4 (P090/P091)
  D.  Complementarity of the Modalities               P093  L1   → Fig. 5 (P094/P095)
  E.  Error Analysis                                  P097  L1   → Fig. 6 (P098/P099)
  F.  Limitations                                     P101  L1
VII.  Conclusion and Future Work                      P103  L0
      References                                      P106  (unnumbered) → [1]–[18] P107–P124
```

(For our DAIC-WOZ report the contract remaps subsections — e.g. Methodology gets *Acoustic
Features / Classical Models / Window Pooling / Parallel Training Protocol*, Results gets
*Per-Budget Performance … Error Analysis / Limitations* — but the numbering, order logic and
float placement rules above carry over.)

### 3.2 Tables and figures by section

| Float | Location (body order) | Section | Display size (from `wp:extent` EMU) | Native px (PIL) |
|---|---|---|---|---|
| TBL1 author index | after P004 | title page | grid 3600/4400 dxa | — |
| TABLE I (TBL2) 4 rows×5 cols | P050 caption | IV.B Splits and Sampling | `tblW 4880` dxa ≈ column width | — |
| Fig. 1 `image2.png` | P054 img / P055 caption | IV.C Class Distribution | **3.30×1.77 in** (`3019425×1619250`) | 1035×555 |
| Fig. 2 `image3.png` (pipeline) | P058 / P059 | V Methodology intro | **3.00×2.74 in** (`2743200×2505075`) | 862×787 |
| TABLE II (TBL3) 6×3 | P072 | V.D Training Protocol | `tblW 4880` dxa | — |
| TABLE III (TBL4) 8×12 | P075 | end of V (1-col span) | `tblW 11470` dxa ≈ full text width | — |
| TABLE IV (TBL5) 8×9 | P077 | end of V (1-col span) | full width | — |
| TABLE V (TBL6) 8×12 | P078 | end of V (1-col span) | full width | — |
| Fig. 3 `image4.png` | P084 / P085 | VI.A Overall Comparison | **3.30×2.06 in** (`3019425×1885950`) | 1035×645 |
| Fig. 4 `image5.png` | P090 / P091 | VI.C Training Behaviour | **3.30×4.02 in** (`3019425×3676650`) | 1035×1260 |
| Fig. 5 `image6.png` | P094 / P095 | VI.D Complementarity | **3.30×1.68 in** (`3019425×1533525`) | 1035×525 |
| Fig. 6 `image7.png` | P098 / P099 | VI.E Error Analysis | **3.30×1.68 in** (`3019425×1533525`) | 1035×525 |
| (logo `image1.png`) | P008 | title page | 2.29×0.64 in | 220×61 |

All figure images are inline (`wp:inline`), in centered paragraphs with `before=80` (4 pt);
captions follow with before 60 / after 160. Width 3.30 in ≈ the 3.39 in column width (small
inset); only the pipeline diagram is narrower (3.00 in).

---

## 4. Replication checklist for the builder (R4)

**Do — page/section architecture (mirror §1.1 exactly; python-docx `add_section` + sectPr XML):**
1. Section 1 (title page): US Letter `12240×15840`, margins `1440` all sides; nextPage break.
2. Section 2: A4 `11906×16838`, margins top `1000`, right/left `893`, bottom `1300`
   (0.69/0.62/0.90/0.62 in); hold **only** the repeated-title paragraph (22 pt).
3. Section 3: continuous, A4, **3 columns** (`w:cols num=3 space=720`) for the author blocks;
   advance columns with `w:br w:type="column"` in empty paragraphs (P017/P019 pattern).
4. Sections 4–5: continuous, A4, **2 columns** (`num=2 space=360`) — Abstract/Keywords flow in
   the left column (§1.1). 5. Section 6: continuous, **1 column** span holding the wide
   results tables (Tables III–V analogue). 6. Section 7 (final): continuous, 2 columns to end.
   (python-docx has no column API: append/modify `w:cols` in each `sectPr` via lxml;
   continuous breaks via `WD_SECTION.CONTINUOUS`. A 3-col author *table* is an acceptable
   fallback only if sectPr surgery fails — flag the deviation.)
7. **No headers/footers/page numbers** (add none). **No page break before Abstract; no TOC**
   (see Don'ts). Page flow is continuous from the author columns into the 2-col abstract.

**Do — styles (direct formatting; set sizes explicitly, do not inherit):**
8. Base font: Times New Roman everywhere (`w:rFonts` ascii/hAnsi/eastAsia/cs). Set Normal =
   TNR **10 pt explicitly** (reference omits it; LO renders 10 pt, §2.1) — python-docx default
   template is Calibri 11, which would be visibly wrong.
9. Body paras: justified, first-line indent 288 twips (0.2 in), space-after 100 (5 pt),
   line `228`/`auto` (set via XML or `line_spacing=0.95`), no space-before.
10. Abstract/Keywords: 9 pt, **whole paragraph bold**, lead-in (`Abstract`/`Keywords`) bold-italic,
    then bold `— `, justified, firstLine 272, line 228, after 160/120.
11. L0 headings: centered, smallCaps 10 pt, before 160/after 80, `keepNext`+`keepLines`.
    L1 headings: left, italic 10 pt, before 120/after 60, `keepNext`+`keepLines`.
12. Captions: tables — centered, before 140/after 80, `keepNext`, `TABLE <ROMAN>.␣␣` regular
    8 pt + smallCaps 8 pt title, **before** the table. Figures — 8 pt regular, justified,
    before 60/after 160, **after** the image, `Fig. <n>. ` + text ending in a period.
13. Tables: centered, all borders single 4 (0.5 pt) black, header row `tblHeader` repeat +
    shading `E6E6E6` + bold 7.5 pt centered text, body 7.5 pt centered, cell margins
    top/bottom 25 dxa, left/right 55 dxa, `vAlign=center`, line 220. Wide tables go in the
    1-column section with `tblW` = full text width.
14. References: manual `[n]` text, hanging indent left=hanging=360 (0.25 in) + left tab stop
    at 360, 8 pt, line 216, after 40, justified; venue italic; curly quotes around titles.
15. Title page (§1.2 table verbatim): title **Title Case** 16 pt bold centered (before 1200/
    after 240), `A PROJECT REPORT` 12 pt, `Submitted by` bold-italic 14 pt, `Team No: Group 8`
    bold 14 pt, borderless 12 pt roll|name table, course line bold 16 pt, two empty spacer
    paras, logo 2.29 in wide centered, then the three 12 pt institute lines **with the comma**
    in `AMRITA SCHOOL OF COMPUTING, BENGALURU`, then month-year. Page-2 title: same string,
    22 pt regular centered. Authors: one paragraph per author, 6 lines joined by `w:br`,
    9 pt (lines 3–4 italic), column breaks between authors (§1.3).

**Heading numbering — preferred: real Word numbering (as in the reference).**
Inject a `numbering.xml` definition: `numId=2 → abstractNumId=1`, L0 `upperRoman "%1."`
(TNR 10 pt), L1 `upperLetter "%2."` (italic 10 pt), `hybridMultilevel`, start 1; put
`pStyle=ListParagraph` + direct `numPr(ilvl, numId=2)` on heading paragraphs with
**number-free text**. This auto-restarts A./B. per section and keeps in-text cross-references
("Section II") correct under reordering. python-docx/docx-js have no numbering API — this
means lxml part surgery (doable: copy the two `w:lvl` blocks from the reference numbering.xml).
*Fallback:* manual typed prefixes (`I.␣Introduction`, `A.␣…`) with no `numPr`. Risk: identical
rendering today, but every insertion/reorder silently breaks numbering and cross-refs, and
L1 letter restarts must be maintained by hand. If manual is chosen, the builder must still
apply the §11 direct formatting and treat the prefix as part of the styled run.

**Don't:**
- Don't use Word `Heading 1/2` styles (reference defines them blue/theme — unused; using them
  changes colour/size and would make a TOC possible but the look wrong).
- Don't add a TOC field, page numbers, headers/footers — none exist in the reference
  (`instrText`/`fldChar`/`TOC` counts in `document.xml` all 0; headings aren't Heading styles
  so a TOC would capture nothing anyway). Don't add `w:updateFields` either (absent in settings).
- Don't insert page breaks before Abstract/Contents/References — flow is continuous
  (only the two nextPage section breaks in §1.1).
- Don't type heading numbers *and* use auto-numbering (double numbers); don't copy the
  reference's team names, personal emails, title, or course code (§5).
- Don't rely on inherited font size for body/headings (§2.1 ambiguity) and don't use
  Calibri anywhere (theme fonts Calibri/Calibri Light in `theme1.xml` are unused by runs).

---

## 5. Surprises & discrepancies (for orchestrator)

1. **Mixed page sizes**: title page is US Letter; everything else A4 (×6 sectPrs). Likely
   template accident, but it is what the file does — replicate or consciously normalize (flag).
2. **Title case**: both title instances are Title Case (16 pt bold / 22 pt), not all-caps as the
   contract skeleton implies; `REPORT_CONTRACT.md` allows builder adjustment — reference says
   Title Case. Also `AMRITA SCHOOL OF COMPUTING, BENGALURU` has a comma the skeleton lacks.
3. **Course line is specific**, not generic: `23CSE473 : Neural Networks and Deep Learning`
   (bold 16 pt). Per contract, use the bracketed placeholder `[Course Code : Course Name]` and
   do **not** assert 23CSE473 is our course — user to confirm/fill.
4. **No TOC, no page numbers, no headers/footers** anywhere; pagination is invisible.
5. **Abstract sits in the left text column** below the 3-across authors (continuous sections) —
   unconventional vs IEEE full-width abstract, but verified in the XML section map *and* the
   LibreOffice render (page 2, left column x≈67/892).
6. **Tables III–V precede the Results heading** (end of Methodology, full-width span) — including
   the per-class report tables that §VI.B discusses. Float placement is manual, not Word-floating.
7. **Normal style carries no size** (§2.1): 10 pt is the LibreOffice-rendered inheritance;
   MS Word's unspecified default (11 pt) would differ. Explicit 10 pt is the safe replication.
8. **Whole abstract + keywords are bold** (only lead-ins italic-bold); figure captions are
   justified, not centered; References heading is unnumbered while §I–VII are auto-numbered;
   stray trailing tabs in refs [8]/[13].
9. Reference identities differ from ours (names `Ballani Sampreeth` vs contract `B. Sampreeth`
   for the same roll BL.SC.U4CSE24104; personal gmail/hotmail vs amrita.edu) — contract wins.

## 6. Verification (spot-checks performed against the reference)

Re-parsed independently of the draft above; all agree:
1. `w:pgSz` multiset = {A4 `11906×16838` ×6, Letter `12240×15840` ×1}; `w:pgMar` =
   {`1000/893/1300/893` ×6, `1440`×4 ×1}; `w:cols` = {`num=2 space=360` ×3, `space=720` ×3, `num=3 space=720` ×1};
   `headerReference`=0, `footerReference`=0 (grep of raw `document.xml`).
2. `w:shd` fill set over whole document = {`E6E6E6`} only; first instance
   `<w:shd w:val="clear" w:color="auto" w:fill="E6E6E6"/>` on Table-I header cells.
3. `styles.xml`: docDefaults rFonts = Times New Roman ×4 attrs, no `w:sz`; Normal style raw =
   name+qFormat only (printed verbatim in check).
4. `numbering.xml`: numFmt sequence contains exactly one `upperRoman`, one `upperLetter` with
   lvlText `%1.`/`%2.`; raw counts `TOC`=0, `instrText`=0, `fldChar`=0, page-break `w:br`=0,
   `lastRenderedPageBreak`=5 (rendering artifacts, ignore).
5. LibreOffice PDF render (6 pp.): Liberation Serif (TNR metric clone) only; pdftohtml font
   sizes ÷1.5 scale map sz32→16 pt (title), sz18→9 pt (authors/abstract), unspecified
   body/heading → 10 pt, numbering sz20 → 10 pt; Abstract confirmed in left column; Tables
   III–V full-width before `VI. Results and Analysis`; title page renders Letter page size.
6. PIL media dims: image1 220×61 (logo, displayed 2.29×0.64 in, aspect preserved);
   images 2–7 native widths 1035 px (image3 862 px) vs display extents in §3.2 — aspects match
   displayed extents (no distortion) for all 7 images.
