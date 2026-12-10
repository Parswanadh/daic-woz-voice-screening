#!/usr/bin/env python3
"""
R4 final report builder: Group 8 DAIC-WOZ report.

Inputs (read-only):
  report_final/REPORT_CONTRACT.md, format_spec.md, content_draft.md,
  testing_evidence.md, assets/ui_result_335.png,
  outputs/parallel_training/budget_curve.json,
  /home/parshu/Downloads/Group 8_Project_Report.docx (logo image1.png only)
Outputs (only):
  report_final/build_final_report.py (this file)
  report_final/Group8_DAICWOZ_Report.docx
  report_final/assets/logo_amrita.png (extracted reference logo, per spec 1.2)
  report_final/assets/fig1_class_distribution.png
  report_final/assets/fig2_methodology.png
  report_final/assets/fig3_budget_auc.png
  report_final/assets/fig4_confusion_matrix.png
(PDF is produced separately by LibreOffice headless for render check.)

Toggles:
  USE_COLUMNS=True  -> faithful 2-col body / 3-col authors / 1-col wide-table spans.
                       Set False to fall back to 1-column body (documented deviation).
  NUMBERING_MODE='real' -> real Word numbering XML (upperRoman / upperLetter).
                       Set 'manual' to fall back to typed prefixes.
"""
import io
import json
import re
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = HERE / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

TITLE = ("Depression Screening from Short Voice Clips: Acoustic Features and "
         "Participant-Level Machine Learning on DAIC-WOZ")
TEAM = [
    ("BL.SC.U4CSE24104", "B. Sampreeth", "bl.sc.u4cse24104@bl.students.amrita.edu"),
    ("BL.SC.U4CSE24105", "B. Charan", "bl.sc.u4cse24105@bl.students.amrita.edu"),
    ("BL.SC.U4CSE24111", "D. Surya Suhaas", "bl.sc.u4cse24111@bl.students.amrita.edu"),
]
REFERENCE_DOCX = Path("/home/parshu/Downloads/Group 8_Project_Report.docx")
BUDGET_JSON = ROOT / "outputs" / "parallel_training" / "budget_curve.json"
UI_PNG = ASSETS / "ui_result_335.png"
LOGO_PNG = ASSETS / "logo_amrita.png"
DRAFT = HERE / "content_draft.md"

USE_COLUMNS = True
NUMBERING_MODE = "real"  # or "manual"

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ---------------------------------------------------------------- figures
def _style_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })
    return plt


def fig1_class_distribution():
    plt = _style_mpl()
    # Table II data: (split, gender code, neg, pos)
    data = [
        ("Train", "code 0", 4, 5),
        ("Train", "code 1", 16, 4),
        ("Dev", "code 0", 1, 1),
        ("Dev", "code 1", 2, 0),
        ("Total", "code 0", 5, 6),
        ("Total", "code 1", 18, 4),
    ]
    # grouped positions with a gap between splits
    pos = []
    x = 0
    for i in range(0, 6, 2):
        pos.extend([x, x + 0.55])
        x += 1.55
    fig, ax = plt.subplots(figsize=(3.3, 2.45))
    neg_c, pos_c = "#B8B8B8", "#3F3F3F"
    for xi, (split, code, neg, p) in zip(pos, data):
        ax.bar(xi, neg, width=0.48, color=neg_c, edgecolor="black", linewidth=0.6)
        ax.bar(xi, p, width=0.48, bottom=neg, color=pos_c, edgecolor="black", linewidth=0.6)
        if neg == 1 and p == 1:
            ax.text(xi, neg + p + 0.7, "1 / 1", ha="center", va="bottom", fontsize=8)
        else:
            if neg >= 2:
                ax.text(xi, neg / 2, str(neg), ha="center", va="center", fontsize=8,
                        color="black")
            if p >= 2:
                ax.text(xi, neg + p / 2, str(p), ha="center", va="center", fontsize=8,
                        color="white")
            elif p == 1:
                ax.text(xi, neg + p / 2, "1", ha="center", va="center", fontsize=7,
                        color="white")
        if p == 0:
            ax.text(xi, neg + 0.45, "0", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{s}\n{c}" for s, c, _, _ in data])
    ax.set_ylabel("Participants")
    ax.set_ylim(0, 24)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=neg_c, edgecolor="black", label="PHQ-8 < 10"),
                       Patch(facecolor=pos_c, edgecolor="black", label="PHQ-8 ≥ 10")],
              loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2,
              frameon=False, handlelength=1.2, columnspacing=1.0)
    fig.text(0.01, 0.005, "Gender code as coded in split files; 1/0 mapping inferred — verify.",
             fontsize=6.5, ha="left", va="bottom", style="italic")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out = ASSETS / "fig1_class_distribution.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig2_methodology():
    plt = _style_mpl()
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(3.3, 5.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 16.0)
    ax.axis("off")

    def box(x, y, w, h, text, dashed=False, fs=8.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.18",
                           facecolor="#EDEDED" if not dashed else "white",
                           edgecolor="black", linewidth=0.9,
                           linestyle=(0, (4, 2)) if dashed else "-")
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                     mutation_scale=11, linewidth=0.9, color="black"))

    box(2.2, 14.6, 5.6, 1.1, "Voice clip\n5–10 s serving unit", fs=8)
    arrow(5.0, 14.6, 5.0, 14.15)
    box(1.2, 12.95, 7.6, 1.15, "Participant-only slicing\n(transcript timestamps; no Ellie)", fs=8)
    arrow(2.6, 12.95, 2.6, 12.5)
    arrow(7.4, 12.95, 7.4, 12.5)
    # parallel row (side-by-side; arrows merge below)
    box(0.15, 10.9, 4.65, 1.55, "119 acoustic\nfeatures\n(pinned NumPy)", fs=8)
    box(5.2, 10.9, 4.65, 1.55, "Frozen SSL\nembeddings\n(design only)", dashed=True, fs=8)
    arrow(2.45, 10.9, 4.2, 10.45)
    arrow(7.55, 10.9, 5.8, 10.45)
    box(1.4, 9.25, 7.2, 1.15, "Classical heads\nLR · SVM · RF · HistGB", fs=8)
    arrow(5.0, 9.25, 5.0, 8.85)
    box(1.05, 7.15, 7.9, 1.65, "Calibration + pooling\nper-budget Platt, threshold,\nuncertain band", fs=8)
    arrow(5.0, 7.15, 5.0, 6.75)
    box(1.4, 5.45, 7.2, 1.25, "Screening output\nprobability · uncertain · no_model", fs=7.5)
    ax.text(5.0, 4.85, "Whitelist extraction (CRC/SHA) → 10 s windows / 5 s stride\n"
                       "+ 5 s subcrops (4,736 windows) precede slicing above.",
            ha="center", va="top", fontsize=7.5, style="italic", linespacing=1.4)
    ax.text(5.0, 3.35, "No Ellie · no gender feature\nlabel = PHQ-8 ≥ 10 recomputed",
            ha="center", va="top", fontsize=7.5, style="italic", linespacing=1.4)
    ax.text(5.0, 1.85, "Parallel feature pool (2 workers)\nwith checkpoint resume",
            ha="center", va="top", fontsize=7.5, style="italic", linespacing=1.4)
    out = ASSETS / "fig2_methodology.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def fig3_budget_auc():
    plt = _style_mpl()
    rows = json.loads(BUDGET_JSON.read_text())["rows"]
    labels, means, los, his = [], [], [], []
    name = {"1x5s": "1×5 s", "1x10s": "1×10 s", "3x10s": "3×10 s",
            "10x10s": "10×10 s", "full": "full"}
    for r in rows:
        labels.append(name.get(r["budget"], r["budget"]))
        means.append(r["roc_auc_mean"])
        los.append(r["roc_auc_ci95"][0])
        his.append(r["roc_auc_ci95"][1])
    fig, ax = plt.subplots(figsize=(3.3, 2.55))
    y = list(range(len(labels)))[::-1]
    for yi, lo, hi, m in zip(y, los, his, means):
        ax.barh(yi, hi - lo, left=lo, height=0.48, color="#C9C9C9",
                edgecolor="black", linewidth=0.7)
        ax.plot([m], [yi], marker="o", markersize=5, color="black", zorder=5)
        ax.text(hi + 0.015, yi, f"{m:.3f}", va="center", ha="left", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("AUC (train-CV OOF, n = 29)")
    ax.set_xlim(0.35, 0.98)
    ax.axvline(0.5, color="#888888", linestyle=":", linewidth=1.1)
    ax.axvline(0.578, color="black", linestyle="--", linewidth=1.1)
    ax.set_ylim(-1.45, len(labels) - 0.3)
    ax.text(0.5, -1.0, "0.5 ", fontsize=7, ha="right", va="center")
    ax.text(0.578, -1.0, " 0.578*", fontsize=7, ha="left", va="center")
    ax.set_title("Budget AUC: mean (●) and 95% interval", fontsize=9)
    fig.text(0.01, 0.005, "*Published official-test AUC [2] (n = 47, different basis).",
             fontsize=6.5, style="italic", ha="left")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    out = ASSETS / "fig3_budget_auc.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def fig4_confusion():
    plt = _style_mpl()
    import numpy as np
    cm = np.array([[18, 5], [6, 4]])
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=20)
    labels = [["TN  18", "FP  5"], ["FN  6", "TP  4"]]
    for i in range(2):
        for j in range(2):
            col = "white" if cm[i, j] >= 12 else "black"
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=13,
                    fontweight="bold", color=col)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted −", "Predicted +"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["True −", "True +"])
    ax.set_title("Participant LR, pooled OOF (n = 33)", fontsize=9)
    ax.set_xticks([-.5, .5, 1.5], minor=True); ax.set_yticks([-.5, .5, 1.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    out = ASSETS / "fig4_confusion_matrix.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def extract_logo():
    if REFERENCE_DOCX.exists():
        try:
            with zipfile.ZipFile(REFERENCE_DOCX) as z:
                LOGO_PNG.write_bytes(z.read("word/media/image1.png"))
            return LOGO_PNG
        except Exception:
            return None
    return None


def ui_crop_bytes():
    from PIL import Image
    im = Image.open(UI_PNG)
    # result panel only (verified visually): right card, top part through sentiment label
    crop = im.crop((1015, 340, 1555, 1050))
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    buf.seek(0)
    return buf


# ---------------------------------------------------------------- docx helpers
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
from docx.shared import Pt, Inches, Emu, RGBColor


def set_rfonts(run):
    rPr = run._element.get_or_add_rPr()
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rPr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), "Times New Roman")


def style_run(run, size=10, bold=False, italic=False, small_caps=False, color=None):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    set_rfonts(run)
    if small_caps:
        rPr = run._element.get_or_add_rPr()
        sc = OxmlElement("w:smallCaps")
        sc.set(qn("w:val"), "true")
        rPr.append(sc)
    return run


def para_fmt(p, align=None, before=0, after=0, first_line_in=None,
             left_in=None, hanging_in=None, line_spacing=0.95,
             keep_next=False, keep_together=False):
    pf = p.paragraph_format
    if align is not None:
        p.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line_spacing
    pf.widow_control = True
    if first_line_in is not None:
        pf.first_line_indent = Inches(first_line_in)
    if left_in is not None:
        pf.left_indent = Inches(left_in)
    if hanging_in is not None:
        # python-docx: first_line_indent negative == hanging
        pf.first_line_indent = Inches(-hanging_in)
        if left_in is None:
            pf.left_indent = Inches(hanging_in)
    if keep_next:
        pf.keep_with_next = True
    if keep_together:
        pf.keep_together = True
    return p


def add_para(doc, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=5,
             first_line_in=0.2, line_spacing=0.95, keep_next=False, keep_together=False):
    p = doc.add_paragraph()
    para_fmt(p, align=align, before=before, after=after, first_line_in=first_line_in,
             line_spacing=line_spacing, keep_next=keep_next, keep_together=keep_together)
    return p


def add_run(p, text, size=10, bold=False, italic=False, small_caps=False):
    r = p.add_run(text)
    style_run(r, size=size, bold=bold, italic=italic, small_caps=small_caps)
    return r


INLINE_RE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)", re.DOTALL)


def add_inline(p, text, size=10, base_bold=False, base_italic=False):
    for tok in INLINE_RE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            add_run(p, tok[2:-2].replace("`", ""), size=size, bold=True, italic=base_italic)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            add_run(p, tok[1:-1], size=size, bold=base_bold, italic=True)
        elif tok.startswith("`") and tok.endswith("`"):
            add_run(p, tok[1:-1], size=size, bold=base_bold, italic=base_italic)
        else:
            add_run(p, tok, size=size, bold=base_bold, italic=base_italic)


def set_section(section, page="A4", cols_num=None, cols_space_twips=None):
    if page == "Letter":
        section.page_width = Inches(8.5); section.page_height = Inches(11.0)
        section.top_margin = Inches(1); section.bottom_margin = Inches(1)
        section.left_margin = Inches(1); section.right_margin = Inches(1)
    else:
        section.page_width = Inches(8.27); section.page_height = Inches(11.69)
        section.top_margin = Inches(1000 / 1440); section.bottom_margin = Inches(1300 / 1440)
        section.left_margin = Inches(893 / 1440); section.right_margin = Inches(893 / 1440)
    section.header_distance = Inches(0.35); section.footer_distance = Inches(0.35)
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols"); sectPr.append(cols)
    if cols_num is None:
        for a in ("w:num",):
            if cols.get(qn(a)) is not None:
                del cols.attrib[qn(a)]
        cols.set(qn("w:space"), "720")
    else:
        cols.set(qn("w:num"), str(cols_num))
        cols.set(qn("w:space"), str(cols_space_twips if cols_space_twips is not None else 360))
    return section


def new_section(doc, page="A4", cols_num=None, cols_space=360, new_page=False):
    sec = doc.add_section(WD_SECTION.NEW_PAGE if new_page else WD_SECTION.CONTINUOUS)
    set_section(sec, page=page, cols_num=cols_num, cols_space_twips=cols_space)
    return sec


# --- real numbering -------------------------------------------------------
def ensure_numbering(doc):
    numbering = doc.part.numbering_part.element
    abs_ids = [int(e.get(qn("w:abstractNumId"))) for e in numbering.findall(qn("w:abstractNum"))]
    num_ids = [int(e.get(qn("w:numId"))) for e in numbering.findall(qn("w:num"))]
    abs_id = (max(abs_ids) + 5) if abs_ids else 42
    num_id = (max(num_ids) + 5) if num_ids else 42
    xml = (
        f'<w:abstractNum {nsdecls("w")} w:abstractNumId="{abs_id}">'
        '<w:name w:val="Group8Headings"/>'
        '<w:multiLevelType w:val="hybridMultilevel"/>'
        '<w:tmpl w:val="12345601"/>'
        '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="upperRoman"/>'
        '<w:lvlText w:val="%1."/><w:lvlJc w:val="center"/>'
        '<w:pPr><w:ind w:left="0" w:firstLine="0"/></w:pPr>'
        '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
        'w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'
        '<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:lvl>'
        '<w:lvl w:ilvl="1"><w:start w:val="1"/><w:lvlRestart w:val="0"/>'
        '<w:numFmt w:val="upperLetter"/><w:lvlText w:val="%2."/>'
        '<w:lvlJc w:val="left"/>'
        '<w:pPr><w:ind w:left="0" w:firstLine="0"/></w:pPr>'
        '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
        'w:eastAsia="Times New Roman" w:cs="Times New Roman"/>'
        '<w:i/><w:iCs/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:lvl>'
        '</w:abstractNum>'
    )
    abs_el = parse_xml(xml)
    first_num = numbering.find(qn("w:num"))
    if first_num is not None:
        first_num.addprevious(abs_el)
    else:
        numbering.append(abs_el)
    num_el = parse_xml(
        f'<w:num {nsdecls("w")} w:numId="{num_id}">'
        f'<w:abstractNumId w:val="{abs_id}"/></w:num>')
    numbering.append(num_el)
    return num_id


NUM_ID = None


def apply_numpr(p, ilvl):
    pPr = p._element.get_or_add_pPr()
    numPr = parse_xml(
        f'<w:numPr {nsdecls("w")}><w:ilvl w:val="{ilvl}"/>'
        f'<w:numId w:val="{NUM_ID}"/></w:numPr>')
    # pPr schema order: pStyle, keepNext, keepLines, ..., numPr, tabs, spacing, ind, jc
    insert_at = 0
    for i, child in enumerate(list(pPr)):
        if child.tag in (qn("w:pStyle"), qn("w:keepNext"), qn("w:keepLines"),
                         qn("w:pageBreakBefore"), qn("w:widowControl")):
            insert_at = i + 1
    pPr.insert(insert_at, numPr)


# --- tables ---------------------------------------------------------------
def _cell_text(cell, text, size=7.5, bold=False):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(0); pf.space_after = Pt(0); pf.line_spacing = 0.92
    pf.first_line_indent = Inches(0); pf.left_indent = Inches(0); pf.right_indent = Inches(0)
    r = p.add_run(text)
    style_run(r, size=size, bold=bold)
    return p


def _shade(cell, fill="E6E6E6"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _cell_borders(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        borders.append(e)
    tcPr.append(borders)
    mar = OxmlElement("w:tcMar")
    for edge, v in (("top", "25"), ("bottom", "25"), ("left", "55"), ("right", "55")):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:w"), v); e.set(qn("w:type"), "dxa"); mar.append(e)
    tcPr.append(mar)


def add_table_caption(doc, roman, title):
    p = add_para(doc, align=WD_ALIGN_PARAGRAPH.CENTER, before=7, after=4,
                 first_line_in=None, keep_next=True)
    p.paragraph_format.first_line_indent = Inches(0)
    add_run(p, f"TABLE {roman}.  ", size=8)
    add_run(p, title.replace("`", ""), size=8, small_caps=True)
    return p


WIDTH_FRACS = {
    "I":   [0.16, 0.14, 0.30, 0.14, 0.26],
    "II":  [0.20, 0.30, 0.18, 0.18, 0.14],
    "III": [0.30, 0.52, 0.18],
    "IV":  [0.28, 0.09, 0.17, 0.12, 0.11, 0.11, 0.12],
    "V":   [0.13, 0.17, 0.16, 0.18, 0.08, 0.10, 0.08, 0.10],
    "VI":  [0.46, 0.28, 0.26],
    "VII": [0.18, 0.16, 0.10, 0.28, 0.14, 0.14],
}


def add_data_table(doc, roman, headers, rows, total_in):
    n = len(headers)
    fracs = WIDTH_FRACS.get(roman) or [1 / n] * n
    if len(fracs) != n:
        fracs = [1 / n] * n
    table = doc.add_table(rows=1, cols=n)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tbl = table._tbl
    tblPr = tbl.tblPr
    # tblW + jc + layout fixed + borders + cellmar (table level)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(total_in * 1440))); tw.set(qn("w:type"), "dxa"); tblPr.append(tw)
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tblPr.append(layout)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4")
        e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000"); borders.append(e)
    tblPr.append(borders)
    # header row
    hdr = table.rows[0]
    trPr = hdr._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.width = Inches(total_in * fracs[i])
        _cell_borders(cell); _shade(cell)
        _cell_text(cell, h, size=7.5, bold=True)
    for r_idx, row in enumerate(rows):
        cells = table.add_row().cells
        is_total = (roman == "III" and r_idx == len(rows) - 1)
        for i, val in enumerate(row):
            cell = cells[i]
            cell.width = Inches(total_in * fracs[i])
            _cell_borders(cell)
            _cell_text(cell, val, size=7.5, bold=is_total)
    # grid widths
    grid = tbl.find(qn("w:tblGrid"))
    if grid is not None:
        for gc, f in zip(grid.findall(qn("w:gridCol")), fracs):
            gc.set(qn("w:w"), str(int(total_in * 1440 * f)))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_figure(doc, image_path_or_bytes, width_in, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format; pf.space_before = Pt(4); pf.space_after = Pt(0)
    pf.first_line_indent = Inches(0); pf.left_indent = Inches(0)
    run = p.add_run()
    if isinstance(image_path_or_bytes, io.BytesIO):
        run.add_picture(image_path_or_bytes, width=Inches(width_in))
    else:
        run.add_picture(str(image_path_or_bytes), width=Inches(width_in))
    cap = add_para(doc, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=3, after=8, first_line_in=None)
    cap.paragraph_format.first_line_indent = Inches(0)
    add_run(cap, caption, size=8)
    return p


# ---------------------------------------------------------------- draft parse
def parse_draft():
    text = DRAFT.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    elements = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        if line.startswith("## "):
            elements.append(("h0", line[3:].strip()))
        elif line.startswith("### "):
            elements.append(("h1", line[4:].strip()))
        elif line.startswith("|"):
            # collect table block (previous caption handled separately)
            rows = []
            while line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                # skip separator row
                if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in cells):
                    cells = [re.sub(r"\*\*(.+?)\*\*", r"\1", c) for c in cells]
                    rows.append(cells)
                if i < len(lines):
                    nxt = lines[i].strip()
                    if nxt.startswith("|"):
                        line = nxt; i += 1; continue
                break
            if rows:
                elements.append(("table", rows))
        elif line.startswith("**Table "):
            elements.append(("tablecap", line))
        elif line.startswith("[Fig."):
            elements.append(("fig", line))
        else:
            # paragraph (join wrapped lines)
            para = line
            while i < len(lines):
                nxt = lines[i].strip()
                if not nxt or nxt.startswith("##") or nxt.startswith("|") or \
                        nxt.startswith("**Table ") or nxt.startswith("[Fig."):
                    break
                para += " " + nxt; i += 1
            elements.append(("p", para.strip()))
    return elements


def clean_cell(s):
    return s.strip()


# ---------------------------------------------------------------- main build
def build():
    global NUM_ID
    fig1 = fig1_class_distribution()
    fig2 = fig2_methodology()
    fig3 = fig3_budget_auc()
    fig4 = fig4_confusion()
    logo = extract_logo()

    doc = Document()
    # Normal style: TNR 10pt explicit (spec 2.1 / 4.8)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10)
    try:
        normal.element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
        normal.element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        normal.element.rPr.rFonts.set(qn("w:cs"), "Times New Roman")
    except Exception:
        pass

    if NUMBERING_MODE == "real":
        NUM_ID = ensure_numbering(doc)

    # ---- Section 1: title page (Letter, 1in, 1 col)
    s1 = doc.sections[0]
    set_section(s1, page="Letter", cols_num=None)

    def title_para(text, size, bold=False, italic=False, before=0, after=0):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format; pf.space_before = Pt(before); pf.space_after = Pt(after)
        pf.first_line_indent = Inches(0)
        add_run(p, text, size=size, bold=bold, italic=italic)
        return p

    title_para(TITLE, 16, bold=True, before=60, after=12)
    title_para("A PROJECT REPORT", 12, before=12, after=24)
    title_para("Submitted by", 14, bold=True, italic=True, before=12, after=18)
    title_para("Team No: Group 8", 14, bold=True, after=6)

    # borderless roll|name table
    t = doc.add_table(rows=0, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    tblPr = t._tbl.tblPr
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), "8000"); tw.set(qn("w:type"), "dxa"); tblPr.append(tw)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "none"); e.set(qn("w:sz"), "0")
        e.set(qn("w:space"), "0"); e.set(qn("w:color"), "FFFFFF"); borders.append(e)
    tblPr.append(borders)
    for roll, name, _email in TEAM:
        cells = t.add_row().cells
        cells[0].width = Inches(3600 / 1440); cells[1].width = Inches(4400 / 1440)
        for c, txt in zip(cells, (roll, name)):
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pp = c.paragraphs[0]; pp.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pp.paragraph_format.space_before = Pt(0); pp.paragraph_format.space_after = Pt(0)
            pp.paragraph_format.first_line_indent = Inches(0)
            add_run(pp, txt, size=12)

    title_para("[Course Code : Course Name]", 16, bold=True, before=24, after=12)
    doc.add_paragraph(); doc.add_paragraph()  # 2 spacer paras per spec
    if logo:
        lp = doc.add_paragraph(); lp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        lp.paragraph_format.space_before = Pt(6); lp.paragraph_format.space_after = Pt(18)
        lp.paragraph_format.first_line_indent = Inches(0)
        lp.add_run().add_picture(str(logo), width=Inches(2.29))
    title_para("AMRITA SCHOOL OF COMPUTING, BENGALURU", 12, before=6, after=12)
    title_para("AMRITA VISHWA VIDYAPEETHAM", 12, before=6, after=12)
    title_para("BENGALURU 560 035", 12, before=6, after=12)
    title_para("December 2026", 12, before=6, after=12)

    # ---- Section 2: repeated title only (A4, 1 col, nextPage)
    new_section(doc, page="A4", cols_num=None, new_page=True)
    tp = doc.add_paragraph(); tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_before = Pt(3); tp.paragraph_format.space_after = Pt(6)
    tp.paragraph_format.first_line_indent = Inches(0)
    add_run(tp, TITLE, size=22)

    # ---- Section 3: authors (A4, 3 cols if enabled)
    if USE_COLUMNS:
        new_section(doc, page="A4", cols_num=3, cols_space=720)
    else:
        new_section(doc, page="A4", cols_num=None)

    def author_block(idx, roll, name, email):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format; pf.space_before = Pt(6); pf.space_after = Pt(2)
        pf.first_line_indent = Inches(0); pf.left_indent = Inches(0)
        lines = [
            (name, False), (roll, False),
            ("Dept. of Computer Science and Engineering", True),
            ("Amrita School of Computing, Amrita Vishwa Vidyapeetham", True),
            ("Bengaluru, India", False), (email, False),
        ]
        for j, (txt, it) in enumerate(lines):
            if j:
                p.add_run().add_break()
            if txt == email and "@bl.students." in txt:
                a, b = txt.split("@bl.students.", 1)
                add_run(p, a + "@bl.students.", size=9, italic=it)
                p.add_run().add_break()
                add_run(p, b, size=9, italic=it)
            else:
                add_run(p, txt, size=9, italic=it)
        return p

    def column_break_para():
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Inches(0)
        r = p.add_run()
        br = OxmlElement("w:br"); br.set(qn("w:type"), "column"); r._element.append(br)
        return p

    for idx, (roll, name, email) in enumerate(TEAM):
        if idx:
            if USE_COLUMNS:
                column_break_para()
            else:
                p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(6)
        author_block(idx, roll, name, email)

    # ---- Section 4: body (A4, 2 cols if enabled)
    if USE_COLUMNS:
        new_section(doc, page="A4", cols_num=2, cols_space=360)
    else:
        new_section(doc, page="A4", cols_num=None)

    wide_active = False

    def set_wide(on):
        nonlocal wide_active
        if not USE_COLUMNS:
            wide_active = on; return
        if on and not wide_active:
            new_section(doc, page="A4", cols_num=None)  # 1-col span
            wide_active = True
        elif not on and wide_active:
            new_section(doc, page="A4", cols_num=2, cols_space=360)
            wide_active = False

    elements = parse_draft()

    # Preprocess: gender-code rewrite for Class Distribution paragraph
    for ei, (kind, val) in enumerate(elements):
        if kind == "p" and val.startswith("10 of 33 used participants"):
            elements[ei] = ("p",
                "10 of 33 used participants (30.3%) are PHQ-8 ≥ 10: 9/29 train, 1/4 dev. "
                "Dev is thus a four-person sanity instrument, not a certifier of small "
                "differences. Gender codes in the split files give 22 participants with "
                "code 1 and 11 with code 0 in the used subset; the male/female mapping of "
                "the codes is inferred and should be verified against corpus documentation "
                "(see note under Table II). Gender is a slice descriptor only, never a "
                "feature [8][11].")
        if kind == "p":
            # renumber confusion fig reference (appearance order: confusion is Fig. 3)
            if "[[18, 5], [6, 4]] (Fig. 4)" in val:
                elements[ei] = ("p", val.replace("[[18, 5], [6, 4]] (Fig. 4)",
                                                  "[[18, 5], [6, 4]] (Fig. 3)"))
            if val.startswith("Table V / Fig. 3:"):
                elements[ei] = ("p", val.replace("Table V / Fig. 3:", "Table V / Fig. 4:", 1))

    h0_counter = 0
    h1_counter = 0
    pending_caption = None  # (roman, title)
    in_references = False
    testing_inserted = False
    fig_order = 0  # appearance counter for captions (sanity)

    def emit_testing_evidence():
        # L1 heading manually lettered after Error Analysis (E -> Testing is F, Limitations G)
        p = doc.add_paragraph()
        para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=6, after=3, first_line_in=None,
                 keep_next=True, keep_together=True)
        p.paragraph_format.first_line_indent = Inches(0)
        if NUMBERING_MODE == "real":
            add_run(p, "Testing Evidence", size=10, italic=True)
            apply_numpr(p, 1)
        else:
            add_run(p, "F.  Testing Evidence", size=10, italic=True)

        paras = [
            "The web UI and JSON API were exercised end-to-end with real DAIC-WOZ "
            "participant clips of known PHQ-8 label (live-server checks, 10 December 2026), "
            "through both the browser and direct sequential API calls. In the browser, "
            "dev participant 335 (PHQ-8 12, 9.5 s clip) rendered 85% (0.853) "
            "\u201clikely depressed\u201d in 158 ms server time, with the sentiment proxy "
            "(valence 0.13, arousal 0.35) shown separately (Fig. 5). The API batch "
            "(Table VII) agreed in direction on the three short speech clips with definite "
            "labels (335: 0.853; dev 302/PHQ 4: 0.00002; train 330/PHQ 12 speech segment: "
            "0.989), returned \u201cuncertain\u201d for train 303/PHQ 0 (0.371), and is "
            "summarised in Table VII. These are plumbing and sanity checks on a handful "
            "of known-label clips, not a held-out accuracy estimate.",
            "Edge cases behaved as designed except where noted. An empty POST body was "
            "rejected with HTTP 400; a supplied transcript changed only the sentiment "
            "proxy (valence \u22120.93, \u201cnegative\u201d for a sad test text) and left "
            "the depression probability bit-identical (0.8528218559023731). Non-WAV bytes "
            "returned a graceful HTTP-200 \u201cno_model\u201d payload with a null "
            "probability rather than a 4xx error \u2014 a minor API-semantics defect. "
            "Health endpoints remained OK after all errors. The full test suite stands "
            "at 251 passed / 1 skipped (controller run; v3 shards 199), with an "
            "independent spot-run of the synthetic parallel end-to-end tests passing "
            "15/15; the full suite was not re-run for this report.",
            "The failures in Table VII define the edges already discussed: a whole-file "
            "upload for dev participant 307 (PHQ-8 4, 20.6 min) returned a confident "
            "wrong label (1.0) with an explicit >60 s unreliability warning (17.1 s); a "
            "0.76 s laughter segment from participant 330 (PHQ-8 12) flipped the "
            "prediction to 0.0002; and a 3 s synthetic tone scored 0.99998 with no "
            "speech-presence gate. Single-clip segment choice can therefore dominate a "
            "participant answer; pooled windows from the same interview remain the "
            "reliable unit.",
        ]
        for txt in paras:
            p = add_para(doc)
            add_inline(p, txt, size=10)

        # Fig. 5 (UI screenshot, cropped result panel)
        # insert before Table VII caption logically? Figure first, then table, both evidence.
        add_figure(doc, ui_crop_bytes(), 3.0 if USE_COLUMNS else 3.3,
                   "Fig. 5. HTML UI result for dev participant 335 clip (PHQ-8 = 12): "
                   "9.5 s clip scored 85% likely depressed (confidence 0.853, PHQ-8 "
                   "regression 18.1, 158 ms). Cropped result panel from "
                   "assets/ui_result_335.png; sentiment bars are a separate proxy. "
                   "Research screening only \u2014 not a diagnosis.")

        # Table VII (wide if columns on)
        set_wide(True)
        add_table_caption(doc, "VII", "API clip batch (live server, sequential; server ms)")
        add_data_table(doc, "VII",
            ["Clip", "Split / true PHQ-8", "Durn.", "Probability / label", "Verdict", "Server ms"],
            [
                ["335_pos", "dev, 12 (pos)", "9.50 s", "0.852822 likely_depressed", "correct", "161.5"],
                ["302_neg", "dev, 4 (neg)", "8.27 s", "0.000023 likely_not_depressed", "correct", "73.3"],
                ["330_speech", "train, 12 (pos)", "4.80 s", "0.989465 likely_depressed", "correct", "26.1"],
                ["330 laughter", "train, 12 (pos)", "0.76 s", "0.000222 likely_not_depressed", "wrong", "34.0"],
                ["303_train_neg", "train, 0 (neg)", "13.46 s", "0.371440 uncertain", "inconclusive", "155.8"],
                ["307 whole file", "dev, 4 (neg)", "1238.8 s", "1.000000 likely_depressed + warning", "wrong", "17140.3"],
                ["9001 synthetic tone", "synthetic (no label)", "3.00 s", "0.999975 likely_depressed", "meaningless", "43.1"],
            ], total_in=7.03 if USE_COLUMNS else 6.8)
        set_wide(False)

    VENUE_ITALICS = [
        "Scientific Reports", "Frontiers in Psychiatry", "Nature Communications",
        "Applied Sciences 16(1):422", "arXiv:2305.12263", "arXiv:2404.14463",
        "arXiv:2010.15120", "arXiv:2406.03510", "arXiv:2607.02904",
        "USC-ICT", "(GitHub)",
    ]

    def emit_reference(p, text):
        m = re.match(r"\[(\d+)\]\s*(.*)", text)
        if not m:
            add_inline(p, text, size=8); return
        add_run(p, f"[{m.group(1)}] ", size=8)
        rest = m.group(2)
        # italicise first matching venue substring
        for v in VENUE_ITALICS:
            if v in rest:
                a, b = rest.split(v, 1)
                add_run(p, a, size=8)
                add_run(p, v, size=8, italic=True)
                add_run(p, b, size=8)
                return
        add_run(p, rest, size=8)

    idx = 0
    while idx < len(elements):
        kind, val = elements[idx]; idx += 1

        if kind == "h0":
            title = val
            if title.startswith("Abstract"):
                # next paragraph is abstract body, handled as p (flag via special)
                p = add_para(doc, before=0, after=8, first_line_in=272 / 1440)
                p.paragraph_format.first_line_indent = Inches(272 / 1440)
                add_run(p, "Abstract", size=9, bold=True, italic=True)
                add_run(p, "\u2014 ", size=9, bold=True)
                # consume next p element
                if idx < len(elements) and elements[idx][0] == "p":
                    add_inline(p, elements[idx][1], size=9, base_bold=True); idx += 1
                continue
            if title.startswith("References"):
                in_references = True
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4,
                         first_line_in=None, keep_next=True, keep_together=True)
                p.paragraph_format.first_line_indent = Inches(0)
                add_run(p, "References", size=10, small_caps=True)
                continue
            # L0 heading
            if not testing_inserted and title == "Conclusion and Future Work":
                pass  # testing inserted earlier at Limitations (see h1 branch)
            h0_counter += 1; h1_counter = 0
            p = doc.add_paragraph()
            para_fmt(p, align=WD_ALIGN_PARAGRAPH.CENTER, before=8, after=4,
                     first_line_in=None, keep_next=True, keep_together=True)
            p.paragraph_format.first_line_indent = Inches(0)
            if NUMBERING_MODE == "real":
                add_run(p, title, size=10, small_caps=True)
                apply_numpr(p, 0)
            else:
                add_run(p, f"{ROMAN[h0_counter-1]}.  {title}", size=10, small_caps=True)
            continue

        if kind == "h1":
            # insert Testing Evidence before Limitations
            if val == "Limitations" and not testing_inserted:
                # Error Analysis was E, so Testing = F in manual mode; in real mode
                # auto-numbering will letter it F automatically. Limitations then G.
                h1_counter += 1
                emit_testing_evidence()
                testing_inserted = True
                # h1_counter now points at Testing; Limitations will be next letter.
            h1_counter += 1
            p = doc.add_paragraph()
            para_fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=6, after=3,
                     first_line_in=None, keep_next=True, keep_together=True)
            p.paragraph_format.first_line_indent = Inches(0)
            if NUMBERING_MODE == "real":
                add_run(p, val, size=10, italic=True)
                apply_numpr(p, 1)
            else:
                add_run(p, f"{LETTERS[h1_counter-1]}.  {val}", size=10, italic=True)
            continue

        if kind == "tablecap":
            m = re.match(r"\*\*Table\s+([IVX]+)\.\*\*\s*(.*)", val)
            if m:
                pending_caption = (m.group(1), m.group(2).strip())
            else:
                pending_caption = ("?", val)
            continue

        if kind == "table":
            rows = val
            headers = [clean_cell(c) for c in rows[0]]
            body = [[clean_cell(c) for c in r] for r in rows[1:]]
            roman, cap_title = pending_caption if pending_caption else ("?", "")
            if roman == "II":
                body = [[c.replace("Female (0)", "Gender code 0")
                           .replace("Male (1)", "Gender code 1") for c in r] for r in body]
            if roman == "VI":
                body = [[c.replace("(ensemble+calibration+curve+gate)",
                                    "(ensemble + calibration + curve + gate)")
                           for c in r] for r in body]
            pending_caption = None
            wide = roman in ("IV", "V")
            if wide:
                set_wide(True)
            add_table_caption(doc, roman, cap_title)
            add_data_table(doc, roman, headers, body,
                           total_in=(7.03 if wide and USE_COLUMNS else
                                     3.3 if USE_COLUMNS else 6.8))
            if wide and roman != "V":  # V stays wide through following Fig. 4
                set_wide(False)
            if roman == "II":
                # gender-code note (spec Table note style, 7pt)
                p = add_para(doc, before=0, after=6, first_line_in=None)
                p.paragraph_format.first_line_indent = Inches(0)
                add_run(p, "Note: gender code 1 / code 0 as coded in the split files; "
                           "the male/female mapping is inferred \u2014 verify against "
                           "corpus documentation.", size=7)
            continue

        if kind == "fig":
            fig_order += 1
            if fig1 is not None and "Class distribution" in val:
                add_figure(doc, fig1, 3.3,
                    "Fig. 1. Class distribution of the used subset \u2014 participants by "
                    "split (train/dev/total), gender code and recomputed PHQ-8 label "
                    "(Table II). Codes are shown as coded; gender is never a model feature.")
            elif "Methodology diagram" in val:
                add_figure(doc, fig2, 2.8,
                    "Fig. 2. Methodology. Participant-only slicing feeds parallel "
                    "119-feature extraction and a reserved frozen-SSL design slot (not "
                    "trained for the reported results); classical heads are calibrated "
                    "and pooled per budget tier before screening output.")
            elif "Confusion matrix" in val:
                add_figure(doc, fig4, 3.3,
                    "Fig. 3. Confusion matrix, participant LR pooled OOF (n = 33, "
                    "10 positive): [[18, 5], [6, 4]] (rows true \u2212/+). Frozen "
                    "threshold; 6/10 positives missed.")
            elif "Budget AUC" in val:
                # keep in the wide span following Table V so the page does not end half-blank
                set_wide(True)
                add_figure(doc, fig3, 3.3,
                    "Fig. 4. Budget AUC chart \u2014 window seed ensemble, train-CV OOF "
                    "(n = 29): AUC mean and participant-bootstrap 95% interval per budget "
                    "(Table V). Dashed line 0.578 is the published official-test anchor "
                    "[2] on a different basis; all intervals overlap.")
                set_wide(False)
            continue

        if kind == "p":
            if in_references:
                p = add_para(doc, before=0, after=2, first_line_in=None, line_spacing=0.9)
                p.paragraph_format.left_indent = Inches(0.25)
                p.paragraph_format.first_line_indent = Inches(-0.25)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                emit_reference(p, val)
                continue
            if val.startswith("**Keywords"):
                p = add_para(doc, before=0, after=6, first_line_in=272 / 1440)
                p.paragraph_format.first_line_indent = Inches(272 / 1440)
                add_run(p, "Keywords", size=9, bold=True, italic=True)
                add_run(p, "\u2014 ", size=9, bold=True)
                rest = re.sub(r"^\*\*Keywords\u2014\*\*\s*", "", val)
                rest = re.sub(r"^\*\*Keywords—\*\*\s*", "", rest)
                add_inline(p, rest, size=9, base_bold=True)
                continue
            p = add_para(doc)
            add_inline(p, val, size=10)
            continue

    out = HERE / "Group8_DAICWOZ_Report.docx"
    doc.save(str(out))
    print(f"saved {out} ({out.stat().st_size} bytes)")
    for f in (fig1, fig2, fig3, fig4, logo):
        if f:
            print(f"  {f} ({Path(f).stat().st_size} bytes)")
    print(f"USE_COLUMNS={USE_COLUMNS} NUMBERING_MODE={NUMBERING_MODE} NUM_ID={NUM_ID}")


if __name__ == "__main__":
    build()
