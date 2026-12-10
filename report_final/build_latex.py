#!/usr/bin/env python3
"""Generate Group8_DAICWOZ_Report.tex from content_draft.md.

Markdown -> LaTeX conversion for body paragraphs/tables/headings, with a
hand-templated preamble + title/author pages matching format_spec.md
(Times 10pt, A4, roman/letter heading numbering, TABLE/Fig captions).
Run: python3 build_latex.py  (writes Group8_DAICWOZ_Report.tex next to itself)
Compile: pdflatex -interaction=nonstopmode Group8_DAICWOZ_Report.tex (twice)
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "content_draft.md"
OUT = HERE / "Group8_DAICWOZ_Report.tex"

UNICODE_MAP = [
    ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("×", r"$\times$"), ("≈", r"$\approx$"),
    ("±", r"$\pm$"), ("−", "-"), ("→", r"$\rightarrow$"), ("—", "---"),
    ("–", "--"), ("“", "``"), ("”", "''"), ("‘", "`"), ("’", "'"),
    ("·", r"$\cdot$"),
]

def esc(text: str) -> str:
    # Renumber draft Fig. refs by appearance order (confusion=Fig.3 before budget=Fig.4)
    text = text.replace("(Fig. 4)", "(Fig. @@FIG3@@)").replace("Table V / Fig. 3:", "Table V / Fig. 4:")
    text = text.replace("(Fig. @@FIG3@@)", "(Fig. 3)")
    text = text.replace("\\", "\x00BS\x00")
    for ch, rep in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                    ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                    ("^", r"\textasciicircum{}")]:
        text = text.replace(ch, rep)
    text = text.replace("\x00BS\x00", r"\textbackslash{}")
    for u, rep in UNICODE_MAP:
        text = text.replace(u, rep)
    # markdown code spans -> \texttt{}
    text = re.sub(r"`([^`]+)`", r"\\texttt{\1}", text)
    # bold then italic (non-greedy, no nested across paragraphs expected)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\\emph{\1}", text)
    return text.strip()

FIG_MAP = [
    ("class distribution", "assets/fig1_class_distribution.png", "Fig. 1."),
    ("methodology diagram", "assets/fig2_methodology.png", "Fig. 2."),
    ("confusion matrix", "assets/fig4_confusion_matrix.png", "Fig. 3."),
    ("budget auc chart", "assets/fig3_budget_auc.png", "Fig. 4."),
]

def figure_block(placeholder: str) -> str:
    low = placeholder.lower()
    for key, path, label in FIG_MAP:
        if key in low:
            cap = placeholder.strip().lstrip("[").rstrip("]")
            cap = re.sub(r"^Fig\.\s*\d+\.\s*", "", cap)
            if "Caption:" in cap:
                cap = cap.split("Caption:", 1)[1].strip()
            cap = cap.split(". Data:")[0].strip()
            return (
                "\\begin{figure}[htbp]\n\\centering\n"
                f"\\includegraphics[width=0.92\\textwidth]{{{path}}}\n"
                f"\\caption*{{{label} {esc(cap)}}}\n\\end{{figure}}\n"
            )
    return "% WARNING: unmapped figure placeholder:\n% " + placeholder.replace("\n", " ")[:200] + "\n"

TESTING_BLOCK = r"""
\subsection{Testing Evidence}

The deployed HTML interface was tested end to end through the browser with real participant clips, and the backend was exercised directly for edge cases. Full-suite results at integration were 251 passed and 1 skipped; the Round-3 v3 shards recorded 199 passed. Notable clip outcomes are: participant 335 (dev, PHQ-8 12) at 0.853, likely depressed; participant 302 (dev, PHQ-8 4) at approximately 0.00002, likely not depressed; a 4.8~s speech segment from participant 330 (train, PHQ-8 12, describing difficulty falling asleep) at 0.989, likely depressed; and a 13.5~s segment from participant 303 (train, PHQ-8 0) at 0.371, uncertain. A laughter-dominated segment from participant 330 scored approximately 0.0002 (wrong; see Error Analysis), and the whole-file analysis of participant 307 scored 1.0 (wrong, with an explicit whole-file warning). Supplying a sad transcript changed only the sentiment output (text-lexicon source), leaving the depression probability bit-identical, as designed. Empty bodies return HTTP 400; unloadable audio degrades gracefully to an uncertain \texttt{no\_model} result rather than crashing.

\begin{center}
{\small\textbf{TABLE VII.} End-to-end clip test outcomes (selected).}
\small
\begin{tabular}{llccc}
\toprule
Clip & True PHQ-8 & Prob. & Label & Verdict \\
\midrule
335 dev segment (9.5~s) & 12 & 0.853 & likely\_depressed & correct \\
330 speech segment (4.8~s) & 12 & 0.989 & likely\_depressed & correct \\
302 dev segment (8.3~s) & 4 & 0.00002 & likely\_not\_depressed & correct \\
303 train segment (13.5~s) & 0 & 0.371 & uncertain & inconclusive \\
330 laughter segment (0.8~s) & 12 & 0.0002 & likely\_not\_depressed & wrong \\
307 whole file (20.6~min) & 4 & 1.000 & likely\_depressed & wrong (+warning) \\
\bottomrule
\end{tabular}
\end{center}
"""

PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
% Group 8 project report -- LaTeX source.
% Generated from content_draft.md by build_latex.py; title/author pages and
% preamble hand-templated to match format_spec.md (reference DOCX layout).
% Compile: pdflatex Group8_DAICWOZ_Report.tex (run twice).
% NOTE: reference DOCX title page is US Letter; this source uses A4 throughout
% (geometry below) -- change a4paper to letterpaper in \documentclass and the
% geometry paper option if your institution requires the mixed patchwork.
\usepackage[%
  top=1.76cm, bottom=2.29cm, left=1.57cm, right=1.57cm]{geometry}
\usepackage{mathptmx}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{caption}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage{needspace}
\pagestyle{empty}
\setlength{\parskip}{5pt}
\setlength{\parindent}{0.2in}
\renewcommand{\thesection}{\Roman{section}}
\renewcommand{\thesubsection}{\Alph{subsection}}
\titleformat{\section}{\normalfont\small\scshape\centering}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\normalfont\small\itshape}{\thesubsection.}{0.5em}{}
\titlespacing*{\section}{0pt}{16pt}{8pt}
\titlespacing*{\subsection}{0pt}{12pt}{6pt}
\begin{document}

% ---------------- Title page ----------------
\begin{titlepage}
\begin{center}
\vspace*{1.2cm}
{\fontsize{16}{20}\selectfont\bfseries Depression Screening from Short Voice Clips: Acoustic Features and Participant-Level Machine Learning on DAIC-WOZ}\\[18pt]
{\fontsize{12}{14}\selectfont A PROJECT REPORT}\\[36pt]
{\fontsize{14}{17}\selectfont\bfseries\itshape Submitted by}\\[10pt]
{\fontsize{14}{17}\selectfont\bfseries Team No: Group 8}\\[14pt]
\begin{tabular}{ll}
{\fontsize{12}{14}\selectfont BL.SC.U4CSE24104} & {\fontsize{12}{14}\selectfont B. Sampreeth} \\
{\fontsize{12}{14}\selectfont BL.SC.U4CSE24105} & {\fontsize{12}{14}\selectfont B. Charan} \\
{\fontsize{12}{14}\selectfont BL.SC.U4CSE24111} & {\fontsize{12}{14}\selectfont D. Surya Suhaas} \\
\end{tabular}\\[24pt]
{\fontsize{16}{20}\selectfont\bfseries [Course Code : Course Name]}\\[48pt]
\includegraphics[width=2.29in]{assets/logo_amrita.png}\\[18pt]
{\fontsize{12}{14}\selectfont AMRITA SCHOOL OF COMPUTING, BENGALURU}\\
{\fontsize{12}{14}\selectfont AMRITA VISHWA VIDYAPEETHAM}\\
{\fontsize{12}{14}\selectfont BENGALURU 560 035}\\
{\fontsize{12}{14}\selectfont December 2026}
\end{center}
\end{titlepage}

% ---------------- Repeated title + authors ----------------
\begin{center}
{\fontsize{18}{22}\selectfont Depression Screening from Short Voice Clips: Acoustic Features and Participant-Level Machine Learning on DAIC-WOZ}
\end{center}

{\small
\textbf{B. Sampreeth}\\
BL.SC.U4CSE24104\\
\textit{Dept. of Computer Science and Engineering}\\
\textit{Amrita School of Computing, Amrita Vishwa Vidyapeetham}\\
Bengaluru 560 035\\
bl.sc.u4cse24104@bl.students.amrita.edu

\medskip
\textbf{B. Charan}\\
BL.SC.U4CSE24105\\
\textit{Dept. of Computer Science and Engineering}\\
\textit{Amrita School of Computing, Amrita Vishwa Vidyapeetham}\\
Bengaluru 560 035\\
bl.sc.u4cse24105@bl.students.amrita.edu

\medskip
\textbf{D. Surya Suhaas}\\
BL.SC.U4CSE24111\\
\textit{Dept.\ of Computer Science and Engineering}\\
\textit{Amrita School of Computing, Amrita Vishwa Vidyapeetham}\\
Bengaluru 560 035\\
bl.sc.u4cse24111@bl.students.amrita.edu
}
"""

def flush_table(lines, out):
    """lines: markdown table rows (already collected). Append LaTeX table."""
    if not lines:
        return
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        rows.append(cells)
    header, body = rows[0], rows[2:] if len(rows) > 2 and set(rows[1][0]) <= set("-: ") else rows[1:]
    ncol = len(header)
    spec = "l" + "r" * (ncol - 1)
    out.append("\\begin{center}\n\\small\n\\resizebox{\\textwidth}{!}{%\n")
    out.append("\\begin{tabular}{" + spec + "}\n\\toprule\n")
    out.append(" & ".join(esc(c) for c in header) + " \\\\\n\\midrule\n")
    for r in body:
        r = (r + [""] * ncol)[:ncol]
        out.append(" & ".join(esc(c) for c in r) + " \\\\\n")
    out.append("\\bottomrule\n\\end{tabular}}\n\\end{center}\n")

def main():
    raw = SRC.read_text()
    raw = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    lines = raw.splitlines()
    out = [PREAMBLE]
    i = 0
    in_abstract = False
    abstract_done = False
    table_buf = []
    def flush():
        if table_buf:
            flush_table(table_buf, out)
            table_buf.clear()
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()
        if stripped.startswith("|"):
            table_buf.append(line); i += 1; continue
        flush()
        if re.match(r"^## Abstract", stripped):
            in_abstract = True; i += 1; continue
        if stripped.startswith("## "):
            flush()
            title = stripped[3:].strip()
            in_abstract = False
            if title.lower().startswith("references"):
                out.append("\\section*{References}\n")
            else:
                out.append("\\section{" + esc(title) + "}\n")
            i += 1; continue
        if stripped.startswith("### "):
            title = stripped[4:].strip()
            if title.lower() == "limitations":
                out.append(TESTING_BLOCK)
            out.append("\\subsection{" + esc(title) + "}\n")
            i += 1; continue
        if stripped.startswith("[Fig."):
            out.append("\\needspace{5cm}\n" if False else "")
            out.append(figure_block(stripped) + "\n")
            i += 1; continue
        if stripped.startswith("**Table"):
            # caption line -> centered small caps-ish bold caption above table (emitted when table follows)
            cap = stripped.strip("*").strip()
            cap = re.sub(r"^\*\*(Table [IVXL]+)\.\*\*\s*", r"\\textbf{\1.} ", cap)
            out.append("\\needspace{7cm}\\begin{center}\\small " + esc(cap) + "\\end{center}\\nopagebreak\n")
            i += 1; continue
        if not stripped:
            i += 1; continue
        # regular paragraph
        para = stripped
        # gather wrapped continuation lines
        while i + 1 < len(lines):
            nxt = lines[i+1].strip()
            if (not nxt or nxt.startswith("#") or nxt.startswith("|") or nxt.startswith("[Fig.")
                    or nxt.startswith("**Table") or nxt.startswith("##")):
                break
            para += " " + nxt; i += 1
        if in_abstract and not abstract_done:
            out.append("{\\small\\textbf{\\textit{Abstract---} " + esc(para) + "}}\n")
            abstract_done = True
        elif in_abstract and stripped.startswith("**Keywords"):
            out.append("\n{\\small\\textbf{\\textit{Keywords---} " + esc(para.replace("**Keywords—**", "").replace("**Keywords---**", "")) + "}}\n")
        else:
            out.append(esc(para) + "\n")
        i += 1
    flush()
    # References formatting is plain paragraphs above; end document.
    out.append("\n\\end{document}\n")
    OUT.write_text("\n".join(out))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")

if __name__ == "__main__":
    main()
