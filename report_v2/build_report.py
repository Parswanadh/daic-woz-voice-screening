#!/usr/bin/env python3
"""Build the DAIC-WOZ Round-2 report (index.html) from report_data.json.

Usage:
    python build_report.py report_data.json -o index.html
    python build_report.py --demo -o index.html      # placeholder smoke-test data
    python build_report.py --demo --demo-data my.json -o index.html

Stdlib only. Fails loudly (exit 2, message on stderr) on: missing/unreadable
data file, invalid JSON, missing required keys (top-level and nested),
array-length mismatches, a template missing its JSON slot, or any
{{PLACEHOLDER}} left unsubstituted. All substituted values are HTML-escaped;
the embedded chart JSON is escaped for safe inclusion inside <script>.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = HERE / "index.template.html"
PLACEHOLDER_RE = re.compile(r"\{\{[A-Z0-9_]+\}\}")

# Top-level keys the orchestrator must supply in report_data.json.
REQUIRED_TOP = [
    "meta", "hero_numbers", "pipeline_steps", "accuracy", "strategy", "latency",
    "training_eta", "dataset", "recommended", "risks", "agents",
]

# Nested required keys: path -> required subkeys/list items.
REQUIRED_NESTED = {
    "meta": ["title", "subtitle", "date_label", "data_status", "goal",
             "hero_intro", "dataset_url", "disclaimer", "footer_note"],
    "accuracy": ["clip_seconds", "auc_lo", "auc_mid", "auc_hi", "chance_auc",
                 "anchor_auc", "anchor_label", "caption", "footnote",
                 "single_clip_note", "pooled_note", "auc_by_budget", "budget_note"],
    "strategy": ["intro", "items", "footnote"],
    "latency": ["tiers", "total_display", "budget_display", "hardware", "footnote"],
    "training_eta": ["scenarios", "hardware", "intro", "footnote"],
    "dataset": ["bandwidths_mbps", "splits", "access_note", "total_display", "footnote"],
    "recommended": ["headline", "intro", "config_rows", "next_steps", "fallback_note"],
    "risks": ["items"],  # template risk intro is static prose
    "agents": ["intro", "rows"],
}

ITEM_KEYS = {
    "hero_numbers": ["value", "label", "note"],
    "pipeline_steps": ["title", "detail", "tag"],
    "accuracy.auc_by_budget": ["budget", "pooled_seconds_display", "auc_lo", "auc_mid",
                               "auc_hi", "uncertain_band", "basis", "note"],
    "strategy.items": ["title", "detail"],
    "latency.tiers": ["tier", "stage", "latency_ms", "latency_display", "basis", "note"],
    "training_eta.scenarios": ["id", "name", "description", "arithmetic", "total_display", "basis"],
    "dataset.splits": ["name", "participants", "files", "size_display", "eta_by_bandwidth", "note"],
    "recommended.config_rows": ["item", "choice", "why"],
    "risks.items": ["title", "detail", "tag"],
    "agents.rows": ["agent", "domain", "owns"],
}


class BuildError(Exception):
    pass


def esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def get_list(data, dotted: str) -> list:
    cur = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise BuildError(f"missing key: {dotted}")
        cur = cur[part]
    if not isinstance(cur, list):
        raise BuildError(f"expected a list at: {dotted}")
    return cur


def validate(data: dict) -> None:
    if not isinstance(data, dict):
        raise BuildError("report_data.json must be a JSON object at the top level")
    missing = [k for k in REQUIRED_TOP if k not in data]
    problems = []
    if missing:
        problems.append("missing top-level key(s): " + ", ".join(missing))
    for section, keys in REQUIRED_NESTED.items():
        if section not in data:
            continue  # already reported above
        block = data.get(section)
        if not isinstance(block, dict):
            problems.append(f"{section}: expected an object")
            continue
        for k in keys:
            if k not in block:
                problems.append(f"{section}.{k}")
    for dotted, keys in ITEM_KEYS.items():
        if dotted.split(".")[0] not in data:
            continue  # already reported as a missing top-level key
        try:
            items = get_list(data, dotted)
        except BuildError as exc:
            problems.append(str(exc))
            continue
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                problems.append(f"{dotted}[{i}]: expected an object")
                continue
            for k in keys:
                if k not in item:
                    problems.append(f"{dotted}[{i}].{k}")
    # accuracy arrays must line up
    acc = data.get("accuracy") or {}
    lens = {k: len(acc[k]) for k in ("clip_seconds", "auc_lo", "auc_mid", "auc_hi")
            if isinstance(acc.get(k), list)}
    if len(lens) == 4 and len(set(lens.values())) > 1:
        problems.append(f"accuracy array lengths differ: {lens}")
    if lens and any(v == 0 for v in lens.values()):
        problems.append("accuracy arrays must be non-empty")
    for i, row in enumerate(acc.get("auc_by_budget") or []):
        if not isinstance(row, dict):
            continue  # reported above as a type problem
        try:
            lo, mid, hi = float(row["auc_lo"]), float(row["auc_mid"]), float(row["auc_hi"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"accuracy.auc_by_budget[{i}]: auc_lo/auc_mid/auc_hi must be numbers")
            continue
        if not (lo <= mid <= hi):
            problems.append(
                f"accuracy.auc_by_budget[{i}]: require auc_lo <= auc_mid <= auc_hi, "
                f"got {lo}, {mid}, {hi}")
    # dataset ETAs must line up with the bandwidth columns
    ds = data.get("dataset") or {}
    bws = ds.get("bandwidths_mbps") or []
    for i, split in enumerate(ds.get("splits") or []):
        etas = split.get("eta_by_bandwidth") if isinstance(split, dict) else None
        if isinstance(etas, list) and bws and len(etas) != len(bws):
            problems.append(
                f"dataset.splits[{i}].eta_by_bandwidth has {len(etas)} entries "
                f"but bandwidths_mbps has {len(bws)}")
    if problems:
        raise BuildError("report_data.json is missing required key(s):\n  " + "\n  ".join(problems))


def basis_pill(basis) -> str:
    b = esc(basis)
    cls = "basis placeholder" if "PLACEHOLDER" in str(basis).upper() else "basis"
    return f'<span class="{cls}">{b}</span>'


def hero_numbers_html(items) -> str:
    return "\n".join(
        f'<div class="stat"><div class="v num">{esc(i["value"])}</div>'
        f'<div class="l">{esc(i["label"])}</div><div class="n">{esc(i["note"])}</div></div>'
        for i in items)


def pipeline_html(steps) -> str:
    parts = []
    for i, s in enumerate(steps):
        if i:
            parts.append('<span class="parrow" aria-hidden="true">&#8594;</span>')
        parts.append(
            f'<div class="pstep"><div class="k">{i + 1}</div><h3>{esc(s["title"])}</h3>'
            f'<p>{esc(s["detail"])}</p><span class="tag">{esc(s["tag"])}</span></div>')
    return "\n".join(parts)


def fmt_auc(v) -> str:
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return esc(v)


def accuracy_rows_html(acc) -> str:
    rows = []
    for sec, lo, mid, hi in zip(acc["clip_seconds"], acc["auc_lo"], acc["auc_mid"], acc["auc_hi"]):
        rows.append(
            f'<tr><td class="num">{esc(sec)}</td><td class="r num">{fmt_auc(lo)}</td>'
            f'<td class="r num strong">{fmt_auc(mid)}</td><td class="r num">{fmt_auc(hi)}</td></tr>')
    return "\n".join(rows)


def budget_rows_html(rows) -> str:
    out = []
    for r in rows:
        rng = f"{fmt_auc(r['auc_lo'])}–{fmt_auc(r['auc_hi'])}"
        out.append(
            f'<tr><td class="strong">{esc(r["budget"])}</td><td>{esc(r["pooled_seconds_display"])}</td>'
            f'<td class="r num strong">{rng}</td><td class="r num">{fmt_auc(r["auc_mid"])}</td>'
            f'<td class="num">{esc(r["uncertain_band"])}</td><td>{basis_pill(r["basis"])}</td>'
            f'<td>{esc(r["note"])}</td></tr>')
    return "\n".join(out)


def strategy_items_html(items) -> str:
    return "\n".join(
        f'<div class="risk"><h3>{esc(s["title"])}</h3><p>{esc(s["detail"])}</p></div>'
        for s in items)


def latency_rows_html(tiers) -> str:
    rows = []
    for t in tiers:
        rows.append(
            f'<tr><td><span class="strong">{esc(t["tier"])}</span><br>'
            f'<span class="note">{esc(t["stage"])}</span></td>'
            f'<td class="r num strong">{esc(t["latency_display"])}</td>'
            f'<td>{basis_pill(t["basis"])}</td><td>{esc(t["note"])}</td></tr>')
    return "\n".join(rows)


def eta_rows_html(scenarios) -> str:
    rows = []
    for s in scenarios:
        rows.append(
            f'<tr><td><span class="strong">{esc(s["id"])} — {esc(s["name"])}</span></td>'
            f'<td>{esc(s["description"])}</td><td class="num">{esc(s["arithmetic"])}</td>'
            f'<td class="r num strong">{esc(s["total_display"])}</td><td>{basis_pill(s["basis"])}</td></tr>')
    return "\n".join(rows)


def dataset_header_html(bandwidths) -> str:
    cells = "".join(f'<th class="r">ETA @ {esc(bw)} Mbps</th>' for bw in bandwidths)
    return "\n" + cells if cells else cells


def dataset_rows_html(splits) -> str:
    rows = []
    for s in splits:
        eta_cells = "".join(f'<td class="r num">{esc(e)}</td>' for e in s["eta_by_bandwidth"])
        rows.append(
            f'<tr><td class="strong">{esc(s["name"])}</td><td class="r num">{esc(s["participants"])}</td>'
            f'<td class="r num">{esc(s["files"])}</td><td class="r num strong">{esc(s["size_display"])}</td>'
            f'{eta_cells}<td>{esc(s["note"])}</td></tr>')
    return "\n".join(rows)


def config_rows_html(rows) -> str:
    return "\n".join(
        f'<tr><td class="strong">{esc(r["item"])}</td><td>{esc(r["choice"])}</td><td>{esc(r["why"])}</td></tr>'
        for r in rows)


def next_steps_html(steps) -> str:
    return "".join(f"<li>{esc(s)}</li>" for s in steps)


def risks_html(items) -> str:
    return "\n".join(
        f'<div class="risk"><span class="tag">{esc(r["tag"])}</span>'
        f'<h3>{esc(r["title"])}</h3><p>{esc(r["detail"])}</p></div>' for r in items)


def agent_rows_html(rows) -> str:
    return "\n".join(
        f'<tr><td class="strong">{esc(r["agent"])}</td><td>{esc(r["domain"])}</td><td>{esc(r["owns"])}</td></tr>'
        for r in rows)


def safe_json_for_script(data) -> str:
    dumped = json.dumps(data, ensure_ascii=False)
    return (dumped.replace("&", "\\u0026").replace("<", "\\u003c")
            .replace(">", "\\u003e").replace("/", "\\/"))


def render(template: str, data: dict) -> str:
    if "{{REPORT_DATA_JSON}}" not in template:
        raise BuildError("template is missing the {{REPORT_DATA_JSON}} slot")
    meta, acc = data["meta"], data["accuracy"]
    lat, eta, ds = data["latency"], data["training_eta"], data["dataset"]
    rec, agents = data["recommended"], data["agents"]
    scalars = {
        "TITLE": meta["title"], "SUBTITLE": meta["subtitle"],
        "DATE_LABEL": meta["date_label"], "DATA_STATUS": meta["data_status"],
        "GOAL_TEXT": meta["goal"], "HERO_INTRO": meta["hero_intro"],
        "DATASET_URL": meta["dataset_url"], "DISCLAIMER": meta["disclaimer"],
        "FOOTER_NOTE": meta["footer_note"],
        "ACC_CAPTION": acc["caption"], "ACC_FOOTNOTE": acc["footnote"],
        "SINGLE_CLIP_NOTE": acc["single_clip_note"], "POOLED_NOTE": acc["pooled_note"],
        "ANCHOR_LABEL": acc["anchor_label"], "ACC_BUDGET_NOTE": acc["budget_note"],
        "STRATEGY_INTRO": data["strategy"]["intro"],
        "STRATEGY_FOOTNOTE": data["strategy"]["footnote"],
        "LATENCY_TOTAL_DISPLAY": lat["total_display"],
        "LATENCY_BUDGET_DISPLAY": lat["budget_display"],
        "LATENCY_HARDWARE": lat["hardware"], "LATENCY_FOOTNOTE": lat["footnote"],
        "ETA_HARDWARE": eta["hardware"], "ETA_INTRO": eta["intro"],
        "ETA_FOOTNOTE": eta["footnote"],
        "DATASET_ACCESS_NOTE": ds["access_note"],
        "DATASET_TOTAL_DISPLAY": ds["total_display"], "DATASET_FOOTNOTE": ds["footnote"],
        "REC_HEADLINE": rec["headline"], "REC_INTRO": rec["intro"],
        "REC_FALLBACK": rec["fallback_note"], "AGENTS_INTRO": agents["intro"],
    }
    out = template
    for key, value in scalars.items():
        out = out.replace("{{" + key + "}}", esc(value))
    fragments = {
        "HERO_NUMBERS_HTML": hero_numbers_html(data["hero_numbers"]),
        "PIPELINE_HTML": pipeline_html(data["pipeline_steps"]),
        "ACC_TABLE_ROWS_HTML": accuracy_rows_html(acc),
        "AUC_BUDGET_ROWS_HTML": budget_rows_html(acc["auc_by_budget"]),
        "STRATEGY_ITEMS_HTML": strategy_items_html(data["strategy"]["items"]),
        "LATENCY_ROWS_HTML": latency_rows_html(lat["tiers"]),
        "ETA_ROWS_HTML": eta_rows_html(eta["scenarios"]),
        "DATASET_BANDWIDTH_HEADERS_HTML": dataset_header_html(ds["bandwidths_mbps"]),
        "DATASET_ROWS_HTML": dataset_rows_html(ds["splits"]),
        "CONFIG_ROWS_HTML": config_rows_html(rec["config_rows"]),
        "NEXT_STEPS_HTML": next_steps_html(rec["next_steps"]),
        "RISKS_HTML": risks_html(data["risks"]["items"]),
        "AGENTS_ROWS_HTML": agent_rows_html(agents["rows"]),
        "REPORT_DATA_JSON": safe_json_for_script(data),
    }
    for key, value in fragments.items():
        out = out.replace("{{" + key + "}}", value)
    leftover = sorted(set(PLACEHOLDER_RE.findall(out)))
    if leftover:
        raise BuildError("unsubstituted placeholder(s) remain: " + ", ".join(leftover))
    return out


def _eta_hours(size_gb: float, mbps: float) -> str:
    """Demo helper only: decimal GB -> hours at a given Mbps, rounded for display."""
    hours = size_gb * 8_000 / mbps / 3600  # size*8e9 bits / (mbps*1e6) seconds
    return f"~{hours:.1f} h" if hours >= 1 else f"~{hours * 60:.0f} min"


def demo_data() -> dict:
    """Clearly-labelled PLACEHOLDER numbers for smoke-testing only."""
    ph = "PLACEHOLDER ESTIMATE"
    url = "https://dcapswoz.ict.usc.edu/wwwdaicwoz/"
    bandwidths = [25, 100, 400]
    splits = []
    for name, n, files, gb, note in [
        ("Train", 107, 107, 45.2, "PLACEHOLDER size — replace with A1 listing."),
        ("Dev", 35, 35, 14.8, "PLACEHOLDER size — replace with A1 listing."),
        ("Test", 47, 47, 19.9, "PLACEHOLDER size; test CSV carries no labels."),
    ]:
        splits.append({
            "name": name, "participants": n, "files": files,
            "size_display": f"~{gb} GB",  # PLACEHOLDER
            "eta_by_bandwidth": [_eta_hours(gb, b) for b in bandwidths],
            "note": note,
        })
    return {
        "meta": {
            "title": "DAIC-WOZ in 5–10 seconds of voice",
            "subtitle": "A screening plan for participant speech — maximum accuracy per second of audio, minimum latency, honest limits.",
            "date_label": "Demo build — placeholder data",
            "data_status": "PLACEHOLDER DEMO — not measured, not final; A1–A4 results pending integration.",
            "goal": "Predict P(PHQ-8 ≥ 10) from 5–10 seconds of participant voice, as fast as possible, without leakage and without clinical claims.",
            "hero_intro": "PLACEHOLDER DEMO NUMBERS below (labelled as such) exist only so the report shell can be smoke-tested before the real A1–A4 measurements land. Screening proxy only — not a diagnosis.",
            "dataset_url": url,
            "disclaimer": "Research screening only — not medical diagnosis. PHQ-8 ≥ 10 is a questionnaire cut-point, not a clinical judgement. PLACEHOLDER DEMO.",
            "footer_note": "Generated by report_v2/build_report.py from report_data.json. Demo build: every number is a labelled placeholder.",
        },
        "hero_numbers": [
            {"value": "5–10 s", "label": "audio per screen", "note": ph + " — target clip length."},
            {"value": "~0.65 s", "label": "latency budget", "note": ph + " — see latency table."},
            {"value": "AUC 0.578", "label": "honest anchor", "note": "Best official-split GitHub result (verified, Round 1)."},
            {"value": "107/35/47", "label": "train/dev/test", "note": "Official participant-disjoint splits; test has no labels."},
        ],
        "pipeline_steps": [
            {"title": "Access & download", "detail": "USC agreement route; resumable per-participant download, train+dev first.", "tag": "A1 · data"},
            {"title": "Slice participant turns", "detail": "Transcript timestamps, Participant speaker only; drop scrubbed/short/silent turns.", "tag": "no Ellie audio"},
            {"title": "Features & embeddings", "detail": "119 canonical prosody/MFCC functionals + frozen wav2vec2/HuBERT/WavLM windows.", "tag": "5–10 s windows"},
            {"title": "Heads", "detail": "Regularised logistic/SVM on participant-mean features; PHQ regression as secondary.", "tag": "dev-tuned threshold"},
            {"title": "Ensemble & pool", "detail": "Late-fuse calibrated tier probabilities; pool windows per participant.", "tag": "p∈[.35,.65] = uncertain"},
            {"title": "5–10 s inference", "detail": "One clip in, probability + uncertainty band + disclaimer out.", "tag": "target < 1 s"},
        ],
        "accuracy": {
            "clip_seconds": [1, 2, 5, 10, 20, 30, 60],
            "auc_lo": [0.48, 0.50, 0.52, 0.54, 0.57, 0.59, 0.61],
            "auc_mid": [0.51, 0.53, 0.55, 0.57, 0.60, 0.63, 0.66],
            "auc_hi": [0.54, 0.56, 0.58, 0.60, 0.63, 0.67, 0.71],
            "chance_auc": 0.5, "anchor_auc": 0.578,
            "anchor_label": "PLACEHOLDER shape; anchor AUC 0.578 (best official-split GitHub)",
            "caption": "PLACEHOLDER DEMO shape only — replace with A2 short-clip measurements. Band = reported range, line = central estimate.",
            "footnote": "PLACEHOLDER DEMO. Final footnote from A2: protocol, seeds, and confidence intervals per clip length.",
            "single_clip_note": "PLACEHOLDER DEMO text: one 5–10s clip is a weak, noisy screen — expect AUC only modestly above chance.",
            "pooled_note": "PLACEHOLDER DEMO text: pooling many windows per participant is the legitimate participant-level claim and should sit well above the single-clip curve.",
            "auc_by_budget": [
                {"budget": "1 × 5 s", "pooled_seconds_display": "5 s (1 clip, ~10 words)",
                 "auc_lo": 0.50, "auc_mid": 0.55, "auc_hi": 0.60, "uncertain_band": "[0.28, 0.72]",
                 "basis": "PLACEHOLDER DEMO — A2 extrapolation",
                 "note": "PLACEHOLDER DEMO numbers mirror A2 §6 ranges; final values from orchestrator integration."},
                {"budget": "1 × 10 s", "pooled_seconds_display": "10 s (1 clip)",
                 "auc_lo": 0.53, "auc_mid": 0.58, "auc_hi": 0.63, "uncertain_band": "[0.32, 0.68]",
                 "basis": "PLACEHOLDER DEMO — A2 extrapolation", "note": "PLACEHOLDER DEMO — see above."},
                {"budget": "3 × 10 s pooled", "pooled_seconds_display": "30 s (3 clips)",
                 "auc_lo": 0.56, "auc_mid": 0.61, "auc_hi": 0.66, "uncertain_band": "[0.35, 0.65]",
                 "basis": "PLACEHOLDER DEMO — A2 extrapolation", "note": "PLACEHOLDER DEMO — pooling substitutes for clip length."},
                {"budget": "10 × 10 s / full", "pooled_seconds_display": "100 s (10 clips) / full interview",
                 "auc_lo": 0.55, "auc_mid": 0.61, "auc_hi": 0.68, "uncertain_band": "[0.35, 0.65]",
                 "basis": "PLACEHOLDER DEMO — A2 extrapolation, near fetched 0.578 anchor",
                 "note": "PLACEHOLDER DEMO — full-interview fetched anchor (Sepideh test) AUC 0.578."},
            ],
            "budget_note": "PLACEHOLDER DEMO. Final note from A2: participant-level ranges are extrapolations (short_clip_accuracy.md §6), not measurements; full-interview fetched anchor Sepideh test AUC 0.578. Dev n=35 → 95% CI ≈ ±0.20 AUC, so budget differences of 0.02–0.05 are within noise on dev alone.",
        },
        "strategy": {
            "intro": "PLACEHOLDER DEMO — A2 §5 scheme, summarised for the report. Train matched to the inference budget, pool opportunistically, calibrate per tier, and never force a label from one 5 s clip.",
            "items": [
                {"title": "Train on many short windows",
                 "detail": "PLACEHOLDER DEMO: many participant-only 10 s windows (stride 5 s) plus random 5 s subcrops per step; participant-balanced weighting so verbose speakers cannot dominate. Effective N stays 107 participants."},
                {"title": "Frozen mid-layer SSL + classical functionals",
                 "detail": "PLACEHOLDER DEMO: frozen WavLM-8 / HuBERT-10 / wav2vec2-8 frame-mean embeddings plus per-window classical functionals (stable means/spreads only at 5 s); gated text member only with enough recognised words."},
                {"title": "Ensemble ≥5 seeds",
                 "detail": "PLACEHOLDER DEMO: bagged window resamples across ≥5 head seeds, probabilities averaged — the direct counter to the F1=0 collapses seen in fetched DAIC runs."},
                {"title": "Inference: mean-logit pooling",
                 "detail": "PLACEHOLDER DEMO: slice supplied audio into 10 s windows, pool calibrated window scores by mean logit; more audio supplied → better tier, no retraining."},
                {"title": "Calibration per budget tier",
                 "detail": "PLACEHOLDER DEMO: each budget (1×5 s, 1×10 s, 3×10 s, 10×10 s) gets its own calibrator fitted on dev out-of-fold predictions; full-interview calibration would be over-confident on one clip."},
                {"title": "Uncertain bands by tier",
                 "detail": "PLACEHOLDER DEMO defaults: 1×5 s [0.28, 0.72], 1×10 s [0.32, 0.68], pooled [0.35, 0.65]; inside the band the output is 'uncertain', never a forced label."},
            ],
            "footnote": "PLACEHOLDER DEMO. Biggest lever overall is pooled voiced seconds; within a fixed 10 s budget, window-matched training + mid-layer frozen SSL. Full scheme, ablations and evaluation protocol: analysis_v2/short_clip_accuracy.md §5/§7.",
        },
        "latency": {
            "tiers": [
                {"tier": "Slice", "stage": "wav → 5–10s clip", "latency_ms": 12, "latency_display": "~12 ms", "basis": "PLACEHOLDER ESTIMATE", "note": ph},
                {"tier": "Classical features", "stage": "119 functionals", "latency_ms": 180, "latency_display": "~180 ms", "basis": "PLACEHOLDER ESTIMATE", "note": ph + "; librosa backend."},
                {"tier": "SSL embedding", "stage": "frozen wav2vec2/HuBERT", "latency_ms": 420, "latency_display": "~420 ms", "basis": "PLACEHOLDER ESTIMATE", "note": ph + "; GPU — CPU will dominate budget."},
                {"tier": "Heads", "stage": "logistic/SVM", "latency_ms": 25, "latency_display": "~25 ms", "basis": "PLACEHOLDER ESTIMATE", "note": ph},
                {"tier": "Ensemble", "stage": "late fusion + pool", "latency_ms": 10, "latency_display": "~10 ms", "basis": "PLACEHOLDER ESTIMATE", "note": ph},
            ],
            "total_display": "~0.65 s", "budget_display": "1.0 s",
            "hardware": "PLACEHOLDER DEMO hardware — A3 supplies measured machine.",
            "footnote": "PLACEHOLDER DEMO. A3 replaces every row with measured ms (synthetic clips / stub models) plus the arithmetic.",
        },
        "training_eta": {
            "scenarios": [
                {"id": "S0", "name": "Classical only", "description": "119 functionals → logistic/SVM/RF, participant CV.",
                 "arithmetic": "PLACEHOLDER: 107 participants × ~2 s features + CV fits.", "total_display": "~30 min", "basis": "PLACEHOLDER ESTIMATE"},
                {"id": "S1", "name": "Frozen SSL + heads", "description": "Frozen wav2vec2/HuBERT/WavLM embeddings → same heads.",
                 "arithmetic": "PLACEHOLDER: 107 participants × ~16 min audio × RTF.", "total_display": "~4 h", "basis": "PLACEHOLDER ESTIMATE"},
                {"id": "S2", "name": "Partial fine-tune / LoRA", "description": "Unfreeze last blocks or LoRA r=8, ≥3 seeds.",
                 "arithmetic": "PLACEHOLDER: epochs × steps × per-step time × seeds.", "total_display": "~24 h", "basis": "PLACEHOLDER ESTIMATE"},
            ],
            "hardware": "PLACEHOLDER DEMO (RTX 4070 Laptop 8 GB class).",
            "intro": "PLACEHOLDER DEMO scenarios — A4 supplies the real arithmetic.",
            "footnote": "PLACEHOLDER DEMO. Each final total must show clips × per-clip time (or epochs × steps) and MEASURED vs ESTIMATE.",
        },
        "dataset": {
            "bandwidths_mbps": bandwidths,
            "splits": splits,
            "access_note": "PLACEHOLDER DEMO: USC agreement route only (academic email, signed agreement). No circumvention, no redistribution. Download train+dev first; resume with checksums.",
            "total_display": "~80 GB (PLACEHOLDER)",
            "footnote": "PLACEHOLDER DEMO sizes/ETAs — A1 replaces with the fetched listing (size ÷ bandwidth, decimal GB stated).",
        },
        "recommended": {
            "headline": "PLACEHOLDER DEMO recommendation: classical baseline first, frozen-SSL probe second, fine-tune only on evidence.",
            "intro": "PLACEHOLDER DEMO — orchestrator/A4 finalise the one-path answer after A1–A4 land.",
            "config_rows": [
                {"item": "First model", "choice": "Participant-level classical (PLACEHOLDER)", "why": "N=107 speakers cannot support end-to-end deep training."},
                {"item": "Deep tier", "choice": "Frozen SSL embeddings + linear head (PLACEHOLDER)", "why": "Adopt only if it beats classical on dev under identical splits."},
                {"item": "Clip length", "choice": "5–10 s windows, pooled per participant (PLACEHOLDER)", "why": "Single-clip claims stay honest; pooled claim is the usable one."},
            ],
            "next_steps": [
                "PLACEHOLDER DEMO step 1 — confirm USC access and download train+dev subset.",
                "PLACEHOLDER DEMO step 2 — extract participant-only features; freeze splits.",
                "PLACEHOLDER DEMO step 3 — benchmark latency (A3) and short-clip accuracy (A2).",
            ],
            "fallback_note": "PLACEHOLDER DEMO fallback text.",
        },
        "risks": {"items": [
            {"title": "The official test set has no labels", "tag": "Evidence limit",
             "detail": "test_split CSV carries Participant_ID + gender only. Never fabricate test metrics — evaluate on dev or participant-level CV."},
            {"title": "Expect AUC near 0.578, not 96%", "tag": "Evidence limit",
             "detail": "Best official-split GitHub AUC is 0.578 (frozen wav2vec2, n=47 test). ~96% claims come from segment-random leakage or Ellie shortcuts."},
            {"title": "PHQ-8 measures two weeks; a clip is five seconds", "tag": "Construct limit",
             "detail": "PHQ-8 rates symptom frequency over the past 2 weeks; a 5 s clip is ~10 words. Sleep, appetite and concentration cannot be seen in that window — only psychomotor/prosodic correlates. Borderline PHQ 9 vs 10 flips labels — hence the uncertain band."},
            {"title": "Tiny N: dev CI is ±0.20 AUC", "tag": "Statistical limit",
             "detail": "107 train / 35 dev participants (30/12 positives). On dev (n=35) the 95% CI on any AUC is roughly ±0.20, so 5 s-vs-10 s differences (0.02–0.05) are invisible on dev alone. Report spread, counts, repeated draws, and per-gender slices."},
            {"title": "Accuracy plateaus after ~80 s pooled", "tag": "Duration evidence",
             "detail": "Large-cohort evidence (Lin et al. 2026, N=1,816) improves with duration then plateaus after ~80 s. A 5–10 s budget sits on the steep, low part of that curve — pooled voiced seconds are the biggest lever available."},
            {"title": "Chen/Lin high numbers do not transfer", "tag": "Transfer limit",
             "detail": "The 0.88–0.94 AUCs in MDD-vs-healthy cohorts (Chen 2024, Lin 2026) use clinical diagnoses, easier spectra, and long/clinical audio. They inform the shape of the duration curve only — never quote them as DAIC-WOZ expectations for PHQ-8≥10 from 10 s."},
        ]},
        "agents": {
            "intro": "Round-2 swarm ownership (orchestrator integrates A1–A4 outputs into report_data.json).",
            "rows": [
                {"agent": "A1", "domain": "Data source", "owns": "analysis_v2/data_source.md, dataset_sizes.json"},
                {"agent": "A2", "domain": "Short-clip accuracy", "owns": "analysis_v2/short_clip_accuracy.md"},
                {"agent": "A3", "domain": "Latency benchmark", "owns": "analysis_v2/latency_benchmark.md, benchmark_results.json, scripts/bench_inference_v2.py"},
                {"agent": "A4", "domain": "Training ETA", "owns": "analysis_v2/training_eta.md, eta_calculation.json"},
                {"agent": "A5", "domain": "This report shell", "owns": "report_v2/index.template.html, build_report.py, report_data.schema.json"},
                {"agent": "Orchestrator", "domain": "Integration + serving", "owns": "report_v2/report_data.json, localhost serving"},
            ],
        },
    }


def load_data(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BuildError(f"cannot read data file {path}: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise BuildError(f"invalid JSON in {path}: {exc}") from exc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", nargs="?", help="report_data.json (required unless --demo)")
    parser.add_argument("-o", "--output", help="output index.html (default: index.html next to the template)")
    parser.add_argument("--template", default=str(DEFAULT_TEMPLATE), help="template path")
    parser.add_argument("--demo", action="store_true", help="build from labelled PLACEHOLDER demo data")
    parser.add_argument("--demo-data", help="where to write demo JSON (default: report_data.demo.json next to this script)")
    args = parser.parse_args(argv)

    template_path = Path(args.template)
    try:
        template = template_path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot read template {template_path}: {exc}", file=sys.stderr)
        return 2

    if args.demo:
        data = demo_data()
        demo_path = Path(args.demo_data) if args.demo_data else HERE / "report_data.demo.json"
        demo_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"demo: wrote placeholder data to {demo_path}")
        data_path = demo_path
    else:
        if not args.data:
            parser.error("report_data.json is required unless --demo is given")
        data_path = Path(args.data)
        data = load_data(data_path)

    try:
        validate(data)
        rendered = render(template, data)
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    output = Path(args.output) if args.output else template_path.resolve().parent / "index.html"
    output.write_text(rendered, encoding="utf-8")
    print(f"built {output} from {data_path} ({len(rendered)} bytes, no placeholders left)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
