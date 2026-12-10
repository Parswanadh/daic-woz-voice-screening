"""Pure UI theme + display helpers for the DAIC-WOZ Streamlit app.

No streamlit import at module top (or anywhere): every helper here is a pure
function of plain dicts/numbers/strings so it is unit-testable headlessly.
The app (``app/streamlit_app.py``) imports these constants/helpers and does
all widget rendering itself.

Palette (CONTRACT3, light green+grey ONLY -- no dark theme):
paper #F3F5F1, surface #FFFFFF, ink #1C2420, muted #5F6B66,
primary green #1E7A46, deep green #14532D, sage #9DB8A6, line #D8DED9.
"""
from __future__ import annotations

import json
import math
from typing import Any, Iterable, Mapping, Optional

# --------------------------------------------------------------------------
# Palette constants (CONTRACT3 locked hexes)
# --------------------------------------------------------------------------
PAPER = "#F3F5F1"
SURFACE = "#FFFFFF"
INK = "#1C2420"
MUTED = "#5F6B66"
PRIMARY_GREEN = "#1E7A46"
DEEP_GREEN = "#14532D"
SAGE = "#9DB8A6"
LINE = "#D8DED9"

# Convenient aliases (same values, shorter names used in CSS/config).
PRIMARY = PRIMARY_GREEN
PRIMARY_COLOR = PRIMARY_GREEN
BACKGROUND = PAPER
BACKGROUND_COLOR = PAPER
SURFACE_COLOR = SURFACE
TEXT_COLOR = INK
MUTED_COLOR = MUTED
DEEP = DEEP_GREEN
LINE_COLOR = LINE

PALETTE: dict[str, str] = {
    "paper": PAPER,
    "surface": SURFACE,
    "ink": INK,
    "muted": MUTED,
    "primary": PRIMARY_GREEN,
    "deep_green": DEEP_GREEN,
    "sage": SAGE,
    "line": LINE,
}

CAP_GB = 10.0
CAP_BYTES = 10_000_000_000  # decimal GB, matching scripts/package_pendrive.py

EMPTY_DISPLAY = "—"
NOT_RUN_LABEL = "not run"

# --------------------------------------------------------------------------
# Uncertain bands by inference budget tier (A2 defaults, CONTRACT3 §3).
# Boundaries are INCLUSIVE: prob == lo or prob == hi is still "uncertain"
# (same convention as src.evaluation.predictor.label_for_prob pooled band).
# --------------------------------------------------------------------------
UNCERTAIN_BANDS: dict[str, tuple[float, float]] = {
    "1x5s": (0.28, 0.72),
    "1x10s": (0.32, 0.68),
    "3x10s": (0.35, 0.65),
    "10x10s": (0.35, 0.65),
    "full": (0.35, 0.65),
    "pooled": (0.35, 0.65),
}
# Short aliases accepted from UI selects / duration inference.
_TIER_ALIASES: dict[str, str] = {
    "1x5": "1x5s",
    "5s": "1x5s",
    "single5": "1x5s",
    "1x10": "1x10s",
    "10s": "1x10s",
    "single10": "1x10s",
    "3x10": "3x10s",
    "10x10": "10x10s",
    "pooled_windows": "pooled",
}
DEFAULT_TIER = "pooled"


def _norm_tier(tier: Any) -> str:
    if tier is None:
        return DEFAULT_TIER
    key = str(tier).strip().lower().replace(" ", "").replace("×", "x").replace("✕", "x")
    key = _TIER_ALIASES.get(key, key)
    return key if key in UNCERTAIN_BANDS else DEFAULT_TIER


def uncertain_band(tier: Any = DEFAULT_TIER) -> tuple[float, float]:
    """(lo, hi) uncertain band for a budget tier; unknown tiers -> pooled."""
    return UNCERTAIN_BANDS[_norm_tier(tier)]


def tier_for_duration(duration_s: Any) -> str:
    """Display tier for a single clip: <=7.5s -> 1x5s, else 1x10s; unknown -> pooled.

    Display-only heuristic for choosing which band to colour the gauge with;
    the predictor's own ``depression_label`` stays authoritative in the app.
    """
    try:
        d = float(duration_s)
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_TIER
    if not math.isfinite(d) or d <= 0:
        return DEFAULT_TIER
    return "1x5s" if d <= 7.5 else "1x10s"


# --------------------------------------------------------------------------
# Probability -> band/label/gauge
# --------------------------------------------------------------------------
def _as_float(value: Any) -> Optional[float]:
    """Finite float(value), else None.

    Catches OverflowError (e.g. float(10**400) from a corrupt/hand-edited
    artifact) as well as TypeError/ValueError, and rejects non-finite
    results (inf/nan, including 'inf'/'nan'/'1e999' strings parsed to inf).
    No caller needs an inf sentinel: prob/AUC/display/byte paths all treat
    non-finite input as missing, which is the sane display fallback.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def clamp_probability(prob: Any, default: Optional[float] = None) -> Optional[float]:
    """Clamp a probability to [0, 1]; None/invalid -> ``default`` (None)."""
    f = _as_float(prob)
    if f is None:
        return default
    return min(1.0, max(0.0, f))


def band_label(prob: Any, tier: Any = DEFAULT_TIER) -> str:
    """likely_depressed / likely_not_depressed / uncertain / unknown.

    Band edges are inclusive-uncertain: prob > hi -> likely_depressed,
    prob < lo -> likely_not_depressed, otherwise (incl. edges) uncertain.
    No probability (None) -> "unknown" (never invent a label).
    """
    p = clamp_probability(prob)
    if p is None:
        return "unknown"
    lo, hi = uncertain_band(tier)
    if p > hi:
        return "likely_depressed"
    if p < lo:
        return "likely_not_depressed"
    return "uncertain"


# Band colour tokens (palette only): state -> hex.
BAND_COLORS: dict[str, str] = {
    "likely_depressed": DEEP_GREEN,
    "likely_not_depressed": SAGE,
    "uncertain": MUTED,
    "unknown": LINE,
}


def _coerce_band(value: Any) -> Optional[tuple[float, float]]:
    """Coerce a [lo, hi] sequence or '[lo, hi]' string to a float pair, else None."""
    vals: list[Any] = []
    if isinstance(value, str):
        text = value.strip().strip("[]()")
        try:
            vals = [float(x) for x in text.split(",") if x.strip()] if text else []
        except (TypeError, ValueError, OverflowError):
            return None  # malformed band string (e.g. 'x-y') -> caller default
    elif isinstance(value, (list, tuple)):
        vals = list(value)
    else:
        return None
    if len(vals) != 2:
        return None
    lo, hi = _as_float(vals[0]), _as_float(vals[1])
    if lo is None or hi is None or not (0.0 <= lo <= hi <= 1.0):
        return None
    return (lo, hi)


def prob_to_band(
    prob: Any, tier: Any = DEFAULT_TIER, *, band: Any = None
) -> dict[str, Any]:
    """Full band mapping for one probability (pure, testable).

    An explicit ``band`` ([lo, hi]) overrides the tier band when valid;
    otherwise the tier's uncertain band is used (edges inclusive-uncertain).
    """
    tier_key = _norm_tier(tier)
    coerced = _coerce_band(band)
    lo, hi = coerced if coerced is not None else uncertain_band(tier_key)
    p = clamp_probability(prob)
    if p is None:
        label = "unknown"
    elif p > hi:
        label = "likely_depressed"
    elif p < lo:
        label = "likely_not_depressed"
    else:
        label = "uncertain"
    return {
        "prob": p,
        "tier": tier_key,
        "band": (lo, hi),
        "band_display": f"[{lo:.2f}, {hi:.2f}]",
        "label": label,
        "label_display": label.replace("_", " "),
        "color": BAND_COLORS[label],
        "is_unknown": p is None,
        "band_source": "band_override" if coerced is not None else "display_tier",
    }


def gauge_for_prob(prob: Any, tier: Any = DEFAULT_TIER, *, band: Any = None) -> dict[str, Any]:
    """Gauge-ready view of a probability: clamped fraction/percent + band colour."""
    band_view = prob_to_band(prob, tier, band=band)
    p = band_view["prob"]
    return {
        **band_view,
        "fraction": 0.0 if p is None else p,
        "percent": 0.0 if p is None else round(p * 100.0, 1),
        "prob_display": format_probability(p),
    }


def gauge_for_result(result: Any, display_tier: Any = None) -> dict[str, Any]:
    """Predictor-authoritative gauge for a CONTRACT result dict.

    Precedence (so the gauge colour never contradicts the model label):
    1. explicit predictor band (``uncertain_band``/``band``) on the result;
    2. explicit predictor tier (``tier``/``budget_tier``/``budget``);
    3. the predictor's own ``depression_label`` -- colour/label follow it
       exactly, with the display-tier band kept only as reference;
    4. display-tier fallback inferred by the caller (clip duration).
    A missing probability always yields the unknown gauge (``—``, LINE).
    """
    data: Mapping[str, Any] = result if isinstance(result, Mapping) else {}
    prob = data.get("depression_prob")
    fallback_tier = display_tier or DEFAULT_TIER
    p = clamp_probability(prob)
    if p is None:
        gauge = gauge_for_prob(None, fallback_tier)
        gauge["band_source"] = "unknown"
        return gauge
    explicit_band = _coerce_band(data.get("uncertain_band") or data.get("band"))
    if explicit_band is not None:
        gauge = gauge_for_prob(p, fallback_tier, band=explicit_band)
        gauge["band_source"] = "predictor_band"
        return gauge
    explicit_tier = data.get("tier") or data.get("budget_tier") or data.get("budget")
    if explicit_tier:
        gauge = gauge_for_prob(p, explicit_tier)
        gauge["band_source"] = "predictor_tier"
        return gauge
    predictor_label = str(data.get("depression_label") or "").strip()
    if predictor_label in ("likely_depressed", "likely_not_depressed", "uncertain"):
        gauge = gauge_for_prob(p, fallback_tier)
        gauge["display_band"] = gauge["band"]
        gauge["display_band_display"] = gauge["band_display"]
        gauge["label"] = predictor_label
        gauge["label_display"] = predictor_label.replace("_", " ")
        gauge["color"] = BAND_COLORS[predictor_label]
        gauge["band_source"] = "predictor_label"
        return gauge
    gauge = gauge_for_prob(p, fallback_tier)
    gauge["band_source"] = "display_tier"
    return gauge


def gauge_caption(gauge: Any) -> str:
    """Honest caption text stating where the gauge band/colour came from.

    Accepts either a :func:`gauge_for_result` dict (``band_source`` key) or
    an app display view (``gauge_band_source`` key). The wording always
    names the ``band_source`` and distinguishes a predictor band/tier from
    the label-derived case, where the printed band is only the display tier.
    """
    data: Mapping[str, Any] = gauge if isinstance(gauge, Mapping) else {}
    source = str(data.get("band_source") or data.get("gauge_band_source") or "display_tier")
    band_display = data.get("band_display") or ""
    display_band_display = data.get("display_band_display") or band_display
    tier = data.get("tier") or "pooled"
    label = str(data.get("label") or data.get("band_label") or "unknown").replace("_", " ")
    if source == "predictor_band":
        return (
            f"Gauge colour/label follow the predictor band {band_display} "
            f"(band_source=predictor_band); inside the band the honest answer is 'uncertain'."
        )
    if source == "predictor_tier":
        return (
            f"Gauge colour/label follow the predictor tier '{tier}' band {band_display} "
            f"(band_source=predictor_tier); inside the band the honest answer is 'uncertain'."
        )
    if source == "predictor_label":
        return (
            f"Colour follows predictor label ('{label}'); band shown is display tier "
            f"{display_band_display} (band_source=predictor_label) — the result carries "
            "no predictor band/tier, so no predictor band is printed."
        )
    if source == "unknown":
        return "No probability — no gauge band or colour is shown (band_source=unknown)."
    return (
        f"Gauge band ({tier}) {band_display} is a display-tier fallback "
        f"(band_source=display_tier); inside the band the honest answer is 'uncertain'."
    )


def format_probability(prob: Any) -> str:
    """'42.0%' for a real probability, '—' when there is none (never invented)."""
    p = clamp_probability(prob)
    return EMPTY_DISPLAY if p is None else f"{p:.1%}"


# --------------------------------------------------------------------------
# Sentiment formatting (separate signal -- depression != sentiment)
# --------------------------------------------------------------------------
def format_sentiment_label(label: Any) -> str:
    """'positive_high_arousal' -> 'Positive · high arousal'; None -> '—'."""
    if label is None or str(label).strip() == "":
        return EMPTY_DISPLAY
    text = str(label).strip()
    if text.lower() == "unknown":
        return "Unknown"
    parts = [p.strip() for p in text.replace("-", "_").split("_") if p.strip()]
    display = " · ".join(p.capitalize() for p in parts)
    return display or EMPTY_DISPLAY


def format_sentiment(sentiment: Any, *, unknown: bool = False) -> dict[str, Any]:
    """Display-ready sentiment values; honest '—' when unknown/missing.

    ``unknown=True`` (e.g. the predictor's no-model tier, where an all-zero
    sentiment would read as a fake neutral measurement) forces '—' displays.
    """
    data: Mapping[str, Any] = sentiment if isinstance(sentiment, Mapping) else {}
    raw_label = data.get("label", "unknown")
    is_unknown = bool(unknown) or str(raw_label).lower() == "unknown"
    valence = _as_float(data.get("valence"))
    arousal = _as_float(data.get("arousal"))
    if is_unknown:
        return {
            "label": str(raw_label),
            "label_display": EMPTY_DISPLAY if unknown else format_sentiment_label(raw_label),
            "valence": valence,
            "arousal": arousal,
            "valence_display": EMPTY_DISPLAY,
            "arousal_display": EMPTY_DISPLAY,
            "summary": EMPTY_DISPLAY,
            "is_unknown": True,
        }
    if valence is not None:
        valence = min(1.0, max(-1.0, valence))
    if arousal is not None:
        arousal = min(1.0, max(0.0, arousal))
    valence_display = EMPTY_DISPLAY if valence is None else f"{valence:+.2f}"
    arousal_display = EMPTY_DISPLAY if arousal is None else f"{arousal:.2f}"
    label_display = format_sentiment_label(raw_label)
    return {
        "label": str(raw_label),
        "label_display": label_display,
        "valence": valence,
        "arousal": arousal,
        "valence_display": valence_display,
        "arousal_display": arousal_display,
        "summary": f"{label_display} (valence {valence_display}, arousal {arousal_display})",
        "is_unknown": False,
    }


# --------------------------------------------------------------------------
# 10 GB extraction-cap gauge
# --------------------------------------------------------------------------
def cap_gauge_percent(
    extracted_gb: Any = None,
    *,
    extracted_bytes: Any = None,
    cap_gb: float = CAP_GB,
) -> float:
    """Percent of the 10 GB cap used, clamped to [0, 100].

    Pass either ``extracted_gb`` or ``extracted_bytes`` (decimal GB, 1e9 B).
    Missing/negative input -> 0.0 (callers show '—' for the missing case);
    over-cap input clamps to 100.0.
    """
    gb = _as_float(extracted_gb)
    if gb is None:
        b = _as_float(extracted_bytes)
        gb = None if b is None else b / 1e9
    cap = _as_float(cap_gb)  # finite-or-None: inf/overflow cap -> 0.0 below
    if gb is None or cap is None or cap <= 0:
        return 0.0
    # gb/cap are both finite floats: float division overflow yields inf,
    # which min() clamps to 100.0 (int/int would raise -- not used here).
    return min(100.0, max(0.0, gb / cap * 100.0))


def cap_gauge(
    extracted_gb: Any = None,
    *,
    extracted_bytes: Any = None,
    cap_gb: float = CAP_GB,
) -> dict[str, Any]:
    """Gauge-ready cap view: percent/fraction/display + over-cap flag."""
    gb = _as_float(extracted_gb)
    if gb is None:
        b = _as_float(extracted_bytes)
        gb = None if b is None else b / 1e9
    cap = _as_float(cap_gb)
    if cap is None or cap <= 0:
        cap = CAP_GB  # display default; gb is finite-or-None via _as_float
    percent = cap_gauge_percent(gb, cap_gb=cap)
    return {
        "extracted_gb": gb,
        "cap_gb": cap,
        "percent": percent,
        "fraction": percent / 100.0,
        "over_cap": bool(gb is not None and gb > cap),
        "display": EMPTY_DISPLAY if gb is None else f"{gb:.2f} / {cap:.0f} GB ({percent:.1f}%)",
    }


# --------------------------------------------------------------------------
# Manifest / checkpoint record summaries (plain dicts in, counts out)
# --------------------------------------------------------------------------
_DONE_VALUES = {"done", "ok", "completed", "complete", "success"}
_FAILED_VALUES = {"error", "failed", "failure"}
_REFUSED_VALUES = {"refused", "refused_cap", "refused-cap"}


def parse_jsonl_text(text: Any) -> list[dict[str, Any]]:
    """Parse JSONL text -> list of dicts, skipping blank/malformed lines."""
    if not text:
        return []
    out: list[dict[str, Any]] = []
    for line in str(text).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(rec, Mapping):
            out.append(dict(rec))
    return out


def summarize_checkpoint_records(records: Optional[Iterable[Mapping[str, Any]]]) -> dict[str, Any]:
    """Count training-checkpoint records by status (done/error/other)."""
    rows = [dict(r) for r in (records or []) if isinstance(r, Mapping)]
    counts = {"total": len(rows), "done": 0, "error": 0, "other": 0}
    kinds: list[str] = []
    for r in rows:
        status = str(r.get("status") or "").strip().lower()
        if status in _DONE_VALUES:
            counts["done"] += 1
        elif status in _FAILED_VALUES:
            counts["error"] += 1
        else:
            counts["other"] += 1
        kind = is_dataset_kind(r)
        if kind and kind != "SYNTHETIC" and kind not in kinds:
            kinds.append(kind)
    synthetic = any(is_synthetic_dataset(r) for r in rows)
    return {
        **counts,
        "synthetic": synthetic,
        "dataset_kind": "SYNTHETIC" if synthetic else (kinds[0] if kinds else ""),
        "display": EMPTY_DISPLAY if not rows else (
            f"{counts['done']} done · {counts['error']} error · {counts['total']} records"
        ),
    }


def _record_extracted_bytes(rec: Mapping[str, Any]) -> int:
    total = _as_float(rec.get("total_extracted_bytes"))
    if total is not None:
        return int(total)
    extracted = rec.get("extracted")
    if isinstance(extracted, list):
        s = 0
        for e in extracted:
            if isinstance(e, Mapping):
                b = _as_float(e.get("bytes"))
                if b is not None:
                    s += int(b)
        return s
    b = _as_float(rec.get("extracted_bytes"))
    return int(b) if b is not None else 0


def summarize_manifest_records(records: Optional[Iterable[Mapping[str, Any]]]) -> dict[str, Any]:
    """Summarise extraction-manifest records (parallel_extract schema).

    The manifest is append-only: a participant may appear several times
    (error -> retry -> done). Counts therefore dedupe by ``participant_id``,
    keeping each participant's LATEST record; records without a participant
    id are counted as-is. Only str/int participant ids (bool excluded,
    cast to str so 300 and "300" dedupe together) are valid dedupe keys;
    missing/invalid/unhashable ids (list/dict/…) are counted as-is and
    never hashed. ``total`` is the deduped participant count and
    ``raw_total`` the raw line count. Extracted bytes prefer the running
    ``cumulative_extracted_bytes`` maximum over ALL records (unaffected by
    dedupe), else the sum of per-record totals for latest-done records.
    """
    rows = [dict(r) for r in (records or []) if isinstance(r, Mapping)]
    latest_by_pid: dict[str, dict[str, Any]] = {}
    without_pid: list[dict[str, Any]] = []
    for r in rows:
        pid = r.get("participant_id")
        if isinstance(pid, bool) or not isinstance(pid, (str, int)) or str(pid).strip() == "":
            without_pid.append(r)  # missing/invalid/unhashable pid: counted as-is
        else:
            latest_by_pid[str(pid)] = r  # later record supersedes earlier ones
    counted = list(latest_by_pid.values()) + without_pid
    counts = {
        "total": len(counted),
        "raw_total": len(rows),
        "done": 0,
        "error": 0,
        "refused": 0,
        "skipped_done": 0,
        "other": 0,
    }
    for r in counted:
        status = str(r.get("status") or "").strip().lower()
        if status == "done":
            counts["done"] += 1
        elif status == "error":
            counts["error"] += 1
        elif status in _REFUSED_VALUES:
            counts["refused"] += 1
        elif status == "skipped_done":
            counts["skipped_done"] += 1
        else:
            counts["other"] += 1
    # Byte fields are finite-filtered via _as_float (inf/nan/'inf'/huge-int
    # overflow values become None and are skipped); present-but-unusable
    # fields are counted in ignored_byte_fields instead of raising in
    # int()/max() below. All int() conversions then act on finite floats.
    ignored_byte_fields = 0
    for r in rows:
        for key in ("cumulative_extracted_bytes", "total_extracted_bytes"):
            if r.get(key) is not None and _as_float(r.get(key)) is None:
                ignored_byte_fields += 1
    cumulative_vals = [_as_float(r.get("cumulative_extracted_bytes")) for r in rows]
    cumulative_vals = [v for v in cumulative_vals if v is not None]
    if cumulative_vals:
        extracted_bytes = int(max(cumulative_vals))
    else:
        extracted_bytes = sum(
            _record_extracted_bytes(r)
            for r in counted
            if str(r.get("status") or "").strip().lower() in {"done", "skipped_done"}
        )
    if not counts["total"]:
        extracted_gb = None
    else:
        try:
            extracted_gb = extracted_bytes / 1e9
        except OverflowError:  # int too large for float (crafted huge sums)
            extracted_gb = math.inf if extracted_bytes > 0 else 0.0
            if not math.isfinite(extracted_gb):
                # Keep the returned GB finite; the cap percent clamps to 100.
                extracted_gb = 1.7976931348623157e308
    gauge = cap_gauge(extracted_gb)
    return {
        **counts,
        "ignored_byte_fields": ignored_byte_fields,
        "extracted_bytes": extracted_bytes,
        "extracted_gb": extracted_gb,
        "cap_percent": gauge["percent"],
        "cap_display": EMPTY_DISPLAY if extracted_gb is None else gauge["display"],
        "has_records": bool(rows),
    }


def summarize_package_manifest(manifest: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarise a PACKAGE_MANIFEST.json dict (package_pendrive schema)."""
    if not isinstance(manifest, Mapping) or not manifest:
        return {
            "present": False,
            "file_count": 0,
            "payload_bytes": None,
            "total_bytes": None,
            "cap_bytes": None,
            "cap_percent": 0.0,
            "verified": None,
            "display": EMPTY_DISPLAY,
        }
    files = manifest.get("files")
    file_count = len(files) if isinstance(files, list) else int(_as_float(manifest.get("file_count")) or 0)
    payload = _as_float(manifest.get("payload_bytes"))
    total = _as_float(manifest.get("total_bytes"))
    if total is None:
        total = payload
    cap_b = _as_float(manifest.get("cap_bytes")) or float(CAP_BYTES)
    verified = manifest.get("verified")
    if total is None:
        display = f"{file_count} files in package manifest"
        percent = 0.0
    else:
        percent = min(100.0, max(0.0, float(total) / cap_b * 100.0)) if cap_b else 0.0
        display = f"{file_count} files · {float(total) / 1e9:.2f} GB of {cap_b / 1e9:.0f} GB cap ({percent:.1f}%)"
    return {
        "present": True,
        "file_count": file_count,
        "payload_bytes": None if payload is None else int(payload),
        "total_bytes": None if total is None else int(total),
        "cap_bytes": int(cap_b),
        "cap_percent": percent,
        "verified": None if verified is None else bool(verified),
        "display": display,
    }


# --------------------------------------------------------------------------
# Dataset-kind / synthetic badges, gate + metrics summaries, stage status
# --------------------------------------------------------------------------
def is_dataset_kind(data: Any) -> str:
    """Raw dataset-kind string from a metrics/manifest dict ('' if absent)."""
    if not isinstance(data, Mapping):
        return ""
    for key in ("dataset_kind", "datasetKind", "mode"):
        v = data.get(key)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def is_synthetic_dataset(data: Any) -> bool:
    """True when a dict declares SYNTHETIC data (kind, flag, or mode)."""
    if not isinstance(data, Mapping):
        return False
    if data.get("synthetic") is True:
        return True
    kind = is_dataset_kind(data).upper()
    return kind.startswith("SYNTHETIC") or kind == "SYNTHETIC ONLY"


def dataset_kind_label(data: Any) -> str:
    """'SYNTHETIC' badge text, otherwise the declared kind ('' if none)."""
    if is_synthetic_dataset(data):
        return "SYNTHETIC"
    return is_dataset_kind(data)


def any_synthetic_dataset(*artifacts: Any) -> bool:
    """True if ANY artifact dict declares synthetic data.

    Centralised badge logic for the Training page: pass every artifact dict
    that was found (metrics, gate_decision, budget_curve, checkpoint
    summary, …) -- a gate-only run (gate_decision.json with
    ``synthetic: true`` / ``dataset_kind: SYNTHETIC`` and no metrics file)
    is therefore still badged SYNTHETIC. Nested ``gate``/``budget_curve``
    dicts inside a metrics file are checked too. None/non-dict artifacts
    are ignored.
    """
    for data in artifacts:
        if not isinstance(data, Mapping):
            continue
        if is_synthetic_dataset(data):
            return True
        for nested_key in ("gate", "budget_curve"):
            nested = data.get(nested_key)
            if isinstance(nested, Mapping) and is_synthetic_dataset(nested):
                return True
    return False


def format_gate_decision(gate: Optional[Mapping[str, Any]]) -> str:
    """Honest gate text: missing file -> 'not run …', else the decision value."""
    if not isinstance(gate, Mapping) or not gate:
        return f"{NOT_RUN_LABEL} — no gate_decision.json found"
    decision = gate.get("decision")
    if decision is None or str(decision).strip() == "":
        return "gate file present, no decision recorded"
    return f"decision: {decision}"


def _first_number(data: Mapping[str, Any], paths: Iterable[Iterable[str]]) -> Optional[float]:
    for path in paths:
        cur: Any = data
        ok = True
        for key in path:
            if isinstance(cur, Mapping) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok:
            v = _as_float(cur)
            if v is not None:
                return v
    return None


def _budget_curve_auc(data: Mapping[str, Any]) -> Optional[float]:
    """AUC from a budget-curve dict (standalone or nested under metrics).

    Prefers the ``full`` budget row's ``roc_auc_mean``, else the last row,
    else the first row, so a budget_curve.json alone still yields a headline.
    """
    cur: Any = data
    if isinstance(cur, Mapping) and isinstance(cur.get("budget_curve"), Mapping):
        cur = cur["budget_curve"]
    if not isinstance(cur, Mapping):
        return None
    rows = cur.get("rows")
    if not isinstance(rows, list) or not rows:
        return None
    dict_rows = [r for r in rows if isinstance(r, Mapping)]
    for row in dict_rows:
        if str(row.get("budget") or "").strip().lower() == "full":
            v = _as_float(row.get("roc_auc_mean"))
            if v is not None:
                return v
    for row in (dict_rows[-1:] + dict_rows[:1]):
        v = _as_float(row.get("roc_auc_mean"))
        if v is not None:
            return v
    return None


def headline_auc(metrics: Optional[Mapping[str, Any]]) -> tuple[Optional[float], str]:
    """Headline AUC + provenance tag: (value, 'classical'|'budget_curve'|'generic'|'deep'|'').

    Fallback order (first numeric hit wins, documented):
    1. classical (W1-C): ``classical_dev_auc_full_oof``,
       ``gate.classical_dev_auc``, bare ``classical_dev_auc``, then classical
       CV aggregates ``cv.mean_classification.roc_auc.mean`` /
       ``oof_classification.roc_auc``;
    2. budget-curve ``full`` row ``roc_auc_mean`` (classical basis — wins
       over any deep fallback below);
    3. generic top-level ``roc_auc``/``auc`` / ``metrics.{auc,roc_auc}``;
    4. deep: ``deep_dev_auc`` / ``gate.deep_dev_auc`` (provenance 'deep',
       rendered labelled by :func:`format_metrics_summary`).
    """
    if not isinstance(metrics, Mapping) or not metrics:
        return (None, "")
    classical = _first_number(
        metrics,
        [
            ("classical_dev_auc_full_oof",),
            ("gate", "classical_dev_auc"),
            ("classical_dev_auc",),
            ("cv", "mean_classification", "roc_auc", "mean"),
            ("oof_classification", "roc_auc"),
        ],
    )
    if classical is not None:
        return (classical, "classical")
    budget = _budget_curve_auc(metrics)
    if budget is not None:
        return (budget, "budget_curve")
    generic = _first_number(
        metrics,
        [("roc_auc",), ("auc",), ("metrics", "auc"), ("metrics", "roc_auc")],
    )
    if generic is not None:
        return (generic, "generic")
    deep = _first_number(metrics, [("deep_dev_auc",), ("gate", "deep_dev_auc")])
    if deep is not None:
        return (deep, "deep")
    return (None, "")


def format_metrics_summary(metrics: Optional[Mapping[str, Any]]) -> str:
    """Short honest metrics line; missing dict -> '— not run (…)'.

    The headline AUC carries its provenance (see :func:`headline_auc`):
    classical/budget-curve/generic AUCs print as ``AUC …`` as-is, while a
    deep-head AUC prints explicitly as ``deep AUC …`` so a deep number is
    never silently presented as the classical headline.
    """
    if not isinstance(metrics, Mapping) or not metrics:
        return f"{EMPTY_DISPLAY} {NOT_RUN_LABEL} (no metrics file found)"
    parts: list[str] = []
    badge = dataset_kind_label(metrics)
    if badge:
        parts.append(badge)
    auc, provenance = headline_auc(metrics)
    if auc is not None:
        parts.append(f"deep AUC {auc:.3f}" if provenance == "deep" else f"AUC {auc:.3f}")
    acc = _first_number(
        metrics,
        [
            ("accuracy",),
            ("metrics", "accuracy"),
            ("cv", "mean_classification", "accuracy", "mean"),
            ("oof_classification", "accuracy"),
        ],
    )
    if acc is not None and auc is None:
        parts.append(f"accuracy {acc:.3f}")
    return " · ".join(parts) if parts else "metrics present (no headline AUC/accuracy recorded)"


TRAINING_STAGES: tuple[str, ...] = (
    "access",
    "download",
    "windows",
    "features",
    "embeddings",
    "heads",
    "gate",
    "serving",
    "pendrive",
)
TRAINING_STAGE_LABELS: dict[str, str] = {
    "access": "Access",
    "download": "Download / extraction",
    "windows": "Windows",
    "features": "Features",
    "embeddings": "Embeddings",
    "heads": "Heads (training)",
    "gate": "Gate (deep adoption)",
    "serving": "Serving",
    "pendrive": "Pendrive package",
}


def format_stage_status(
    stage: str,
    *,
    present: Optional[bool] = None,
    detail: Optional[str] = None,
    count: Any = None,
    decision: Any = None,
    dataset_kind: Any = None,
    synthetic: Any = None,
    data: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """One stage's status row; missing evidence -> honest 'not run'.

    Evidence can be passed explicitly (present/detail/…) or as a raw
    metrics/checkpoint dict via ``data`` -- dataset kind/synthetic/decision
    are then read from it.
    """
    if isinstance(data, Mapping):
        if dataset_kind is None:
            dataset_kind = is_dataset_kind(data) or None
        if synthetic is None and is_synthetic_dataset(data):
            synthetic = True
        if decision is None:
            decision = data.get("decision")
            if decision is None and "status" not in data and present is None:
                present = bool(data)
        if present is None and data:
            present = True
    is_present = bool(present)
    status = "done" if is_present else NOT_RUN_LABEL
    is_synth = bool(synthetic) or (str(dataset_kind or "").upper().startswith("SYNTHETIC"))
    badge = "SYNTHETIC" if is_synth else (str(dataset_kind).strip() if dataset_kind else "")
    bits: list[str] = []
    if detail:
        bits.append(str(detail))
    if count is not None and str(count) != "":
        bits.append(f"count: {count}")
    if decision is not None and str(decision).strip() != "":
        bits.append(f"decision: {decision}")
    if badge:
        bits.append(f"[{badge}]")
    stage_label = TRAINING_STAGE_LABELS.get(str(stage), str(stage).replace("_", " ").title())
    display = f"{stage_label} — {status}" + (f" · {' · '.join(bits)}" if bits else "")
    return {
        "stage": str(stage),
        "stage_label": stage_label,
        "status": status,
        "present": is_present,
        "detail": detail or "",
        "count": count,
        "decision": decision,
        "synthetic": is_synth,
        "badge": badge,
        "display": display,
        "label": display,
    }


def train_stage_statuses(evidence: Optional[Mapping[str, Any]] = None) -> list[dict[str, Any]]:
    """Ordered stage rows for TRAINING_STAGES; absent stages -> 'not run'.

    ``evidence`` maps stage id -> kwargs dict for :func:`format_stage_status`
    (or a raw dict, passed as ``data``).
    """
    ev = evidence or {}
    rows: list[dict[str, Any]] = []
    for stage in TRAINING_STAGES:
        item = ev.get(stage) if isinstance(ev, Mapping) else None
        if item is None:
            rows.append(format_stage_status(stage))
        elif isinstance(item, Mapping) and "present" not in item and "detail" not in item and "count" not in item:
            rows.append(format_stage_status(stage, data=item))
        elif isinstance(item, Mapping):
            rows.append(format_stage_status(stage, **{k: item[k] for k in item if k != "data"}, data=item.get("data")))
        else:
            rows.append(format_stage_status(stage))
    return rows


# --------------------------------------------------------------------------
# Pages + framework summary (static, concise -- full detail in HTML report)
# --------------------------------------------------------------------------
PAGES: tuple[str, ...] = ("Predict", "Training", "Data & Extraction", "Frameworks")

FRAMEWORK_ROWS: tuple[dict[str, str], ...] = (
    {"Stage": "Access", "Chosen stack": "USC restricted agreement; official splits 107/35/47, test unlabelled + locked", "Note": "See HTML report"},
    {"Stage": "Download / extraction", "Chosen stack": "Bounded pool, range-fetch whitelist (_AUDIO.wav + _TRANSCRIPT.csv), CRC32/SHA256, ≤10 GB cap", "Note": "Append-only extraction_manifest.jsonl"},
    {"Stage": "Windows", "Chosen stack": "Participant-sharded windows: 10 s stride 5 s + random 5 s subcrops", "Note": "No segment-random splits"},
    {"Stage": "Features", "Chosen stack": "Pinned NumPy-fallback backend, 119 canonical FEATURE_NAMES (no librosa drift)", "Note": "One backend per extract→train→serve chain"},
    {"Stage": "Embeddings", "Chosen stack": "Frozen SSL probe (wav2vec2 / HuBERT / WavLM blocks), single GPU fp16; fine-tune only if probe beats classical on dev", "Note": "Gated, single-process"},
    {"Stage": "Heads", "Chosen stack": "sklearn participant-level CV (logistic/SVM/RF), ≥5 seeds, PHQ≥10 recomputed", "Note": "No Ellie, no gender feature"},
    {"Stage": "Calibration & pooling", "Chosen stack": "Per-budget Platt/isotonic on dev-OOF; mean-logit pooling; bands 1×5s [0.28, 0.72], 1×10s [0.32, 0.68], pooled [0.35, 0.65]", "Note": "Threshold from train-CV/dev-OOF, never test"},
    {"Stage": "Serving", "Chosen stack": "src.evaluation.predictor.predict_audio resolver: deep → classical → bundles → honest no-model", "Note": "No probability invented without a model"},
    {"Stage": "Packaging", "Chosen stack": "Pendrive package ≤10 GB (features/embeddings/models/manifests) + SHA256 verify", "Note": "PACKAGE_MANIFEST.json"},
)


# --------------------------------------------------------------------------
# Streamlit CSS (injected by the app as a string; built from constants)
# --------------------------------------------------------------------------
def streamlit_css() -> str:
    """Light green/grey card CSS for Streamlit, from the palette constants."""
    return f"""
<style>
.stApp {{ background-color: {PAPER}; color: {INK}; }}
[data-testid="stSidebar"] {{ background-color: {SURFACE}; border-right: 1px solid {LINE}; }}
h1, h2, h3, h4 {{ color: {DEEP_GREEN}; }}
[data-testid="stMetric"] {{
    background-color: {SURFACE};
    border: 1px solid {LINE};
    border-top: 4px solid {SAGE};
    border-radius: 10px;
    padding: 0.6rem 0.8rem;
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; }}
[data-testid="stMetricValue"] p {{ color: {INK}; }}
.stButton > button {{
    background-color: {PRIMARY_GREEN}; color: {SURFACE};
    border: 1px solid {DEEP_GREEN}; border-radius: 8px;
}}
.stButton > button:hover {{ background-color: {DEEP_GREEN}; color: {SURFACE}; }}
[data-testid="stProgress"] > div > div {{ background-color: {PRIMARY_GREEN}; }}
[data-testid="stDataFrame"], [data-testid="stTable"] {{
    background-color: {SURFACE}; border: 1px solid {LINE}; border-radius: 8px;
}}
hr {{ border-color: {LINE}; }}
.daic-gauge-track {{
    background-color: {SURFACE}; border: 1px solid {LINE};
    border-radius: 999px; height: 18px; overflow: hidden;
}}
.daic-gauge-fill {{ height: 100%; border-radius: 999px; }}
.daic-band-uncertain {{ background-color: {SAGE}; opacity: 0.55; }}
</style>
"""


STREAMLIT_CSS = streamlit_css()

__all__ = [
    "BACKGROUND",
    "BACKGROUND_COLOR",
    "BAND_COLORS",
    "CAP_BYTES",
    "CAP_GB",
    "DEEP",
    "DEEP_GREEN",
    "DEFAULT_TIER",
    "EMPTY_DISPLAY",
    "FRAMEWORK_ROWS",
    "INK",
    "LINE",
    "LINE_COLOR",
    "MUTED",
    "MUTED_COLOR",
    "NOT_RUN_LABEL",
    "PAGES",
    "PALETTE",
    "PAPER",
    "PRIMARY",
    "PRIMARY_COLOR",
    "PRIMARY_GREEN",
    "SAGE",
    "STREAMLIT_CSS",
    "SURFACE",
    "SURFACE_COLOR",
    "TEXT_COLOR",
    "TRAINING_STAGES",
    "TRAINING_STAGE_LABELS",
    "UNCERTAIN_BANDS",
    "any_synthetic_dataset",
    "band_label",
    "cap_gauge",
    "cap_gauge_percent",
    "clamp_probability",
    "dataset_kind_label",
    "format_gate_decision",
    "format_metrics_summary",
    "format_probability",
    "format_sentiment",
    "format_sentiment_label",
    "format_stage_status",
    "gauge_caption",
    "gauge_for_prob",
    "gauge_for_result",
    "headline_auc",
    "is_dataset_kind",
    "is_synthetic_dataset",
    "parse_jsonl_text",
    "prob_to_band",
    "streamlit_css",
    "summarize_checkpoint_records",
    "summarize_manifest_records",
    "summarize_package_manifest",
    "tier_for_duration",
    "train_stage_statuses",
    "uncertain_band",
]
