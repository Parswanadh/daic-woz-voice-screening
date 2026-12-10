"""Streamlit app for DAIC-WOZ speech depression screening + sentiment proxy.

Run (after installing requirements):
    streamlit run app/streamlit_app.py

Round-3 (W2-A) evolution of the Round-1 app -- same CONTRACT, new shell:
multi-page-feel single app with a sidebar section switcher
(Predict / Training / Data & Extraction / Frameworks), light green/grey
palette (CONTRACT3, see ``app/ui_theme.py`` + ``app/.streamlit/config.toml``).

Design notes
------------
- Importing this module does NOT require streamlit: the import is guarded and
  the pure helpers (``format_result_for_display`` + everything in
  ``ui_theme``) are testable headlessly. ``python -m py_compile
  app/streamlit_app.py`` therefore works anywhere.
- Prediction goes through ``src.evaluation.predictor.predict_audio`` which
  tries classical -> deep/text -> joblib bundle -> honest no-model state,
  imported defensively inside the predict handler. When no trained model is
  loaded the app says so and shows ``—`` for the probability instead of
  inventing a number.
- Training/Data pages read artifact JSON/JSONL files when present
  (metrics, checkpoint.jsonl counts, gate_decision.json, extraction
  manifest, PACKAGE_MANIFEST.json) and otherwise show an honest
  "not run" empty state -- never fabricated progress.
- Research screening only -- NOT a medical diagnosis (see the disclaimer
  rendered on every page).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (PROJECT_ROOT, PROJECT_ROOT / "src", PROJECT_ROOT / "app"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:  # pragma: no cover - exercised only when streamlit is installed
    import streamlit as st

    HAS_STREAMLIT = True
except Exception:  # ImportError or a broken partial install
    st = None  # type: ignore[assignment]
    HAS_STREAMLIT = False

try:  # Pure helpers live in ui_theme (no streamlit import there).
    import ui_theme
except Exception:  # pragma: no cover - ui_theme ships next to this file
    ui_theme = None  # type: ignore[assignment]

DISCLAIMER = "Research screening only — not medical diagnosis."

HOW_IT_WORKS = """
### How it works — and what this is not

- **Depression screening here is a PHQ-8 proxy, not a diagnosis.** The target is
  "PHQ-8 score >= 10" (the usual screening cut-off) learned/hinted from speech.
  Only a clinician can diagnose depression; this app never does.
- **Depression ≠ sentiment.** Valence/arousal describe *how the speech sounds*
  (bright/lively vs flat/quiet). A person can sound flat because they are tired,
  ill, concentrating, or being polite — and can sound cheerful while depressed.
  Sentiment is shown as a separate, complementary signal, never as the
  depression score itself.
- **Why would speech carry any signal at all?** Depression is *associated* (on
  average, weakly and inconsistently) with flatter affect, slower speech, more
  and longer pauses, lower pitch variability and lower energy. Those cues are
  exactly what the acoustic features measure — which is also why the signal is
  noisy and why participant-level validation matters.
- **Pooling note:** one 5–10 s clip is a very small sample of a person. When
  several windows from the same participant are available they are pooled
  (mean-logit pooling) before judging, and each budget tier gets its own
  uncertain band — 1×5 s [0.28, 0.72], 1×10 s [0.32, 0.68],
  pooled [0.35, 0.65]. Inside the band the answer is "uncertain", never a
  forced label. Pooling substitutes for clip length; it does not create
  certainty that is not there.
- **No trained model loaded = no probability.** If you see the yellow warning,
  run training first (`python scripts/train_all.py`). The app will not guess.
- **Leakage warning (for anyone evaluating this project):** participant-level
  splits only — never random segment splits (same speaker in train and test
  inflates scores; the famous ~96% DAIC-WOZ numbers are exactly that artefact).
  Never train on Ellie's turns, and never use gender as a feature (evaluation
  slice only). The official test split CSV has **no PHQ labels** (ID + gender
  only), so there are no honest "test metrics" to report from it — evaluate on
  dev / participant-level CV and recompute `y = (PHQ8 >= 10)` from the score.
"""


def _safe_float(value: Any) -> Optional[float]:
    """Finite float(value) or None for missing/non-numeric/bool input (never raises).

    Delegates to ui_theme._as_float (the module is already imported above),
    which also catches OverflowError (e.g. float(10**400)) and rejects
    non-finite results (inf/nan). The inline fallback duplicates that logic
    only for the (unreachable in practice) ui_theme-import-failed case.
    Behaviour for normal values is unchanged: numerics/numeric strings
    convert, None/bool/garbage -> None.
    """
    if ui_theme is not None:
        return ui_theme._as_float(value)
    if value is None or isinstance(value, bool):  # pragma: no cover - fallback
        return None
    try:  # pragma: no cover - fallback
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):  # pragma: no cover
        return None
    if f != f or f in (float("inf"), float("-inf")):  # pragma: no cover
        return None
    return f


def format_result_for_display(result: dict[str, Any], tier: Optional[str] = None) -> dict[str, Any]:
    """Pure helper: CONTRACT result dict -> display-ready values (headless-testable).

    ``tier`` selects the display band; when omitted it is inferred from the
    clip duration in ``result['features']`` (see ui_theme.tier_for_duration).
    Gauge colour/label are predictor-authoritative (see
    ui_theme.gauge_for_result): an explicit predictor band/tier or its
    ``depression_label`` wins over the display tier. Non-numeric
    prob/confidence/PHQ values degrade to None -> '—', never an exception.
    """
    prob = _safe_float(result.get("depression_prob"))
    if prob is not None:
        prob = min(1.0, max(0.0, prob))
    confidence = _safe_float(result.get("confidence"))
    if confidence is not None:
        confidence = min(1.0, max(0.0, confidence))
    sentiment = result.get("sentiment") or {}
    features = result.get("features")
    effective_tier = tier
    if effective_tier is None and isinstance(features, dict):
        effective_tier = ui_theme.tier_for_duration(features.get("duration_s")) if ui_theme else None
    gauge = ui_theme.gauge_for_result(result, effective_tier or "pooled") if ui_theme else {}
    # In the honest no-model tier an all-zero sentiment would read as a
    # fake "neutral" measurement; show — unless a transcript supplied one.
    sentiment_unknown = (
        result.get("status") == "no_model"
        and sentiment.get("label") == "unknown"
        and not result.get("sentiment_source")
    )
    sent_view = (
        ui_theme.format_sentiment(sentiment, unknown=sentiment_unknown)
        if ui_theme
        else {"valence_display": "—", "arousal_display": "—", "label_display": "—"}
    )
    return {
        "has_model": result.get("status") == "ok" and prob is not None,
        "status": result.get("status", "unknown"),
        "message": result.get("message"),
        "depression_prob": prob,
        "depression_prob_display": "—" if prob is None else f"{prob:.1%}",
        "depression_label": result.get("depression_label", "uncertain"),
        "confidence": confidence,
        "confidence_display": "—" if confidence is None else f"{confidence:.1%}",
        "phq8_regression": _safe_float(result.get("phq8_regression")),
        "model_name": result.get("model_name", "unknown"),
        "_sentiment_unknown": sentiment_unknown,
        "sentiment_valence": sentiment.get("valence"),
        "sentiment_arousal": sentiment.get("arousal"),
        "sentiment_label": sentiment.get("label", "unknown"),
        "sentiment_valence_display": sent_view.get("valence_display", "—"),
        "sentiment_arousal_display": sent_view.get("arousal_display", "—"),
        "sentiment_label_display": sent_view.get("label_display", "—"),
        "features": features,
        "disclaimer": result.get("disclaimer") or DISCLAIMER,
        "tier": gauge.get("tier", "pooled"),
        "band": gauge.get("band"),
        "band_display": gauge.get("band_display", ""),
        "band_label": gauge.get("label", "unknown"),
        "gauge_percent": gauge.get("percent", 0.0),
        "gauge_fraction": gauge.get("fraction", 0.0),
        "gauge_color": gauge.get("color", "#D8DED9"),
        "gauge_band_source": gauge.get("band_source", "display_tier"),
        "display_band": gauge.get("display_band", gauge.get("band")),
        "display_band_display": gauge.get("display_band_display", gauge.get("band_display", "")),
    }


def _predict_bytes(audio_bytes: bytes, transcript: Optional[str] = None) -> dict[str, Any]:
    """Write uploaded/recorded bytes to a temp wav and call the CONTRACT predictor."""
    from src.evaluation.predictor import predict_audio

    suffix = ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        return predict_audio(tmp_path, transcript=transcript or None)
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass


def _safe_predict_bytes(
    audio_bytes: bytes, transcript: Optional[str] = None
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Defensive predict: (result, None) or (None, error-message). Never guesses."""
    try:
        return _predict_bytes(audio_bytes, transcript), None
    except Exception as exc:  # import failure, bad wav, model load failure, ...
        return None, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------
# Artifact readers (Training / Data pages) -- best-effort, honest when absent
# Search order (consistent for every artifact kind): repo-relative paths
# first (outputs/, data/processed/, models/, src/models/), then the same
# relative paths under $DAIC_UI_ARTIFACT_ROOT when that env var is set
# (e.g. point it at a W1 run directory outside the repo). No hardcoded
# machine-specific temp paths are shipped in the UI.
# --------------------------------------------------------------------------
ARTIFACT_ROOT_ENV_VAR = "DAIC_UI_ARTIFACT_ROOT"


def _artifact_candidates(
    *relative: str,
    project_root: Optional[Path] = None,
    env: Optional[Any] = None,
) -> list[Path]:
    """Repo-relative candidates first, then $DAIC_UI_ARTIFACT_ROOT variants."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    out: list[Path] = [root / rel for rel in relative]
    env_map = env if env is not None else os.environ
    try:
        env_root_raw = env_map.get(ARTIFACT_ROOT_ENV_VAR) if hasattr(env_map, "get") else None
    except Exception:
        env_root_raw = None
    if env_root_raw:
        env_root = Path(str(env_root_raw)).expanduser()
        if not env_root.is_absolute():
            env_root = root / env_root
        out.extend(env_root / rel for rel in relative)
    return out


def _first_existing(paths: list[Path]) -> Optional[Path]:
    for p in paths:
        try:
            if p.is_file():
                return p
        except Exception:
            continue
    return None


def _read_json(path: Optional[Path]) -> Optional[dict[str, Any]]:
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _read_jsonl_records(path: Optional[Path]) -> list[dict[str, Any]]:
    if path is None:
        return []
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    if ui_theme is not None:
        return ui_theme.parse_jsonl_text(text)
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if isinstance(rec, dict):
            records.append(rec)
    return records


def _count_jsonl(path: Optional[Path]) -> dict[str, Any]:
    """Stream a JSONL checkpoint and delegate counting to ui_theme.

    Only the status/dataset-kind fields are retained per line, so counting a
    large features/windows file stays light; all status semantics live in
    ``ui_theme.summarize_checkpoint_records`` (no duplicated logic here).
    """
    empty = {
        "present": False,
        "total": 0,
        "done": 0,
        "error": 0,
        "other": 0,
        "display": "—",
        "synthetic": False,
        "dataset_kind": "",
        "path": None if path is None else str(path),
    }
    if path is None:
        return empty
    minimal: list[dict[str, Any]] = []
    try:
        with Path(path).open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if isinstance(rec, dict):
                    minimal.append(
                        {
                            "status": rec.get("status"),
                            "dataset_kind": rec.get("dataset_kind"),
                            "synthetic": rec.get("synthetic"),
                        }
                    )
    except Exception:
        return empty
    if ui_theme is not None:
        summary = ui_theme.summarize_checkpoint_records(minimal)
    else:  # pragma: no cover - ui_theme ships with the app
        summary = {"total": len(minimal), "done": 0, "error": 0, "other": len(minimal), "display": "—", "synthetic": False, "dataset_kind": ""}
    return {
        "present": bool(summary.get("total")),
        "total": int(summary.get("total") or 0),
        "done": int(summary.get("done") or 0),
        "error": int(summary.get("error") or 0),
        "other": int(summary.get("other") or 0),
        "display": summary.get("display", "—"),
        "synthetic": bool(summary.get("synthetic")),
        "dataset_kind": summary.get("dataset_kind", ""),
        "path": str(path),
    }


def _manifest_path(
    project_root: Optional[Path] = None, env: Optional[Any] = None
) -> Optional[Path]:
    return _first_existing(
        _artifact_candidates(
            "data/processed/extraction_manifest.jsonl",
            "data/raw/DAIC-WOZ/extraction_manifest.jsonl",
            "data/extraction_manifest.jsonl",
            "outputs/extraction_manifest.jsonl",
            "outputs/parallel_extract/extraction_manifest.jsonl",
            project_root=project_root,
            env=env,
        )
    )


def _train_artifact_paths(
    project_root: Optional[Path] = None, env: Optional[Any] = None
) -> dict[str, Optional[Path]]:
    """Artifact paths: repo-relative first, then $DAIC_UI_ARTIFACT_ROOT.

    ``project_root``/``env`` are injectable for tests (tmp_path repo layout).
    """
    def find(name: str) -> Optional[Path]:
        return _first_existing(
            _artifact_candidates(
                f"outputs/parallel_training/{name}",
                f"outputs/w1c/{name}",
                f"outputs/{name}",
                project_root=project_root,
                env=env,
            )
        )

    def find_rel(*rels: str) -> Optional[Path]:
        return _first_existing(_artifact_candidates(*rels, project_root=project_root, env=env))

    return {
        "metrics": find("metrics.json") or find_rel("src/models/metrics_classical.json"),
        "gate": find("gate_decision.json"),
        "checkpoint": find("checkpoint.jsonl"),
        "budget_curve": find("budget_curve.json"),
        "windows": find_rel(
            "data/processed/windows.jsonl",
            "outputs/windows.jsonl",
            "outputs/parallel_windows/windows.jsonl",
        ),
        "features": find_rel(
            "data/processed/features.jsonl",
            "outputs/features.jsonl",
            "outputs/parallel_windows/features.jsonl",
        ),
        "embeddings": find_rel(
            "data/processed/embedding_result.json",
            "outputs/embedding_result.json",
            "outputs/parallel_windows/embedding_result.json",
        ),
        "package": find_rel(
            "PACKAGE_MANIFEST.json",
            "outputs/PACKAGE_MANIFEST.json",
            "pendrive/PACKAGE_MANIFEST.json",
        ),
    }


def _model_bundles() -> list[Path]:
    models_dir = PROJECT_ROOT / "models"
    if not models_dir.is_dir():
        return []
    return sorted(models_dir.glob("*.joblib")) + sorted(models_dir.glob("*.pkl"))


# --------------------------------------------------------------------------
# Predict page
# --------------------------------------------------------------------------
def _render_gauge(view: dict[str, Any]) -> None:  # pragma: no cover - streamlit only
    if not view["has_model"]:
        return
    percent = float(view.get("gauge_percent") or 0.0)
    color = str(view.get("gauge_color") or (ui_theme.PRIMARY_GREEN if ui_theme else "#1E7A46"))
    st.markdown(
        f'<div class="daic-gauge-track"><div class="daic-gauge-fill" '
        f'style="width: {percent:.1f}%; background-color: {color};"></div></div>',
        unsafe_allow_html=True,
    )
    st.progress(float(view.get("gauge_fraction") or 0.0))
    if ui_theme is not None:
        # ui_theme.gauge_caption states the band_source accurately (predictor
        # band/tier vs label-derived vs display fallback).
        authority = ui_theme.gauge_caption(view) + " "
    else:  # pragma: no cover - ui_theme ships with the app
        authority = (
            f"Gauge band ({view.get('tier')}): {view.get('band_display')} "
            f"(band_source={view.get('gauge_band_source', 'display_tier')}). "
        )
    st.caption(
        authority
        + "Pooling several windows from one participant (pooled band) is more stable "
        "than any single clip."
    )


def _render_result(result: dict[str, Any], tier: Optional[str] = None) -> None:  # pragma: no cover - streamlit only
    view = format_result_for_display(result, tier=tier)
    st.caption(f"Model: `{view['model_name']}` · Status: `{view['status']}`")

    if not view["has_model"]:
        st.warning(
            "No trained model loaded — run training first: "
            "`python scripts/train_all.py` (see README). "
            "Showing acoustic features only; no probability was invented."
        )
        c1, c2 = st.columns(2)
        c1.metric("Depression probability (PHQ-8 ≥ 10 proxy)", "—")
        c2.metric("Label", str(view["depression_label"]).replace("_", " "))
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Depression probability (PHQ-8 ≥ 10 proxy)", view["depression_prob_display"])
        c2.metric("Model label", str(view["depression_label"]).replace("_", " "))
        c3.metric("Confidence", view["confidence_display"])
        _render_gauge(view)
        phq_value = _safe_float(view.get("phq8_regression"))
        if phq_value is not None:
            st.metric("PHQ-8 regression estimate (optional)", f"{phq_value:.1f}")

    st.subheader("Speech sentiment proxy (separate signal — not the depression score)")
    s1, s2, s3 = st.columns(3)
    s1.metric("Valence (−1 … 1)", view.get("sentiment_valence_display", "—"))
    s2.metric("Arousal (0 … 1)", view.get("sentiment_arousal_display", "—"))
    s3.metric("Sentiment label", view.get("sentiment_label_display", "—"))
    st.caption(
        "Depression ≠ sentiment: valence/arousal describe how the voice sounds. "
        "Flat/low-arousal speech can accompany depression but is not depression itself, "
        "and a single short clip is a noisy sample — pool several windows per participant "
        "where possible."
    )

    if view["features"]:
        with st.expander("Acoustic features", expanded=False):
            clean: dict[str, Any] = {}
            for k, v in dict(view["features"]).items():
                try:
                    clean[str(k)] = round(float(v), 4)  # type: ignore[arg-type]
                except Exception:
                    clean[str(k)] = v
            st.json(clean)

    st.warning(f"⚠️ {view['disclaimer']} If you or someone you know is in distress, please contact local support services or a clinician.")


def _page_predict() -> None:  # pragma: no cover - streamlit only
    st.header("Predict — 5–10 s participant clip")
    st.caption(
        "Best: a single 5–10 second participant wav (one window). "
        "The bands shown assume that budget (1×5 s [0.28, 0.72], 1×10 s [0.32, 0.68]); "
        "pooling several windows from the same participant uses the narrower pooled band "
        "[0.35, 0.65] and is more stable than any one clip."
    )
    tier_choice = st.selectbox(
        "Gauge band (display tier)",
        ["auto (from clip duration)", "1x5s", "1x10s", "pooled"],
        index=0,
        help="Colour/label band for the gauge. The predictor's own label is unchanged.",
    )
    display_tier: Optional[str] = None if tier_choice.startswith("auto") else tier_choice

    audio_bytes: Optional[bytes] = None
    uploaded = st.file_uploader("Upload a .wav interview clip (5–10 s guidance)", type=["wav"])
    if uploaded is not None:
        audio_bytes = uploaded.getvalue()
        st.audio(audio_bytes)
    if hasattr(st, "audio_input"):
        try:
            recorded = st.audio_input("…or record in your browser (if supported)")
        except Exception:
            recorded = None
        if recorded is not None:
            audio_bytes = recorded.getvalue()
            st.caption("Recorded clip ready — press Run screening below.")
    transcript = st.text_area(
        "Optional transcript (only used if a text/deep model accepts one)",
        placeholder="Paste participant words here (optional)…",
        height=80,
    ).strip() or None

    if st.button("Run screening", type="primary", disabled=audio_bytes is None):
        with st.spinner("Analysing speech…"):
            result, error = _safe_predict_bytes(audio_bytes or b"", transcript)
        st.header("Result")
        if result is None:
            st.error(
                f"Prediction could not run ({error}). No probability was invented — "
                "check the wav and that a trained model is available."
            )
        else:
            _render_result(result, tier=display_tier)

    with st.expander("How it works — depression ≠ sentiment", expanded=True):
        st.markdown(HOW_IT_WORKS)


# --------------------------------------------------------------------------
# Training page
# --------------------------------------------------------------------------
def _page_training() -> None:  # pragma: no cover - streamlit only
    st.header("Training pipeline")
    st.caption(
        "Stage status is read from artifact files when present (metrics JSONs, "
        "checkpoint.jsonl counts, gate_decision.json, budget_curve.json) — searched "
        "repo-relative first, then under $DAIC_UI_ARTIFACT_ROOT if set. Missing "
        "artifacts show an honest 'not run' — nothing here is fabricated."
    )
    paths = _train_artifact_paths()
    manifest = _read_jsonl_records(_manifest_path())
    metrics = _read_json(paths.get("metrics"))
    gate = _read_json(paths.get("gate"))
    budget_curve = _read_json(paths.get("budget_curve"))
    checkpoint = _count_jsonl(paths.get("checkpoint"))
    windows = _count_jsonl(paths.get("windows"))
    features = _count_jsonl(paths.get("features"))
    embeddings = _read_json(paths.get("embeddings"))
    package = _read_json(paths.get("package"))

    manifest_summary = ui_theme.summarize_manifest_records(manifest) if ui_theme else {}
    # Centralised synthetic derivation: metrics, gate, budget curve and the
    # checkpoint summary all count (a gate-only synthetic run is still badged).
    synthetic = bool(
        ui_theme
        and ui_theme.any_synthetic_dataset(metrics, gate, budget_curve, checkpoint)
    )
    metrics_for_summary = metrics or budget_curve

    serving_present = False
    serving_detail = "no model bundle found under models/"
    try:
        bundles = _model_bundles()
        if bundles:
            serving_present = True
            serving_detail = ", ".join(p.name for p in bundles[:3]) + (", …" if len(bundles) > 3 else "")
    except Exception:
        pass

    evidence: dict[str, Any] = {
        "access": {
            "present": bool(manifest or metrics),
            "detail": "inferred from artifacts present — USC agreement itself is confirmed outside this app",
        },
        "download": {
            "present": bool(manifest_summary.get("has_records")),
            "detail": (
                f"{manifest_summary.get('done', 0)} done · {manifest_summary.get('error', 0)} error · "
                f"{manifest_summary.get('refused', 0)} refused"
                if manifest_summary.get("has_records")
                else None
            ),
        },
        "windows": {
            "present": windows["present"],
            "detail": f"{windows['total']} records in windows.jsonl" if windows["present"] else None,
        },
        "features": {
            "present": features["present"],
            "detail": f"{features['total']} records in features.jsonl" if features["present"] else None,
        },
        "embeddings": {
            "present": embeddings is not None,
            "detail": "embedding_result.json present" if embeddings is not None else None,
            "data": embeddings,
        },
        "heads": {
            "present": bool(metrics_for_summary) or checkpoint["present"],
            "detail": (
                f"checkpoint: {checkpoint.get('display', '—')}; metrics: "
                f"{ui_theme.format_metrics_summary(metrics_for_summary) if ui_theme else '—'}"
                + (f"; budget_curve: {ui_theme.format_metrics_summary(budget_curve)}" if ui_theme and budget_curve and metrics else "")
            )
            if (metrics_for_summary or checkpoint["present"])
            else None,
            "synthetic": synthetic,
        },
        "gate": {
            "present": gate is not None,
            "detail": ui_theme.format_gate_decision(gate) if ui_theme else None,
            "decision": (gate or {}).get("decision"),
            "synthetic": synthetic,
        },
        "serving": {"present": serving_present, "detail": serving_detail},
        "pendrive": {
            "present": package is not None,
            "detail": (ui_theme.summarize_package_manifest(package)["display"] if ui_theme and package else None),
        },
    }

    if ui_theme is not None:
        rows = ui_theme.train_stage_statuses(evidence)
        st.table(
            [
                {
                    "Stage": r["stage_label"],
                    "Status": r["status"],
                    "Detail": (" · ".join(x for x in [r["detail"], f"[{r['badge']}]" if r["badge"] and r["badge"] not in r["detail"] else ""] if x)),
                }
                for r in rows
            ]
        )
        if synthetic:
            st.warning("SYNTHETIC — metrics/artifacts above come from synthetic-labelled runs only, not real DAIC-WOZ data.")
        st.caption(
            "Gate: "
            + ui_theme.format_gate_decision(gate)
            + " · Metrics: "
            + ui_theme.format_metrics_summary(metrics_for_summary)
            + (
                " · Budget curve: present"
                if budget_curve
                else " · Budget curve: not run (no budget_curve.json found)"
            )
            + " · Features ∥ embeddings run in parallel after windows (single GPU process for embeddings)."
        )
    else:  # pragma: no cover - ui_theme ships with the app
        st.info("ui_theme helpers unavailable — stage status cannot be summarised.")


# --------------------------------------------------------------------------
# Data & Extraction page
# --------------------------------------------------------------------------
def _page_data() -> None:  # pragma: no cover - streamlit only
    st.header("Data & Extraction")
    st.caption(
        "Whitelist extraction only (_AUDIO.wav + _TRANSCRIPT.csv), append-only "
        "manifest, hard cap 10 GB. Wavs are transient after featurization; "
        "persistent artifacts are features/embeddings/models/manifests."
    )
    manifest_path = _manifest_path()
    records = _read_jsonl_records(manifest_path)
    if ui_theme is None:  # pragma: no cover
        st.info("ui_theme helpers unavailable.")
        return
    summary = ui_theme.summarize_manifest_records(records)
    if not summary["has_records"]:
        st.info(
            "No extraction_manifest.jsonl found in the expected locations "
            "(repo data/processed/, outputs/, then $DAIC_UI_ARTIFACT_ROOT if set) — "
            "extraction has not run or its artifacts live elsewhere. "
            "Nothing is shown as done."
        )
        c1, c2, c3, c4 = st.columns(4)
        for col, label in zip((c1, c2, c3, c4), ("Done", "Error", "Refused (cap)", "Total records")):
            col.metric(label, "—")
        st.metric("Extracted vs 10 GB cap", "—")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Done", str(summary["done"]))
    c2.metric("Error", str(summary["error"]))
    c3.metric("Refused (cap)", str(summary["refused"]))
    c4.metric("Total records", str(summary["total"]))
    if summary.get("skipped_done"):
        st.caption(f"Plus {summary['skipped_done']} skipped_done (resumed) record(s).")
    if int(summary.get("raw_total") or 0) > int(summary.get("total") or 0):
        st.caption(
            f"Append-only manifest has {summary['raw_total']} raw records for "
            f"{summary['total']} participants — counts use each participant's latest record."
        )
    st.metric("Extracted vs 10 GB cap", summary["cap_display"])
    st.progress(min(1.0, max(0.0, summary["cap_percent"] / 100.0)))
    if summary["cap_percent"] >= 100.0:
        st.warning("At/over the 10 GB extraction cap — further extraction is refused by the cap guard.")
    st.caption(f"Manifest: `{manifest_path}`" if manifest_path else "Manifest records loaded.")

    package = _read_json(_train_artifact_paths().get("package"))
    pkg = ui_theme.summarize_package_manifest(package)
    st.subheader("Pendrive package")
    if pkg["present"]:
        p1, p2, p3 = st.columns(3)
        p1.metric("Package files", str(pkg["file_count"]))
        p2.metric("Package size / cap", pkg["display"])
        p3.metric("Verified", "—" if pkg["verified"] is None else ("yes" if pkg["verified"] else "no"))
        st.caption("Status read from PACKAGE_MANIFEST.json when present.")
    else:
        st.info("No PACKAGE_MANIFEST.json found — no pendrive package has been built (or it lives elsewhere).")


# --------------------------------------------------------------------------
# Frameworks page
# --------------------------------------------------------------------------
def _page_frameworks() -> None:  # pragma: no cover - streamlit only
    st.header("Frameworks — chosen stack per stage")
    st.caption(
        "Concise summary only — the full rationale, measurements, and benchmark "
        "tables live in the HTML report (`report_v2/index.html`, pipeline / "
        "frameworks section), not duplicated here."
    )
    if ui_theme is not None:
        st.table([dict(r) for r in ui_theme.FRAMEWORK_ROWS])
    st.caption(
        "Uncertain bands: 1×5 s [0.28, 0.72] · 1×10 s [0.32, 0.68] · pooled [0.35, 0.65]. "
        "Thresholds/calibrators come from train-CV/dev-OOF only — never the unlabelled test split."
    )


# --------------------------------------------------------------------------
# App shell
# --------------------------------------------------------------------------
def _sidebar_model_status() -> None:  # pragma: no cover - streamlit only
    with st.sidebar.expander("Model status", expanded=False):
        try:
            from src.evaluation.predictor import model_availability

            availability = model_availability()
            for route in availability.get("routes", []):
                icon = "✅" if route.get("available") else "⬜"
                st.write(f"{icon} **{route['route']}** — `{route.get('function') or 'not available'}`")
            bundles = availability.get("joblib_bundles") or []
            if bundles:
                st.write("**Joblib bundles:**")
                for b in bundles:
                    st.write(f"- `{Path(b).name}`")
            if not availability.get("any_available"):
                st.warning("no trained model loaded — run training: `python scripts/train_all.py`")
        except Exception as exc:
            st.caption(f"Model availability unavailable: {exc}")


def main() -> int:  # pragma: no cover - streamlit path (manual UI check)
    if not HAS_STREAMLIT or st is None:
        print(
            "Streamlit is not installed, so the web app cannot start.\n"
            "Install dependencies first:\n"
            "    pip install -r requirements.txt\n"
            "then run:\n"
            "    streamlit run app/streamlit_app.py\n"
            "The prediction / evaluation code works without Streamlit "
            "(see scripts/predict.py). The pure display helpers in "
            "app/ui_theme.py also work headlessly (tests/test_ui_theme.py).",
            file=sys.stderr,
        )
        return 2

    st.set_page_config(
        page_title="DAIC-WOZ Speech Screening (research only)",
        page_icon="🌿",
        layout="wide",
    )
    if ui_theme is not None:
        try:
            st.markdown(ui_theme.streamlit_css(), unsafe_allow_html=True)
        except Exception:
            pass
    st.title("DAIC-WOZ Speech Depression Screening")
    st.caption("Research screening demo — speech-based PHQ-8 proxy + sentiment proxy. Not a diagnosis.")
    st.warning(f"⚠️ {DISCLAIMER} Research screening only — not medical advice, diagnosis, or treatment.")

    pages = list(ui_theme.PAGES) if ui_theme is not None else ["Predict", "Training", "Data & Extraction", "Frameworks"]
    with st.sidebar:
        st.header("Section")
        section = st.radio("Section", pages, index=0, label_visibility="collapsed")
    _sidebar_model_status()

    if section == "Predict":
        _page_predict()
    elif section == "Training":
        _page_training()
    elif section == "Data & Extraction":
        _page_data()
    else:
        _page_frameworks()

    st.caption("Project: DAIC-WOZ speech-based depression screening + speech sentiment proxy · Research only · Not medical advice, diagnosis, or treatment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
