"""W2-A UI theme helper tests: palette, bands, gauges, empty states, config.

Pure-function tests only -- no streamlit, no model, no downloads.
Run:  python -m pytest tests/test_ui_theme.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
for _p in (PROJECT_ROOT, APP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ui_theme  # noqa: E402


# --------------------------------------------------------------------------
# Palette constants (CONTRACT3 locked hexes)
# --------------------------------------------------------------------------
def test_palette_constants_exact_hexes():
    assert ui_theme.PAPER == "#F3F5F1"
    assert ui_theme.SURFACE == "#FFFFFF"
    assert ui_theme.INK == "#1C2420"
    assert ui_theme.MUTED == "#5F6B66"
    assert ui_theme.PRIMARY_GREEN == "#1E7A46"
    assert ui_theme.DEEP_GREEN == "#14532D"
    assert ui_theme.SAGE == "#9DB8A6"
    assert ui_theme.LINE == "#D8DED9"
    assert ui_theme.PALETTE == {
        "paper": "#F3F5F1",
        "surface": "#FFFFFF",
        "ink": "#1C2420",
        "muted": "#5F6B66",
        "primary": "#1E7A46",
        "deep_green": "#14532D",
        "sage": "#9DB8A6",
        "line": "#D8DED9",
    }


def test_ui_theme_does_not_import_streamlit():
    source = (APP_DIR / "ui_theme.py").read_text(encoding="utf-8")
    assert "import streamlit" not in source
    assert "from streamlit" not in source


def test_css_uses_palette_only():
    css = ui_theme.streamlit_css()
    for hexcode in ("#F3F5F1", "#FFFFFF", "#1C2420", "#5F6B66", "#1E7A46", "#14532D", "#9DB8A6", "#D8DED9"):
        assert hexcode in css
    assert "#000000" not in css and "#111" not in css


# --------------------------------------------------------------------------
# Uncertain bands: boundaries inclusive (0.28/0.72, 0.32/0.68, 0.35/0.65)
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "tier,lo,hi",
    [
        ("1x5s", 0.28, 0.72),
        ("1x10s", 0.32, 0.68),
        ("pooled", 0.35, 0.65),
        ("3x10s", 0.35, 0.65),
        ("1x5", 0.28, 0.72),
        ("1×10s", 0.32, 0.68),
    ],
)
def test_uncertain_band_edges_inclusive(tier, lo, hi):
    assert ui_theme.uncertain_band(tier) == (lo, hi)
    assert ui_theme.band_label(lo, tier) == "uncertain"  # edge itself: uncertain
    assert ui_theme.band_label(hi, tier) == "uncertain"
    assert ui_theme.band_label(lo - 0.01, tier) == "likely_not_depressed"
    assert ui_theme.band_label(hi + 0.01, tier) == "likely_depressed"
    assert ui_theme.band_label(0.0, tier) == "likely_not_depressed"
    assert ui_theme.band_label(1.0, tier) == "likely_depressed"


def test_unknown_tier_falls_back_to_pooled_and_unknown_prob():
    assert ui_theme.uncertain_band("nonsense") == (0.35, 0.65)
    assert ui_theme.uncertain_band(None) == (0.35, 0.65)
    assert ui_theme.band_label(None, "1x5s") == "unknown"
    gauge = ui_theme.gauge_for_prob(None, "1x5s")
    assert gauge["is_unknown"] is True
    assert gauge["prob"] is None
    assert gauge["prob_display"] == "—"
    assert gauge["percent"] == 0.0
    assert gauge["color"] == ui_theme.LINE


def test_gauge_band_colours_and_clamping():
    hi = ui_theme.gauge_for_prob(0.9, "1x5s")
    assert hi["label"] == "likely_depressed" and hi["color"] == ui_theme.DEEP_GREEN
    assert hi["percent"] == 90.0 and hi["fraction"] == pytest.approx(0.9)
    mid = ui_theme.gauge_for_prob(0.5, "pooled")
    assert mid["label"] == "uncertain" and mid["color"] == ui_theme.MUTED
    lo = ui_theme.gauge_for_prob(0.1, "1x10s")
    assert lo["label"] == "likely_not_depressed" and lo["color"] == ui_theme.SAGE
    # Out-of-range probabilities clamp into the gauge, never overflow it.
    assert ui_theme.gauge_for_prob(1.7)["percent"] == 100.0
    assert ui_theme.gauge_for_prob(-0.4)["percent"] == 0.0
    assert ui_theme.format_probability(0.42) == "42.0%"
    assert ui_theme.format_probability(None) == "—"


def test_tier_for_duration():
    assert ui_theme.tier_for_duration(5) == "1x5s"
    assert ui_theme.tier_for_duration(7.5) == "1x5s"
    assert ui_theme.tier_for_duration(10) == "1x10s"
    assert ui_theme.tier_for_duration(None) == "pooled"


# --------------------------------------------------------------------------
# Cap gauge (extracted / 10 GB), clamped
# --------------------------------------------------------------------------
def test_cap_gauge_percent_clamp_and_bytes():
    assert ui_theme.cap_gauge_percent(5.0) == pytest.approx(50.0)
    assert ui_theme.cap_gauge_percent(0.0) == 0.0
    assert ui_theme.cap_gauge_percent(10.0) == 100.0
    assert ui_theme.cap_gauge_percent(25.0) == 100.0  # over cap clamps
    assert ui_theme.cap_gauge_percent(-3.0) == 0.0  # negative clamps
    assert ui_theme.cap_gauge_percent(None) == 0.0
    assert ui_theme.cap_gauge_percent(None, extracted_bytes=2_500_000_000) == pytest.approx(25.0)
    gauge = ui_theme.cap_gauge(12.0)
    assert gauge["over_cap"] is True and gauge["percent"] == 100.0
    assert ui_theme.cap_gauge(None)["display"] == "—"
    assert "5.00 / 10 GB (50.0%)" in ui_theme.cap_gauge(5.0)["display"]


# --------------------------------------------------------------------------
# Sentiment formatting
# --------------------------------------------------------------------------
def test_sentiment_label_and_unknown_handling():
    assert ui_theme.format_sentiment_label("positive_high_arousal") == "Positive · High · Arousal"
    assert ui_theme.format_sentiment_label("neutral") == "Neutral"
    assert ui_theme.format_sentiment_label(None) == "—"
    view = ui_theme.format_sentiment({"valence": 0.12, "arousal": 0.34, "label": "positive_high_arousal"})
    assert view["valence_display"] == "+0.12"
    assert view["arousal_display"] == "0.34"
    assert view["is_unknown"] is False
    unknown = ui_theme.format_sentiment({"valence": 0.0, "arousal": 0.0, "label": "unknown"}, unknown=True)
    assert unknown["valence_display"] == "—" and unknown["arousal_display"] == "—"
    assert unknown["is_unknown"] is True
    missing = ui_theme.format_sentiment(None)
    assert missing["summary"] == "—"


# --------------------------------------------------------------------------
# Empty-state / stage-status / manifest / package formatting
# --------------------------------------------------------------------------
def test_stage_status_missing_is_honest_not_run():
    row = ui_theme.format_stage_status("heads")
    assert row["status"] == "not run" and row["present"] is False
    assert row["display"].startswith("Heads (training) — not run")
    rows = ui_theme.train_stage_statuses({})
    assert [r["stage"] for r in rows] == list(ui_theme.TRAINING_STAGES)
    assert all(r["status"] == "not run" for r in rows)


def test_stage_status_synthetic_badge_and_gate():
    row = ui_theme.format_stage_status(
        "heads", present=True, detail="15 cells", dataset_kind="SYNTHETIC"
    )
    assert row["status"] == "done" and row["synthetic"] is True
    assert row["badge"] == "SYNTHETIC" and "[SYNTHETIC]" in row["display"]
    from_data = ui_theme.format_stage_status("heads", data={"dataset_kind": "SYNTHETIC", "roc_auc": 0.9})
    assert from_data["synthetic"] is True and from_data["status"] == "done"
    assert ui_theme.is_synthetic_dataset({"dataset_kind": "SYNTHETIC"}) is True
    assert ui_theme.is_synthetic_dataset({"synthetic": True}) is True
    assert ui_theme.is_synthetic_dataset({"dataset_kind": "real"}) is False
    assert ui_theme.format_gate_decision(None).startswith("not run")
    assert ui_theme.format_gate_decision({"decision": "classical_only"}) == "decision: classical_only"
    assert ui_theme.format_metrics_summary(None).startswith("— not run")
    assert "SYNTHETIC" in ui_theme.format_metrics_summary({"dataset_kind": "SYNTHETIC", "roc_auc": 0.95})


def test_manifest_and_checkpoint_summaries():
    records = [
        {"status": "done", "total_extracted_bytes": 1_000_000_000, "cumulative_extracted_bytes": 1_000_000_000},
        {"status": "done", "total_extracted_bytes": 2_000_000_000, "cumulative_extracted_bytes": 3_000_000_000},
        {"status": "error"},
        {"status": "refused_cap"},
        {"status": "skipped_done", "cumulative_extracted_bytes": 3_000_000_000},
    ]
    summary = ui_theme.summarize_manifest_records(records)
    assert summary["done"] == 2 and summary["error"] == 1 and summary["refused"] == 1
    assert summary["extracted_gb"] == pytest.approx(3.0)
    assert summary["cap_percent"] == pytest.approx(30.0)
    empty = ui_theme.summarize_manifest_records([])
    assert empty["has_records"] is False and empty["extracted_gb"] is None

    ckpt = ui_theme.summarize_checkpoint_records(
        [{"status": "done"}, {"status": "done"}, {"status": "error"}]
    )
    assert ckpt["done"] == 2 and ckpt["error"] == 1 and ckpt["total"] == 3

    parsed = ui_theme.parse_jsonl_text('{"a": 1}\n\nnot json\n{"b": 2}\n')
    assert parsed == [{"a": 1}, {"b": 2}]


def test_package_manifest_summary():
    missing = ui_theme.summarize_package_manifest(None)
    assert missing["present"] is False and missing["display"] == "—"
    present = ui_theme.summarize_package_manifest(
        {"payload_bytes": 5_000_000_000, "cap_bytes": 10_000_000_000, "files": [{"path": "a"}, {"path": "b"}]}
    )
    assert present["present"] is True and present["file_count"] == 2
    assert present["cap_percent"] == pytest.approx(50.0)


# --------------------------------------------------------------------------
# Streamlit config.toml (if present -- this deliverable creates it)
# --------------------------------------------------------------------------
def test_config_toml_parses_with_expected_colours():
    import tomllib

    config_path = APP_DIR / ".streamlit" / "config.toml"
    assert config_path.is_file(), "app/.streamlit/config.toml is a W2-A deliverable"
    data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    theme = data["theme"]
    assert theme["primaryColor"] == "#1E7A46"
    assert theme["backgroundColor"] == "#F3F5F1"
    assert theme["secondaryBackgroundColor"] == "#FFFFFF"
    assert theme["textColor"] == "#1C2420"
    assert theme["font"] == "sansSerif"


# --------------------------------------------------------------------------
# App module still formats the CONTRACT result headlessly (Round-1 compat)
# --------------------------------------------------------------------------
def test_app_format_result_still_headless_and_no_model_honest():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "streamlit_app_under_test_ui", APP_DIR / "streamlit_app.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    view = mod.format_result_for_display(
        {
            "status": "no_model",
            "depression_prob": None,
            "depression_label": "uncertain",
            "confidence": 0.0,
            "model_name": "none_trained_model_loaded",
            "sentiment": {"valence": 0.0, "arousal": 0.0, "label": "unknown"},
            "features": {"duration_s": 5.0, "rms": 0.1},
        }
    )
    assert view["has_model"] is False
    assert view["depression_prob_display"] == "—"
    assert view["_sentiment_unknown"] is True
    assert view["tier"] == "1x5s"  # 5 s clip -> 1x5 display band
    assert view["band"] == (0.28, 0.72)


# --------------------------------------------------------------------------
# Fix round 1: W1-C metrics keys, manifest dedupe, synthetic centralisation,
# predictor-authoritative gauge, float guards, repo-relative artifact paths
# --------------------------------------------------------------------------
def _load_app_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "streamlit_app_under_test_ui_fix1", APP_DIR / "streamlit_app.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_metrics_summary_reads_w1c_keys_not_dropped():
    # Fixture replicating the real /tmp/opencode/w1c/metrics.json key layout.
    metrics = {
        "dataset_kind": "SYNTHETIC",
        "synthetic": True,
        "classical_dev_auc_full_oof": 0.9911111111111112,
        "deep_dev_auc": None,
        "gate": {
            "decision": "classical_only",
            "classical_dev_auc": 0.9911111111111112,
            "deep_dev_auc": None,
            "dataset_kind": "SYNTHETIC",
            "synthetic": True,
        },
        "budget_curve": {
            "dataset_kind": "SYNTHETIC",
            "rows": [
                {"budget": "1x5s", "roc_auc_mean": 0.9792222222222223},
                {"budget": "full", "roc_auc_mean": 0.9911111111111112},
            ],
        },
    }
    summary = ui_theme.format_metrics_summary(metrics)
    assert "SYNTHETIC" in summary
    assert "AUC 0.991" in summary  # previously dropped: no headline AUC found

    # Gate-only nested path.
    gate_only = {"gate": {"classical_dev_auc": 0.875, "dataset_kind": "SYNTHETIC", "decision": "classical_only"}}
    assert "AUC 0.875" in ui_theme.format_metrics_summary(gate_only)
    # Bare gate_decision dict (top-level classical_dev_auc).
    assert "AUC 0.875" in ui_theme.format_metrics_summary({"classical_dev_auc": 0.875})
    # Standalone budget_curve.json: full-row roc_auc_mean.
    curve = {"rows": [{"budget": "1x5s", "roc_auc_mean": 0.55}, {"budget": "full", "roc_auc_mean": 0.71}]}
    assert "AUC 0.710" in ui_theme.format_metrics_summary(curve)


def test_manifest_counts_latest_per_participant():
    records = [
        {"participant_id": 300, "status": "error", "cumulative_extracted_bytes": 0},
        {"participant_id": 300, "status": "done", "total_extracted_bytes": 1_000_000_000, "cumulative_extracted_bytes": 1_000_000_000},
        {"participant_id": 301, "status": "done", "cumulative_extracted_bytes": 3_000_000_000},
        {"participant_id": 301, "status": "error", "cumulative_extracted_bytes": 3_000_000_000},
        {"participant_id": 302, "status": "refused_cap"},
        {"participant_id": 302, "status": "refused_cap"},
        {"participant_id": 303, "status": "done", "cumulative_extracted_bytes": 4_500_000_000},
        {"participant_id": 303, "status": "done", "cumulative_extracted_bytes": 4_500_000_000},
    ]
    summary = ui_theme.summarize_manifest_records(records)
    assert summary["total"] == 4  # deduped participants, not 8 raw records
    assert summary["raw_total"] == 8
    assert summary["done"] == 2  # 300 (latest done), 303 (latest done)
    assert summary["error"] == 1  # 301 latest is error
    assert summary["refused"] == 1  # 302 counted once
    assert summary["extracted_gb"] == pytest.approx(4.5)  # cumulative max unaffected


def test_any_synthetic_dataset_gate_only_and_nested():
    gate_only = {"decision": "classical_only", "synthetic": True, "dataset_kind": "SYNTHETIC"}
    assert ui_theme.any_synthetic_dataset(None, gate_only) is True
    assert ui_theme.any_synthetic_dataset(gate_only) is True
    assert ui_theme.any_synthetic_dataset({"gate": gate_only}) is True
    assert ui_theme.any_synthetic_dataset({"budget_curve": {"synthetic": True}}) is True
    assert ui_theme.any_synthetic_dataset(None, {}, {"dataset_kind": "real"}) is False
    assert ui_theme.any_synthetic_dataset() is False


def test_gauge_is_predictor_authoritative_over_display_tier():
    # Predictor says uncertain (its own band); the 1x10 display band alone
    # would call 0.70 likely_depressed. Colour must follow the predictor.
    gauge = ui_theme.gauge_for_result(
        {"depression_prob": 0.70, "depression_label": "uncertain", "status": "ok"},
        display_tier="1x10s",
    )
    assert gauge["label"] == "uncertain"
    assert gauge["color"] == ui_theme.MUTED
    assert gauge["band_source"] == "predictor_label"

    # Explicit predictor tier present wins over display tier.
    tiered = ui_theme.gauge_for_result(
        {"depression_prob": 0.70, "depression_label": "likely_depressed", "tier": "1x5s"},
        display_tier="1x10s",
    )
    assert tiered["label"] == "uncertain"  # 0.70 inside [0.28, 0.72]
    assert tiered["band_source"] == "predictor_tier"

    # Explicit predictor band wins.
    banded = ui_theme.gauge_for_result(
        {"depression_prob": 0.70, "uncertain_band": [0.30, 0.80]}, display_tier="1x10s"
    )
    assert banded["label"] == "uncertain" and banded["band_source"] == "predictor_band"

    # No predictor label/tier: display-tier fallback still works.
    fallback = ui_theme.gauge_for_result({"depression_prob": 0.70}, display_tier="1x10s")
    assert fallback["label"] == "likely_depressed"
    assert fallback["band_source"] == "display_tier"

    # No probability: always unknown, even with a stale label present.
    none_gauge = ui_theme.gauge_for_result(
        {"depression_prob": None, "depression_label": "uncertain"}, display_tier="1x5s"
    )
    assert none_gauge["label"] == "unknown" and none_gauge["prob_display"] == "—"


def test_format_result_float_guards_never_raise():
    mod = _load_app_module()
    view = mod.format_result_for_display(
        {
            "status": "ok",
            "depression_prob": "not-a-number",
            "confidence": [0.5],
            "phq8_regression": {"bad": True},
            "depression_label": "uncertain",
            "model_name": "x",
            "sentiment": {"valence": "bad", "arousal": None, "label": "neutral"},
            "features": {"duration_s": "bad"},
        }
    )
    assert view["has_model"] is False
    assert view["depression_prob_display"] == "—"
    assert view["confidence_display"] == "—"
    assert view["phq8_regression"] is None
    assert view["sentiment_valence_display"] == "—"


def test_artifact_paths_repo_first_then_env_override(tmp_path):
    mod = _load_app_module()
    repo_train = tmp_path / "outputs" / "parallel_training"
    repo_train.mkdir(parents=True)
    (repo_train / "metrics.json").write_text('{"dataset_kind": "SYNTHETIC"}', encoding="utf-8")
    (repo_train / "gate_decision.json").write_text('{"decision": "classical_only"}', encoding="utf-8")
    ext_root = tmp_path / "ext_artifacts"
    ext_train = ext_root / "outputs" / "parallel_training"
    ext_train.mkdir(parents=True)
    (ext_train / "metrics.json").write_text('{"dataset_kind": "REAL"}', encoding="utf-8")
    (ext_train / "checkpoint.jsonl").write_text('{"status": "done"}\n', encoding="utf-8")

    paths = mod._train_artifact_paths(project_root=tmp_path, env={})
    assert paths["metrics"] == repo_train / "metrics.json"
    assert paths["gate"] == repo_train / "gate_decision.json"
    assert paths["checkpoint"] is None

    env = {"DAIC_UI_ARTIFACT_ROOT": str(ext_root)}
    paths_env = mod._train_artifact_paths(project_root=tmp_path, env=env)
    # Repo-relative wins over the env override, consistently.
    assert paths_env["metrics"] == repo_train / "metrics.json"
    # Env override supplies what the repo lacks.
    assert paths_env["checkpoint"] == ext_train / "checkpoint.jsonl"

    # Manifest discovery in a tmp repo layout.
    manifest = tmp_path / "data" / "processed" / "extraction_manifest.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"participant_id": 300, "status": "done"}\n', encoding="utf-8")
    assert mod._manifest_path(project_root=tmp_path, env={}) == manifest


def test_no_hardcoded_tmp_paths_and_no_dead_format_percent():
    app_source = (APP_DIR / "streamlit_app.py").read_text(encoding="utf-8")
    assert "/tmp/opencode" not in app_source
    assert "DAIC_UI_ARTIFACT_ROOT" in app_source
    assert not hasattr(ui_theme, "format_percent")


def test_count_jsonl_delegates_to_checkpoint_summary(tmp_path):
    mod = _load_app_module()
    ckpt = tmp_path / "checkpoint.jsonl"
    ckpt.write_text(
        '{"status": "done", "dataset_kind": "SYNTHETIC"}\n'
        '{"status": "done"}\n'
        '{"status": "error"}\n'
        "not json\n\n",
        encoding="utf-8",
    )
    counted = mod._count_jsonl(ckpt)
    assert counted["present"] is True
    assert counted["total"] == 3 and counted["done"] == 2 and counted["error"] == 1
    assert counted["synthetic"] is True
    missing = mod._count_jsonl(tmp_path / "nope.jsonl")
    assert missing["present"] is False and missing["total"] == 0


# --------------------------------------------------------------------------
# Micro-fix round 2 residuals: AUC provenance, gauge caption honesty,
# malformed-band / unhashable-pid crash guards, dead _candidates wrapper
# --------------------------------------------------------------------------
def test_metrics_summary_auc_provenance_deep_labelled_classical_as_is():
    # Deep-only fixture: must render explicitly labelled 'deep AUC'.
    deep_only = {"dataset_kind": "SYNTHETIC", "deep_dev_auc": 0.812, "gate": {"deep_dev_auc": 0.812}}
    summary = ui_theme.format_metrics_summary(deep_only)
    assert "deep AUC 0.812" in summary
    assert ui_theme.headline_auc(deep_only) == (pytest.approx(0.812), "deep")

    # Budget-curve (classical basis) wins over the deep fallback when no
    # classical keys are present.
    budget_vs_deep = {
        "deep_dev_auc": 0.60,
        "rows": [{"budget": "full", "roc_auc_mean": 0.71}],
    }
    assert "AUC 0.710" in ui_theme.format_metrics_summary(budget_vs_deep)
    assert "deep AUC" not in ui_theme.format_metrics_summary(budget_vs_deep)
    assert ui_theme.headline_auc(budget_vs_deep)[1] == "budget_curve"

    # Classical fixture unchanged: plain 'AUC …', no deep label.
    classical = {"dataset_kind": "SYNTHETIC", "classical_dev_auc_full_oof": 0.9911, "deep_dev_auc": None}
    classical_summary = ui_theme.format_metrics_summary(classical)
    assert "AUC 0.991" in classical_summary and "deep AUC" not in classical_summary
    assert ui_theme.headline_auc(classical)[1] == "classical"


def test_gauge_caption_states_band_source_both_branches():
    # Label-derived branch: colour follows predictor label, printed band is
    # the display tier — caption must say exactly that.
    label_gauge = ui_theme.gauge_for_result(
        {"depression_prob": 0.70, "depression_label": "uncertain"}, display_tier="1x10s"
    )
    assert label_gauge["band_source"] == "predictor_label"
    caption = ui_theme.gauge_caption(label_gauge)
    assert "band_source=predictor_label" in caption
    assert "Colour follows predictor label" in caption
    assert "band shown is display tier" in caption
    assert "[0.32, 0.68]" in caption

    # Predictor-band branch: printed band IS the predictor band.
    band_gauge = ui_theme.gauge_for_result(
        {"depression_prob": 0.70, "uncertain_band": [0.30, 0.80]}, display_tier="1x10s"
    )
    assert band_gauge["band_source"] == "predictor_band"
    band_caption = ui_theme.gauge_caption(band_gauge)
    assert "band_source=predictor_band" in band_caption
    assert "[0.30, 0.80]" in band_caption

    # Display fallback branch + app-view key compatibility (gauge_band_source).
    fallback = ui_theme.gauge_for_result({"depression_prob": 0.70}, display_tier="1x10s")
    assert "band_source=display_tier" in ui_theme.gauge_caption(fallback)
    view_style = {"gauge_band_source": "predictor_label", "band_label": "uncertain", "display_band_display": "[0.32, 0.68]"}
    assert "band_source=predictor_label" in ui_theme.gauge_caption(view_style)


def test_malformed_band_string_does_not_raise():
    assert ui_theme._coerce_band("x-y") is None
    assert ui_theme._coerce_band("[x, y]") is None
    assert ui_theme._coerce_band("") is None
    # Caller falls back to the tier band, no exception.
    view = ui_theme.prob_to_band(0.70, "1x10s", band="x-y")
    assert view["band"] == (0.32, 0.68) and view["label"] == "likely_depressed"
    gauge = ui_theme.gauge_for_result(
        {"depression_prob": 0.70, "depression_label": "likely_depressed", "uncertain_band": "x-y"},
        display_tier="1x10s",
    )
    assert gauge["label"] == "likely_depressed"  # fell through to label, no raise


def test_manifest_unhashable_pid_counted_as_is_no_crash():
    records = [
        {"participant_id": [300], "status": "done"},
        {"participant_id": {"id": 301}, "status": "error"},
        {"participant_id": 302, "status": "error"},
        {"participant_id": "302", "status": "done"},  # str/int cast together
        {"participant_id": True, "status": "done"},  # bool pid: invalid, as-is
        {"status": "done"},  # missing pid: as-is
    ]
    summary = ui_theme.summarize_manifest_records(records)  # must not raise
    # Valid pid 302 deduped (latest done); 4 invalid/missing counted as-is.
    assert summary["raw_total"] == 6
    assert summary["total"] == 5
    assert summary["done"] == 4  # list-pid, 302-latest, bool-pid, missing-pid
    assert summary["error"] == 1  # dict-pid


def test_dead_candidates_wrapper_removed():
    mod = _load_app_module()
    assert not hasattr(mod, "_candidates")
    assert hasattr(mod, "_artifact_candidates")


# --------------------------------------------------------------------------
# Micro-fix round 3: OverflowError / non-finite guards (corrupt artifacts)
# --------------------------------------------------------------------------
def test_as_float_overflow_and_nonfinite_return_none():
    assert ui_theme._as_float(10**400) is None
    assert ui_theme._as_float(float("inf")) is None
    assert ui_theme._as_float(float("-inf")) is None
    assert ui_theme._as_float(float("nan")) is None
    assert ui_theme._as_float("inf") is None
    assert ui_theme._as_float("1e999") is None
    assert ui_theme._as_float(0.5) == pytest.approx(0.5)


def test_overflow_paths_coerce_band_and_headline_auc_no_raise():
    # List-path band with a huge int (float(10**400) OverflowError formerly).
    assert ui_theme._coerce_band([10**400, 0.72]) is None
    assert ui_theme._coerce_band([0.28, float("inf")]) is None
    assert ui_theme._coerce_band("1e999, 0.72") is None
    view = ui_theme.prob_to_band(0.70, "1x10s", band=[10**400, 0.72])
    assert view["band"] == (0.32, 0.68)  # fell back to tier band

    # AUC paths via _first_number/headline_auc.
    assert ui_theme.headline_auc({"roc_auc": 10**400}) == (None, "")
    assert ui_theme.headline_auc({"classical_dev_auc_full_oof": float("inf")}) == (None, "")
    assert ui_theme.headline_auc({"rows": [{"budget": "full", "roc_auc_mean": 10**400}]}) == (None, "")
    # Sane fallback: a later valid key still wins after an overflow value.
    mixed = ui_theme.headline_auc({"classical_dev_auc_full_oof": 10**400, "deep_dev_auc": 0.8})
    assert mixed == (pytest.approx(0.8), "deep")
    assert "deep AUC 0.800" in ui_theme.format_metrics_summary(mixed_metrics(mixed))


def mixed_metrics(pair):
    return {"deep_dev_auc": pair[0]}


def test_prob_inf_nan_clamping_no_raise():
    for bad in (float("inf"), float("-inf"), float("nan"), 10**400, "inf"):
        assert ui_theme.clamp_probability(bad) is None
        assert ui_theme.band_label(bad) == "unknown"
        gauge = ui_theme.gauge_for_prob(bad, "pooled")
        assert gauge["is_unknown"] is True and gauge["percent"] == 0.0
    assert ui_theme.tier_for_duration(float("inf")) == "pooled"
    assert ui_theme.tier_for_duration(10**400) == "pooled"
    assert ui_theme.cap_gauge_percent(float("inf")) == 0.0
    assert ui_theme.cap_gauge(5.0, cap_gb=10**400)["cap_gb"] == ui_theme.CAP_GB


def test_manifest_nonfinite_byte_fields_skipped_and_counted():
    records = [
        {"participant_id": 300, "status": "done", "total_extracted_bytes": 10**400, "cumulative_extracted_bytes": float("inf")},
        {"participant_id": 301, "status": "done", "total_extracted_bytes": "inf", "cumulative_extracted_bytes": 2_000_000_000},
        {"participant_id": 302, "status": "done", "cumulative_extracted_bytes": "nan"},
        {"participant_id": 303, "status": "error", "total_extracted_bytes": float("nan")},
    ]
    summary = ui_theme.summarize_manifest_records(records)  # must not raise
    assert summary["done"] == 3 and summary["error"] == 1 and summary["total"] == 4
    # Finite cumulative maximum wins; unusable byte fields counted, skipped.
    assert summary["extracted_bytes"] == 2_000_000_000
    assert summary["extracted_gb"] == pytest.approx(2.0)
    assert summary["ignored_byte_fields"] == 5

    # Fallback sum path (no finite cumulative): per-record totals are
    # finite-filtered by _record_extracted_bytes via _as_float.
    fallback = ui_theme.summarize_manifest_records(
        [
            {"participant_id": 300, "status": "done", "total_extracted_bytes": 10**400},
            {"participant_id": 301, "status": "done", "total_extracted_bytes": 1_500_000_000},
        ]
    )
    assert fallback["extracted_bytes"] == 1_500_000_000
    assert fallback["ignored_byte_fields"] == 1


def test_app_safe_float_overflow_residual_via_display_path():
    # Residual from round 3: app-level _safe_float must not raise on
    # OverflowError / non-finite crafted prob/confidence/PHQ values.
    mod = _load_app_module()
    # Normal values unchanged.
    assert mod._safe_float(0.5) == pytest.approx(0.5)
    assert mod._safe_float("0.25") == pytest.approx(0.25)
    assert mod._safe_float(True) is None
    assert mod._safe_float("x") is None
    assert mod._safe_float(None) is None
    # Crafted overflow / non-finite values -> None, no raise.
    for bad in (10**400, float("inf"), float("-inf"), float("nan"), "inf", "1e999"):
        assert mod._safe_float(bad) is None

    view = mod.format_result_for_display(
        {
            "status": "ok",
            "depression_prob": 10**400,
            "confidence": "inf",
            "phq8_regression": 10**400,
            "depression_label": "uncertain",
            "model_name": "crafted",
            "sentiment": {"valence": float("nan"), "arousal": "inf", "label": "neutral"},
            "features": {"duration_s": 10**400},
        }
    )
    assert view["has_model"] is False  # prob degraded to None -> honest no-model display
    assert view["depression_prob"] is None
    assert view["depression_prob_display"] == "—"
    assert view["confidence"] is None and view["confidence_display"] == "—"
    assert view["phq8_regression"] is None
    assert view["sentiment_valence_display"] == "—"
