"""W2-B serving-hygiene tests for ``src.evaluation.predictor``.

Regressions covered (A3 latency findings, analysis_v2/latency_benchmark.md):
1. No per-call joblib reload: the resolver must NOT pass ``model_path=`` to
   classical ``predict_audio`` (that bypasses the module-level mtime cache).
   Mocked cache-simulation asserts exactly 1 load over 3 predicts.
2. Discarded deep heuristic probe skipped entirely when no trained deep
   artifact/marker exists (0 deep predict calls), and never called twice
   via canonical+bare module twins when a probe IS allowed (1 call).
3. Trained-flag detection: explicit flags win, artifacts/marker gate the
   probe, unknown => untrained (fail-safe).
4. CONTRACT keys/types/disclaimer + uncertain band [0.35, 0.65] preserved.

Lightweight: fakes for the mocked tests; the one real-classical test uses
the existing tiny ``models/classical.joblib`` on a synthetic wav and skips
cleanly when that artifact (or sklearn) is absent.
Run:  python -m pytest tests/test_predictor_hygiene.py -v
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.evaluation import predictor as pred  # noqa: E402

CONTRACT_KEYS = {
    "depression_prob",
    "depression_label",
    "phq8_regression",
    "sentiment",
    "confidence",
    "model_name",
    "disclaimer",
}

HEURISTIC_RESULT = {
    "depression_prob": 0.5,
    "depression_label": "uncertain",
    "phq8_regression": None,
    "sentiment": {"valence": 0.0, "arousal": 0.5, "label": "neutral"},
    "confidence": 0.35,
    "model_name": "deep_audio/heuristic-untrained-fallback",
    "disclaimer": pred.DISCLAIMER,
}


def _contract(prob, model_name, **extra):
    out = {
        "depression_prob": prob,
        "depression_label": pred.label_for_prob(prob),
        "phq8_regression": None,
        "sentiment": {"valence": 0.1, "arousal": 0.4, "label": "neutral"},
        "confidence": max(prob, 1.0 - prob),
        "model_name": model_name,
        "disclaimer": pred.DISCLAIMER,
    }
    out.update(extra)
    return out


def _fake_classical(monkeypatch, prob=0.9, label=None):
    """Classical fake replicating the real cache semantics.

    ``model_path is not None`` => direct load (per-call reload, loads+=1);
    otherwise the (path, mtime, size)-style cache loads once.  If the
    resolver regresses to passing ``model_path=``, loads becomes 3.
    """
    sim = {"loads": 0, "predict_calls": 0, "model_paths_seen": [], "cache": {}}

    def predict_audio(wav_path, classifier=None, model_path=None):
        sim["predict_calls"] += 1
        sim["model_paths_seen"].append(model_path)
        if model_path is not None:
            sim["loads"] += 1  # DepressionClassifier.load direct (cache bypass)
        elif "classical.joblib" not in sim["cache"]:
            sim["loads"] += 1  # _load_default_classifier first (cached) load
            sim["cache"]["classical.joblib"] = object()
        out = _contract(prob, "classical_fake")
        if label is not None:
            out["depression_label"] = label  # simulate a tier-band label leak
        return out

    mod = types.ModuleType("src.models.classical")
    mod.predict_audio = predict_audio
    monkeypatch.setitem(sys.modules, "src.models.classical", mod)
    monkeypatch.setitem(sys.modules, "classical", mod)
    return mod, sim


def _fake_deep(monkeypatch, result, *, bare_twin=False, **mod_attrs):
    calls = {"n": 0}

    def predict_audio(wav_path):
        calls["n"] += 1
        return dict(result)

    mod = types.ModuleType("src.models.deep_audio")
    mod.predict_audio = predict_audio
    for key, value in mod_attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, "src.models.deep_audio", mod)
    if bare_twin:
        # A *separate* bare-name object for the same file (the old bug):
        # the resolver must never call this one.
        twin_calls = {"n": 0}

        def twin_predict(wav_path):
            twin_calls["n"] += 1
            return dict(result)

        twin = types.ModuleType("deep_audio")
        twin.predict_audio = twin_predict
        monkeypatch.setitem(sys.modules, "deep_audio", twin)
        return mod, calls, twin_calls
    monkeypatch.setitem(sys.modules, "deep_audio", mod)
    return mod, calls, calls


def _empty_models(monkeypatch, tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(pred, "MODELS_DIR", models_dir)
    return models_dir


@pytest.fixture()
def wav(tmp_path):
    return pred.make_synthetic_wav(tmp_path / "hygiene.wav", seconds=1.0, seed=3)


# --------------------------------------------------------------------------
# 1. No per-call reload (mocked joblib-load counting)
# --------------------------------------------------------------------------
def test_no_per_call_reload_loads_once_over_3_predicts(monkeypatch, tmp_path, wav):
    _, sim = _fake_classical(monkeypatch)
    _, deep_calls, _ = _fake_deep(monkeypatch, HEURISTIC_RESULT)
    _empty_models(monkeypatch, tmp_path)

    results = [pred.predict_audio(wav) for _ in range(3)]

    assert sim["predict_calls"] == 3
    assert sim["loads"] == 1, f"expected 1 cached load over 3 predicts, got {sim['loads']}"
    assert sim["model_paths_seen"] == [None, None, None], (
        "resolver must never pass model_path= (bypasses the mtime cache)"
    )
    assert deep_calls["n"] == 0
    assert all(r["status"] == "ok" and r["model_name"] == "classical_fake" for r in results)


def test_call_predict_never_passes_model_path():
    seen = {}

    def fn(wav_path, classifier=None, model_path=None):
        seen["model_path"] = model_path
        return _contract(0.9, "x")

    pred._call_predict(fn, Path("a.wav"), None)
    assert seen["model_path"] is None


# --------------------------------------------------------------------------
# 2. Deep heuristic probe skipped / single canonical call
# --------------------------------------------------------------------------
def test_heuristic_called_zero_times_when_no_deep_artifact(monkeypatch, tmp_path, wav):
    _fake_classical(monkeypatch)
    _, deep_calls, _ = _fake_deep(monkeypatch, HEURISTIC_RESULT)
    _empty_models(monkeypatch, tmp_path)  # no deep artifact, fake has no TRAINED marker

    result = pred.predict_audio(wav)

    assert deep_calls["n"] == 0
    assert result["status"] == "ok"
    assert result["model_name"] == "classical_fake"


def test_deep_probe_called_once_canonical_only_when_artifact_present(monkeypatch, tmp_path, wav):
    _fake_classical(monkeypatch, prob=0.9)
    _, deep_calls, twin_calls = _fake_deep(
        monkeypatch, _contract(0.8, "deep_audio/mel-cnn-v1", trained=True), bare_twin=True
    )
    models_dir = _empty_models(monkeypatch, tmp_path)
    (models_dir / "deep_audio.joblib").write_bytes(b"x")  # trained deep artifact

    result = pred.predict_audio(wav)

    assert deep_calls["n"] == 1, "canonical deep probe exactly once"
    assert twin_calls["n"] == 0, "bare deep_audio twin must never be called"
    assert result["status"] == "ok"
    assert "late_fusion" in result["model_name"]
    assert result["depression_prob"] == pytest.approx(0.85)


def test_deep_artifact_present_but_heuristic_result_discarded(monkeypatch, tmp_path, wav):
    _fake_classical(monkeypatch, prob=0.9)
    _, deep_calls, _ = _fake_deep(monkeypatch, HEURISTIC_RESULT)
    models_dir = _empty_models(monkeypatch, tmp_path)
    (models_dir / "deep_audio.pt").write_bytes(b"x")

    result = pred.predict_audio(wav)

    assert deep_calls["n"] == 1  # probe allowed by artifact, called once...
    assert result["model_name"] == "classical_fake"  # ...but heuristic discarded
    assert result["depression_prob"] == pytest.approx(0.9)


def test_model_availability_single_canonical_deep_route(monkeypatch, tmp_path):
    _fake_classical(monkeypatch)
    _fake_deep(monkeypatch, HEURISTIC_RESULT)
    _empty_models(monkeypatch, tmp_path)

    avail = pred.model_availability()

    assert [r["module"] for r in avail["routes"]] == [
        "src.models.deep_audio",
        "src.models.classical",
        "src.models.text_sentiment",
    ]
    deep_route = avail["routes"][0]
    assert deep_route["available"] is False  # heuristic-only module is not a trained route
    assert deep_route["probe_allowed"] is False
    assert avail["any_available"] is True  # classical fake route


# --------------------------------------------------------------------------
# 3. Trained-flag detection branches
# --------------------------------------------------------------------------
def test_deep_trained_status_branches(tmp_path):
    empty = tmp_path / "m"
    empty.mkdir()
    plain = types.SimpleNamespace()  # no marker attrs

    allowed, _, _, marker = pred._deep_trained_status(plain, models_dir=empty)
    assert allowed is False and marker is None  # unknown => fail-safe untrained

    allowed, _, _, marker = pred._deep_trained_status(
        types.SimpleNamespace(TRAINED=True), models_dir=empty
    )
    assert allowed is True  # marker True allows probe without artifacts

    allowed, _, _, marker = pred._deep_trained_status(
        types.SimpleNamespace(has_trained_model=lambda: True), models_dir=empty
    )
    assert allowed is True

    (empty / "deep_audio.joblib").write_bytes(b"x")
    allowed, _, artifacts, marker = pred._deep_trained_status(plain, models_dir=empty)
    assert allowed is True and marker is None and [p.name for p in artifacts] == ["deep_audio.joblib"]

    allowed, _, _, marker = pred._deep_trained_status(
        types.SimpleNamespace(TRAINED=False), models_dir=empty
    )
    assert allowed is False  # explicit False vetoes artifacts

    classical_only = tmp_path / "classical_only"
    classical_only.mkdir()
    (classical_only / "classical.joblib").write_bytes(b"x")
    assert pred._find_deep_artifacts(classical_only) == []  # classical is NOT a deep artifact
    allowed, _, _, _ = pred._deep_trained_status(plain, models_dir=classical_only)
    assert allowed is False


def test_trained_flag_result_branches():
    trained_name = _contract(0.8, "deep_audio/mel-cnn-v1")
    heuristic_name = _contract(0.5, "deep_audio/heuristic-untrained-fallback")

    # Explicit flag wins over model_name, both ways.
    assert pred._deep_result_is_trained({"trained": True}, heuristic_name, probe_allowed=False) is True
    assert pred._deep_result_is_trained({"trained": False}, trained_name, probe_allowed=True) is False
    assert pred._deep_result_is_trained({"backend": "heuristic-untrained"}, trained_name, True) is False
    # No flag: heuristic name => untrained; clean name requires the pre-call gate.
    assert pred._deep_result_is_trained({}, heuristic_name, probe_allowed=True) is False
    assert pred._deep_result_is_trained({}, trained_name, probe_allowed=True) is True
    assert pred._deep_result_is_trained({}, trained_name, probe_allowed=False) is False  # unknown => fail-safe
    # Legacy helper (used by test_app_smoke) keeps working, flag-aware.
    assert pred._is_untrained_heuristic(heuristic_name) is True
    assert pred._is_untrained_heuristic(trained_name, {"is_trained": True}) is False


# --------------------------------------------------------------------------
# Fix round 1: bare-twin adoption order, marker parsing, single-call
# _call_predict, bundle cache, tier-label correction
# --------------------------------------------------------------------------
def test_bare_twin_adopted_first_without_import(monkeypatch):
    """Bare-first process: pre-loaded bare twin must be adopted as canonical
    WITHOUT importing a second module object (import counter == 0 calls)."""
    import importlib

    bare = types.ModuleType("deep_audio")
    bare.predict_audio = lambda wav_path: _contract(0.5, "deep_audio/heuristic-untrained-fallback")
    monkeypatch.setitem(sys.modules, "deep_audio", bare)
    monkeypatch.delitem(sys.modules, "src.models.deep_audio", raising=False)

    calls = []
    orig_import = importlib.import_module

    def counting_import(name, *args, **kwargs):
        calls.append(name)
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", counting_import)
    got = pred._resolve_canonical_module("deep_audio")
    assert got is bare
    assert sys.modules["src.models.deep_audio"] is bare  # canonical alias present
    assert calls == [], f"resolver must not import when bare twin already loaded, got {calls}"


def test_marker_string_parsing_and_none_veto(tmp_path):
    for v in ("false", "0", "no", "False", " NO "):
        assert pred._parse_trained_marker(v) is False, v
    for v in ("true", "1", "yes", "True", " YES "):
        assert pred._parse_trained_marker(v) is True, v
    assert pred._parse_trained_marker(None) is False  # present None => veto (documented)
    assert pred._parse_trained_marker(True) is True
    assert pred._module_trained_marker(types.SimpleNamespace(TRAINED="false")) is False
    assert pred._module_trained_marker(types.SimpleNamespace(TRAINED="yes")) is True
    assert pred._module_trained_marker(types.SimpleNamespace(TRAINED=None)) is False
    assert pred._module_trained_marker(types.SimpleNamespace(has_trained_model=lambda: "false")) is False
    assert pred._module_trained_marker(types.SimpleNamespace()) is None  # missing => unknown
    # Payload flags are string-safe too (bool("false") bug).
    assert pred._explicit_trained_flag({"trained": "false"}) is False
    assert pred._explicit_trained_flag({"trained": "true"}) is True
    # String-False marker vetoes even a present artifact.
    models_dir = tmp_path / "m"
    models_dir.mkdir()
    (models_dir / "deep_audio.joblib").write_bytes(b"x")
    allowed, _, _, marker = pred._deep_trained_status(
        types.SimpleNamespace(TRAINED="false"), models_dir=models_dir
    )
    assert allowed is False and marker is False


def test_call_predict_transcript_once_and_internal_typeerror_not_retried():
    calls = {"transcript_fn": 0, "varkw": 0, "boom": 0, "seen_transcript": "unset"}

    def with_transcript(wav_path, transcript=None):
        calls["transcript_fn"] += 1
        calls["seen_transcript"] = transcript
        return {"ok": True}

    def kwargs_fn(wav_path, **kw):
        calls["varkw"] += 1
        calls["seen_transcript"] = kw.get("transcript")
        return {"ok": True}

    def boom(wav_path, transcript=None):
        calls["boom"] += 1
        raise TypeError("inside fn")

    assert pred._call_predict(with_transcript, Path("a.wav"), "hello") == {"ok": True}
    assert calls["transcript_fn"] == 1 and calls["seen_transcript"] == "hello"
    assert pred._call_predict(kwargs_fn, Path("a.wav"), "hi") == {"ok": True}
    assert calls["varkw"] == 1 and calls["seen_transcript"] == "hi"
    with pytest.raises(TypeError, match="inside fn"):
        pred._call_predict(boom, Path("a.wav"), "x")
    assert calls["boom"] == 1, "internal TypeError must propagate, never blind-retry"


class _FakeBundleEstimator:
    classes_ = [0, 1]

    def predict_proba(self, X):
        return [[0.2, 0.8]]


def test_bundle_cache_loads_once_and_reloads_on_change(monkeypatch, tmp_path, wav):
    pred._BUNDLE_CACHE.clear()
    loads = {"n": 0}

    def fake_load(path):
        loads["n"] += 1
        return {"model": _FakeBundleEstimator()}

    fake_joblib = types.ModuleType("joblib")
    fake_joblib.load = fake_load
    monkeypatch.setitem(sys.modules, "joblib", fake_joblib)

    bundle = tmp_path / "bundle.joblib"
    bundle.write_bytes(b"v1")
    features = {n: 0.0 for n in pred.FEATURE_NAMES}
    results = [pred._predict_with_bundle(bundle, features, wav) for _ in range(3)]
    assert loads["n"] == 1, f"bundle joblib loads over 3 calls: {loads['n']}"
    assert all(r["depression_prob"] == pytest.approx(0.8) for r in results)
    assert pred._load_bundle_cached(bundle) is pred._load_bundle_cached(bundle)
    assert loads["n"] == 1
    bundle.write_bytes(b"v2-longer-content")  # size change => new cache key
    pred._load_bundle_cached(bundle)
    assert loads["n"] == 2
    pred._BUNDLE_CACHE.clear()


def test_tier_label_corrected_to_pooled_band(monkeypatch, tmp_path, wav):
    # Unit: tier labels conflicting with the pooled band are corrected,
    # and no extra/debug key is added (CONTRACT keys exact).
    base_keys = set(pred.normalize_prediction(0.5, model_name="x"))
    out = pred.normalize_prediction(
        {"depression_prob": 0.5, "depression_label": "likely_depressed", "model_name": "classical"},
        model_name="x",
    )
    assert out["depression_label"] == "uncertain"
    assert set(out) == base_keys
    out = pred.normalize_prediction(
        {"depression_prob": 0.9, "depression_label": "uncertain", "model_name": "classical"},
        model_name="x",
    )
    assert out["depression_label"] == "likely_depressed"
    out = pred.normalize_prediction(
        {"depression_prob": 0.38, "depression_label": "likely_not_depressed", "model_name": "classical"},
        model_name="x",
    )
    assert out["depression_label"] == "uncertain"
    # Integration: fake classical p=0.5 claiming likely_depressed (its own
    # (0.4, 0.6) band style) must surface as pooled uncertain.
    _fake_classical(monkeypatch, prob=0.5, label="likely_depressed")
    _fake_deep(monkeypatch, HEURISTIC_RESULT)
    _empty_models(monkeypatch, tmp_path)
    result = pred.predict_audio(wav)
    assert result["depression_prob"] == pytest.approx(0.5)
    assert result["depression_label"] == "uncertain"


# --------------------------------------------------------------------------
# 4. Contract + uncertain band
# --------------------------------------------------------------------------
def test_uncertain_band_boundaries():
    assert pred.label_for_prob(0.34) == "likely_not_depressed"
    assert pred.label_for_prob(0.35) == "uncertain"  # [0.35, 0.65] pooled band, inclusive
    assert pred.label_for_prob(0.5) == "uncertain"
    assert pred.label_for_prob(0.65) == "uncertain"
    assert pred.label_for_prob(0.66) == "likely_depressed"
    for p in (0.35, 0.5, 0.65):
        assert pred.normalize_prediction(p, model_name="m")["depression_label"] == "uncertain"


def test_predict_uncertain_band_via_fake_classical(monkeypatch, tmp_path, wav):
    _fake_classical(monkeypatch, prob=0.5)
    _fake_deep(monkeypatch, HEURISTIC_RESULT)
    _empty_models(monkeypatch, tmp_path)
    result = pred.predict_audio(wav)
    assert result["depression_label"] == "uncertain"
    assert result["depression_prob"] == pytest.approx(0.5)


def test_contract_keys_types_on_synthetic_wav(monkeypatch, tmp_path, wav):
    _fake_classical(monkeypatch, prob=0.9)
    _fake_deep(monkeypatch, HEURISTIC_RESULT)
    _empty_models(monkeypatch, tmp_path)
    result = pred.predict_audio(wav)
    assert CONTRACT_KEYS <= set(result)
    assert result["disclaimer"] == pred.DISCLAIMER
    assert isinstance(result["depression_prob"], float) and 0.0 <= result["depression_prob"] <= 1.0
    assert isinstance(result["confidence"], float)
    assert isinstance(result["model_name"], str)
    assert result["depression_label"] in ("likely_depressed", "likely_not_depressed", "uncertain")
    sent = result["sentiment"]
    assert isinstance(sent["valence"], float) and isinstance(sent["arousal"], float)
    assert isinstance(sent["label"], str)


@pytest.mark.skipif(
    not (PROJECT_ROOT / "models" / "classical.joblib").is_file(),
    reason="models/classical.joblib absent; real-classical contract test skipped",
)
def test_contract_real_classical_joblib(tmp_path):
    """Real path: synthetic wav -> predictor -> CONTRACT via the cached loader."""
    pytest.importorskip("sklearn")
    from src.models import classical as cl_mod

    wav = pred.make_synthetic_wav(tmp_path / "real.wav", seconds=2.0, seed=5)
    counter = {"n": 0}
    orig_load = cl_mod.DepressionClassifier.load.__func__

    def _counting_load(cls, path):
        counter["n"] += 1
        return orig_load(cls, path)

    cl_mod.DepressionClassifier.load = classmethod(_counting_load)
    try:
        cl_mod._MODEL_CACHE.clear()
        results = [pred.predict_audio(wav) for _ in range(3)]
    finally:
        cl_mod.DepressionClassifier.load = classmethod(orig_load)

    assert counter["n"] == 1, f"real joblib loads over 3 predicts: {counter['n']} (cache bypass?)"
    for result in results:
        assert CONTRACT_KEYS <= set(result)
        assert result["disclaimer"] == pred.DISCLAIMER
        assert result["status"] == "ok"
        assert isinstance(result["depression_prob"], float)
        assert 0.0 <= result["depression_prob"] <= 1.0
        assert result["depression_label"] in ("likely_depressed", "likely_not_depressed", "uncertain")
        assert isinstance(result["sentiment"]["valence"], float)
