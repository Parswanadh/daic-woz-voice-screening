"""Tests for Agent 4 deep audio + text sentiment.

Must pass with NO torch/transformers/librosa installed (the host case).
Heavy-dep tests either skip or assert the graceful-degradation error type.
Run: python -m pytest tests/test_deep.py -q   (from project root)
"""
import csv
import json
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))
sys.path.insert(0, str(PROJECT_ROOT))

import deep_audio  # noqa: E402
import text_sentiment  # noqa: E402

try:
    import numpy as np
except ImportError:  # pure-python text tests must still run on a bare interpreter
    np = None


def _need_np():
    if np is None:
        pytest.skip("numpy absent (mel/contract tests need it; text tests still run)")


def _write_tone_wav(path: Path, freq=220.0, seconds=1.0, sr=16000):
    import math
    frames = b"".join(
        struct.pack("<h", int(0.5 * math.sin(2 * math.pi * freq * (i / sr)) * 32767))
        for i in range(int(seconds * sr)))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(frames)
    return path


# ---------------------------------------------------------------- imports
def test_modules_import_without_heavy_deps():
    assert hasattr(deep_audio, "predict_audio")
    assert hasattr(deep_audio, "log_mel_spectrogram")
    assert hasattr(text_sentiment, "predict_transcript_sentiment")
    b = deep_audio.available_backends()
    for k in ("numpy", "torch", "transformers", "sklearn"):
        assert k in b and isinstance(b[k], bool)
    assert "facebook/wav2vec2-base" in b["embedding_model_ids"]
    assert "microsoft/wavlm-base-plus" in b["embedding_model_ids"]


def test_torch_cnn_raises_clear_error_when_absent():
    if deep_audio.HAS_TORCH:
        pytest.skip("torch installed; absence-path not applicable")
    with pytest.raises(deep_audio.OptionalDependencyError, match="PyTorch is optional"):
        deep_audio.build_mel_cnn()
    with pytest.raises(deep_audio.OptionalDependencyError):
        deep_audio.MelCNN()


# ---------------------------------------------------------------- mel
def test_mel_shape_and_finiteness(tmp_path):
    _need_np()
    wav = _write_tone_wav(tmp_path / "tone.wav")
    y, sr = deep_audio.load_wav_mono(str(wav))
    assert sr == 16000 and len(y) > 8000
    mel = deep_audio.log_mel_spectrogram(y, sr=sr)
    assert mel.shape[0] == deep_audio.DEFAULT_N_MELS
    assert mel.shape[1] >= 10
    assert np.all(np.isfinite(mel))
    stats = deep_audio.mel_stats_vector(mel)
    assert stats.shape == (3 * deep_audio.DEFAULT_N_MELS + 4,)


def test_mel_short_and_silent_audio():
    _need_np()
    mel = deep_audio.log_mel_spectrogram(np.zeros(100, dtype=np.float32), sr=16000)
    assert mel.shape[0] == deep_audio.DEFAULT_N_MELS and mel.shape[1] >= 1
    assert np.all(np.isfinite(mel))


def test_fb_shape():
    _need_np()
    fb = deep_audio.mel_filterbank()
    assert fb.shape == (deep_audio.DEFAULT_N_MELS, 513)


# ---------------------------------------------------------------- text sentiment
def test_text_sentiment_positive_negative_neutral():
    pos = text_sentiment.score_text("I am very happy and excited about this wonderful day!")
    neg = text_sentiment.score_text("I feel sad, tired and hopeless about everything")
    neu = text_sentiment.score_text("The meeting is at three o'clock in room twelve")
    assert pos["valence"] > 0.15 and pos["label"] == "positive"
    assert neg["valence"] < -0.15 and neg["label"] == "negative"
    assert abs(neu["valence"]) < 0.15 and neu["label"] == "neutral"
    for d in (pos, neg, neu):
        assert d["modality"] == "text" and d["source"] == "text_lexicon"
        assert "arousal_proxy" in d and 0.0 <= d["arousal_proxy"] <= 1.0


def test_text_negation_and_intensifier():
    not_happy = text_sentiment.score_text("I am not happy at all")
    plain_happy = text_sentiment.score_text("I am happy")
    very_happy = text_sentiment.score_text("I am very very happy")
    assert not_happy["valence"] < 0 < plain_happy["valence"] <= very_happy["valence"]


def test_transcript_participant_only_aggregation():
    utts = [
        {"speaker": "Ellie", "text": "That sounds wonderful and amazing!"},
        {"speaker": "Participant", "text": "I feel sad and hopeless."},
        {"speaker": "Participant", "text": "I am so tired all the time."},
        {"speaker": "Ellie", "text": "Great, great, fantastic!"},
    ]
    doc = text_sentiment.predict_transcript_sentiment(utts)
    assert doc["n_utterances"] == 4 and doc["n_participant_utterances"] == 2
    assert doc["valence"] < -0.1 and doc["label"] == "negative"
    assert doc["modality"] == "text"
    # fusion adapter keeps text provenance obvious
    contract_sent = text_sentiment.to_contract_sentiment(doc)
    assert set(contract_sent) == {"valence", "arousal", "label"}
    feats = text_sentiment.sentiment_features_for_fusion(doc)
    assert feats["text_valence"] == doc["valence"]
    assert all(k.startswith("text_") for k in feats)


def test_transcript_csv_loader(tmp_path):
    p = tmp_path / "300_TRANSCRIPT.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Speaker", "StartTime", "StopTime", "Text"])
        w.writerow(["Ellie", 0.0, 1.0, "How are you feeling today?"])
        w.writerow(["Participant", 1.0, 3.0, "I feel terrible and exhausted"])
    doc = text_sentiment.predict_transcript_sentiment(text_sentiment.load_transcript_csv(str(p)))
    assert doc["n_participant_utterances"] == 1 and doc["valence"] < 0


def test_distilbert_backend_degrades_to_lexicon_when_absent():
    try:
        import transformers  # noqa: F401
        pytest.skip("transformers installed; would need network/cache to load model")
    except ImportError:
        pass
    out = text_sentiment.score_text("I am happy and excited", backend="auto")
    assert out["source"] == "text_lexicon" and "fallback_reason" in out
    assert out["valence"] > 0
    one = text_sentiment.DistilBERTSentiment()
    result, reason = one.try_predict("anything")
    assert result is None and "lexicon" in reason.lower()


# ---------------------------------------------------------------- contract
def test_predict_audio_contract_dict(tmp_path):
    _need_np()
    wav = _write_tone_wav(tmp_path / "tone.wav")
    out = deep_audio.predict_audio(str(wav))
    assert set(out) == {"depression_prob", "depression_label", "phq8_regression",
                        "sentiment", "confidence", "model_name", "disclaimer"}
    assert 0.0 <= out["depression_prob"] <= 1.0
    assert out["depression_label"] in ("likely_depressed", "likely_not_depressed", "uncertain")
    assert set(out["sentiment"]) == {"valence", "arousal", "label"}
    assert -1.0 <= out["sentiment"]["valence"] <= 1.0
    assert 0.0 <= out["sentiment"]["arousal"] <= 1.0
    assert 0.0 <= out["confidence"] <= 1.0
    assert out["disclaimer"] == "Research screening only — not medical diagnosis."
    if not deep_audio.HAS_TORCH:
        # honest labelling of the untrained path
        assert "heuristic" in out["model_name"] and out["confidence"] <= 0.35


def test_predict_audio_with_stub_model(tmp_path):
    _need_np()
    wav = _write_tone_wav(tmp_path / "tone.wav")

    class Stub:
        def predict_from_mel(self, mel):
            assert mel.shape[0] == deep_audio.DEFAULT_N_MELS
            return {"depression_prob": 0.9, "depression_label": "likely_depressed",
                    "phq8_regression": 17.0,
                    "sentiment": {"valence": -0.4, "arousal": 0.3, "label": "negative"},
                    "confidence": 0.8, "model_name": "stub/test",
                    "disclaimer": deep_audio.DISCLAIMER}
    out = deep_audio.predict_audio(str(wav), model=Stub())
    assert out["depression_prob"] == 0.9 and out["phq8_regression"] == 17.0
    assert out["model_name"] == "stub/test"


def test_frozen_extractor_try_extract_never_crashes_import_or_call(tmp_path):
    _need_np()
    ext = deep_audio.FrozenEmbeddingExtractor()
    assert ext.model_id == "facebook/wav2vec2-base"
    if deep_audio.HAS_TRANSFORMERS:
        pytest.skip("transformers installed; extract may attempt a download")
    wav = _write_tone_wav(tmp_path / "tone.wav")
    emb, reason = ext.try_extract(str(wav))
    assert emb is None and reason and "mel" in reason.lower()  # documents fallback


def test_frozen_extractor_pooling_with_stub_model(tmp_path):
    """Block 8/10 pooling + 10s chunking, verified without any download."""
    if not deep_audio.HAS_TORCH:
        pytest.skip("torch absent (stub model needs torch tensors)")
    _need_np()
    import torch
    from types import SimpleNamespace

    wav = _write_tone_wav(tmp_path / "tone.wav", seconds=1.0)
    calls = {"n": 0}

    class StubProcessor:
        def __call__(self, seg, sampling_rate=None, return_tensors=None):
            return {"input_values": torch.zeros(1, len(seg))}

    class StubModel:
        def __call__(self, input_values=None, output_hidden_states=False):
            calls["n"] += 1
            assert output_hidden_states is True  # pool_layers=(8,10) path
            states = tuple(torch.full((1, 5, 4), float(i)) for i in range(13))
            return SimpleNamespace(last_hidden_state=states[-1], hidden_states=states)

    ext = deep_audio.FrozenEmbeddingExtractor()
    ext._processor, ext._model = StubProcessor(), StubModel()
    emb = ext.extract(str(wav))
    assert emb.shape == (4,)
    # mean of blocks 8 and 10 == 9.0 everywhere
    assert np.allclose(emb, 9.0)
    assert ext.window_s == 10.0 and ext.pool_layers == (8, 10)


def test_missing_wav_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        deep_audio.predict_audio("/nonexistent/nope.wav")


# ---------------------------------------------------------------- utils
def test_participant_split_disjoint_and_deterministic():
    ids = [f"P{i}" for i in range(20)] * 3
    a = deep_audio.group_participant_split(ids, seed=0)
    b = deep_audio.group_participant_split(ids, seed=0)
    assert a == b
    tr, va, te = a
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert set(tr) | set(va) | set(te) == {f"P{i}" for i in range(20)}


def test_early_stopper():
    s = deep_audio.EarlyStopper(patience=2, mode="max")
    assert s.update(0.5) is False
    assert s.update(0.6) is False and s.best_epoch == 1
    assert s.update(0.55) is False
    assert s.update(0.54) is True


# ---------------------------------------------------------------- training smoke
def test_train_deep_synthetic_smoke(tmp_path):
    metrics = tmp_path / "metrics_deep.json"
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "train_deep.py"),
           "--synthetic", "--n-participants", "12", "--segments-per-participant", "2",
           "--epochs", "2", "--out", str(metrics)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    data = json.loads(metrics.read_text())
    assert data["status"] in ("ok", "unavailable")  # unavailable only if sklearn+torch both absent
    if data["status"] == "ok":
        assert data["synthetic"] is True and data["participant_level"] is True
        assert data["split"]["overlap_between_splits"] is False if "overlap_between_splits" in data["split"] else data["overlap_between_splits"] is False
        assert data["metrics"]["n_participants"] >= 1
        assert data["backend"] is not None
