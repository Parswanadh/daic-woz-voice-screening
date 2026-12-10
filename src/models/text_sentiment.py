"""Text sentiment for DAIC-WOZ transcripts (Agent 4) -- TEXT modality only.

This module scores *words*. It is NOT speech sentiment (that is
``deep_audio.predict_audio``'s ``sentiment`` block, a spectral/energy
proxy), and text sentiment is NOT depression. Low/negative text valence
may co-occur with depressive symptoms, flat affect, or simply describing
a hard week; fusion (Agent 5) must keep the modalities labelled apart:

  - Speech: deep_audio -> {"valence", "arousal", "label"}  (contract)
  - Text:   here -> {"valence", "arousal_proxy", "label", "modality": "text", ...}

Backends:
  - ``lexicon`` (default): hand-built valence/arousal lexicon below, pure
    stdlib (re/math), negation + intensifier aware. Works offline with no
    downloads -- this is the guaranteed path.
  - ``distilbert`` (optional, lazy transformers): model id
    ``distilbert-base-uncased-finetuned-sst-2-english``. SST-2 gives
    positive/negative only -- no arousal -- so ``arousal_proxy`` then falls
    back to the lexicon arousal of the same text. If transformers or the
    model download is unavailable, ``backend="auto"``/``"distilbert"``
    degrade to the lexicon and report ``fallback_reason``; nothing is
    downloaded at import time.

Inference-time transcripts normally come from Whisper ASR run by the app
(Agent 5) on Participant audio only -- Ellie turns are dropped before ASR
scoring here too. If ASR/transcript is unavailable, fusion must degrade to
acoustic-only with lower confidence (deep_audio's heuristic already caps
confidence at 0.35); never substitute Ellie text to fill the gap.

Public interface for Agent 5:
  - ``score_text(text, backend="lexicon")`` -> per-utterance dict
  - ``predict_text_sentiment(text, ...)``  -> alias (single utterance)
  - ``predict_transcript_sentiment(utterances)`` -> document dict,
    Participant turns only (Ellie/interviewer turns excluded when speaker
    info is present). Utterances: list[str] or list[dict] with speaker/text
    keys (case-insensitive, DAIC transcript style).
  - ``load_transcript_csv(path)`` -> list[dict] (stdlib csv)
  - ``to_contract_sentiment(text_doc)`` -> CONTRACT-shaped speech-sentiment
    dict ``{"valence","arousal","label"}`` for drop-in fusion comparisons.
    NOTE: the returned dict is still TEXT-derived; keep ``modality`` from
    the source doc in your own fusion record.
  - ``sentiment_features_for_fusion(text_doc)`` -> flat numeric feature dict.
"""
from __future__ import annotations

import csv
import math
import re
from typing import Any, Iterable, Optional

DISTILBERT_MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"

# Valence lexicon: word -> score in [-1, 1] (VADER-flavoured polarity, hand-built).
VALENCE_LEXICON: dict[str, float] = {
    # positive
    "good": 0.6, "great": 0.8, "wonderful": 0.9, "amazing": 0.9, "excellent": 0.9,
    "happy": 0.8, "glad": 0.7, "joy": 0.8, "joyful": 0.8, "love": 0.8, "loved": 0.8,
    "enjoy": 0.7, "enjoyed": 0.7, "fun": 0.7, "excited": 0.8, "proud": 0.7,
    "grateful": 0.7, "thankful": 0.7, "calm": 0.5, "relaxed": 0.5, "peaceful": 0.6,
    "hopeful": 0.6, "hope": 0.5, "confident": 0.6, "strong": 0.5, "better": 0.5,
    "best": 0.8, "okay": 0.2, "ok": 0.2, "fine": 0.3, "nice": 0.6, "win": 0.7,
    "won": 0.6, "smile": 0.6, "laugh": 0.6, "laughed": 0.6, "brilliant": 0.8,
    "fantastic": 0.9, "awesome": 0.9, "super": 0.7, "perfect": 0.8, "alive": 0.5,
    "energetic": 0.6, "motivated": 0.6, "interested": 0.4, "curious": 0.4,
    # negative
    "bad": -0.6, "terrible": -0.9, "awful": -0.9, "horrible": -0.9, "worst": -0.9,
    "sad": -0.7, "unhappy": -0.7, "depressed": -0.8, "down": -0.4, "miserable": -0.9,
    "hopeless": -0.9, "worthless": -0.9, "alone": -0.6, "lonely": -0.7,
    "tired": -0.5, "exhausted": -0.7, "sleepy": -0.3, "empty": -0.7, "numb": -0.6,
    "anxious": -0.7, "anxiety": -0.7, "afraid": -0.7, "scared": -0.7, "worried": -0.6,
    "worry": -0.6, "stress": -0.6, "stressed": -0.6, "angry": -0.7, "mad": -0.6,
    "furious": -0.9, "hate": -0.8, "hated": -0.8, "pain": -0.7, "painful": -0.7,
    "hurt": -0.6, "suffer": -0.7, "suffering": -0.7, "cry": -0.6, "crying": -0.6,
    "tears": -0.5, "lost": -0.5, "failure": -0.7, "fail": -0.6, "failed": -0.6,
    "useless": -0.8, "stupid": -0.7, "dumb": -0.6, "boring": -0.5, "bored": -0.5,
    "sick": -0.6, "ill": -0.5, "dead": -0.8, "death": -0.7, "die": -0.7,
    "kill": -0.8, "panic": -0.8, "panicked": -0.8, "terrified": -0.9,
    "frustrated": -0.6, "annoying": -0.6, "annoyed": -0.6, "disappointed": -0.7,
    "ashamed": -0.7, "guilty": -0.6, "embarrassed": -0.6, "regret": -0.6,
    "trouble": -0.5, "harsh": -0.5, "rough": -0.4, "hard": -0.3, "difficult": -0.4,
    "black": -0.2, "dark": -0.3, "gloomy": -0.6, "bleak": -0.7, "flat": -0.3,
    "low": -0.3, "slow": -0.2, "weak": -0.5, "helpless": -0.8, "trapped": -0.7,
    "nope": -0.3, "no": -0.2, "never": -0.3, "cant": -0.4, "can't": -0.4,
    "won't": -0.3, "dont": -0.3, "don't": -0.3, "nothing": -0.4, "nobody": -0.4,
}

# Arousal lexicon (TEXT proxy only): word -> activation in [0, 1].
AROUSAL_LEXICON: dict[str, float] = {
    "excited": 0.95, "thrilling": 0.9, "thrilled": 0.9, "furious": 0.95,
    "angry": 0.85, "mad": 0.8, "panic": 0.9, "panicked": 0.9, "terrified": 0.95,
    "afraid": 0.8, "scared": 0.8, "anxious": 0.75, "anxiety": 0.75, "worried": 0.6,
    "happy": 0.7, "joy": 0.8, "joyful": 0.8, "love": 0.8, "amazing": 0.85,
    "wonderful": 0.7, "fantastic": 0.8, "awesome": 0.85, "great": 0.7,
    "calm": 0.15, "relaxed": 0.2, "peaceful": 0.15, "sleepy": 0.1, "tired": 0.25,
    "exhausted": 0.3, "bored": 0.15, "boring": 0.2, "sad": 0.35, "depressed": 0.3,
    "numb": 0.1, "empty": 0.2, "hopeless": 0.4, "down": 0.3, "low": 0.25,
    "energetic": 0.85, "alive": 0.7, "stress": 0.7, "stressed": 0.7,
    "frustrated": 0.65, "annoyed": 0.6, "crying": 0.55, "pain": 0.6, "painful": 0.55,
    "strong": 0.6, "motivated": 0.65, "proud": 0.6, "fun": 0.75, "laugh": 0.7,
    "laughed": 0.7, "smile": 0.5, "confident": 0.55, "hopeful": 0.5,
}

NEGATORS = {"not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
            "n't", "nt", "cannot", "can't", "cant", "won't", "wont", "don't", "dont",
            "isn't", "aren't", "wasn't", "weren't", "doesn't", "didn't", "haven't",
            "hasn't", "hadn't", "shouldn't", "wouldn't", "couldn't"}
INTENSIFIERS = {"very", "really", "so", "extremely", "totally", "totally", "really",
                "super", "absolutely", "quite", "hugely", "incredibly", "truly", "deeply"}
_TOKEN_RE = re.compile(r"[a-z']+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _label(valence: float) -> str:
    if valence >= 0.15:
        return "positive"
    if valence <= -0.15:
        return "negative"
    return "neutral"


def score_text_lexicon(text: str) -> dict:
    """Offline lexicon scoring. Returns valence/arousal_proxy/label/source."""
    tokens = _tokenize(text)
    raw_sum = 0.0
    arousal_vals: list[float] = []
    n_scored = 0
    for i, tok in enumerate(tokens):
        if tok not in VALENCE_LEXICON and tok not in AROUSAL_LEXICON:
            continue
        window = tokens[max(0, i - 3):i]
        negated = any(w in NEGATORS for w in window)
        boosted = any(w in INTENSIFIERS for w in window[-2:])
        v = VALENCE_LEXICON.get(tok, 0.0)
        if v != 0.0:
            if boosted:
                v *= 1.4
            if negated:
                v *= -0.8
            raw_sum += max(-1.5, min(1.5, v))
            n_scored += 1
        if tok in AROUSAL_LEXICON:
            arousal_vals.append(AROUSAL_LEXICON[tok])
    # VADER-style normalisation: saturating squashing of the raw sum.
    exclam = min((text or "").count("!"), 3)
    valence = raw_sum / math.sqrt(raw_sum * raw_sum + 4.0) if raw_sum != 0.0 else 0.0
    if exclam and valence != 0.0:
        valence = float(max(-1.0, min(1.0, valence * (1.0 + 0.1 * exclam))))
    arousal = (sum(arousal_vals) / len(arousal_vals)) if arousal_vals else 0.5
    if exclam and arousal_vals:
        arousal = min(1.0, arousal * (1.0 + 0.05 * exclam))
    return {
        "valence": float(max(-1.0, min(1.0, valence))),
        "arousal_proxy": float(max(0.0, min(1.0, arousal))),
        "label": _label(float(valence)),
        "raw_compound": float(raw_sum),
        "n_scored_tokens": int(n_scored),
        "n_tokens": int(len(tokens)),
        "source": "text_lexicon",
        "modality": "text",
    }


class DistilBERTSentiment:
    """Optional SST-2 sentiment via lazy transformers pipeline.

    Construction AND first predict are lazy-safe: errors (missing deps,
    download failure) raise RuntimeError with the lexicon fallback spelled
    out; ``try_predict`` returns (None, reason) instead. No arousal signal
    exists in SST-2, so arousal_proxy is borrowed from the lexicon.
    """

    def __init__(self, model_id: str = DISTILBERT_MODEL_ID):
        self.model_id = model_id
        self._pipe = None
        self._error: Optional[str] = None

    def _load(self):
        if self._pipe is not None:
            return
        if self._error:
            raise RuntimeError(self._error)
        try:
            from transformers import pipeline  # type: ignore
        except Exception as e:
            self._error = (f"DistilBERT sentiment unavailable: transformers import "
                           f"failed ({e}). Install: pip install transformers torch. "
                           "Fallback: built-in lexicon (backend='lexicon').")
            raise RuntimeError(self._error) from e
        try:
            self._pipe = pipeline("sentiment-analysis", model=self.model_id,
                                  trust_remote_code=False)
        except Exception as e:
            self._error = (f"DistilBERT model {self.model_id!r} could not be loaded "
                           f"({type(e).__name__}: {e}). Likely offline/cache-miss. "
                           "Offline fallback: built-in lexicon. Pre-download the "
                           "model once with network access to enable this backend.")
            raise RuntimeError(self._error) from e

    def predict(self, text: str) -> dict:
        self._load()
        out = self._pipe(str(text or "")[:2000])[0]  # type: ignore[index]
        label = str(out.get("label", "")).upper()
        score = float(out.get("score", 0.5))
        p_pos = score if label.startswith("POS") else 1.0 - score
        valence = float(max(-1.0, min(1.0, 2.0 * p_pos - 1.0)))
        lex = score_text_lexicon(text)
        return {
            "valence": valence,
            "arousal_proxy": lex["arousal_proxy"],  # SST-2 has no arousal head
            "label": _label(valence),
            "raw_compound": valence,
            "n_scored_tokens": lex["n_scored_tokens"],
            "n_tokens": lex["n_tokens"],
            "source": "text_distilbert_sst2",
            "modality": "text",
            "model_id": self.model_id,
        }

    def try_predict(self, text: str):
        try:
            return self.predict(text), None
        except Exception as e:
            return None, str(e)


def score_text(text: str, backend: str = "lexicon",
               distilbert: Optional[DistilBERTSentiment] = None) -> dict:
    """Score one utterance. backend in {lexicon, distilbert, auto}.

    ``auto``/``distilbert`` fall back to the lexicon on any backend failure
    and record ``fallback_reason`` + ``source='text_lexicon'`` -- the caller
    always gets a usable dict, never a crash, for missing HF deps.
    """
    backend = (backend or "lexicon").lower()
    if backend in ("distilbert", "auto"):
        scorer = distilbert or DistilBERTSentiment()
        result, reason = scorer.try_predict(text)
        if result is not None:
            return result
        if backend == "distilbert":
            # explicit request: still degrade, but say so loudly in the dict
            out = score_text_lexicon(text)
            out["fallback_reason"] = reason
            out["requested_backend"] = "distilbert"
            return out
        out = score_text_lexicon(text)
        out["fallback_reason"] = reason
        return out
    if backend != "lexicon":
        raise ValueError(f"unknown backend {backend!r}; use lexicon|distilbert|auto")
    return score_text_lexicon(text)


def predict_text_sentiment(text: str, backend: str = "lexicon", **kw) -> dict:
    """Single-utterance TEXT sentiment (alias of score_text)."""
    return score_text(text, backend=backend, **kw)


def _speaker_of(utt: Any) -> Optional[str]:
    if isinstance(utt, dict):
        for k in utt:
            if k.lower() in ("speaker", "speaker_id", "turn_speaker", "participant"):
                return str(utt[k])
    return None


def _text_of(utt: Any) -> str:
    if isinstance(utt, str):
        return utt
    if isinstance(utt, dict):
        for k in utt:
            if k.lower() in ("text", "value", "utterance", "transcript", "content", "words"):
                return str(utt[k] or "")
        # last resort: join remaining string values
        return " ".join(str(v) for v in utt.values() if isinstance(v, str))
    return str(utt or "")


def is_participant_turn(utt: Any) -> bool:
    """True if speaker is Participant (or no speaker info at all).

    DAIC-WOZ transcripts label turns Participant/Ellie; Ellie
    (interviewer) turns must not contaminate participant sentiment.
    """
    spk = _speaker_of(utt)
    if spk is None:
        return True
    s = spk.lower()
    return ("participant" in s) or s.strip() in ("p", "subject", "interviewee")


def predict_transcript_sentiment(utterances: Iterable[Any], backend: str = "lexicon",
                                 participant_only: bool = True, **kw) -> dict:
    """Aggregate per-utterance TEXT sentiment to a document dict.

    Participant turns only by default. Valence/arousal_proxy are weighted
    by each utterance's scored-token count (utterances with no lexicon hits
    still count in n_utterances but add no weight). Returns modality='text'
    plus fusion-friendly stats (std, negative fraction).
    """
    utts = list(utterances or [])
    kept = [u for u in utts if (is_participant_turn(u) if participant_only else True)]
    per_utt = [score_text(_text_of(u), backend=backend, **kw) for u in kept]
    total_w = sum(u["n_scored_tokens"] for u in per_utt)
    if per_utt and total_w > 0:
        valence = sum(u["valence"] * u["n_scored_tokens"] for u in per_utt) / total_w
        arousal = sum(u["arousal_proxy"] * u["n_scored_tokens"] for u in per_utt) / total_w
    elif per_utt:
        valence = sum(u["valence"] for u in per_utt) / len(per_utt)
        arousal = sum(u["arousal_proxy"] for u in per_utt) / len(per_utt)
    else:
        valence, arousal = 0.0, 0.5
    vals = [u["valence"] for u in per_utt]
    mean_v = sum(vals) / len(vals) if vals else 0.0
    var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals) if vals else 0.0
    sources = sorted({u.get("source", "text_lexicon") for u in per_utt}) or ["text_lexicon"]
    doc = {
        "valence": float(max(-1.0, min(1.0, valence))),
        "arousal_proxy": float(max(0.0, min(1.0, arousal))),
        "label": _label(float(valence)),
        "modality": "text",
        "source": sources[0] if len(sources) == 1 else "+".join(sources),
        "n_utterances": int(len(utts)),
        "n_participant_utterances": int(len(kept)),
        "n_scored_tokens": int(total_w),
        "valence_std": float(math.sqrt(var_v)),
        "negative_fraction": float(sum(1 for v in vals if v < -0.15) / len(vals)) if vals else 0.0,
        "positive_fraction": float(sum(1 for v in vals if v > 0.15) / len(vals)) if vals else 0.0,
        "per_utterance": per_utt,
    }
    if any("fallback_reason" in u for u in per_utt):
        doc["fallback_reason"] = next(u["fallback_reason"] for u in per_utt
                                      if "fallback_reason" in u)
    return doc


def load_transcript_csv(path: str) -> list[dict]:
    """Load a DAIC-style transcript CSV via stdlib csv (case-insensitive cols)."""
    rows: list[dict] = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fields = {fn.lower(): fn for fn in (reader.fieldnames or [])}
        spk_key = next((fields[k] for k in ("speaker", "speaker_id", "turn_speaker")
                        if k in fields), None)
        txt_key = next((fields[k] for k in
                        ("text", "value", "utterance", "transcript", "content")
                        if k in fields), None)
        if txt_key is None:
            raise ValueError(f"no text/value/utterance column in {path}; "
                             f"found columns: {reader.fieldnames}")
        for row in reader:
            rows.append({
                "speaker": (row.get(spk_key) if spk_key else None),
                "text": row.get(txt_key) or "",
                # keep raw row for Agent2/5 compatibility
                "raw": {k: v for k, v in row.items() if k != txt_key},
            })
    return rows


def to_contract_sentiment(text_doc: dict) -> dict:
    """Map a TEXT doc to CONTRACT sentiment shape {valence, arousal, label}.

    WARNING for fusion: values are still text-derived (arousal_proxy ->
    arousal). Keep text_doc['modality']=='text' alongside in your record;
    never merge silently into the speech sentiment block.
    """
    return {
        "valence": float(max(-1.0, min(1.0, float(text_doc.get("valence", 0.0))))),
        "arousal": float(max(0.0, min(1.0, float(text_doc.get("arousal_proxy",
                                                  text_doc.get("arousal", 0.5)))))),
        "label": str(text_doc.get("label") or _label(float(text_doc.get("valence", 0.0)))),
    }


def sentiment_features_for_fusion(text_doc: dict) -> dict:
    """Flat numeric features for Agent 5 stacking (all prefixed ``text_``)."""
    return {
        "text_valence": float(text_doc.get("valence", 0.0)),
        "text_arousal_proxy": float(text_doc.get("arousal_proxy", 0.5)),
        "text_valence_std": float(text_doc.get("valence_std", 0.0)),
        "text_negative_fraction": float(text_doc.get("negative_fraction", 0.0)),
        "text_positive_fraction": float(text_doc.get("positive_fraction", 0.0)),
        "text_n_participant_utterances": float(text_doc.get("n_participant_utterances", 0)),
        "text_n_scored_tokens": float(text_doc.get("n_scored_tokens", 0)),
    }


__all__ = [
    "DISTILBERT_MODEL_ID", "VALENCE_LEXICON", "AROUSAL_LEXICON",
    "score_text_lexicon", "score_text", "predict_text_sentiment",
    "predict_transcript_sentiment", "load_transcript_csv", "is_participant_turn",
    "DistilBERTSentiment", "to_contract_sentiment", "sentiment_features_for_fusion",
]
