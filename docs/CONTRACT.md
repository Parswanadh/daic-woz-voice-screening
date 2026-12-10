# Shared Contract (orchestrator-owned — agents must NOT edit this file)

Project: DAIC-WOZ speech-based depression screening + speech sentiment proxy.
Root: /home/parshu/projects/exp/daic-woz-speech-depression/
Host: Linux, Python 3.14 system (prefer project venv instructions), RTX 4070 Laptop GPU present.
Dataset: user says they have DAIC-WOZ locally but it was NOT found in shallow search of
/home/parshu/projects/exp or /home/parshu (maxdepth 4, *DAIC*/*woz*). Agents must implement
auto-discovery: $DAIC_WOZ_PATH, ./data/raw, ./data, ~/Downloads, ~/projects/**/DAIC-WOZ*,
and a synthetic-wav smoke fallback. NEVER claim real-data metrics if real data not found.

DAIC-WOZ facts to verify (research agent): interviews with virtual interviewer "Ellie",
participant wavs like 300_P.wav / 300_D.wav / 300_R.wav, split csvs train_split.csv,
dev_split.csv, test_split.csv, full-length PHQ_8Score, PTSD scores, transcripts
*_TRANSCRIPT.csv with speaker (Participant/Ellie), start/end times, text.
Official splits must be by Participant_ID (no speaker leakage across folds).

## Ownership (edit ONLY your folder — prevents parallel conflicts)
- Agent1 Research: research/ only (plus return summary in chat)
- Agent2 Data+Features: src/data/, src/features/, scripts/eda_and_features.py, tests/test_data_features.py
- Agent3 Classical ML: src/models/classical.py, scripts/train_classical.py, tests/test_classical.py
- Agent4 Deep Audio+Text: src/models/deep_audio.py, src/models/text_sentiment.py, scripts/train_deep.py, tests/test_deep.py
- Agent5 App+Eval+Integration: app/, src/evaluation/, scripts/train_all.py, scripts/predict.py, README.md, requirements.txt, tests/test_app_smoke.py, pyproject.toml

## Prediction interface every model/app must use
```python
predict_audio(wav_path: str) -> dict:
  {
    "depression_prob": float,          # 0..1, PHQ-8 >= 10 proxy, NOT a diagnosis
    "depression_label": "likely_depressed" | "likely_not_depressed" | "uncertain",
    "phq8_regression": float | None,   # optional
    "sentiment": {"valence": float, "arousal": float, "label": str},  # speech proxy, -1..1 / 0..1
    "confidence": float,
    "model_name": str,
    "disclaimer": "Research screening only — not medical diagnosis."
  }
```

## Rules for all agents
- Verify by running code (smoke test on synthetic wav if real data absent). Report exact commands + output.
- No hallucinated GitHub URLs/metrics: only cite URLs you fetched/searched this session; label unverified claims.
- No clinical claims. Depression != sentiment; explain relationship honestly (flat affect, slow speech, pauses, low arousal).
- Participant-level splits only. No random row splits on frames from same speaker.
- Keep deps minimal & pinned loosely; code must import-fail gracefully if optional dep (torch/transformers/xgboost/librosa) missing.
- Return: files created, how verified, blockers, interface notes for Agent5.
