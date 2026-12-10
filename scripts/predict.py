#!/usr/bin/env python3
"""CLI prediction:  python scripts/predict.py path/to.wav

Prints the CONTRACT prediction JSON to stdout.  Exit codes: 0 = JSON produced
(including the honest ``status="no_model"`` JSON when nothing is trained),
2 = input file missing / unreadable.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict depression/sentiment proxy for one wav file (CONTRACT JSON).")
    parser.add_argument("wav", help="Path to a .wav file")
    parser.add_argument("--transcript", default=None, help="Optional transcript text (used only by a text-capable model, if present)")
    parser.add_argument("--indent", type=int, default=2, help="JSON indent (default 2)")
    args = parser.parse_args(argv)

    wav = Path(args.wav)
    if not wav.is_file():
        print(f"error: wav file not found: {wav}", file=sys.stderr)
        return 2

    from src.evaluation.predictor import predict_audio

    result = predict_audio(wav, transcript=args.transcript)
    print(json.dumps(result, indent=args.indent, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
