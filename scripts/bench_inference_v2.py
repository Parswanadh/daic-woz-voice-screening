#!/usr/bin/env python3
"""Round-2 (Agent A3) latency benchmark: 5-10 s clip inference timing.

Times, per environment (warmup + interleaved-round medians, >=5 runs):
  (a) Agent-2 ``extract_features`` on synthetic 5 s / 10 s wavs
      (numpy fallback and librosa backend if importable),
  (b) classical ``predict_audio`` end-to-end -- direct module-level
      (mtime-cached and joblib-reload variants) and via
      ``src.evaluation.predictor.predict_audio`` (the tier resolver),
  (c) MelCNN forward on random log-mel (5 s / 10 s shapes), CPU + GPU,
      plus a *random-weight* ``Wav2Vec2Model`` built from the public
      ``facebook/wav2vec2-base`` config (768-d, 12 layers, 94.4M params)
      -- same shapes/compute as the real frozen encoder, but NO weights
      are downloaded (Round-2 constraint) and outputs are meaningless,
  (d) text lexicon sentiment (``score_text``, backend='lexicon').

Plus component isolation (wav load, log-mel, predictor's simple-features
and its discarded deep-heuristic tier probe, sklearn head-only, joblib
load), a DepressionClassifier.load counter probe that *verifies* the
mtime cache behaviour of each call path, and subprocess cold-start probes.

Usage (run in BOTH envs; results merge into one JSON, torch env LAST so
GPU-based estimates win):
    python   scripts/bench_inference_v2.py            # conda py3.13 sklearn env
    /usr/bin/python3 scripts/bench_inference_v2.py    # system torch env
Options: --runs N (default 9) --warmup N (default 2) --out PATH --no-merge

Output JSON schema ``bench_inference_v2_results_v1``:
    {hardware, envs{<label>:{metadata,tasks,cache_probe,cold_start,
    unavailable[]}}, estimates{...labelled ESTIMATE...}, merge_history}
Every task entry: median/mean/std/min/max ms over interleaved rounds,
raw runs_ms, RTF (median/clip_duration) where defined, and
``label`` = MEASURED or MEASURED-random-weight. Nothing here trains.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
RESULTS_DEFAULT = PROJECT_ROOT / "analysis_v2" / "benchmark_results.json"

DISCLAIMER = "Research screening only — not medical diagnosis."


def _present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


HAS_TORCH = _present("torch")
try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

torch = None
if HAS_TORCH:
    try:
        import torch as _torch
        torch = _torch
    except Exception:
        HAS_TORCH = False


def env_label() -> str:
    vi = sys.version_info
    kind = "torch" if HAS_TORCH else "sklearn"
    where = "conda" if ("conda" in sys.executable or "miniconda" in sys.executable) else "system"
    return f"{where}_py{vi.major}{vi.minor}_{kind}"


def _inference(fn):
    """Wrap a torch forward in inference_mode (serving semantics; the
    frozen-extractor code path uses no_grad)."""
    def _wrapped():
        with torch.inference_mode():
            return fn()
    return _wrapped


def _sync_cuda() -> None:
    if HAS_TORCH and torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def summarise(times_ms: list[float], clip_sec: float | None) -> dict:
    n = len(times_ms)
    med = statistics.median(times_ms) if n else float("nan")
    return {
        "median_ms": med,
        "mean_ms": statistics.fmean(times_ms) if n else float("nan"),
        "std_ms": statistics.stdev(times_ms) if n > 1 else 0.0,
        "min_ms": min(times_ms) if n else float("nan"),
        "max_ms": max(times_ms) if n else float("nan"),
        "n": n,
        "runs_ms": [round(float(t), 4) for t in times_ms],
        "rtf_median": (med / 1000.0 / clip_sec) if clip_sec else None,
        "label": "MEASURED",
    }


def bench_sequential(tasks: dict[str, tuple[object, float | None, str]],
                     warmup: int, runs: int) -> dict[str, dict]:
    """Back-to-back steady-state timing for torch tasks.

    Why not interleaved: in a mixed numpy+torch CPU process the FIRST torch
    CPU op after numpy-heavy work pays a ~70-120 ms OpenMP/OpenBLAS
    thread-pool wake/contend penalty (reproduced in isolation, Round-2);
    interleaving therefore measures pool contention, not model compute.
    Sequential back-to-back timing measures steady-state compute. The
    contended interleaved value is still reported for MelCNN-CPU (see
    ``melcnn_forward_cpu_fp32_5s_interleaved_contended``) because a fused
    CPU server that mixes numpy features + torch CPU in one process will
    pay exactly that penalty unless threads are limited / processes split.
    """
    out = {}
    for name, (fn, clip, label) in tasks.items():
        for _ in range(max(warmup, 3)):
            fn(); _sync_cuda()
        ts = []
        for _ in range(runs):
            _sync_cuda()
            t0 = time.perf_counter(); fn(); _sync_cuda()
            ts.append((time.perf_counter() - t0) * 1000.0)
        s = summarise(ts, clip); s["label"] = label; s["method"] = "sequential-steady-state"
        out[name] = s
    return out


def bench_interleaved(tasks: dict[str, tuple[object, float | None, str]],
                      warmup: int, runs: int) -> dict[str, dict]:
    """Round-robin timing: equalises machine-load drift across tasks.

    tasks: name -> (fn, clip_sec_or_None, label)."""
    samples: dict[str, list[float]] = {k: [] for k in tasks}
    for _ in range(warmup):
        for _name, (fn, _c, _l) in tasks.items():
            fn()
            _sync_cuda()
    for _ in range(runs):
        for name, (fn, _c, _l) in tasks.items():
            _sync_cuda()
            t0 = time.perf_counter()
            fn()
            _sync_cuda()
            samples[name].append((time.perf_counter() - t0) * 1000.0)
    out = {}
    for name, (_fn, clip, label) in tasks.items():
        s = summarise(samples[name], clip)
        s["label"] = label
        s["method"] = "interleaved-round-robin"
        out[name] = s
    return out


def cold_start_probe(snippet: str, reps: int) -> dict:
    """Subprocess cold start: interpreter + import + snippet (includes
    interpreter startup; that is the point for a cold served process)."""
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, "-c", snippet], cwd=str(PROJECT_ROOT),
                           capture_output=True, text=True, timeout=300)
        times.append((time.perf_counter() - t0) * 1000.0)
        if r.returncode != 0:
            return {"error": (r.stderr or r.stdout)[-500:], "runs_ms": times}
    s = summarise(times, None)
    s["note"] = "subprocess: interpreter startup + import + snippet, cwd=project root"
    return s


# --------------------------------------------------------------------------
def build_wav2vec2_random(device: str, dtype):
    """Random-weight Wav2Vec2Model from the public base config. NO download:
    ``Wav2Vec2Model(config)`` never touches the hub (verified in Round-2:
    no facebook/wav2vec2-base entry exists in the local HF cache)."""
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    cfg = Wav2Vec2Config(
        hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
        intermediate_size=3072, conv_dim=[512] * 7,
        conv_kernel=[10, 3, 3, 3, 3, 2, 2], conv_stride=[5, 2, 2, 2, 2, 2, 2],
        conv_bias=True, num_conv_pos_embeddings=128,
        num_conv_pos_embedding_groups=16, hidden_act="gelu",
        hidden_dropout=0.0, feat_proj_dropout=0.0, attention_dropout=0.0,
        mask_time_prob=0.0, initializer_range=0.02)
    m = Wav2Vec2Model(cfg).eval().to(device=device, dtype=dtype)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=9)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", type=str, default=str(RESULTS_DEFAULT))
    ap.add_argument("--no-merge", action="store_true",
                    help="overwrite output JSON instead of merging this env into it")
    ap.add_argument("--cold-reps", type=int, default=3)
    args = ap.parse_args()

    if np is None:
        print("numpy is required", file=sys.stderr)
        return 2
    label_env = env_label()
    load_start = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    print(f"[bench] env={label_env} exe={sys.executable} runs={args.runs} "
          f"warmup={args.warmup} loadavg={load_start}", flush=True)

    # ---- synthetic clips (generation NOT timed) --------------------------
    from src.features.audio_features import (
        LIBROSA_AVAILABLE, extract_features, load_wav_stdlib, make_synthetic_wav)
    bench_dir = Path(tempfile.mkdtemp(prefix="a3_bench_", dir="/tmp/opencode"
                                       if Path("/tmp/opencode").is_dir() else None))
    wavs: dict[int, Path] = {}
    for sec in (5, 10):
        p = bench_dir / f"synth_{sec}s_220hz.wav"
        make_synthetic_wav(p, 220.0, duration_sec=float(sec), tone_sec=0.8, pause_sec=0.3)
        wavs[sec] = p
    y_by_sec = {sec: load_wav_stdlib(wavs[sec]) for sec in (5, 10)}

    tasks: dict[str, tuple[object, float | None, str]] = {}
    unavailable: list[dict] = []

    def add(name, fn, clip, lbl="MEASURED"):
        if HAS_TORCH and name.startswith(("melcnn_", "wav2vec2_")):
            fn = _inference(fn)
        tasks[name] = (fn, clip, lbl)

    # (a) Agent-2 extract_features / backends
    for sec in (5, 10):
        add(f"extract_features_agent2_{sec}s",
            (lambda s=sec: extract_features(wavs[s])), float(sec))
        add(f"load_wav_stdlib_{sec}s",
            (lambda s=sec: load_wav_stdlib(wavs[s])), float(sec))
        add(f"_features_numpy_direct_{sec}s",
            (lambda s=sec: __import__("src.features.audio_features", fromlist=["_features_numpy"])
             ._features_numpy(y_by_sec[s][0], y_by_sec[s][1])), float(sec))
    if LIBROSA_AVAILABLE:
        import librosa  # noqa: F401
        from src.features.audio_features import _features_librosa
        for sec in (5, 10):
            add(f"_features_librosa_direct_{sec}s",
                (lambda s=sec: _features_librosa(y_by_sec[s][0], y_by_sec[s][1])), float(sec))
        backend_note = "librosa"
    else:
        backend_note = "numpy_fallback"
        unavailable.append({
            "task": "_features_librosa_direct_5s/10s",
            "reason": "librosa not installed in this env; extract_features "
                      "uses the numpy fallback backend (LIBROSA_AVAILABLE=False)"})

    # (b) classical direct + predictor + components
    cache_probe: dict = {"label": "MEASURED (load-counter probe, n=3 per path)"}
    clf_head_task = None
    try:
        from src.models import classical as cl_mod
        from src.evaluation.predictor import extract_simple_features, predict_audio as predictor_predict
        from src.models import deep_audio as da_mod

        # --- cache verification probe (definitive load counting) ---
        counter = {"n": 0}
        _orig_load = cl_mod.DepressionClassifier.load.__func__

        def _counting_load(cls, path):
            counter["n"] += 1
            return _orig_load(cls, path)

        cl_mod.DepressionClassifier.load = classmethod(_counting_load)
        try:
            if hasattr(cl_mod, "_MODEL_CACHE"):
                cl_mod._MODEL_CACHE.clear()
            probe_paths = {
                "classical_module_no_model_path": lambda: cl_mod.predict_audio(str(wavs[5])),
                "classical_module_with_model_path": lambda: cl_mod.predict_audio(
                    str(wavs[5]), model_path=str(PROJECT_ROOT / "models" / "classical.joblib")),
                "predictor_predict_audio": lambda: predictor_predict(str(wavs[5])),
            }
            for pname, pfn in probe_paths.items():
                before = counter["n"]
                ts = []
                for _ in range(3):
                    t0 = time.perf_counter(); pfn(); ts.append((time.perf_counter() - t0) * 1000.0)
                cache_probe[pname] = {
                    "loads_in_3_calls": counter["n"] - before,
                    "median_ms": statistics.median(ts), "runs_ms": [round(t, 3) for t in ts]}
            cache_probe["model_cache_size_after"] = (
                len(cl_mod._MODEL_CACHE) if hasattr(cl_mod, "_MODEL_CACHE") else None)
            cache_probe["cache_key"] = ("(path, mtime, size) in "
                                        "classical._load_default_classifier; bypassed when "
                                        "model_path is passed (DepressionClassifier.load direct)")
        finally:
            cl_mod.DepressionClassifier.load = classmethod(_orig_load)

        for sec in (5, 10):
            add(f"classical_predict_cached_{sec}s",
                (lambda s=sec: cl_mod.predict_audio(str(wavs[s]))), float(sec))
            add(f"classical_predict_modelpath_reload_{sec}s",
                (lambda s=sec: cl_mod.predict_audio(
                    str(wavs[s]),
                    model_path=str(PROJECT_ROOT / "models" / "classical.joblib"))), float(sec))
            add(f"predictor_predict_5s" if sec == 5 else f"predictor_predict_10s",
                (lambda s=sec: predictor_predict(str(wavs[s]))), float(sec))
            add(f"predictor_extract_simple_{sec}s",
                (lambda s=sec: extract_simple_features(str(wavs[s]))), float(sec))
            add(f"deep_heuristic_predict_{sec}s",
                (lambda s=sec: da_mod.predict_audio(str(wavs[s]))), float(sec))
        transcript_5s = ("I have been feeling tired and sad lately but work "
                         "was okay today and I felt hopeful in the morning")
        add("predictor_predict_with_transcript_5s",
            lambda: predictor_predict(str(wavs[5]), transcript=transcript_5s), 5.0)
        add("joblib_load_classical",
            lambda: cl_mod.DepressionClassifier.load(
                str(PROJECT_ROOT / "models" / "classical.joblib")), None)
        # head-only: preloaded classifier + prebuilt row (isolates sklearn pipeline)
        try:
            clf = cl_mod._load_default_classifier()
            feats5, _names = extract_features(wavs[5])
            row = {n: float(feats5.get(n, float("nan"))) for n in (clf.feature_names_in_ or [])}
            import pandas as pd
            X_row = pd.DataFrame([row], columns=clf.feature_names_in_)
            clf_head_task = (lambda: clf.predict_proba_positive(X_row))
            add("classical_head_only_preloaded", clf_head_task, None)
        except Exception as e:  # noqa: BLE001
            unavailable.append({"task": "classical_head_only_preloaded",
                                "reason": f"{type(e).__name__}: {e}"})
        # log-mel front-end (deep_audio numpy path, used by MelCNN tier)
        for sec in (5, 10):
            def _logmel(s=sec):
                y, sr = da_mod.load_wav_mono(str(wavs[s]))
                return da_mod.normalize_mel(da_mod.log_mel_spectrogram(y, sr=sr))
            add(f"log_mel_numpy_incl_load_{sec}s", _logmel, float(sec))
            add(f"load_wav_mono_deep_{sec}s",
                (lambda s=sec: da_mod.load_wav_mono(str(wavs[s]))), float(sec))

        # (d) text lexicon
        from src.models.text_sentiment import predict_transcript_sentiment, score_text
        add("text_lexicon_5s_equiv", lambda: score_text(transcript_5s, backend="lexicon"), 5.0)
        transcript_10s = transcript_5s + " the weather was really good and I laughed with my friend at lunch today"
        add("text_lexicon_10s_equiv", lambda: score_text(transcript_10s, backend="lexicon"), 10.0)
        utts = [{"speaker": "Participant", "text": transcript_5s} for _ in range(10)]
        add("text_transcript_doc_10utts",
            lambda: predict_transcript_sentiment(list(utts), backend="lexicon"), 10.0)
    except Exception as e:  # noqa: BLE001
        unavailable.append({"task": "classical/predictor/text group",
                            "reason": f"{type(e).__name__}: {e}"})
        import traceback; traceback.print_exc()

    # (c) torch tiers
    wav2vec2_meta: dict = {}
    if HAS_TORCH and torch is not None:
        try:
            from src.models.deep_audio import build_mel_cnn, load_wav_mono, log_mel_spectrogram
            gen = torch.Generator().manual_seed(0)
            mel_shapes = {}
            for sec in (5, 10):
                y, sr = load_wav_mono(str(wavs[sec]))
                mel_shapes[sec] = log_mel_spectrogram(y, sr=sr).shape  # (64, T)
            for sec in (5, 10):
                T = int(mel_shapes[sec][1])
                x_rand = torch.randn(1, 1, 64, T, generator=gen)
                for dev, dt, suf in [("cpu", torch.float32, "cpu_fp32")]:
                    net = build_mel_cnn().eval().to(dev)
                    xx = x_rand.to(dev)
                    with torch.no_grad():
                        add(f"melcnn_forward_{suf}_{sec}s",
                            (lambda n=net, v=xx: n(v)), float(sec), "MEASURED-random-init")
                        del net
                if torch.cuda.is_available():
                    net32 = build_mel_cnn().eval().cuda()
                    xx32 = x_rand.cuda()
                    with torch.no_grad():
                        add(f"melcnn_forward_gpu_fp32_{sec}s",
                            (lambda n=net32, v=xx32: n(v)), float(sec), "MEASURED-random-init")
                    net16 = build_mel_cnn().eval().cuda().half()
                    xx16 = x_rand.cuda().half()
                    with torch.no_grad():
                        add(f"melcnn_forward_gpu_fp16_{sec}s",
                            (lambda n=net16, v=xx16: n(v)), float(sec), "MEASURED-random-init")
                    del net32, net16
                    torch.cuda.empty_cache()
            # frozen-SSL proxy: random-weight wav2vec2-base config
            unavailable.append({
                "task": "FrozenEmbeddingExtractor(real facebook/wav2vec2-base)",
                "reason": "NOT run: would download 378MB fp32 weights (forbidden "
                          "Round-2). Random-weight Wav2Vec2Model(config) used; "
                          "timing transfers (identical shapes/layers), outputs meaningless."})
            params = None
            for sec in (5, 10):
                wave_t = torch.from_numpy(np.asarray(y_by_sec[sec][0], dtype=np.float32))
                wave_t = (wave_t - wave_t.mean()) / (wave_t.std() + 1e-12)
                x1 = wave_t[None, :]
                # CPU fp32
                m_cpu = build_wav2vec2_random("cpu", torch.float32)
                params = int(sum(p.numel() for p in m_cpu.parameters()))
                with torch.no_grad():
                    add(f"wav2vec2_rw_forward_cpu_fp32_{sec}s",
                        (lambda m=m_cpu, v=x1: m(v)), float(sec), "MEASURED-random-weight")
                if torch.cuda.is_available():
                    m_gpu = build_wav2vec2_random("cuda", torch.float32)
                    xg = x1.cuda()
                    with torch.no_grad():
                        add(f"wav2vec2_rw_forward_gpu_fp32_{sec}s",
                            (lambda m=m_gpu, v=xg: m(v)), float(sec), "MEASURED-random-weight")

                        def _extractor_core(m=m_gpu, v=xg):
                            out = m(v, output_hidden_states=True)
                            hs = torch.stack([out.hidden_states[8], out.hidden_states[10]]).mean(0)
                            return hs.mean(dim=1)
                        add(f"wav2vec2_rw_extractor_core_gpu_fp32_{sec}s",
                            _extractor_core, float(sec), "MEASURED-random-weight")
                    m16 = build_wav2vec2_random("cuda", torch.float16)
                    x16 = x1.cuda().half()
                    with torch.no_grad():
                        add(f"wav2vec2_rw_forward_gpu_fp16_{sec}s",
                            (lambda m=m16, v=x16: m(v)), float(sec), "MEASURED-random-weight")
                    del m_cpu, m_gpu, m16
                    torch.cuda.empty_cache()
                else:
                    del m_cpu
                # batched windows (GPU): amortisation for pooled multi-window inference
                if torch.cuda.is_available() and sec == 5:
                    mb = build_wav2vec2_random("cuda", torch.float32)
                    xb = x1.repeat(4, 1).cuda()
                    with torch.no_grad():
                        add("wav2vec2_rw_forward_gpu_fp32_batch4x5s",
                            (lambda m=mb, v=xb: m(v)), 20.0, "MEASURED-random-weight")
                    del mb; torch.cuda.empty_cache()
            if params:
                wav2vec2_meta = {
                    "config": "facebook/wav2vec2-base architecture from public config "
                              "(hidden 768, 12 layers, 12 heads, conv stride product 320)",
                    "params_M": round(params / 1e6, 1),
                    "random_init": True, "weights_downloaded": False,
                    "output_frames": {"5s": 249, "10s": 499},
                    "note": "timing only; activations meaningless (random weights)"}
        except Exception as e:  # noqa: BLE001
            unavailable.append({"task": "torch tier group (MelCNN/wav2vec2-rw)",
                                "reason": f"{type(e).__name__}: {e}"})
            import traceback; traceback.print_exc()
    else:
        unavailable.append({"task": "melcnn_forward_* / wav2vec2_rw_*",
                            "reason": "torch not installed in this env (see system torch env)"})

    # ---- run timings: interleaved for numpy/sklearn/text tasks,
    # sequential steady-state for torch tasks (see bench_sequential) -------
    torch_tasks = {k: v for k, v in tasks.items()
                   if k.startswith(("melcnn_", "wav2vec2_"))}
    inter_tasks = {k: v for k, v in tasks.items() if k not in torch_tasks}
    # contended variant: MelCNN-CPU timed inside the interleaved mix, to
    # quantify the numpy->torch thread-pool penalty a fused CPU server pays.
    contended_probe: dict = {}
    if torch_tasks.get("melcnn_forward_cpu_fp32_5s") and inter_tasks:
        mix = dict(inter_tasks)
        mix["melcnn_forward_cpu_fp32_5s_interleaved_contended"] = (
            torch_tasks["melcnn_forward_cpu_fp32_5s"][0], 5.0, "MEASURED-random-init")
        print(f"[bench] timing {len(mix)} interleaved tasks x {args.runs} rounds ...", flush=True)
        mix_timed = bench_interleaved(mix, args.warmup, args.runs)
        contended_probe = mix_timed.pop("melcnn_forward_cpu_fp32_5s_interleaved_contended")
        timed = mix_timed
    else:
        print(f"[bench] timing {len(inter_tasks)} interleaved tasks x {args.runs} ...", flush=True)
        timed = bench_interleaved(inter_tasks, args.warmup, args.runs)
    if torch_tasks:
        print(f"[bench] timing {len(torch_tasks)} torch tasks sequential steady-state "
              f"x {args.runs} (+warmup) ...", flush=True)
        timed.update(bench_sequential(torch_tasks, args.warmup, args.runs))
    if contended_probe:
        timed["melcnn_forward_cpu_fp32_5s_interleaved_contended"] = contended_probe
    for name in sorted(timed):
        t = timed[name]
        print(f"  {name:52s} median {t['median_ms']:9.2f} ms  std {t['std_ms']:8.2f}  "
              f"n={t['n']}  {t['label']} [{t.get('method','')}]", flush=True)

    # ---- torch CPU thread-count probe (steady-state, sequential) ----------
    thread_probe: dict = {}
    if HAS_TORCH and torch is not None:
        try:
            from src.models.deep_audio import build_mel_cnn as _bmc
            _net = _bmc().eval()
            _x5 = torch.randn(1, 1, 64, 309)
            _default_threads = torch.get_num_threads()
            for _thr in sorted({int(_default_threads), 8, 4, 2, 1}, reverse=True):
                torch.set_num_threads(_thr)
                _fn = _inference(lambda: _net(_x5))
                _fn()
                _ts = []
                for _ in range(5):
                    _t0 = time.perf_counter(); _fn(); _ts.append((time.perf_counter() - _t0) * 1000.0)
                thread_probe[f"melcnn_cpu_5s_threads{_thr}"] = {
                    "median_ms": statistics.median(_ts), "runs_ms": [round(x, 3) for x in _ts],
                    "label": "MEASURED-random-init", "method": "sequential-steady-state"}
                print(f"  thread_probe melcnn_cpu_5s thr={_thr}: "
                      f"{statistics.median(_ts):.2f} ms", flush=True)
            torch.set_num_threads(_default_threads)
            del _net, _x5
        except Exception as _e:  # noqa: BLE001
            thread_probe["error"] = f"{type(_e).__name__}: {_e}"

    # ---- cold-start probes (subprocess) ----------------------------------
    cold: dict = {}
    cold["cold_import_predictor"] = cold_start_probe(
        "import src.evaluation.predictor", args.cold_reps)
    if HAS_TORCH:
        cold["cold_import_torch_melcnn_build"] = cold_start_probe(
            "from src.models.deep_audio import build_mel_cnn; build_mel_cnn()", args.cold_reps)
        cold["cold_import_wav2vec2_rw_build"] = cold_start_probe(
            "import sys; sys.path.insert(0,'.'); "
            "from scripts.bench_inference_v2 import build_wav2vec2_random;"
            " import torch; build_wav2vec2_random('cpu', torch.float32)", args.cold_reps)

    # ---- metadata ---------------------------------------------------------
    def _ver(mod):
        try:
            import importlib.metadata as md
            return md.version(mod)
        except Exception:
            return None

    meta = {
        "env_label": label_env, "executable": sys.executable,
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "loadavg_start": load_start,
        "loadavg_end": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        "numpy": _ver("numpy"), "scikit_learn": _ver("scikit-learn"),
        "librosa_available": LIBROSA_AVAILABLE, "librosa": _ver("librosa"),
        "extract_features_backend_detected": backend_note,
        "torch": (torch.__version__ if torch else None),
        "torch_cuda_available": bool(torch and torch.cuda.is_available()),
        "gpu": (torch.cuda.get_device_name(0) if torch and torch.cuda.is_available() else None),
        "torch_num_threads": (torch.get_num_threads() if torch else None),
        "transformers": _ver("transformers"),
        "onnxruntime": _ver("onnxruntime"),
        "runs_setting": args.runs, "warmup_setting": args.warmup,
        "timing_method": "numpy/sklearn/text tasks: interleaved round-robin rounds; "
                         "torch tasks: sequential steady-state back-to-back (>=3 warmup) "
                         "under torch.inference_mode (avoids numpy->torch OpenMP "
                         "thread-pool penalty contaminating compute timing; the "
                         "contended interleaved MelCNN-CPU value is reported "
                         "separately); perf_counter; cuda.synchronize() "
                         "before/after each timed call; median reported "
                         "(std = sample stdev across rounds)",
        "synthetic_wavs": {f"{s}s": {"path": str(wavs[s]),
                                     "generator": "audio_features.make_synthetic_wav "
                                                  "220Hz tone_sec=0.8 pause_sec=0.3",
                                     "sr": int(y_by_sec[s][1]), "samples": int(len(y_by_sec[s][0]))}
                           for s in (5, 10)},
        "classical_joblib_bytes": (PROJECT_ROOT / "models" / "classical.joblib").stat().st_size
        if (PROJECT_ROOT / "models" / "classical.joblib").exists() else None,
        "wav2vec2_random_weight": wav2vec2_meta,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "disclaimer": DISCLAIMER,
    }
    env_result = {"metadata": meta, "tasks": timed, "cache_probe": cache_probe,
                  "cold_start": cold, "unavailable": unavailable,
                  "torch_cpu_thread_probe": thread_probe}

    out_path = Path(args.out)
    existing: dict = {}
    if out_path.exists() and not args.no_merge:
        try:
            existing = json.loads(out_path.read_text())
        except Exception:
            existing = {}
    doc = existing if existing else {
        "schema": "bench_inference_v2_results_v1",
        "note": "Raw Round-2 latency numbers. MEASURED = timed on this box "
                "(synthetic clips / random-weight stubs where labelled); "
                "ESTIMATE = derived/published, see per-entry labels. "
                "Random-weight SSL timing transfers (same shapes), outputs meaningless.",
        "hardware": {"gpu": "NVIDIA GeForce RTX 4070 Laptop GPU 8188 MiB",
                     "machine_note": "shared box; parallel Round-2 agents may load CPU "
                                     "(see per-env loadavg); medians over interleaved rounds"},
        "envs": {}, "estimates": {}, "merge_history": []}
    doc.setdefault("envs", {})[label_env] = env_result
    doc.setdefault("merge_history", []).append(
        {"env": label_env, "at": meta["timestamp_utc"], "executable": sys.executable})
    doc["updated_at"] = meta["timestamp_utc"]

    # estimates: GPU-based values only from a torch env (last run wins)
    est = build_estimates(timed, wav2vec2_meta)
    if est.get("wav2vec2_base_gpu_served_estimate"):
        doc["estimates"] = est
    elif not doc.get("estimates"):
        doc["estimates"] = est

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2))
    print(f"[bench] wrote {out_path} (env={label_env})", flush=True)
    return 0


def build_estimates(timed: dict, w2v_meta: dict) -> dict:
    """ESTIMATE block: analytic FLOPs + published corroboration + served sums.

    All numbers here are ESTIMATE (derived from MEASURED components or
    published sources) and must never be quoted as MEASURED."""
    est: dict = {
        "label": "ESTIMATE",
        "nvidia_published_crosscheck": {
            "label": "ESTIMATE-published (different GPU; corroboration only)",
            "source_url": "https://catalog.ngc.nvidia.com/orgs/nvidia/dle/"
                          "resources/wav2vec2_pyt/-/performance",
            "source": "NVIDIA NGC 'wav2vec 2.0 for PyTorch' performance page, fetched 2026-12-09",
            "hardware": "NVIDIA DGX A100 (1x A100 80GB)",
            "bs1_avg_clip_duration_s": 6.54,
            "bf16_avg_latency_ms": 10.45, "tf32_avg_latency_ms": 10.31,
            "rtf_bf16": round(10.45 / 6540.0, 5),
            "note": "BS=1 latency is kernel-launch bound, so A100 and RTX 4070 "
                    "Laptop numbers land in the same ms range (see MEASURED "
                    "random-weight rows); do not scale by peak FLOPS."},
        "wav2vec2_base_flops_analytic": {
            "label": "ESTIMATE (analytic; params measured on random-weight build)",
            "params_M": w2v_meta.get("params_M"),
            "weight_bytes_fp32_MB": round((w2v_meta.get("params_M") or 94.4) * 4, 0),
            "formula": "transformer linear FLOPs/token ~= 2*L*(4d^2 attn proj + 8d^2 FFN) "
                       "= 2*12*12*768^2 ~= 170 MFLOP/token; +attention scores "
                       "4*L*d*T^2; conv front-end excluded (small vs transformer)",
            "tokens_per_sec": 50,  # 16000/320=50, actual 249 frames/5s
            "gflop_5s_transformer_est": 42.3,
            "gflop_10s_transformer_est": 86.8,
            "note": "checkpoint cold-load ESTIMATE: 378MB fp32 at 0.5-3 GB/s storage "
                    "= 0.13-0.76 s read + HF load overhead -> order 1 s one-time; "
                    "fp16 checkpoint halves bytes. NOT a per-clip cost."},
        "asr_not_in_codebase": {
            "label": "ESTIMATE-not-measured",
            "note": "No ASR exists in this repo and faster-whisper is not installed "
                    "in either bench env (tiny.en/base.en weights happen to be in "
                    "the local HF cache). Any fused-with-ASR budget must add a "
                    "Whisper allowance that is UNMEASURED here; plan 100-1000 ms "
                    "per 5-10s clip on GPU as a placeholder range only and measure "
                    "before claiming <1 s served latency including ASR."},
        "onnx_not_measured": {
            "label": "ESTIMATE-not-measured",
            "note": "torch.onnx.export fails in the torch env ('Module onnx is not "
                    "installed') and onnxruntime there exposes only CPU/Azure "
                    "providers (no CUDA EP). ONNX-GPU speedup is therefore an "
                    "unmeasured ESTIMATE (expect kernel-launch-bound, roughly "
                    "0.7-1.3x of eager fp16 at BS=1; measure after installing "
                    "onnx + onnxruntime-gpu). fp16 eager IS measured."},
    }
    g5 = timed.get("wav2vec2_rw_forward_gpu_fp32_5s")
    g10 = timed.get("wav2vec2_rw_forward_gpu_fp32_10s")
    g5h = timed.get("wav2vec2_rw_forward_gpu_fp16_5s")
    core5 = timed.get("wav2vec2_rw_extractor_core_gpu_fp32_5s")
    if g5 and g10:
        def _m(t):
            return round(t["median_ms"], 2) if t else None
        load_mono5 = timed.get("load_wav_mono_deep_5s")
        head = timed.get("classical_head_only_preloaded")
        est["wav2vec2_base_gpu_served_estimate"] = {
            "label": "ESTIMATE-sum of MEASURED components (random-weight forward) "
                     "+ small ESTIMATE allowances for pool/head/processor",
            "forward_fp32_gpu_ms": {"5s": _m(g5), "10s": _m(g10)},
            "forward_fp16_gpu_ms_5s": _m(g5h),
            "extractor_core_hidden8_10_pool_gpu_ms": {
                "5s": _m(core5),
                "10s": _m(timed.get("wav2vec2_rw_extractor_core_gpu_fp32_10s"))},
            "wav_load_ms_5s": _m(load_mono5),
            "sklearn_head_ms_ref": _m(head),
            "served_total_fp32_gpu_est_ms": {
                "5s": round((core5["median_ms"] if core5 else g5["median_ms"]) + 5 + 2, 1),
                "10s": round(((timed.get("wav2vec2_rw_extractor_core_gpu_fp32_10s") or g10)["median_ms"]) + 5 + 2, 1)},
            "served_total_fp16_gpu_est_ms_5s": round(g5h["median_ms"] + 5 + 2, 1) if g5h else None,
            "rtf_forward_gpu_fp32": {"5s": round(g5["median_ms"] / 5000, 5),
                                     "10s": round(g10["median_ms"] / 10000, 5)},
            "allowances_included_ms": "load+normalise-inside-core excluded: +5 ms processor/load, "
                                      "+2 ms pooling-mean + small logistic head (ESTIMATE; "
                                      "head-only measured separately is sub-ms to few-ms)",
            "caveat": "real checkpoint forward = same shapes; first-call CUDA "
                      "warmup and HF processor overhead excluded (see cold_start)"}
    return est


if __name__ == "__main__":
    raise SystemExit(main())
