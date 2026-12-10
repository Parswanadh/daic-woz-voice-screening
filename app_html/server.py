#!/usr/bin/env python3
"""HTML-UI backend for DAIC-WOZ short-clip screening (stdlib only).

Serves app_html/index.html and a tiny JSON API:
  GET  /api/healthz   -> {"ok": true}
  GET  /api/status    -> predictor availability + RAM + model files
  POST /api/predict   -> raw WAV bytes in body (optional ?transcript=...),
                         predictor.predict_audio() contract dict out.
  GET  /explainer     -> app_html/explainer.html if built, else 404 JSON
  GET  /report        -> report_v2/index.html (frameworks/parallelism report)
  GET  /download/Group8_DAICWOZ_Report.docx|.pdf -> report file as attachment

Run (from repo root):
  ~/miniconda3/bin/python app_html/server.py --port 8501
Binds 127.0.0.1 by default. Research screening only — not medical diagnosis.
"""
import argparse
import json
import sys
import tempfile
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
INDEX_PATH = APP_DIR / "index.html"
EXPLAINER_PATH = APP_DIR / "explainer.html"
REPORT_DIR = PROJECT_ROOT / "report_final"
# Whitelisted static routes: exact URL path -> (file, content_type, disposition).
# Dict lookup only — nothing from the request is joined into a filesystem path,
# so path traversal is impossible. Missing file -> 404 JSON.
STATIC_ROUTES = {
    "/explainer": (EXPLAINER_PATH, "text/html; charset=utf-8", None),
    "/report": (PROJECT_ROOT / "report_v2" / "index.html", "text/html; charset=utf-8", None),
    "/download/Group8_DAICWOZ_Report.docx": (
        REPORT_DIR / "Group8_DAICWOZ_Report.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        'attachment; filename="Group8_DAICWOZ_Report.docx"',
    ),
    "/download/Group8_DAICWOZ_Report.pdf": (
        REPORT_DIR / "Group8_DAICWOZ_Report.pdf",
        "application/pdf",
        'attachment; filename="Group8_DAICWOZ_Report.pdf"',
    ),
}
UPLOAD_DIR = Path("/tmp/opencode/html-ui-uploads")
MAX_BYTES = 200 * 1024 * 1024  # whole DAIC interview WAVs are ~25-45 MB

sys.path.insert(0, str(PROJECT_ROOT))
try:
    from src.evaluation import predictor as _predictor  # noqa: E402
    _IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - degraded serving
    _predictor = None
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return obj.item()
        except Exception:
            pass
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _ram_available_gb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return round(kb / 1024 / 1024, 2)
    except Exception:
        pass
    return None


def _wav_duration_sec(path):
    try:
        with wave.open(str(path), "rb") as w:
            rate = w.getframerate()
            return round(w.getnframes() / rate, 3) if rate else None
    except Exception:
        return None


class Handler(BaseHTTPRequestHandler):
    server_version = "DaicHtmlUI/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def _send_json(self, code, payload):
        body = json.dumps(_jsonable(payload), allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, code, body, content_type, disposition=None, head_only=False):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _serve_static_route(self, path, head_only=False):
        """Serve a whitelisted STATIC_ROUTES entry. True iff path was whitelisted."""
        entry = STATIC_ROUTES.get(path)
        if entry is None:
            return False
        file_path, content_type, disposition = entry
        try:
            body = file_path.read_bytes()
        except OSError:
            if path == "/explainer":
                payload = {"error": "explainer not built yet"}
            else:
                payload = {"error": "not found", "path": path}
            self._send_bytes(
                404, json.dumps(payload).encode(),
                "application/json; charset=utf-8", head_only=head_only,
            )
            return True
        self._send_bytes(200, body, content_type, disposition, head_only=head_only)
        return True

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/healthz":
            return self._send_json(200, {"ok": True})
        if parsed.path == "/api/status":
            availability = None
            if _predictor is not None:
                try:
                    availability = _predictor.model_availability()
                except Exception as exc:
                    availability = {"error": f"{type(exc).__name__}: {exc}"}
            return self._send_json(200, {
                "predictor_imported": _predictor is not None,
                "import_error": _IMPORT_ERROR,
                "model_availability": availability,
                "classical_joblib_exists": (PROJECT_ROOT / "models" / "classical.joblib").exists(),
                "ram_available_gb": _ram_available_gb(),
                "max_upload_mb": MAX_BYTES // (1024 * 1024),
                "disclaimer": "Research screening only — not medical diagnosis.",
            })
        if self._serve_static_route(parsed.path):
            return
        if parsed.path in ("/", "/index.html"):
            try:
                body = INDEX_PATH.read_bytes()
            except FileNotFoundError:
                return self._send_json(500, {"error": "index.html missing"})
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        return self._send_json(404, {"error": "not found", "path": parsed.path})

    def do_HEAD(self):
        parsed = urlparse(self.path)
        if self._serve_static_route(parsed.path, head_only=True):
            return
        if parsed.path in ("/", "/index.html"):
            try:
                body = INDEX_PATH.read_bytes()
            except OSError:
                self._send_bytes(
                    404, json.dumps({"error": "index.html missing"}).encode(),
                    "application/json; charset=utf-8", head_only=True,
                )
                return
            self._send_bytes(200, body, "text/html; charset=utf-8", head_only=True)
            return
        body = json.dumps({"error": "not found", "path": parsed.path}).encode()
        self._send_bytes(404, body, "application/json; charset=utf-8", head_only=True)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            return self._send_json(404, {"error": "not found", "path": parsed.path})
        if _predictor is None:
            return self._send_json(503, {"error": f"predictor unavailable: {_IMPORT_ERROR}"})
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._send_json(400, {"error": "empty body — POST raw WAV bytes"})
        if length > MAX_BYTES:
            return self._send_json(413, {"error": f"upload too large (>{MAX_BYTES // (1024 * 1024)} MB)"})
        raw = self.rfile.read(length)
        transcript = (parse_qs(parsed.query).get("transcript") or [None])[0]
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        tmp = None
        t0 = time.perf_counter()
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav", dir=UPLOAD_DIR) as f:
                f.write(raw)
                tmp = Path(f.name)
            duration = _wav_duration_sec(tmp)
            result = _predictor.predict_audio(str(tmp), transcript)
            result = dict(result)
            result["_server"] = {
                "ms": round((time.perf_counter() - t0) * 1000, 1),
                "duration_sec": duration,
                "bytes": len(raw),
            }
            if duration and duration > 60:
                result["_server"]["warning"] = (
                    "Whole-file analysis (>60 s): features include interviewer (Ellie) speech "
                    "and long silences, unlike the participant-only windows the model trained on — "
                    "treat this result as unreliable. Upload a 5–10 s participant-only clip instead."
                )
            return self._send_json(200, result)
        except Exception as exc:
            return self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
        finally:
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8501)
    args = ap.parse_args()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    print(f"DAIC-WOZ HTML UI on http://{args.host}:{args.port}/  predictor={'ok' if _predictor else _IMPORT_ERROR}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
