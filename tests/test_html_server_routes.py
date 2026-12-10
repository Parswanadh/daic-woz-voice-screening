"""Route tests for app_html/server.py whitelisted static routes.

Spawns the stdlib server as a subprocess on port 8511 with the conda
python, then issues sequential urllib GETs:
  /explainer (200 HTML or graceful 404 JSON while E1 has not landed),
  /report (200 containing DAIC-WOZ when report_v2/index.html exists,
           else graceful 404 JSON), both report downloads (200 + correct
  Content-Type/Content-Disposition + non-empty), /api/healthz,
  path-traversal attempt -> 404, unknown path -> 404, and one HEAD on a
  download.

Run:  ~/miniconda3/bin/python -m pytest tests/test_html_server_routes.py -v
"""
from __future__ import annotations

import atexit
import http.client
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER_PY = PROJECT_ROOT / "app_html" / "server.py"
REPORT_INDEX = PROJECT_ROOT / "report_v2" / "index.html"
PORT = 8511
BASE = f"http://127.0.0.1:{PORT}"

DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
PDF_TYPE = "application/pdf"


def _conda_python() -> str:
    candidate = Path.home() / "miniconda3" / "bin" / "python"
    return str(candidate) if candidate.exists() else "python3"


def _get(path: str, timeout: float = 15.0):
    """urllib GET returning (status, headers, body) without raising on HTTP errors."""
    try:
        with urllib.request.urlopen(BASE + path, timeout=timeout) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


@pytest.fixture(scope="module")
def server():
    proc = subprocess.Popen(
        [_conda_python(), str(SERVER_PY), "--port", str(PORT)],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    atexit.register(proc.terminate)
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early with code {proc.returncode}")
            try:
                status, _, _ = _get("/api/healthz", timeout=2)
                if status == 200:
                    break
            except Exception:
                pass
            time.sleep(0.25)
        else:
            raise RuntimeError("server did not become healthy on port 8511")
        yield BASE
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_healthz(server):
    status, headers, body = _get("/api/healthz")
    assert status == 200
    assert "application/json" in headers.get("Content-Type", "")
    assert json.loads(body) == {"ok": True}


def test_explainer_html_or_graceful_404(server):
    status, headers, body = _get("/explainer")
    ctype = headers.get("Content-Type", "")
    assert status in (200, 404), f"/explainer -> {status}"
    if status == 200:
        assert "text/html" in ctype
        assert len(body) > 0
    else:  # E1 has not landed explainer.html yet
        assert "application/json" in ctype
        assert json.loads(body) == {"error": "explainer not built yet"}


def test_report(server):
    if REPORT_INDEX.exists():
        status, headers, body = _get("/report")
        assert status == 200
        assert "text/html" in headers.get("Content-Type", "")
        assert b"DAIC-WOZ" in body
    else:  # route must degrade to 404 JSON, not crash, while the file is absent
        status, headers, body = _get("/report")
        assert status == 404
        assert "application/json" in headers.get("Content-Type", "")
        assert json.loads(body)["error"] == "not found"


def test_download_docx(server):
    status, headers, body = _get("/download/Group8_DAICWOZ_Report.docx")
    assert status == 200
    assert DOCX_TYPE in headers.get("Content-Type", "")
    assert headers.get("Content-Disposition", "") == (
        'attachment; filename="Group8_DAICWOZ_Report.docx"'
    )
    assert len(body) > 100 * 1024


def test_download_pdf(server):
    status, headers, body = _get("/download/Group8_DAICWOZ_Report.pdf")
    assert status == 200
    assert PDF_TYPE in headers.get("Content-Type", "")
    assert headers.get("Content-Disposition", "") == (
        'attachment; filename="Group8_DAICWOZ_Report.pdf"'
    )
    assert len(body) > 10 * 1024


def test_head_download_pdf(server):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    try:
        conn.request("HEAD", "/download/Group8_DAICWOZ_Report.pdf")
        resp = conn.getresponse()
        body = resp.read()
        assert resp.status == 200
        assert PDF_TYPE in (resp.getheader("Content-Type") or "")
        assert resp.getheader("Content-Disposition") == (
            'attachment; filename="Group8_DAICWOZ_Report.pdf"'
        )
        assert int(resp.getheader("Content-Length") or 0) > 10 * 1024
        assert body == b""
    finally:
        conn.close()


def test_path_traversal_rejected(server):
    # Raw path via http.client so no client-side URL normalisation can mask it.
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    try:
        conn.request("GET", "/download/../server.py")
        resp = conn.getresponse()
        body = resp.read()
        assert resp.status == 404
        assert "application/json" in (resp.getheader("Content-Type") or "")
        assert json.loads(body)["error"] == "not found"
    finally:
        conn.close()


def test_unknown_path_404(server):
    status, headers, body = _get("/no-such-route-xyz")
    assert status == 404
    assert "application/json" in headers.get("Content-Type", "")
    assert json.loads(body) == {"error": "not found", "path": "/no-such-route-xyz"}
