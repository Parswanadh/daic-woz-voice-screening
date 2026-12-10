#!/usr/bin/env bash
# deploy_tunnel.sh — launch a Cloudflare Quick Tunnel to a local port.
#
# Note on naming: the user said "cwfangler" — this is in fact `cloudflared`
# (Cloudflare's tunnel client) in Quick Tunnel mode. A Quick Tunnel needs
# NO Cloudflare account, API token, zone, or config file: it simply assigns
# a random *.trycloudflare.com URL that forwards to the local port.
# Trade-off: the URL is ephemeral (it changes every time the tunnel restarts)
# and there is no authentication/access control on it by design.
#
# Why `--config /dev/null`: this machine has ~/.cloudflared/config.yml for an
# unrelated named tunnel (nod.parswanadh.dev). Without an explicit empty
# config, cloudflared picks up that file's credentials-file, the Quick Tunnel
# registers with Cloudflare's edge incorrectly, and the public URL returns
# bare 404s forever (verified 2026-12-10: 404 at 4+ min, no origin hits in
# the log). With `--config /dev/null` the same command returned 200 in ~60s.
# (The pre-existing :3000 quick tunnel on this box uses the same flag.)
#
# Usage:
#   scripts/deploy_tunnel.sh [PORT] [NAME]
#     PORT   local port to expose   (default: 8501)
#     NAME   short label            (default: ui)
#
# Examples:
#   scripts/deploy_tunnel.sh 8501 ui
#   scripts/deploy_tunnel.sh 8765 report
#
# Artifacts (under <project>/logs/):
#   cloudflared-<NAME>.log   cloudflared stdout/stderr (truncated per launch)
#   cloudflared-<NAME>.pid   pid of the running cloudflared process
#   cloudflared-<NAME>.url   the https://*.trycloudflare.com public URL
#
# The tunnel forwards to the port, not to a specific backend process, so it
# survives local server restarts (brief 502s while the backend is down).
# Re-running this script kills the previous tunnel for the same NAME
# (by pidfile) and starts a fresh one with a new URL.
set -euo pipefail

PORT="${1:-8501}"
NAME="${2:-ui}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$PROJECT_DIR/logs"
LOG_FILE="$LOG_DIR/cloudflared-${NAME}.log"
PID_FILE="$LOG_DIR/cloudflared-${NAME}.pid"
URL_FILE="$LOG_DIR/cloudflared-${NAME}.url"

# --- validate args ---------------------------------------------------------
case "$PORT" in
  ''|*[!0-9]*) echo "error: PORT must be numeric (got: $PORT)" >&2; exit 2 ;;
esac
case "$NAME" in
  ''|*[!A-Za-z0-9_-]*) echo "error: NAME must be [A-Za-z0-9_-]+ (got: $NAME)" >&2; exit 2 ;;
esac

# --- locate cloudflared ----------------------------------------------------
if [ -x "$HOME/.local/bin/cloudflared" ]; then
  CLOUDFLARED_BIN="$HOME/.local/bin/cloudflared"
elif command -v cloudflared >/dev/null 2>&1; then
  CLOUDFLARED_BIN="$(command -v cloudflared)"
else
  echo "error: cloudflared not found (looked in ~/.local/bin and PATH)" >&2
  exit 1
fi

is_cloudflared_pid() {
  local pid="$1"
  [ -n "$pid" ] && [ -d "/proc/$pid" ] && \
    tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q 'cloudflared'
}

mkdir -p "$LOG_DIR"

# --- kill any existing tunnel for this NAME (by pidfile) -------------------
if [ -f "$PID_FILE" ]; then
  old_pid="$(tr -d '[:space:]' < "$PID_FILE" || true)"
  if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
    if is_cloudflared_pid "$old_pid"; then
      echo "Stopping previous tunnel (name=$NAME pid=$old_pid)..."
      kill "$old_pid" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "$old_pid" 2>/dev/null || break
        sleep 1
      done
      kill -0 "$old_pid" 2>/dev/null && kill -9 "$old_pid" 2>/dev/null || true
    else
      echo "Warning: pidfile pid $old_pid is not a cloudflared process; leaving it alone." >&2
    fi
  fi
  rm -f "$PID_FILE"
fi

# --- launch (detached, survives terminal close) ----------------------------
: > "$LOG_FILE"   # fresh log so URL extraction only sees this run
echo "Launching cloudflared quick tunnel -> http://127.0.0.1:${PORT} (name=${NAME})"
setsid "$CLOUDFLARED_BIN" tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate --config /dev/null >>"$LOG_FILE" 2>&1 </dev/null &
pid=$!

# setsid may fork in some shells; if $! is not cloudflared itself, resolve the child.
sleep 1
if ! is_cloudflared_pid "$pid"; then
  child="$(pgrep -P "$pid" 2>/dev/null | head -n1 || true)"
  if [ -n "$child" ] && is_cloudflared_pid "$child"; then
    pid="$child"
  fi
fi
echo "$pid" > "$PID_FILE"
echo "cloudflared pid: $pid (pidfile: $PID_FILE)"

# --- wait for the trycloudflare URL (up to ~60s) ----------------------------
url=""
for _ in $(seq 1 60); do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "error: cloudflared (pid $pid) exited early. Log tail:" >&2
    tail -n 50 "$LOG_FILE" >&2 || true
    exit 1
  fi
  url="$(grep -Eo 'https://[A-Za-z0-9-]+\.trycloudflare\.com' "$LOG_FILE" 2>/dev/null | tail -n1 || true)"
  [ -n "$url" ] && break
  sleep 1
done

if [ -z "$url" ]; then
  echo "error: no trycloudflare URL appeared in $LOG_FILE within 60s. Log:" >&2
  tail -n 50 "$LOG_FILE" >&2 || true
  exit 1
fi

echo "$url" > "$URL_FILE"
echo "Public URL (${NAME} -> http://127.0.0.1:${PORT}): $url"
echo "  url file: $URL_FILE"
echo "  log file: $LOG_FILE"
echo "  pid file: $PID_FILE"
