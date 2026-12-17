#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
PORT="${PROPPULSE_PORT:-8765}"

# Verify core binaries
if ! command -v ffmpeg >/dev/null 2>&1 && [ ! -x "/opt/homebrew/bin/ffmpeg" ] && [ ! -x "/usr/local/bin/ffmpeg" ]; then
  echo "[PropPulse] ERROR: ffmpeg not found. Install via Homebrew (brew install ffmpeg) or apt." >&2
  exit 1
fi

REQ_HASH="$(shasum -a 256 requirements.txt | awk '{print $1}')"
if [ ! -x ".venv/bin/python" ] || [ ! -f ".venv/.deps_hash" ] || [ "$(cat .venv/.deps_hash 2>/dev/null || true)" != "$REQ_HASH" ]; then
  if [ ! -x ".venv/bin/python" ]; then
    echo "[PropPulse] Creating Python virtual environment (3.10–3.12)..."
    PY_BIN="$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)"
    "$PY_BIN" -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), f"Unsupported Python {sys.version}"'
    "$PY_BIN" -m venv .venv
  fi
  echo "[PropPulse] Installing/syncing Python dependencies..."
  .venv/bin/pip install -q -r requirements.txt
  echo "$REQ_HASH" > .venv/.deps_hash
fi

if [ ! -f "data/traders_catalog.json" ]; then
  .venv/bin/python scripts/build_catalog.py
fi

if [ ! -f "models/mediapipe/face_landmarker.task" ] || [ ! -f "models/mediapipe/pose_landmarker_lite.task" ] || [ ! -f "models/mediapipe/hand_landmarker.task" ]; then
  .venv/bin/python scripts/setup_models.py
fi

if [ ! -f "frontend/dist/index.html" ] || [ -n "$(find frontend/src frontend/index.html -newer frontend/dist/index.html 2>/dev/null | head -n 1)" ]; then
  if ! command -v npm >/dev/null 2>&1; then
    echo "[PropPulse] ERROR: npm not found. Install Node.js 20+ to build WebUI." >&2
    exit 1
  fi
  echo "[PropPulse] Building WebUI frontend (fresh or source updated)..."
  (cd frontend && ([ -d node_modules ] || npm install --no-audit --no-fund --silent) && npm run build)
fi

echo "[PropPulse] Starting cross-platform server at http://127.0.0.1:${PORT}"
exec .venv/bin/python -m uvicorn backend.orchestrator:app --host 127.0.0.1 --port "${PORT}" --timeout-graceful-shutdown 6
