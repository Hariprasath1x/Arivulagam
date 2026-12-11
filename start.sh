#!/usr/bin/env bash
set -euo pipefail

# Resolve repository and project directories portably (no hardcoded paths)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/Arivulagam"
BACKEND_DIR="$PROJECT_DIR/backend"
FRONTEND_DIR="$PROJECT_DIR/frontend"
VENV_DIR="$BACKEND_DIR/.venv"
VENV_PYTHON="$VENV_DIR/bin/python"
VENV_UVICORN="$VENV_DIR/bin/uvicorn"
REQUIREMENTS_FILE="$BACKEND_DIR/requirements.txt"
ENV_FILE="$BACKEND_DIR/.env"

BACKEND_HOST="127.0.0.1"
BACKEND_PORT="8000"
FRONTEND_PORT="5173"

OLLAMA_BASE_URL="http://127.0.0.1:11434"
GENERATION_MODEL="qwen3.5:4b"
EMBEDDING_MODEL="nomic-embed-text"

BACKEND_PID=""
FRONTEND_PID=""
CLEANING_UP=0

# Load optional overrides from backend/.env if present
if [[ -f "$ENV_FILE" ]]; then
  while IFS='=' read -r raw_key raw_val || [[ -n "${raw_key:-}" ]]; do
    key="$(echo "${raw_key:-}" | tr -d '[:space:]')"
    [[ -z "$key" || "$key" == \#* ]] && continue
    val="${raw_val:-}"
    val="${val%%#*}"
    val="$(echo "$val" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")"
    case "$key" in
      OLLAMA_BASE_URL) [[ -n "$val" ]] && OLLAMA_BASE_URL="$val" ;;
      OLLAMA_GENERATION_MODEL) [[ -n "$val" ]] && GENERATION_MODEL="$val" ;;
      OLLAMA_EMBEDDING_MODEL) [[ -n "$val" ]] && EMBEDDING_MODEL="$val" ;;
    esac
  done < "$ENV_FILE"
fi

stop_process_tree() {
  local pid="$1"
  local label="$2"
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    return 0
  fi

  # Terminate direct children (e.g., vite spawned by npm) first, then the parent PID
  if command -v pkill >/dev/null 2>&1; then
    pkill -TERM -P "$pid" 2>/dev/null || true
  fi
  kill -TERM "$pid" 2>/dev/null || true

  local waited=0
  while kill -0 "$pid" 2>/dev/null && [[ "$waited" -lt 10 ]]; do
    sleep 0.2
    waited=$((waited + 1))
  done

  if kill -0 "$pid" 2>/dev/null; then
    if command -v pkill >/dev/null 2>&1; then
      pkill -KILL -P "$pid" 2>/dev/null || true
    fi
    kill -KILL "$pid" 2>/dev/null || true
  fi

  wait "$pid" 2>/dev/null || true
  echo "Stopped $label (PID $pid)."
}

cleanup() {
  local exit_code=$?
  if [[ "$CLEANING_UP" -eq 1 ]]; then
    return
  fi
  CLEANING_UP=1

  if [[ -n "$FRONTEND_PID" || -n "$BACKEND_PID" ]]; then
    echo ""
    echo "Shutting down Arivulagam..."
    stop_process_tree "$FRONTEND_PID" "Frontend"
    stop_process_tree "$BACKEND_PID" "Backend"
  fi
  exit "$exit_code"
}

on_interrupt() {
  trap - INT TERM EXIT
  CLEANING_UP=1
  echo ""
  echo "Shutting down Arivulagam..."
  stop_process_tree "$FRONTEND_PID" "Frontend"
  stop_process_tree "$BACKEND_PID" "Backend"
  exit 0
}

trap on_interrupt INT TERM
trap cleanup EXIT

fail() {
  echo "Error: $1" >&2
  exit 1
}

# 1. Validate directory structure and dependency manifests
[[ -d "$PROJECT_DIR" ]] || fail "Project directory not found at: $PROJECT_DIR"
[[ -d "$BACKEND_DIR" ]] || fail "Backend directory not found at: $BACKEND_DIR"
[[ -d "$FRONTEND_DIR" ]] || fail "Frontend directory not found at: $FRONTEND_DIR"
[[ -f "$REQUIREMENTS_FILE" ]] || fail "Missing backend requirements file: $REQUIREMENTS_FILE"
[[ -f "$FRONTEND_DIR/package.json" ]] || fail "Missing frontend package.json: $FRONTEND_DIR/package.json"
[[ -f "$FRONTEND_DIR/package-lock.json" ]] || fail "Missing frontend package-lock.json: $FRONTEND_DIR/package-lock.json"

# 2. Validate Node.js and npm
command -v node >/dev/null 2>&1 || fail "Node.js is not installed. Install Node.js and retry."
command -v npm >/dev/null 2>&1 || fail "npm is not installed. Install npm and retry."

# 3. Validate or prepare existing backend Python virtual environment
if [[ ! -x "$VENV_PYTHON" ]]; then
  PYTHON_BIN=""
  for candidate in "$HOME/.pyenv/shims/python" "$(command -v python3.13 2>/dev/null || true)" "$(command -v python3 2>/dev/null || true)"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      PYTHON_BIN="$candidate"
      break
    fi
  done
  [[ -n "$PYTHON_BIN" ]] || fail "Python 3.13 not found. Install Python 3.13 via pyenv and retry."
  echo "Creating backend virtual environment at $VENV_DIR..."
  "$PYTHON_BIN" -m venv "$VENV_DIR" || fail "Failed to create virtual environment."
fi

# Verify Python 3.13 in venv
PY_VERSION="$("$VENV_PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
[[ "$PY_VERSION" == "3.13" ]] || fail "Expected Python 3.13 in $VENV_DIR, found Python $PY_VERSION."

# Install backend dependencies only if required imports are missing
if ! "$VENV_PYTHON" -c "import fastapi, uvicorn, pydantic, pydantic_settings, multipart, fitz, docx, chromadb, ollama, tiktoken, httpx, pytest" >/dev/null 2>&1; then
  echo "Installing backend dependencies from requirements.txt..."
  "$VENV_DIR/bin/pip" install -r "$REQUIREMENTS_FILE" || fail "Failed to install backend dependencies."
fi

[[ -x "$VENV_UVICORN" ]] || fail "uvicorn executable not found at $VENV_UVICORN."

# 4. Install frontend dependencies only if needed (respecting package-lock.json)
if [[ ! -d "$FRONTEND_DIR/node_modules" || ! -x "$FRONTEND_DIR/node_modules/.bin/vite" ]]; then
  echo "Installing frontend dependencies using npm ci..."
  (cd "$FRONTEND_DIR" && npm ci) || fail "Failed to install frontend dependencies."
fi

# 5. Validate Ollama service and required models
command -v curl >/dev/null 2>&1 || fail "curl is required to verify Ollama and service health."

OLLAMA_TAGS_JSON="$(curl -sf --max-time 5 "${OLLAMA_BASE_URL%/}/api/tags" 2>/dev/null || true)"
[[ -n "$OLLAMA_TAGS_JSON" ]] || fail "Ollama is not reachable at $OLLAMA_BASE_URL. Start Ollama with: ollama serve"

MODEL_STATUS="$("$VENV_PYTHON" -c '
import json, sys
data = json.loads(sys.argv[1])
available = [m.get("name", "") for m in data.get("models", [])]
required = [sys.argv[2], sys.argv[3]]
missing = [
    req for req in required
    if not any(name == req or name == f"{req}:latest" or name.startswith(f"{req}:") for name in available)
]
if missing:
    print("MISSING:" + ",".join(missing))
else:
    print("OK")
' "$OLLAMA_TAGS_JSON" "$GENERATION_MODEL" "$EMBEDDING_MODEL")" || fail "Failed to parse Ollama model list from $OLLAMA_BASE_URL."

if [[ "$MODEL_STATUS" == MISSING:* ]]; then
  missing_models="${MODEL_STATUS#MISSING:}"
  fail "Missing required Ollama model(s): $missing_models. Pull them with: ollama pull <model>"
fi
[[ "$MODEL_STATUS" == "OK" ]] || fail "Unexpected Ollama model verification output."

# 6. Ensure target ports are not already occupied by unrelated processes
if command -v lsof >/dev/null 2>&1; then
  if lsof -iTCP:"$BACKEND_PORT" -sTCP:LISTEN -t >/dev/null 2>&1; then
    fail "Port $BACKEND_PORT is already in use. Stop the process using port $BACKEND_PORT and retry."
  fi
  if lsof -iTCP:"$FRONTEND_PORT" -sTCP:LISTEN -t >/dev/null 2>&1; then
    fail "Port $FRONTEND_PORT is already in use. Stop the process using port $FRONTEND_PORT and retry."
  fi
fi

echo "========================================"
echo "          ARIVULAGAM"
echo "========================================"
echo ""
echo "Ollama       : Connected"
echo "Generation   : $GENERATION_MODEL"
echo "Embeddings   : $EMBEDDING_MODEL"
echo ""
echo "Backend      : Starting..."

(
  cd "$BACKEND_DIR"
  exec "$VENV_UVICORN" app.main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT"
) &
BACKEND_PID=$!

# Wait for backend health endpoint
backend_ready=0
for _ in $(seq 1 30); do
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    fail "Backend failed to start and exited unexpectedly."
  fi
  if curl -sf --max-time 2 "http://${BACKEND_HOST}:${BACKEND_PORT}/health" >/dev/null 2>&1; then
    backend_ready=1
    break
  fi
  sleep 0.5
done
[[ "$backend_ready" -eq 1 ]] || fail "Backend did not become healthy on http://${BACKEND_HOST}:${BACKEND_PORT}/health."

echo "Frontend     : Starting..."

(
  cd "$FRONTEND_DIR"
  exec npm run dev -- --port "$FRONTEND_PORT" --strictPort
) &
FRONTEND_PID=$!

# Wait for Vite dev server
frontend_ready=0
for _ in $(seq 1 30); do
  if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    fail "Frontend failed to start and exited unexpectedly."
  fi
  if curl -sf --max-time 2 "http://localhost:${FRONTEND_PORT}" >/dev/null 2>&1; then
    frontend_ready=1
    break
  fi
  sleep 0.5
done
[[ "$frontend_ready" -eq 1 ]] || fail "Frontend did not respond on http://localhost:${FRONTEND_PORT}."

echo ""
echo "Application  : http://localhost:${FRONTEND_PORT}"
echo "API          : http://${BACKEND_HOST}:${BACKEND_PORT}"
echo "API Docs     : http://${BACKEND_HOST}:${BACKEND_PORT}/docs"
echo ""
echo "Press CTRL+C to stop Arivulagam."

# Monitor child processes (compatible with macOS bash 3.2)
while true; do
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "Error: Backend process exited unexpectedly." >&2
    exit 1
  fi
  if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    echo "Error: Frontend process exited unexpectedly." >&2
    exit 1
  fi
  sleep 1
done
