#!/usr/bin/env bash
# Set up the Ragas evaluation tool in its own virtualenv (evaluation/.venv), separate from the
# app's .venv so Ragas and its dependencies never change the app's pinned packages.
# Safe to re-run. Usage: bash evaluation/setup.sh
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[31m✗\033[0m %s\n' "$*"; exit 1; }

bold "1/3  Python environment (evaluation/.venv)"
if command -v uv >/dev/null 2>&1; then
  [ -x .venv/bin/python ] || uv venv .venv --python 3.12
  uv pip install --python .venv/bin/python -r requirements.txt
else
  PY=""
  for candidate in python3.13 python3.12 python3; do
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] < (3, 14) else 1)'; then
      PY="$candidate"; break
    fi
  done
  [ -n "$PY" ] || die "Python 3.12 or 3.13 not found. Install uv (brew install uv) or Python 3.12 (brew install python@3.12)."
  [ -x .venv/bin/python ] || "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip --quiet
  .venv/bin/python -m pip install -r requirements.txt
fi
ok "Dependencies installed ($(.venv/bin/python --version))"

bold "2/3  Configuration (evaluation/.env)"
if [ -f .env ]; then
  ok "evaluation/.env already exists (left unchanged)"
else
  cp .env.example .env
  ok "Created evaluation/.env from .env.example"
fi

bold "3/3  Judge models (Ollama)"
setting() {
  .venv/bin/python -c 'import sys; from ragas_eval.config import get_settings; print(getattr(get_settings(), sys.argv[1]))' "$1"
}
JUDGE_MODEL="$(setting judge_model)" || die "Could not read evaluation/.env (see the error above)."
EMBEDDING_MODEL="$(setting embedding_model)" || die "Could not read evaluation/.env (see the error above)."
OLLAMA_URL="$(setting ollama_host)" || die "Could not read evaluation/.env (see the error above)."
if ! command -v ollama >/dev/null 2>&1; then
  warn "Ollama not installed. Install it, then run: ollama pull ${JUDGE_MODEL} && ollama pull ${EMBEDDING_MODEL}"
elif ! curl -fsS "${OLLAMA_URL}/api/version" >/dev/null 2>&1; then
  warn "Ollama is not reachable at ${OLLAMA_URL}. Start it, then run: ollama pull ${JUDGE_MODEL} && ollama pull ${EMBEDDING_MODEL}"
else
  for MODEL in "$JUDGE_MODEL" "$EMBEDDING_MODEL"; do
    printf '  Pulling %s\n' "$MODEL"
    OLLAMA_HOST="$OLLAMA_URL" ollama pull "$MODEL" || warn "Could not pull '${MODEL}'. Check the name in evaluation/.env."
  done
fi

bold "Setup complete"
cat <<EOF
  Start the app (from the project root):   bash start.sh
  Start the evaluation dashboard:          bash evaluation/start.sh   -> http://localhost:8501
  Check everything from the command line:  cd evaluation && .venv/bin/python -m ragas_eval check --judge-call
EOF
