#!/usr/bin/env bash
# Start the Ragas evaluation dashboard on http://localhost:8501 (set PORT to change it).
# The app itself runs separately (bash start.sh in the project root); the dashboard needs it
# only to start new evaluations, not to view earlier results.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
PORT="${PORT:-8501}"

[ -x .venv/bin/python ] || { echo "Run 'bash evaluation/setup.sh' first (no evaluation/.venv found)."; exit 1; }

APP_URL="$(.venv/bin/python -c 'from ragas_eval.config import get_settings; print(get_settings().app_url)')" \
  || { echo "Could not read evaluation/.env (see the error above)."; exit 1; }
if ! curl -fsS "${APP_URL}/api/health" >/dev/null 2>&1; then
  echo "Note: the app is not reachable at ${APP_URL}. Start it with 'bash start.sh' from the project root to run new evaluations."
fi

echo "Evaluation dashboard: http://localhost:${PORT}"
( sleep 3; command -v open >/dev/null 2>&1 && open "http://localhost:${PORT}" ) >/dev/null 2>&1 &
# Server address, headless mode and telemetry opt-out are in .streamlit/config.toml.
exec .venv/bin/python -m streamlit run dashboard.py --server.port "$PORT"
