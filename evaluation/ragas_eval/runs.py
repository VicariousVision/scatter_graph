"""Evaluation runs on disk, and starting/stopping them as background processes.

Each run is a folder in evaluation/runs/:
    run.json       settings, status, progress and summary statistics
    samples.jsonl  one line per evaluated answer: question, answer, contexts, scores, errors
    log.txt        output of the background process
Both JSON files are replaced atomically, so the dashboard can read them while a run writes.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import EVAL_DIR, RUNS_DIR

RUN_FILE, SAMPLES_FILE, LOG_FILE = "run.json", "samples.jsonl", "log.txt"
ACTIVE = ("queued", "running")

# Processes started by this dashboard process. Polling them reaps finished children, which
# would otherwise linger as zombies and still look alive to os.kill(pid, 0).
_children: dict[str, subprocess.Popen[bytes]] = {}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_dir(run_id: str) -> Path:
    path = (RUNS_DIR / run_id).resolve()
    if path.parent != RUNS_DIR.resolve() or not (path / RUN_FILE).is_file():
        raise FileNotFoundError(f"No run {run_id!r} in {RUNS_DIR}")
    return path


def create_run(config: dict[str, Any]) -> Path:
    """Make a run folder from a config with name, source, metrics and judge."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "-", config.get("name", "").lower()).strip("-")[:40] or "run"
    path = RUNS_DIR / f"{stamp}-{slug}"
    n = 1
    while path.exists():
        n += 1
        path = RUNS_DIR / f"{stamp}-{slug}-{n}"
    path.mkdir()
    run = {
        "id": path.name,
        "name": config.get("name") or path.name,
        "created_at": now(),
        "started_at": None,
        "finished_at": None,
        "status": "queued",
        "pid": None,
        "error": None,
        "source": config["source"],
        "metrics": config["metrics"],
        "judge": config.get("judge", {}),
        "app": {},
        "progress": {"phase": "queued", "done": 0, "total": 0, "message": "Waiting to start"},
        "summary": {},
    }
    write_run(path, run)
    write_samples(path, [])
    return path


def read_run(path: Path) -> dict[str, Any]:
    run = json.loads((path / RUN_FILE).read_text(encoding="utf-8"))
    run["dir"] = str(path)
    return run


def write_run(path: Path, run: dict[str, Any]) -> None:
    _write_json(path / RUN_FILE, {k: v for k, v in run.items() if k != "dir"})


def read_samples(path: Path) -> list[dict[str, Any]]:
    file = path / SAMPLES_FILE
    if not file.is_file():
        return []
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_samples(path: Path, samples: list[dict[str, Any]]) -> None:
    tmp = path / (SAMPLES_FILE + ".tmp")
    tmp.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples), encoding="utf-8")
    tmp.replace(path / SAMPLES_FILE)


def read_log(path: Path, max_chars: int = 20000) -> str:
    file = path / LOG_FILE
    if not file.is_file():
        return ""
    text = file.read_text(encoding="utf-8", errors="replace")
    return text[-max_chars:]


def list_runs() -> list[dict[str, Any]]:
    """All runs, newest first. Unreadable folders are skipped."""
    if not RUNS_DIR.is_dir():
        return []
    runs = []
    for path in RUNS_DIR.iterdir():
        if (path / RUN_FILE).is_file():
            try:
                runs.append(read_run(path))
            except (OSError, ValueError):
                continue
    return sorted(runs, key=lambda r: r.get("created_at") or "", reverse=True)


def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    for child in _children.values():
        if child.pid == pid:
            return child.poll() is None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def effective_status(run: dict[str, Any]) -> str:
    """The stored status, or "interrupted" if the run's process is gone without finishing."""
    status = run.get("status", "unknown")
    if status not in ACTIVE:
        return status
    child = _children.get(run.get("id", ""))
    if child is not None and child.poll() is None:
        return status
    if pid_alive(run.get("pid")):
        return status
    if status == "queued" and child is None and _age_seconds(run.get("created_at")) < 30:
        return status  # started from the command line a moment ago
    return "interrupted"


def _age_seconds(stamp: Optional[str]) -> float:
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(stamp or "")).total_seconds()
    except ValueError:
        return float("inf")


def start_background(path: Path) -> int:
    """Run (or resume) a run in a separate process that outlives dashboard reruns."""
    with open(path / LOG_FILE, "ab") as log:
        log.write(f"\n=== {now()} starting ===\n".encode())
        log.flush()
        child = subprocess.Popen(
            [sys.executable, "-u", "-m", "ragas_eval", "execute", str(path)],
            cwd=EVAL_DIR,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # not killed when Streamlit reruns or stops
        )
    _children[path.name] = child
    return child.pid


def stop(run: dict[str, Any]) -> bool:
    """Ask a running evaluation to stop. It saves what it has and is marked cancelled."""
    child = _children.get(run.get("id", ""))
    pid = run.get("pid") or (child.pid if child is not None else None)
    if not pid_alive(pid):
        return False
    os.kill(pid, signal.SIGTERM)
    return True
