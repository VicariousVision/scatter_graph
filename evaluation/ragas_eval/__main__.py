"""Command line for the evaluation tool. Run from the evaluation/ folder:

    .venv/bin/python -m ragas_eval check [--judge-call]
    .venv/bin/python -m ragas_eval run --testset starter.jsonl [--metrics faithfulness,answer_relevancy]
    .venv/bin/python -m ragas_eval run --chat [--conversation ID ...]
    .venv/bin/python -m ragas_eval resume RUN_ID
    .venv/bin/python -m ragas_eval list | metrics
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import httpx

from . import runs, testsets
from .clients import AppClient, AppError, chat_blockers, model_installed, ollama_models
from .config import get_settings
from .metrics import METRICS, default_metrics
from .runner import execute


def _metric_keys(value: Optional[str], chat: bool) -> list[str]:
    if not value:
        return default_metrics(chat)
    keys = [k.strip() for k in value.split(",") if k.strip()]
    unknown = [k for k in keys if k not in METRICS]
    if unknown:
        raise SystemExit(f"Unknown metric(s): {', '.join(unknown)}. See: python -m ragas_eval metrics")
    return keys


def _check(judge_call: bool) -> int:
    s = get_settings()
    ok = True
    print(f"App at {s.app_url}")
    try:
        with AppClient(s.app_url, timeout=10) as app:
            health = app.health()
        for name, component in health.get("components", {}).items():
            print(f"  [{'ok' if component.get('ok') else 'FAIL'}] {name}: {component.get('detail')}")
        if chat_blockers(health):
            ok = False
    except AppError as exc:
        print(f"  [FAIL] {exc}")
        ok = False

    print(f"Ollama at {s.ollama_host}")
    try:
        installed = ollama_models(s.ollama_host)
        for role, model in (("judge", s.judge_model), ("embeddings", s.embedding_model)):
            present = model_installed(model, installed)
            ok = ok and present
            print(f"  [{'ok' if present else 'FAIL'}] {role}: {model}" + ("" if present else f" (run `ollama pull {model}`)"))
    except httpx.HTTPError as exc:
        print(f"  [FAIL] not reachable ({type(exc).__name__})")
        return 1

    if judge_call and ok:
        from pydantic import BaseModel

        from .judge import JudgeError, OllamaJudge

        class Ping(BaseModel):
            ok: bool

        started = time.perf_counter()
        try:
            asyncio.run(OllamaJudge(s).agenerate('Return a JSON object {"ok": true}.', Ping))
            print(f"  [ok] judge returned valid JSON in {time.perf_counter() - started:.1f} s")
        except JudgeError as exc:
            print(f"  [FAIL] judge call: {exc}")
            ok = False
    return 0 if ok else 1


def _run(args: argparse.Namespace) -> int:
    s = get_settings()
    if args.testset:
        name = testsets.safe_name(args.testset)
        testsets.load(name)  # fail now, with the line number, if the file is invalid
        source = {"type": "testset", "testset": name, "limit": args.limit}
        default_name = Path(name).stem
    else:
        source = {"type": "chat", "conversations": args.conversation or "all"}
        default_name = "chat history"
    path = runs.create_run(
        {
            "name": args.name or default_name,
            "source": source,
            "metrics": _metric_keys(args.metrics, chat=not args.testset),
            "judge": {"model": args.judge_model or s.judge_model, "embedding_model": args.embedding_model or s.embedding_model},
        }
    )
    print(f"Run {path.name} (open the dashboard to see results)")
    return execute(path)


def _list() -> int:
    for run in runs.list_runs():
        summary = run.get("summary") or {}
        means = ", ".join(
            f"{k}={v['mean']:.2f}" for k, v in (summary.get("metrics") or {}).items() if v.get("mean") is not None
        )
        print(f"{run['id']}  {runs.effective_status(run):<11} {summary.get('samples', 0):>4} answers  {means}")
    return 0


def _metrics() -> int:
    for spec in METRICS.values():
        flags = [f for f, on in (("reference", spec.needs_reference), ("default", spec.default)) if on]
        print(f"{spec.key:<24} {spec.label:<34} {spec.cost:<36} {' '.join(flags)}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(prog="python -m ragas_eval", description="Ragas evaluation for Legal GraphRAG")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="check the app, Ollama and the judge models")
    check.add_argument("--judge-call", action="store_true", help="also send one tiny request to the judge model")

    run = sub.add_parser("run", help="create a run and execute it in the foreground")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--testset", help="file name in evaluation/testsets/, e.g. starter.jsonl")
    source.add_argument("--chat", action="store_true", help="evaluate answers from the app's chat history")
    run.add_argument("--conversation", action="append", help="conversation id to include (repeatable; default: all)")
    run.add_argument("--metrics", help="comma-separated metric keys (default: the default set)")
    run.add_argument("--limit", type=int, help="only the first N questions of the test set")
    run.add_argument("--name", help="a name for the run")
    run.add_argument("--judge-model", help="Ollama model that grades the answers")
    run.add_argument("--embedding-model", help="Ollama embedding model for the metrics that need one")

    resume = sub.add_parser("resume", help="continue a stopped or failed run")
    resume.add_argument("run_id")
    run_folder = sub.add_parser("execute", help="execute a run folder (used by the dashboard)")
    run_folder.add_argument("path", type=Path)
    sub.add_parser("list", help="list runs")
    sub.add_parser("metrics", help="list the available metrics")

    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            return _check(args.judge_call)
        if args.command == "run":
            return _run(args)
        if args.command == "resume":
            return execute(runs.run_dir(args.run_id))
        if args.command == "execute":
            return execute(args.path)
        if args.command == "list":
            return _list()
        return _metrics()
    except (testsets.TestsetError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
