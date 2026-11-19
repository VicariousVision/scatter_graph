"""Executes one evaluation run: get answers from the app, score them, then summarise.

Answers come from one of two sources:
- a test set: each question is sent to POST /api/ask (single turn, nothing saved in the app);
- chat history: answers already given in the app's conversations, read with their contexts.

Progress and results are saved after every question, so the dashboard can show a run while
it works, and a stopped or failed run can be resumed without redoing finished work.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from . import runs, testsets
from .clients import AppClient, AppError, chat_blockers, model_installed, ollama_models
from .config import Settings, get_settings
from .metrics import METRICS, TESTSET_ONLY

logger = logging.getLogger(__name__)

# If this many questions in a row fail, the app is down rather than one question being bad.
MAX_APP_FAILURES_IN_A_ROW = 3
EMBEDDING_METRICS = {"answer_relevancy", "semantic_similarity"}

Progress = Callable[[str, int, int, str], None]


def _on_sigterm(_signum: int, _frame: Any) -> None:
    # The dashboard's Stop button sends SIGTERM. Unwind like Ctrl+C so results are saved.
    raise KeyboardInterrupt


def _empty_sample(sample_id: str, question: str) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "question": question,
        "reference": None,
        "expect_no_answer": None,
        "expected_sources": [],
        "tags": [],
        "notes": None,
        "answer": None,
        "no_answer": None,
        "contexts": None,
        "sources": [],
        "latency_s": None,
        "app_error": None,
        "scores": {},
        "skipped": {},
        "errors": {},
        "timings": {},
    }


def _merge(done: list[dict[str, Any]], old: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Samples handled so far in this pass, then earlier samples not reached yet."""
    ids = {s["sample_id"] for s in done}
    return done + [s for s in old if s["sample_id"] not in ids]


def _require_app(app: AppClient) -> dict[str, Any]:
    health = app.health()
    blockers = chat_blockers(health)
    if blockers:
        raise AppError("The app can't answer questions yet: " + "; ".join(blockers))
    return health


def _collect_testset(path: Path, run: dict[str, Any], s: Settings, samples: list[dict[str, Any]], progress: Progress) -> None:
    source = run["source"]
    cases = testsets.load(source["testset"])
    if source.get("limit"):
        cases = cases[: int(source["limit"])]
    if not cases:
        raise testsets.TestsetError(f"{source['testset']} has no questions.")
    old = list(samples)
    by_id = {x["sample_id"]: x for x in old}
    done: list[dict[str, Any]] = []
    failures = 0
    with AppClient(s.app_url, s.app_timeout_seconds) as app:
        health = _require_app(app)
        run["app"] = run.get("app") or {
            "url": s.app_url,
            "llm_model": health.get("models", {}).get("llm"),
            "embedding_model": health.get("models", {}).get("embedder"),
        }
        for n, case in enumerate(cases):
            previous = by_id.get(case.id)
            if (
                previous is not None
                and previous.get("answer") is not None
                and not previous.get("app_error")
                and previous["question"] == case.question
            ):
                sample = previous
            else:
                progress("answering", n, len(cases), f"Asking the app: {case.question[:120]}")
                sample = _empty_sample(case.id, case.question)
                started = time.perf_counter()
                try:
                    result = app.ask(case.question)
                except AppError as exc:
                    failures += 1
                    sample["app_error"] = str(exc)
                    logger.warning("Question %s failed: %s", case.id, exc)
                    if failures >= MAX_APP_FAILURES_IN_A_ROW:
                        done.append(sample)
                        samples[:] = _merge(done, old)
                        raise AppError(f"{failures} questions in a row failed. Last error: {exc}") from exc
                else:
                    failures = 0
                    sample.update(
                        answer=result.get("answer") or "",
                        no_answer=bool(result.get("no_answer")),
                        contexts=result.get("contexts"),
                        sources=result.get("sources") or [],
                        latency_s=round(time.perf_counter() - started, 2),
                    )
                    run["app"] = {"url": s.app_url, **(result.get("config") or {})}
            # The test case's expectations may have been edited since a stopped run. The
            # answer stays valid, but scores that compare against the old ones don't.
            expectations = {
                "reference": case.reference,
                "expect_no_answer": case.expected_refusal,
                "expected_sources": case.expected_sources,
            }
            if any(sample.get(k) != v for k, v in expectations.items()):
                for bucket in ("scores", "skipped", "errors"):
                    for key in TESTSET_ONLY:
                        sample[bucket].pop(key, None)
            sample.update(expectations, tags=case.tags, notes=case.notes)
            done.append(sample)
            samples[:] = _merge(done, old)
            runs.write_samples(path, samples)
    samples[:] = done


def _collect_chat(path: Path, run: dict[str, Any], s: Settings, samples: list[dict[str, Any]], progress: Progress) -> None:
    by_id = {x["sample_id"]: x for x in samples}
    done: list[dict[str, Any]] = []
    with AppClient(s.app_url, s.app_timeout_seconds) as app:
        health = app.health()
        run["app"] = {
            "url": s.app_url,
            "llm_model": health.get("models", {}).get("llm"),
            "embedding_model": health.get("models", {}).get("embedder"),
        }
        wanted = run["source"].get("conversations") or "all"
        ids = [c["id"] for c in app.conversations()] if wanted == "all" else list(wanted)
        for n, conversation_id in enumerate(ids):
            progress("collecting", n, len(ids), "Reading chat history")
            conversation = app.conversation(conversation_id)
            question: Optional[str] = None
            turn = 0
            for message in conversation.get("messages", []):
                if message["role"] == "user":
                    question, turn = message["content"], turn + 1
                    continue
                if message["role"] != "assistant" or question is None:
                    continue
                if message["id"] in by_id:
                    done.append(by_id[message["id"]])
                    continue
                sample = _empty_sample(message["id"], question)
                sample.update(
                    conversation_id=conversation_id,
                    conversation_title=conversation.get("title"),
                    turn=turn,
                    # Follow-ups were answered with the conversation history, but are scored
                    # on their own text; the tag lets the dashboard compare the two groups.
                    tags=["first question" if turn == 1 else "follow-up"],
                    answer=message.get("content") or "",
                    no_answer=bool(message.get("no_answer")),
                    contexts=message.get("contexts"),
                    sources=message.get("sources") or [],
                    created_at=message.get("created_at"),
                )
                done.append(sample)
    if not done:
        raise AppError("No answers found in the selected conversations.")
    samples[:] = done
    runs.write_samples(path, samples)


def _require_models(s: Settings, judge_model: Optional[str], embedding_model: Optional[str]) -> None:
    from .judge import JudgeUnavailable

    try:
        installed = ollama_models(s.ollama_host)
    except httpx.HTTPError as exc:
        raise JudgeUnavailable(f"Ollama is not reachable at {s.ollama_host} ({type(exc).__name__}).") from exc
    missing = [m for m in (judge_model, embedding_model) if m and not model_installed(m, installed)]
    if missing:
        raise JudgeUnavailable(
            "Not pulled in Ollama: " + ", ".join(missing) + ". Run " + " && ".join(f"`ollama pull {m}`" for m in missing)
        )


async def _score(path: Path, run: dict[str, Any], s: Settings, samples: list[dict[str, Any]], progress: Progress) -> None:
    # Imported here: Ragas is heavy, and collecting answers doesn't need it.
    from .judge import OllamaEmbedder, OllamaJudge
    from .scoring import Scorer

    keys: list[str] = run["metrics"]
    chosen = run.get("judge") or {}
    judge = OllamaJudge(s, chosen.get("model"))
    embedder = OllamaEmbedder(s, chosen.get("embedding_model"))
    run["judge"] = {
        "model": judge.model,
        "embedding_model": embedder.model,
        "temperature": s.judge_temperature,
        "num_ctx": s.judge_num_ctx,
        "max_tokens": s.judge_max_tokens,
        "format": s.judge_format,
        "think": s.judge_think,
        "answer_relevancy_strictness": s.answer_relevancy_strictness,
    }
    scorer = Scorer(keys, judge, embedder, s.answer_relevancy_strictness)
    todo = [x for x in samples if scorer.pending(x)]
    gradable = [x for x in todo if x.get("answer") is not None and not x.get("app_error")]
    if gradable and scorer.uses_models:
        needs_judge = any(METRICS[k].ragas and k != "semantic_similarity" for k in keys)
        needs_embedder = any(k in EMBEDDING_METRICS for k in keys)
        _require_models(s, judge.model if needs_judge else None, embedder.model if needs_embedder else None)

    total, finished = len(samples), len(samples) - len(todo)
    progress("scoring", finished, total, "Scoring answers")
    slots = asyncio.Semaphore(s.scoring_concurrency)

    async def score_one(sample: dict[str, Any]) -> None:
        nonlocal finished
        async with slots:
            progress("scoring", finished, total, f"Scoring: {sample['question'][:120]}")
            await scorer.score(sample)
            finished += 1
            runs.write_samples(path, samples)
            progress("scoring", finished, total, f"Scored {finished} of {total}")

    await asyncio.gather(*(score_one(x) for x in todo))


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "median": None, "std": None, "min": None, "max": None, "count": 0}
    return {
        "mean": round(statistics.fmean(values), 4),
        "median": round(statistics.median(values), 4),
        "std": round(statistics.pstdev(values), 4) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "count": len(values),
    }


def summarize(samples: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    metrics = {}
    for key in keys:
        values = [x["scores"][key] for x in samples if key in x.get("scores", {})]
        metrics[key] = _stats(values) | {
            "skipped": sum(key in x.get("skipped", {}) for x in samples),
            "errors": sum(key in x.get("errors", {}) for x in samples),
        }
    answered = [x for x in samples if x.get("answer") is not None and not x.get("app_error")]
    latencies = sorted(x["latency_s"] for x in answered if x.get("latency_s") is not None)
    latency = _stats(latencies)
    if latencies:
        latency["p90"] = latencies[min(len(latencies) - 1, round(0.9 * (len(latencies) - 1)))]
    return {
        "samples": len(samples),
        "answered": len(answered),
        "app_errors": sum(bool(x.get("app_error")) for x in samples),
        "refusals": sum(bool(x.get("no_answer")) for x in answered),
        "false_refusals": sum(bool(x.get("no_answer")) and x.get("expect_no_answer") is False for x in answered),
        "missed_refusals": sum(not x.get("no_answer") and x.get("expect_no_answer") is True for x in answered),
        "expectations_set": sum(x.get("expect_no_answer") is not None for x in answered),
        "latency": latency,
        "metrics": metrics,
    }


def execute(path: Path) -> int:
    """Run or resume the run in ``path``. Returns 0 when it finished."""
    path = path.resolve()
    s = get_settings()
    run = runs.read_run(path)
    pid = run.get("pid")
    if run.get("status") in runs.ACTIVE and pid and pid != os.getpid() and runs.pid_alive(pid):
        logger.error("Run %s is already being executed by process %s.", run["id"], pid)
        return 2

    run.update(status="running", pid=os.getpid(), started_at=runs.now(), finished_at=None, error=None)
    runs.write_run(path, run)

    def progress(phase: str, done: int, total: int, message: str) -> None:
        run["progress"] = {"phase": phase, "done": done, "total": total, "message": message, "updated_at": runs.now()}
        runs.write_run(path, run)

    samples = runs.read_samples(path)
    previous_handler = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        logger.info("Run %s: %s, metrics %s", run["id"], run["source"], ", ".join(run["metrics"]))
        if run["source"]["type"] == "testset":
            _collect_testset(path, run, s, samples, progress)
        else:
            _collect_chat(path, run, s, samples, progress)
        asyncio.run(_score(path, run, s, samples, progress))
        run["status"] = "done"
        progress("done", len(samples), len(samples), "Finished")
    except KeyboardInterrupt:
        run["status"] = "cancelled"
        run["progress"]["message"] = "Stopped. Resume to continue where it left off."
        logger.info("Run %s stopped by the user", run["id"])
    except Exception as exc:
        run["status"] = "failed"
        run["error"] = str(exc) or type(exc).__name__
        expected = isinstance(exc, (AppError, testsets.TestsetError)) or type(exc).__name__ == "JudgeUnavailable"
        if expected:
            logger.error("Run %s failed: %s", run["id"], exc)
        else:
            logger.exception("Run %s failed", run["id"])
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
        run["summary"] = summarize(samples, run["metrics"])
        run.update(finished_at=runs.now(), pid=None)
        runs.write_samples(path, samples)
        runs.write_run(path, run)
    logger.info("Run %s %s", run["id"], run["status"])
    return 0 if run["status"] == "done" else 1
