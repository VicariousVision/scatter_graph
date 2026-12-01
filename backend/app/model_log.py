"""Model call log: every Ollama chat and embedding request the app makes, as JSON Lines.

Turned on with ``LOG_MODEL_CALLS``. Each line of ``backend/data/model_calls.jsonl`` is one
call: what was sent (messages, options, output format), what came back, Ollama's token
counts and timings, and where the call came from (document, chunk, conversation).
Embedding vectors are left out; their input texts, count and size are kept. A one-line
summary of each call also goes to the normal app log.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional

import ollama
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Full prompts add a few MB per large document. Rotation keeps at most about 300 MB.
_MAX_BYTES = 50 * 1024 * 1024
_BACKUPS = 5

_records = logging.getLogger(f"{__name__}.records")
_records.propagate = False  # the JSON lines go to the file only, not to the console
_records.setLevel(logging.INFO)
_setup_lock = threading.Lock()

# Where the current call comes from. A ContextVar follows the work into asyncio tasks and
# asyncio.to_thread, which is how extraction calls reach the (synchronous) Ollama client.
_context: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar("model_call_context", default={})


@contextlib.contextmanager
def call_context(**fields: Any) -> Iterator[None]:
    """Tag the model calls made inside this block, e.g. ``call_context(chunk=12)``."""
    token = _context.set({**_context.get(), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def _open(path: Path) -> None:
    """Attach the file handler on first use, so the API and the CLI scripts both log."""
    with _setup_lock:
        if _records.handlers:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(path, maxBytes=_MAX_BYTES, backupCount=_BACKUPS, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        _records.addHandler(handler)
        logger.info("Logging every model call to %s", path)


def _plain(value: Any) -> Any:
    """Messages may be ollama ``Message`` models; make everything JSON-friendly."""
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_plain(v) for v in value]
    return value


def _seconds(ns: Optional[int]) -> Optional[float]:
    return round(ns / 1e9, 3) if ns else None


def _metrics(response: ollama.ChatResponse | ollama.EmbedResponse) -> dict[str, Any]:
    """Ollama's own counters. ``load_s`` > 0 means the model was (re)loaded for this call."""
    metrics = {
        "prompt_tokens": response.prompt_eval_count,
        "output_tokens": response.eval_count,
        "load_s": _seconds(response.load_duration),
        "prompt_s": _seconds(response.prompt_eval_duration),
        "generate_s": _seconds(response.eval_duration),
        "ollama_total_s": _seconds(response.total_duration),
    }
    if response.eval_count and response.eval_duration:
        metrics["output_tokens_per_s"] = round(response.eval_count / (response.eval_duration / 1e9), 1)
    return {k: v for k, v in metrics.items() if v is not None}


def _summary(record: dict[str, Any]) -> str:
    where = " ".join(f"{k}={v}" for k, v in record.get("context", {}).items())
    head = f"{record['purpose']} {record['model']}" + (f" [{where}]" if where else "")
    if "error" in record:
        return f"{head}: failed after {record['wall_s']} s: {record['error']}"
    m = record.get("metrics", {})
    if record["kind"] == "embed":
        r = record["response"]
        return f"{head}: {r['vectors']} vector(s) of {r['dimensions']} dims, {record['wall_s']} s"
    speed = f", {m['output_tokens_per_s']} tok/s" if "output_tokens_per_s" in m else ""
    return (
        f"{head}: {m.get('prompt_tokens', '?')} prompt + {m.get('output_tokens', '?')} output tokens, "
        f"{record['wall_s']} s{speed}, stop={record['response'].get('done_reason')}"
    )


class _CallLog:
    def __init__(self, path: Path, purpose: str) -> None:
        self._path = path
        self._purpose = purpose

    def chat(self, model: str, request: dict[str, Any], start: float, response: Any = None, error: Any = None) -> None:
        record = self._record("chat", model, start)
        record["request"] = _plain(request)
        if response is not None:
            message = response.message
            record["response"] = {"content": message.content, "done_reason": response.done_reason}
            if message.thinking:
                record["response"]["thinking"] = message.thinking
            record["metrics"] = _metrics(response)
        self._write(record, error)

    def embed(self, model: str, inputs: Any, start: float, response: Any = None, error: Any = None) -> None:
        record = self._record("embed", model, start)
        record["request"] = {"inputs": [inputs] if isinstance(inputs, str) else list(inputs)}
        if response is not None:
            vectors = response.embeddings
            record["response"] = {"vectors": len(vectors), "dimensions": len(vectors[0]) if vectors else 0}
            record["metrics"] = _metrics(response)
        self._write(record, error)

    def _record(self, kind: str, model: str, start: float) -> dict[str, Any]:
        record: dict[str, Any] = {
            "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "kind": kind,
            "purpose": self._purpose,
            "model": model,
            # Includes time spent waiting in Ollama's queue; ollama_total_s does not.
            "wall_s": round(time.perf_counter() - start, 3),
        }
        if context := _context.get():
            record["context"] = context
        return record

    def _write(self, record: dict[str, Any], error: Any) -> None:
        if error is not None:
            record["error"] = f"{type(error).__name__}: {error}"
        _open(self._path)
        _records.info(json.dumps(record, ensure_ascii=False, default=str))
        logger.info("%s", _summary(record))


class LoggedClient(ollama.Client):
    """``ollama.Client`` that logs each chat and embed call. ``purpose`` labels the records."""

    def __init__(self, log_path: Path, purpose: str, host: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(host, **kwargs)
        self._call_log = _CallLog(log_path, purpose)

    def chat(self, model: str = "", messages: Any = None, **kwargs: Any) -> Any:
        if kwargs.get("stream"):  # never used by the app; a stream has no single reply to log
            return super().chat(model, messages, **kwargs)
        request = {"messages": messages, **{k: v for k, v in kwargs.items() if v is not None}}
        start = time.perf_counter()
        try:
            response = super().chat(model, messages, **kwargs)
        except Exception as exc:
            self._call_log.chat(model, request, start, error=exc)
            raise
        self._call_log.chat(model, request, start, response=response)
        return response

    def embed(self, model: str = "", input: Any = "", **kwargs: Any) -> ollama.EmbedResponse:  # noqa: A002
        start = time.perf_counter()
        try:
            response = super().embed(model, input, **kwargs)
        except Exception as exc:
            self._call_log.embed(model, input, start, error=exc)
            raise
        self._call_log.embed(model, input, start, response=response)
        return response


class LoggedAsyncClient(ollama.AsyncClient):
    """Async counterpart for embeddings: document chunks are embedded on the async path."""

    def __init__(self, log_path: Path, purpose: str, host: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(host, **kwargs)
        self._call_log = _CallLog(log_path, purpose)

    async def embed(self, model: str = "", input: Any = "", **kwargs: Any) -> ollama.EmbedResponse:  # noqa: A002
        start = time.perf_counter()
        try:
            response = await super().embed(model, input, **kwargs)
        except Exception as exc:
            self._call_log.embed(model, input, start, error=exc)
            raise
        self._call_log.embed(model, input, start, response=response)
        return response
