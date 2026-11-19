"""The local Ragas judge: Ollama chat and embedding models behind Ragas's modern interfaces.

Ragas's ``llm_factory`` expects an OpenAI-compatible client. Ollama's OpenAI endpoint can't
set ``num_ctx`` or turn Gemma's thinking off, and a judge prompt (every retrieved excerpt
plus Ragas's few-shot examples) is longer than Ollama's default context, which would be
cut off without an error. These classes call Ollama's native API instead.
"""

from __future__ import annotations

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Coroutine, TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM

from .config import Settings

T = TypeVar("T", bound=BaseModel)

# Gemma 4 may emit an empty thought block even with thinking disabled (same safety net as
# backend/app/clients.py).
_THOUGHT_BLOCK = re.compile(r"^\s*<\|channel>\s*thought.*?<channel\|>\s*", re.DOTALL)


class JudgeError(RuntimeError):
    """One judge call failed (timeout, invalid output). The metric is recorded as an error."""


class JudgeUnavailable(JudgeError):
    """Ollama or the model is missing. The run stops, because every later call would fail too."""


def _run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    # Works whether or not the caller is already inside an event loop.
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _post(client: httpx.AsyncClient, path: str, payload: dict[str, Any], host: str, timeout: float) -> dict[str, Any]:
    try:
        response = await client.post(path, json=payload)
    except httpx.ConnectError as exc:
        raise JudgeUnavailable(f"Ollama is not reachable at {host}. Is it running?") from exc
    except httpx.TimeoutException as exc:
        raise JudgeError(f"{payload['model']} did not answer within {timeout:.0f} s (EVAL_JUDGE_TIMEOUT_SECONDS).") from exc
    if response.is_error:
        try:
            detail = response.json().get("error", response.text)
        except ValueError:
            detail = response.text
        if response.status_code == 404:
            raise JudgeUnavailable(f"{detail}. Pull it with `ollama pull {payload['model']}`.")
        raise JudgeError(f"Ollama returned {response.status_code}: {detail}")
    return response.json()


def _parse(content: str, model: type[T]) -> T:
    text = _THOUGHT_BLOCK.sub("", content, count=1).strip()
    try:
        return model.model_validate_json(text)
    except ValidationError:
        # Some models wrap the JSON in prose or code fences; try the outermost object.
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end and (start, end) != (0, len(text) - 1):
            return model.model_validate_json(text[start : end + 1])
        raise


def _describe(exc: ValidationError) -> str:
    problems = [f"{'.'.join(str(p) for p in e['loc']) or 'output'}: {e['msg']}" for e in exc.errors()[:3]]
    return "; ".join(problems)


class OllamaJudge(InstructorBaseRagasLLM):
    """Structured-output LLM for Ragas metrics, backed by Ollama's /api/chat."""

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self.model = model or settings.judge_model
        self.provider = "ollama"
        self._s = settings

    def _payload(self, messages: list[dict[str, str]], response_model: type[BaseModel]) -> dict[str, Any]:
        s = self._s
        return {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": response_model.model_json_schema() if s.judge_format == "schema" else "json",
            "think": s.judge_think,
            "keep_alive": s.judge_keep_alive,
            "options": {
                "temperature": s.judge_temperature,
                "num_ctx": s.judge_num_ctx,
                # Hard stop for a model stuck repeating itself inside the JSON.
                "num_predict": s.judge_max_tokens,
            },
        }

    async def agenerate(self, prompt: str, response_model: type[T]) -> T:  # type: ignore[override]
        s = self._s
        messages = [{"role": "user", "content": prompt}]
        problem = ""
        async with httpx.AsyncClient(base_url=s.ollama_host, timeout=httpx.Timeout(s.judge_timeout_seconds, connect=5.0)) as client:
            for _attempt in range(s.judge_retries + 1):
                data = await _post(client, "/api/chat", self._payload(messages, response_model), s.ollama_host, s.judge_timeout_seconds)
                content = (data.get("message") or {}).get("content") or ""
                try:
                    return _parse(content, response_model)
                except ValidationError as exc:
                    if data.get("done_reason") == "length":
                        problem = f"the output reached EVAL_JUDGE_MAX_TOKENS ({s.judge_max_tokens}) and was cut off"
                    else:
                        problem = _describe(exc)
                    # Show the model its output and the error, as Instructor's retries do.
                    messages = [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": content[:4000]},
                        {
                            "role": "user",
                            "content": f"That output was not valid ({problem}). Reply again with only a JSON "
                            "object that follows the schema in the instructions.",
                        },
                    ]
        raise JudgeError(f"{self.model} gave no valid JSON after {s.judge_retries + 1} attempt(s): {problem}")

    def generate(self, prompt: str, response_model: type[T]) -> T:  # type: ignore[override]
        return _run_sync(self.agenerate(prompt, response_model))


class OllamaEmbedder(BaseRagasEmbedding):
    """Embeddings for Ragas metrics, backed by Ollama's /api/embed."""

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        super().__init__(cache=None)
        self.model = model or settings.embedding_model
        self._s = settings

    def _payload(self, texts: list[str]) -> dict[str, Any]:
        prefix = self._s.embedding_prefix
        return {"model": self.model, "input": [prefix + t for t in texts], "keep_alive": self._s.judge_keep_alive}

    async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        s = self._s
        async with httpx.AsyncClient(base_url=s.ollama_host, timeout=httpx.Timeout(s.judge_timeout_seconds, connect=5.0)) as client:
            data = await _post(client, "/api/embed", self._payload(texts), s.ollama_host, s.judge_timeout_seconds)
        vectors = data.get("embeddings") or []
        if len(vectors) != len(texts):
            raise JudgeError(f"{self.model} returned {len(vectors)} embeddings for {len(texts)} texts.")
        return vectors

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return (await self.aembed_texts([text]))[0]

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return _run_sync(self.aembed_texts(texts))

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.embed_texts([text])[0]
