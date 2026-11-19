"""Factories for the Neo4j driver, the Gemma LLM and the embedding model (all via Ollama)."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from functools import lru_cache
from typing import Any, Optional

import httpx
import neo4j
from neo4j_graphrag.embeddings.ollama import OllamaEmbeddings
from neo4j_graphrag.llm.ollama_llm import OllamaLLM
from neo4j_graphrag.llm.types import LLMResponse

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

# Gemma 4 may emit an empty thought block ("<|channel>thought\n<channel|>") before the
# answer even with thinking disabled. Ollama normally strips it; this is a safety net.
_THOUGHT_BLOCK = re.compile(r"^\s*<\|channel>\s*thought.*?<channel\|>\s*", re.DOTALL)

# What a skipped chunk returns: the extractor parses it as "nothing found in this chunk".
_EMPTY_GRAPH_JSON = '{"nodes": [], "relationships": []}'
# If this many calls in a row time out, Ollama is stuck rather than one chunk being bad,
# so the timeout is raised and the job fails instead of crawling through every chunk.
MAX_CONSECUTIVE_SKIPS = 3


class GemmaOllamaLLM(OllamaLLM):
    """OllamaLLM with three fixes for local use.

    1. neo4j-graphrag 1.23's async path sends the whole ``model_params`` dict as Ollama
       ``options``, so ``format``/``think``/``num_ctx`` are silently ignored. SimpleKGPipeline
       only calls ``ainvoke``, so we route it through the (correct) sync path in a thread.
    2. An optional cap on concurrent calls, so extraction doesn't flood a laptop GPU.
    3. With ``skip_timeouts``, a call that times out returns an empty graph instead of
       raising. A local model can loop on one chunk (JSON mode has no length limit of its
       own), and ``on_error="IGNORE"`` in the pipeline only covers unparseable output, not
       a timeout, so one stuck chunk would otherwise fail the whole document.
    """

    def __init__(
        self,
        *args: Any,
        max_concurrency: Optional[int] = None,
        skip_timeouts: bool = False,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self._slots = threading.BoundedSemaphore(max_concurrency) if max_concurrency else None
        self._skip_timeouts = skip_timeouts
        self._skip_lock = threading.Lock()
        self._consecutive_skips = 0
        self.skipped_calls = 0

    def _call(
        self,
        input: Any,
        message_history: Any,
        system_instruction: Optional[str],
        response_format: Any,
        **kwargs: Any,
    ) -> LLMResponse:
        if self._slots is None:
            return super().invoke(input, message_history, system_instruction, response_format, **kwargs)
        with self._slots:
            return super().invoke(input, message_history, system_instruction, response_format, **kwargs)

    def invoke(  # type: ignore[override]
        self,
        input: Any,
        message_history: Any = None,
        system_instruction: Optional[str] = None,
        response_format: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        try:
            response = self._call(input, message_history, system_instruction, response_format, **kwargs)
        except httpx.TimeoutException:
            if not self._skip_timeouts:
                raise
            with self._skip_lock:
                self.skipped_calls += 1
                self._consecutive_skips += 1
                stuck = self._consecutive_skips >= MAX_CONSECUTIVE_SKIPS
            if stuck:
                logger.error("%d model calls in a row timed out; giving up on this document", MAX_CONSECUTIVE_SKIPS)
                raise
            logger.warning("Model call timed out; skipping this chunk (%d skipped so far)", self.skipped_calls)
            return LLMResponse(content=_EMPTY_GRAPH_JSON)
        with self._skip_lock:
            self._consecutive_skips = 0
        cleaned = _THOUGHT_BLOCK.sub("", response.content or "", count=1)
        return LLMResponse(content=cleaned, usage=response.usage)

    async def ainvoke(  # type: ignore[override]
        self,
        input: Any,
        message_history: Any = None,
        system_instruction: Optional[str] = None,
        response_format: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        return await asyncio.to_thread(
            self.invoke, input, message_history, system_instruction, response_format, **kwargs
        )


class PrefixedOllamaEmbeddings(OllamaEmbeddings):
    """OllamaEmbeddings that prepends embeddinggemma's task prefix to every text."""

    def __init__(self, model: str, prefix: str = "", **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)
        self.prefix = prefix

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return super().embed_query(self.prefix + text, **kwargs)

    async def async_embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return await super().async_embed_query(self.prefix + text, **kwargs)


@lru_cache
def get_driver() -> neo4j.Driver:
    s = get_settings()
    return neo4j.GraphDatabase.driver(
        s.neo4j_uri,
        auth=(s.neo4j_username, s.neo4j_password),
        connection_timeout=5.0,
    )


def ensure_model_context(s: Settings) -> None:
    """Reload the chat model if it is loaded with a different context size than configured.

    Ollama's MLX runner keeps the context size from whichever client loaded the model first
    and ignores a different ``num_ctx`` on later requests. Another app that loaded the model
    with a smaller window would silently cap this project too. Unloading and warming the
    model with our value fixes that. Failures are logged and never block ingestion.
    """
    try:
        with httpx.Client(base_url=s.ollama_host, timeout=120.0) as client:
            loaded = client.get("/api/ps").json().get("models", [])
            current = next((m for m in loaded if s.llm_model in (m.get("model"), m.get("name"))), None)
            if current is None or current.get("context_length") in (None, s.ollama_num_ctx):
                return
            logger.warning(
                "%s is loaded with a context of %s, not %s; reloading it",
                s.llm_model, current["context_length"], s.ollama_num_ctx,
            )
            client.post("/api/generate", json={"model": s.llm_model, "keep_alive": 0}).raise_for_status()
            client.post(
                "/api/generate",
                json={
                    "model": s.llm_model,
                    "keep_alive": s.ollama_keep_alive,
                    "options": {"num_ctx": s.ollama_num_ctx},
                },
            ).raise_for_status()
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Could not check the model's context size: %s", exc)


def _model_params(
    s: Settings, temperature: float, json_output: bool, max_tokens: int | None = None
) -> dict[str, Any]:
    options: dict[str, Any] = {"temperature": temperature, "num_ctx": s.ollama_num_ctx}
    if max_tokens:
        options["num_predict"] = max_tokens  # hard stop for a model stuck in a repetition loop
    params: dict[str, Any] = {
        "options": options,
        "keep_alive": s.ollama_keep_alive,
        "think": s.ollama_think,
    }
    if json_output:
        params["format"] = "json"
    return params


def make_extraction_llm(s: Settings | None = None, skip_timeouts: bool = False) -> GemmaOllamaLLM:
    """Deterministic, JSON-constrained LLM for schema and entity/relation extraction.

    Output length and wait time are capped (a normal call is a few hundred tokens and tens
    of seconds). Pass ``skip_timeouts=True`` for per-chunk extraction only: schema
    extraction needs a real answer, so it must fail loudly instead of getting an empty graph.
    """
    s = s or get_settings()
    return GemmaOllamaLLM(
        model_name=s.llm_model,
        model_params=_model_params(s, temperature=0.0, json_output=True, max_tokens=s.extraction_max_tokens),
        max_concurrency=s.extraction_concurrency,
        skip_timeouts=skip_timeouts,
        host=s.ollama_host,
        timeout=s.extraction_timeout_seconds,
    )


def make_chat_llm(s: Settings | None = None) -> GemmaOllamaLLM:
    """LLM used by GraphRAG for answers and for summarising the chat history."""
    s = s or get_settings()
    return GemmaOllamaLLM(
        model_name=s.llm_model,
        model_params=_model_params(s, temperature=s.chat_temperature, json_output=False),
        host=s.ollama_host,
        timeout=s.ollama_timeout_seconds,
    )


def make_document_embedder(s: Settings | None = None) -> PrefixedOllamaEmbeddings:
    s = s or get_settings()
    return PrefixedOllamaEmbeddings(
        model=s.embedding_model, prefix=s.embedding_document_prefix, host=s.ollama_host
    )


def make_query_embedder(s: Settings | None = None) -> PrefixedOllamaEmbeddings:
    s = s or get_settings()
    return PrefixedOllamaEmbeddings(
        model=s.embedding_model, prefix=s.embedding_query_prefix, host=s.ollama_host
    )
