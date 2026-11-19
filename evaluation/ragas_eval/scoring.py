"""Scores one sample (question, answer, contexts, optional reference) with the chosen metrics.

Each metric is scored on its own, so a judge failure on one metric is recorded as an error
for that metric and the rest still get scores. Finished metrics are never re-scored, which
lets an interrupted run resume where it stopped.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable

from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithoutReference,
    ContextPrecisionWithReference,
    ContextRecall,
    ContextRelevance,
    FactualCorrectness,
    Faithfulness,
    ResponseGroundedness,
    SemanticSimilarity,
)

from .judge import JudgeError, JudgeUnavailable, OllamaEmbedder, OllamaJudge
from .metrics import METRICS, rule_check, skip_reason

logger = logging.getLogger(__name__)


def _inputs(key: str, s: dict[str, Any]) -> dict[str, Any]:
    """The keyword arguments each Ragas metric's ascore() takes."""
    q, a, ctx, ref = s["question"], s["answer"], s.get("contexts") or [], s.get("reference")
    return {
        "faithfulness": lambda: {"user_input": q, "response": a, "retrieved_contexts": ctx},
        "answer_relevancy": lambda: {"user_input": q, "response": a},
        "response_groundedness": lambda: {"response": a, "retrieved_contexts": ctx},
        "factual_correctness": lambda: {"response": a, "reference": ref},
        "semantic_similarity": lambda: {"reference": ref, "response": a},
        "context_utilization": lambda: {"user_input": q, "response": a, "retrieved_contexts": ctx},
        "context_relevance": lambda: {"user_input": q, "retrieved_contexts": ctx},
        "context_recall": lambda: {"user_input": q, "retrieved_contexts": ctx, "reference": ref},
        "context_precision": lambda: {"user_input": q, "reference": ref, "retrieved_contexts": ctx},
    }[key]()


class Scorer:
    def __init__(self, keys: list[str], judge: OllamaJudge, embedder: OllamaEmbedder, strictness: int) -> None:
        unknown = [k for k in keys if k not in METRICS]
        if unknown:
            raise ValueError(f"Unknown metric(s): {', '.join(unknown)}")
        self.keys = keys
        builders: dict[str, Callable[[], Any]] = {
            "faithfulness": lambda: Faithfulness(llm=judge),
            "answer_relevancy": lambda: AnswerRelevancy(llm=judge, embeddings=embedder, strictness=strictness),
            # These two retry on any exception (5 times by default) and return NaN; the judge
            # already retries invalid JSON, so fewer rounds keep a failing call cheap.
            "response_groundedness": lambda: ResponseGroundedness(llm=judge, max_retries=2),
            "factual_correctness": lambda: FactualCorrectness(llm=judge, mode="f1"),
            "semantic_similarity": lambda: SemanticSimilarity(embeddings=embedder),
            "context_utilization": lambda: ContextPrecisionWithoutReference(llm=judge),
            "context_relevance": lambda: ContextRelevance(llm=judge, max_retries=2),
            "context_recall": lambda: ContextRecall(llm=judge),
            "context_precision": lambda: ContextPrecisionWithReference(llm=judge),
        }
        self._ragas = {k: builders[k]() for k in keys if METRICS[k].ragas}

    @property
    def uses_models(self) -> bool:
        return bool(self._ragas)

    def pending(self, sample: dict[str, Any]) -> bool:
        done = set(sample.get("scores", {})) | set(sample.get("skipped", {}))
        return any(k not in done for k in self.keys)

    async def score(self, sample: dict[str, Any]) -> None:
        """Fill sample["scores"], ["skipped"], ["errors"] and ["timings"] in place."""
        scores = sample.setdefault("scores", {})
        skipped = sample.setdefault("skipped", {})
        errors = sample.setdefault("errors", {})
        timings = sample.setdefault("timings", {})
        for key in self.keys:
            if key in scores or key in skipped:
                continue
            reason = skip_reason(METRICS[key], sample)
            if reason:
                skipped[key] = reason
                continue
            errors.pop(key, None)
            started = time.perf_counter()
            try:
                if key in self._ragas:
                    value = (await self._ragas[key].ascore(**_inputs(key, sample))).value
                else:
                    value = rule_check(key, sample)
            except JudgeUnavailable:
                raise
            except JudgeError as exc:
                errors[key] = str(exc)
            except Exception as exc:  # a Ragas bug or odd judge output must not stop the run
                logger.exception("%s failed on sample %s", key, sample.get("sample_id"))
                errors[key] = f"{type(exc).__name__}: {exc}"
            else:
                if value is None or math.isnan(float(value)):
                    skipped[key] = "No score: the judge found nothing to check (for example, no claims in the answer)."
                else:
                    scores[key] = round(float(value), 4)
            timings[key] = round(time.perf_counter() - started, 2)
