"""The metrics this tool computes, and the rules for when each one applies.

Ragas metrics are graded by the local judge (see scoring.py). Rule checks are plain code
that test the app's product rules: refusing when the documents lack the answer, and citing
the source file names. This module does not import Ragas, so the dashboard stays light.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

ANSWER, RETRIEVAL, RULES = "Answer quality", "Retrieval", "Product rules"


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    group: str
    description: str
    cost: str  # judge work per question, shown in the UI
    ragas: bool = True
    needs_reference: bool = False
    needs_contexts: bool = False
    # Grades the answer text, so it is skipped when the app refused (refusal_correct covers that).
    grades_answer: bool = True
    default: bool = True


_SPECS = [
    MetricSpec(
        "faithfulness", "Faithfulness", ANSWER,
        "Share of the answer's claims that the retrieved context supports. Low scores mean the "
        "model added facts that are not in the documents.",
        "2 judge calls", needs_contexts=True,
    ),
    MetricSpec(
        "answer_relevancy", "Answer relevancy", ANSWER,
        "How directly the answer addresses the question. The judge writes the question the answer "
        "seems to reply to, and its embedding is compared with the real question. Evasive answers score 0.",
        "1 judge call per EVAL_ANSWER_RELEVANCY_STRICTNESS, plus embeddings",
    ),
    MetricSpec(
        "response_groundedness", "Response groundedness", ANSWER,
        "A quick 0-2 rating, from two judge prompts, of how well the context supports the answer. "
        "Coarser and cheaper than faithfulness.",
        "2 judge calls", needs_contexts=True, default=False,
    ),
    MetricSpec(
        "factual_correctness", "Factual correctness", ANSWER,
        "F1 overlap between the claims in the answer and the claims in the reference answer.",
        "4 judge calls", needs_reference=True,
    ),
    MetricSpec(
        "semantic_similarity", "Semantic similarity", ANSWER,
        "Embedding similarity between the answer and the reference answer.",
        "embeddings only", needs_reference=True,
    ),
    MetricSpec(
        "context_utilization", "Context precision (no reference)", RETRIEVAL,
        "Whether the retrieved excerpts that were useful for the answer are ranked near the top. "
        "Uses the answer in place of a reference answer.",
        "1 judge call per retrieved excerpt", needs_contexts=True,
    ),
    MetricSpec(
        "context_relevance", "Context relevance", RETRIEVAL,
        "A 0-2 rating, from two judge prompts, of how relevant the retrieved excerpts are to the question.",
        "2 judge calls", needs_contexts=True, grades_answer=False, default=False,
    ),
    MetricSpec(
        "context_recall", "Context recall", RETRIEVAL,
        "Share of the reference answer's statements that the retrieved context contains. Low scores "
        "mean retrieval missed passages the answer needed.",
        "1 judge call", needs_reference=True, needs_contexts=True, grades_answer=False,
    ),
    MetricSpec(
        "context_precision", "Context precision", RETRIEVAL,
        "Whether the excerpts relevant to the reference answer are ranked near the top.",
        "1 judge call per retrieved excerpt", needs_reference=True, needs_contexts=True,
        grades_answer=False, default=False,
    ),
    MetricSpec(
        "source_recall", "Expected sources retrieved", RETRIEVAL,
        "Share of the test case's expected_sources (file names) that were among the retrieved sources.",
        "none", ragas=False, grades_answer=False,
    ),
    MetricSpec(
        "refusal_correct", "Refusal correct", RULES,
        "1 when the app refused exactly when it should have. Needs expect_no_answer in the test case "
        "(a reference answer implies an answer is expected).",
        "none", ragas=False, grades_answer=False,
    ),
    MetricSpec(
        "has_citation", "Cites a source", RULES,
        "1 when the answer cites at least one file name in square brackets, as the system prompt requires.",
        "none", ragas=False,
    ),
    MetricSpec(
        "citation_validity", "Citations valid", RULES,
        "Share of the cited file names that were among the retrieved sources. Below 1 means the "
        "answer cites a document it was not given.",
        "none", ragas=False,
    ),
]

METRICS: dict[str, MetricSpec] = {spec.key: spec for spec in _SPECS}
DEFAULT_METRICS = [spec.key for spec in _SPECS if spec.default]
# Metrics that compare against a test case's reference answer or expectations. Chat
# history has neither, so they never apply to it.
TESTSET_ONLY = {spec.key for spec in _SPECS if spec.needs_reference} | {"refusal_correct", "source_recall"}


def default_metrics(chat: bool) -> list[str]:
    return [k for k in DEFAULT_METRICS if not (chat and k in TESTSET_ONLY)]
# Calls per retrieved excerpt are estimated with the app's default RETRIEVAL_TOP_K.
_JUDGE_CALLS = {
    "faithfulness": 2, "response_groundedness": 2, "factual_correctness": 4, "context_relevance": 2,
    "context_recall": 1, "context_utilization": 6, "context_precision": 6,
}


def estimate_judge_calls(keys: list[str], questions: int, with_reference: int, strictness: int) -> int:
    """Rough number of judge calls for a run, for the UI."""
    total = 0
    for key in keys:
        spec = METRICS[key]
        per_question = strictness if key == "answer_relevancy" else _JUDGE_CALLS.get(key, 0)
        total += per_question * (with_reference if spec.needs_reference else questions)
    return total


def skip_reason(spec: MetricSpec, sample: dict[str, Any]) -> Optional[str]:
    """Why a metric doesn't apply to this sample, or None if it does."""
    if sample.get("app_error"):
        return "The app returned an error for this question."
    if spec.grades_answer and sample.get("no_answer"):
        return "The app refused to answer, so there is no answer to grade (see Refusal correct)."
    if spec.needs_reference and not sample.get("reference"):
        return "The test case has no reference answer."
    if spec.needs_contexts and sample.get("contexts") is None:
        return "No context text was stored with this answer (it predates context storage). Ask it again."
    if spec.needs_contexts and not sample.get("contexts"):
        return "Nothing was retrieved for this question."
    if spec.key == "source_recall" and not sample.get("expected_sources"):
        return "The test case lists no expected_sources."
    if spec.key == "refusal_correct" and sample.get("expect_no_answer") is None:
        return "The test case doesn't say whether an answer is expected."
    if spec.key == "citation_validity" and not cited_files(sample):
        return "The answer cites no file names."
    return None


# ---- rule checks (no judge) -------------------------------------------------------------

# [text] not followed by "(" (a Markdown link).
_BRACKETS = re.compile(r"\[([^\[\]\n]{1,300})\](?!\()")
_FILE_NAME = re.compile(r"\.[A-Za-z0-9]{2,5}$")
_LABEL = re.compile(r"^(sources?|files?|documents?)\s*:\s*", re.IGNORECASE)


def _file_key(name: str) -> str:
    # The app reports a document's file name, or its path when the name is missing.
    return name.replace("\\", "/").rsplit("/", 1)[-1].strip().casefold()


def retrieved_files(sample: dict[str, Any]) -> set[str]:
    return {_file_key(str(s["file_name"])) for s in sample.get("sources") or [] if s.get("file_name")}


def cited_files(sample: dict[str, Any]) -> set[str]:
    """File names cited in square brackets, e.g. "[lease.pdf]" or "[a.pdf; b.pdf, excerpt 2]"."""
    known = retrieved_files(sample)
    cited: set[str] = set()
    for group in _BRACKETS.findall(sample.get("answer") or ""):
        for part in re.split(r"[;,]", group):
            name = _LABEL.sub("", part.strip().strip("'\"`")).strip()
            if name and (_FILE_NAME.search(name) or _file_key(name) in known):
                cited.add(_file_key(name))
    return cited


def rule_check(key: str, sample: dict[str, Any]) -> float:
    if key == "refusal_correct":
        return float(bool(sample.get("no_answer")) == bool(sample.get("expect_no_answer")))
    if key == "has_citation":
        return float(bool(cited_files(sample)))
    if key == "citation_validity":
        cited = cited_files(sample)
        return len(cited & retrieved_files(sample)) / len(cited)
    if key == "source_recall":
        expected = {_file_key(str(name)) for name in sample.get("expected_sources") or []}
        return len(expected & retrieved_files(sample)) / len(expected)
    raise KeyError(key)
