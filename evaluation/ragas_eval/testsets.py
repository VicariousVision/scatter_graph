"""Test sets: questions with optional reference answers, stored as JSONL in evaluation/testsets/.

One JSON object per line. Only "question" is required:

    {"id": "term-1", "question": "How can the lease be terminated?",
     "reference": "Either party may terminate with 3 months' written notice (clause 14.2).",
     "expected_sources": ["lease.pdf"], "expect_no_answer": false, "tags": ["termination"]}
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .config import TESTSETS_DIR

_TRUE = {"true", "yes", "y", "1", "no_answer", "no answer", "refuse", "refusal"}
_FALSE = {"false", "no", "n", "0", "answer"}


class TestsetError(ValueError):
    """A test set file or upload could not be read. The message says where."""


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = ""
    question: str = Field(min_length=1, max_length=4000)
    reference: Optional[str] = None
    # True: the documents don't contain the answer, so the app should refuse.
    expect_no_answer: Optional[bool] = None
    expected_sources: list[str] = []
    tags: list[str] = []
    notes: Optional[str] = None

    @field_validator("id", "question", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Any:
        return "" if v is None else str(v).strip()

    @field_validator("reference", "notes", mode="before")
    @classmethod
    def _blank_is_none(cls, v: Any) -> Any:
        if v is None or (isinstance(v, float) and v != v):  # NaN from a spreadsheet
            return None
        return str(v).strip() or None

    @field_validator("expected_sources", "tags", mode="before")
    @classmethod
    def _split(cls, v: Any) -> Any:
        if v is None or (isinstance(v, float) and v != v):
            return []
        if isinstance(v, str):
            v = re.split(r"[;\n]", v)
        return [str(x).strip() for x in v if str(x).strip()]

    @field_validator("expect_no_answer", mode="before")
    @classmethod
    def _bool(cls, v: Any) -> Any:
        if isinstance(v, bool):
            return v
        if v is None or (isinstance(v, float) and v != v):
            return None
        text = str(v).strip().lower()
        if not text:
            return None
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
        raise ValueError(f"expected true/false, got {v!r}")

    @property
    def expected_refusal(self) -> Optional[bool]:
        """Whether the app should refuse. A reference answer implies it should not."""
        if self.expect_no_answer is not None:
            return self.expect_no_answer
        return False if self.reference else None

    def to_json(self) -> dict[str, Any]:
        return self.model_dump(exclude_defaults=True)


def _finish(cases: list[EvalCase], places: list[str]) -> list[EvalCase]:
    """Reject duplicate ids, then give rows without an id the next free "qN"."""
    used: dict[str, str] = {}
    for case, place in zip(cases, places):
        if case.id:
            if case.id in used:
                raise TestsetError(f"{place}: id {case.id!r} is already used ({used[case.id]}).")
            used[case.id] = place
    n = 0
    for case in cases:
        if not case.id:
            n += 1
            while f"q{n}" in used:
                n += 1
            case.id = f"q{n}"
            used[case.id] = "generated"
    return cases


def _validate(rows: list[tuple[str, Any]]) -> list[EvalCase]:
    cases, places = [], []
    for place, row in rows:
        if not isinstance(row, dict):
            raise TestsetError(f"{place}: expected a JSON object.")
        try:
            cases.append(EvalCase.model_validate(row))
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'row'}: {e['msg']}" for e in exc.errors())
            raise TestsetError(f"{place}: {problems}") from exc
        places.append(place)
    return _finish(cases, places)


def parse(name: str, data: bytes) -> list[EvalCase]:
    """Read JSONL, a JSON array, or CSV (list columns separated by ';')."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise TestsetError(f"{name} is not UTF-8 text.") from exc
    if name.lower().endswith(".csv"):
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or "question" not in reader.fieldnames:
            raise TestsetError(f"{name}: the CSV needs a 'question' column.")
        return _validate([(f"{name} row {n}", row) for n, row in enumerate(reader, start=2)])
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            items = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise TestsetError(f"{name}: invalid JSON ({exc}).") from exc
        return _validate([(f"{name} item {n}", item) for n, item in enumerate(items, start=1)])
    rows = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        try:
            rows.append((f"{name} line {n}", json.loads(line)))
        except json.JSONDecodeError as exc:
            raise TestsetError(f"{name} line {n}: invalid JSON ({exc.msg}).") from exc
    return _validate(rows)


def from_rows(rows: list[dict[str, Any]]) -> list[EvalCase]:
    """Validate rows edited in the dashboard. Rows without a question are dropped."""
    kept = [(f"row {n}", r) for n, r in enumerate(rows, start=1) if str(r.get("question") or "").strip()]
    return _validate(kept)


def safe_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")
    stem = re.sub(r"\.jsonl$", "", stem, flags=re.IGNORECASE)
    if not stem:
        raise TestsetError("Give the test set a name (letters, digits, '-', '_' or '.').")
    return f"{stem}.jsonl"


def list_testsets() -> list[str]:
    TESTSETS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(p.name for p in TESTSETS_DIR.glob("*.jsonl"))


def path_for(name: str) -> Path:
    path = (TESTSETS_DIR / safe_name(name)).resolve()
    if path.parent != TESTSETS_DIR.resolve():
        raise TestsetError("Test sets must live in evaluation/testsets/.")
    return path


def load(name: str) -> list[EvalCase]:
    path = path_for(name)
    if not path.is_file():
        raise TestsetError(f"Test set {path.name} not found in evaluation/testsets/.")
    return parse(path.name, path.read_bytes())


def to_jsonl(cases: list[EvalCase]) -> str:
    return "".join(json.dumps(c.to_json(), ensure_ascii=False) + "\n" for c in cases)


def save(name: str, cases: list[EvalCase]) -> Path:
    path = path_for(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(to_jsonl(cases), encoding="utf-8")
    tmp.replace(path)
    return path
