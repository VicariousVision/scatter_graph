"""One-off questions outside any conversation, for the evaluation tool in evaluation/."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(tags=["evaluation"])


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@router.post("/ask")
def ask(request: Request, body: Question) -> dict[str, Any]:
    """Answer one question from the knowledge graph. No history is used and nothing is saved.

    Returns the answer, a `no_answer` flag, the full context text the model saw
    (`contexts`), the sources and subgraph, and the model settings used.
    """
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "The question is empty.")
    return request.app.state.chat.ask_once(question)
