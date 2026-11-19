"""Settings for the evaluation tool, read from evaluation/.env. Every key starts with EVAL_."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

EVAL_DIR = Path(__file__).resolve().parent.parent
TESTSETS_DIR = EVAL_DIR / "testsets"
RUNS_DIR = EVAL_DIR / "runs"


class Settings(BaseSettings):
    # The prefix keeps these apart from variables such as OLLAMA_HOST that the Ollama
    # server itself reads from the shell.
    model_config = SettingsConfigDict(
        env_file=EVAL_DIR / ".env", env_file_encoding="utf-8", env_prefix="EVAL_", extra="ignore"
    )

    # The app under test (Legal GraphRAG's FastAPI server).
    app_url: str = "http://localhost:8000"
    app_timeout_seconds: float = 900

    # The judge: an Ollama chat model that grades answers, plus an embedding model.
    ollama_host: str = "http://localhost:11434"
    judge_model: str = "gemma4:e4b-mlx"
    judge_temperature: float = 0.0
    # Judge prompts hold every retrieved excerpt plus Ragas's few-shot examples. Matching the
    # app's OLLAMA_NUM_CTX means a shared model is not reloaded with a different window.
    judge_num_ctx: int = 16384
    judge_max_tokens: int = 4096
    judge_timeout_seconds: float = 300
    judge_think: bool = False
    # "json" asks Ollama for any valid JSON (verified with gemma4:e4b-mlx). "schema" also
    # constrains output to the expected JSON schema, if the model's runner supports it.
    judge_format: Literal["json", "schema"] = "json"
    judge_retries: int = Field(2, ge=0, le=5)
    judge_keep_alive: str = "30m"
    embedding_model: str = "embeddinggemma-2:latest"
    # embeddinggemma's prompt for comparing two texts.
    embedding_prefix: str = "task: sentence similarity | query: "

    # Questions scored at the same time. Keep at 1 unless Ollama runs with OLLAMA_NUM_PARALLEL > 1.
    scoring_concurrency: int = Field(1, ge=1, le=8)
    # Questions the judge generates per answer for answer relevancy. With a deterministic
    # judge (temperature 0) more than 1 just repeats the same question.
    answer_relevancy_strictness: int = Field(1, ge=1, le=5)


@lru_cache
def get_settings() -> Settings:
    return Settings()
