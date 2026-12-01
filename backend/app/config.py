from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent

# Names of the indexes the retriever searches. Both index the lexical-graph Chunk nodes
# written during ingestion (label "Chunk", properties "embedding" and "text").
VECTOR_INDEX_NAME = "chunk_embeddings"
FULLTEXT_INDEX_NAME = "chunk_fulltext"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    neo4j_uri: str = "neo4j://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "neo4j"

    ollama_host: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b"
    embedding_model: str = "nomic-embed-text:latest"
    embedding_dimensions: int = 768
    # nomic-embed-text is trained with task prefixes and expects them on every input.
    # (embeddinggemma used "task: search result | query: " and "title: none | text: ".)
    embedding_query_prefix: str = "search_query: "
    embedding_document_prefix: str = "search_document: "
    ollama_num_ctx: int = 16384
    ollama_think: bool = False
    ollama_keep_alive: str = "30m"
    ollama_timeout_seconds: float = 900  # chat answers
    # Extraction calls take tens of seconds. Capping tokens and time stops one looping
    # generation from blocking a whole document for the full chat timeout.
    extraction_max_tokens: int = 4096
    extraction_timeout_seconds: float = 180

    chunk_size: int = 1200
    chunk_overlap: int = 150
    extraction_concurrency: int = 2
    schema_sample_chars: int = 12000
    max_upload_mb: int = 50

    retrieval_top_k: int = 6
    chat_temperature: float = 0.2
    history_window: int = 10

    cors_origins: list[str] = ["http://localhost:5173"]

    # Write every model request and reply (prompts, answers, token counts, timings) to
    # model_log_path. Off by default: the log contains the full text of uploaded documents.
    log_model_calls: bool = False

    @property
    def upload_dir(self) -> Path:
        return BACKEND_DIR / "data" / "uploads"

    @property
    def model_log_path(self) -> Path:
        return BACKEND_DIR / "data" / "model_calls.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()
