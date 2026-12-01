# Tech Stack

## Backend (`backend/`)
- Python 3.11–3.14, virtualenv at `.venv/` (repo root), FastAPI + Uvicorn, `pydantic-settings` for config.
- `neo4j-graphrag[ollama]` (KG builder components: loader, splitter, embedder, extractor, pruner, resolver; HybridCypherRetriever, GraphRAG, Neo4jMessageHistory), `neo4j` driver, `ollama` client, `httpx`.
- Neo4j 5.18+ with the **APOC** plugin. Vector index `chunk_embeddings` and fulltext index `chunk_fulltext` on `Chunk` nodes.
- Ollama models: `qwen2.5:7b` (extraction and chat, llama.cpp runner), `nomic-embed-text:latest` (768-dim embeddings, needs the `search_query: ` / `search_document: ` prefixes). `start.sh` keeps Ollama's `OLLAMA_NUM_PARALLEL` equal to `EXTRACTION_CONCURRENCY`.
- Dependencies are **pinned exactly** in `backend/requirements.txt`.

## Frontend (`frontend/`)
- React 19, TypeScript (strict), Vite, Node 20.19+.
- `@tanstack/react-query` (fetching and polling), `react-force-graph-2d`, `react-dropzone`, `react-markdown`, `lucide-react`.
- Dependencies are **pinned exactly** in `package.json`. `frontend/requirements.txt` is a human-readable summary only, so keep it in sync when changing packages.
- The UI calls `/api`. Vite proxies it to FastAPI in dev. In production FastAPI serves `frontend/dist`.

## Commands

```bash
bash setup.sh                 # venv, backend deps, frontend deps + build, backend/.env, model pulls (re-runnable)
bash start.sh                 # API + built UI at http://localhost:8000 (docs at /docs)
bash start.sh --dev           # API with --reload on :8000 + Vite dev UI at http://localhost:5173

# Frontend (run in frontend/)
npm ci                        # install from lockfile
npm run build                 # tsc -b && vite build (type check + bundle). Use this to verify TS changes
npm run dev                   # Vite only

# Backend, manual run (from backend/)
../.venv/bin/python -m uvicorn app.main:app --port 8000

# Scripts (from repo root)
.venv/bin/python backend/scripts/ingest_pdf.py path/to/file.pdf
.venv/bin/python backend/scripts/smoke_test.py --pdf path/to/file.pdf --question "Who are the parties?"

# Evaluation tool (separate venv in evaluation/.venv; Ragas 0.4.4, Streamlit, Altair)
bash evaluation/setup.sh      # evaluation/.venv, evaluation/.env, judge model pulls
bash evaluation/start.sh      # dashboard at http://localhost:8501 (needs the app running to start runs)
cd evaluation && .venv/bin/python -m ragas_eval check --judge-call
```

Evaluation conventions: Ragas metrics come from `ragas.metrics.collections` and are graded by `OllamaJudge`/`OllamaEmbedder` in `evaluation/ragas_eval/judge.py` (Ollama's native API, so `num_ctx` and `think` can be set). Settings use the `EVAL_` prefix in `evaluation/.env`. Keep Ragas imports out of modules the dashboard loads (`clients`, `metrics`, `runs`, `testsets`, `charts`, `runner`).

There is no unit test suite or linter configured. `smoke_test.py` is the end-to-end check and needs a running server, Neo4j and Ollama. For frontend changes, `npm run build` must pass.

## Configuration
- All runtime settings live in `backend/.env`, loaded by `backend/app/config.py` (`Settings`, via `get_settings()`). `backend/.env.example` lists every key.
- When adding a setting: add the field to `Settings` with a default, document it in `.env.example` and in the README config table.
- `backend/.env` holds the Neo4j password. Never read it, print it, or commit it. It is git-ignored along with `backend/data/`.
- Changing `EMBEDDING_MODEL` or `EMBEDDING_DIMENSIONS` after ingesting requires dropping the `chunk_embeddings` index and re-ingesting.

## Code conventions
- **Python:** type hints on all signatures, module docstring at the top of each file, `logging.getLogger(__name__)` (no `print`), comments that explain *why* (library quirks, local-model constraints). Use `from __future__ import annotations` where the neighbors do.
- **Neo4j:** parameterized Cypher only, with `$params`. Use the configured database (`database_=s.neo4j_database`). Exclude internal properties (`__*`, `embedding`) from API responses via `public_properties`. Convert Neo4j values with `to_jsonable`. Sanitize user text with `to_fulltext_query` before fulltext search.
- **Prompts** belong in `backend/app/prompts.py`. Entity labels must never use `RESERVED_LABELS` (`Document`, `Chunk`, `Session`, `Message`).
- **Errors:** map infrastructure failures to HTTP statuses in the exception handlers in `main.py` (503 Neo4j/Ollama down, 504 timeout, 502 model error). Raise `HTTPException` for client errors in routes.
- **TypeScript:** `strict`, `noUnusedLocals/Parameters`, `verbatimModuleSyntax` (use `import type`), `erasableSyntaxOnly` (no enums or parameter properties). Function components with hooks. API response shapes live in `src/types.ts`, and all HTTP calls go through `src/api.ts`.
- Keep the library workarounds in `backend/app/clients.py` (`GemmaOllamaLLM`) unless the pinned library version is upgraded and verified.
