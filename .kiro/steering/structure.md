# Project Structure

```
.
├── README.md              # User docs: setup, config table, REST API, graph model, troubleshooting
├── setup.sh               # One-time/re-runnable setup (venv, deps, build, .env, model pulls)
├── start.sh               # Starts Ollama if needed, then the API (+ Vite with --dev)
├── .venv/                 # Python virtualenv (git-ignored)
├── backend/
│   ├── requirements.txt   # Pinned Python deps
│   ├── .env / .env.example
│   ├── data/              # Runtime uploads and logs (git-ignored)
│   ├── scripts/           # ingest_pdf.py (CLI ingest), smoke_test.py (end-to-end check)
│   └── app/
│       ├── main.py        # FastAPI app, lifespan, exception handlers, serves frontend/dist
│       ├── config.py      # Settings (pydantic-settings), index name constants
│       ├── clients.py     # Neo4j driver, LLM and embedding factories (Ollama workarounds)
│       ├── model_log.py   # LOG_MODEL_CALLS: logging Ollama clients, call_context tags (JSONL)
│       ├── ingest.py      # IngestionService: in-memory queue, schema extraction, chunk-by-chunk writes, resume
│       ├── chat.py        # ChatService: HybridCypherRetriever + GraphRAG, conversations, history
│       ├── graph.py       # Read-only Cypher queries for the graph view
│       ├── indexes.py     # Create/inspect vector and fulltext indexes
│       ├── health.py      # Neo4j/APOC/index/Ollama/model checks
│       ├── prompts.py     # Legal extraction prompts, RAG template, NO_ANSWER, RESERVED_LABELS
│       ├── utils.py       # to_jsonable, public_properties, to_fulltext_query
│       └── routes/        # Thin routers (health, documents, graph, conversations, ask) under /api
├── evaluation/            # Separate Ragas evaluation tool: own .venv, requirements, .env, README
│   ├── dashboard.py       # Streamlit dashboard (Results, Compare runs, New evaluation, Test sets)
│   ├── ragas_eval/        # clients (app API, Ollama), judge (Ollama-backed Ragas LLM/embeddings),
│   │                      # metrics, scoring, runner, runs (storage), testsets, charts, CLI (__main__)
│   ├── testsets/          # JSONL test sets (tracked)
│   └── runs/              # Evaluation results (git-ignored)
└── frontend/
    ├── package.json, package-lock.json, vite.config.ts, tsconfig*.json
    ├── requirements.txt   # Human-readable dependency summary (not used by tools)
    ├── dist/              # Build output served by FastAPI (git-ignored)
    └── src/
        ├── main.tsx, App.tsx, index.css
        ├── api.ts         # All fetch calls to /api
        ├── types.ts       # API response types
        ├── format.ts      # Display helpers
        └── components/    # ChatPanel, ConversationList, DocumentsPanel, GraphView, StatusBar
```

## Architecture
- **Layering:** routes in `routes/` stay thin and delegate to services on `request.app.state` (`ingestion`, `chat`, `driver`, `settings`), which are created in the `lifespan` function in `main.py`. Business logic lives in the service modules, not in routes.
- **Blocking work:** the Neo4j driver and neo4j-graphrag calls are synchronous. Call them from async routes with `run_in_threadpool`.
- **Ingestion flow:** upload (validate type, size, `%PDF-` header, SHA-256 duplicate check) → queue → load → sample-based schema extraction → split, embed, write Document + Chunks → extract and write each chunk in its own transaction → resolve. Built from the library components `SimpleKGPipeline` uses, so progress is saved per chunk. Unfinished documents carry `__ingestStatus`/`__extractionSchema` (Document) and `__extracted` (Chunk); uploading the same file again resumes them. One document at a time.
- **Query flow:** hybrid (vector + fulltext) search over `Chunk` → Cypher expansion to entities and relationships → LLM answers from that context only. The response includes sources and a subgraph.
- **Graph model:** `(:Document)<-[:FROM_DOCUMENT]-(:Chunk)`, `(:Chunk)-[:NEXT_CHUNK]->(:Chunk)`, `(:__Entity__:<Label>)-[:FROM_CHUNK]->(:Chunk)`, `(:Session)-[:LAST_MESSAGE]->(:Message)`. The graph view shows only `__Entity__` nodes.
- **Adding an endpoint:** create or extend a router in `routes/`, register it in `routes/__init__.py`, add the type to `frontend/src/types.ts` and a call to `frontend/src/api.ts`, and update the REST API table in `README.md`.
- **Frontend:** `App.tsx` composes the panels. Server state goes through React Query. Components are in `src/components/`, one per file, PascalCase.
- **Evaluation:** `evaluation/` never imports backend code and never connects to Neo4j. It uses `POST /api/ask` (stateless, nothing saved) and `GET /api/conversations/{id}?include_contexts=true`. Each assistant `Message` stores `contexts` (the full context text the LLM saw) for this. The endpoints serve the evaluation tool, not the UI, so they have no entries in `frontend/src/api.ts`.
