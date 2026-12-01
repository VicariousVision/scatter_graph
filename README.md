# Legal GraphRAG

A local question-answering app for legal PDFs. Each uploaded PDF is turned into a Neo4j
knowledge graph of parties, agreements, clauses, obligations and so on. You can then chat
with a local model (Qwen 2.5 by default) that answers **only** from that graph and cites the source documents.

- **Ingestion:** the [neo4j-graphrag](https://neo4j.com/docs/neo4j-graphrag-python/current/) components that `SimpleKGPipeline` uses, run chunk by chunk so results are saved as they are extracted. Automatic legal-domain schema extraction and entity resolution across documents.
- **Retrieval:** `HybridCypherRetriever` (vector + fulltext search over chunks, then expansion to the entities and relationships linked to each chunk).
- **Answers:** `GraphRAG` with a custom `RagTemplate` that restricts the model to the retrieved context. Conversations are stored in Neo4j with `Neo4jMessageHistory`.
- **Models (via Ollama):** `qwen2.5:7b` for extraction and answers, `nomic-embed-text:latest` for embeddings.
- **Stack:** FastAPI REST backend, React + Vite UI.

## Prerequisites

| Tool | Version | macOS install |
| --- | --- | --- |
| Python | 3.11 – 3.14 (or [uv](https://docs.astral.sh/uv/), which installs Python for you) | `brew install uv` |
| Node.js | 20.19+ | `brew install node` |
| Ollama | recent | <https://ollama.com/download> |
| Neo4j Desktop | DBMS version 5.18+ with the **APOC** plugin | <https://neo4j.com/download/> |

`qwen2.5:7b` takes about 6.6 GB in Ollama with two parallel 16k contexts, `nomic-embed-text`
about 0.3 GB. A 16 GB Apple-silicon Mac is enough for both plus Neo4j.

## Quick start

1. **Neo4j Desktop:** create a local DBMS, open its **Plugins** tab and install **APOC**, then start it. Note the password.
2. **Ollama:** start the Ollama app.
3. **Set up and run:**

   ```bash
   bash setup.sh    # venv + backend deps, frontend deps + build, backend/.env, model pulls
   bash start.sh    # http://localhost:8000
   ```

`setup.sh` asks for the Neo4j password and writes it to `backend/.env`. It is safe to re-run.
The status bar at the top of the UI shows whether Neo4j, APOC, the indexes, Ollama and both
models are ready. Hover a pill to see details.

For UI development with hot reload, run `bash start.sh --dev` and open <http://localhost:5173>.

### Manual setup (without the scripts)

```bash
uv venv .venv --python 3.12 && uv pip install -r backend/requirements.txt
# or: python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt
(cd frontend && npm ci && npm run build)
cp backend/.env.example backend/.env    # then set NEO4J_PASSWORD
ollama pull qwen2.5:7b && ollama pull nomic-embed-text:latest
cd backend && ../.venv/bin/python -m uvicorn app.main:app --port 8000
```

## Using the app

1. **Upload PDFs** in the Documents panel. Each one is queued and processed in the
   background, one at a time. The current stage is shown while it runs (reading, schema,
   embedding, extracting, writing, merging). A typical contract takes a few minutes on a laptop.
2. **Ask questions** in the chat. Use **New chat** for separate conversations. Follow-up
   questions use the conversation history. Answers cite file names, and each answer lists the
   source excerpts it was based on.
3. **Graph view:**
   - **Answer subgraph** shows the entities and relationships retrieved for the selected answer.
     Click "N entities in graph" under any answer to show its subgraph.
   - **Full graph** shows the whole knowledge graph (the 500 most connected entities). You can
     filter it by document or entity type. Entities used in the selected answer are highlighted.
   - Click a node to see its properties, relationships and source documents.

## How the graph is built

```
(:Document {fileName, documentId, ...})<-[:FROM_DOCUMENT]-(:Chunk {text, embedding, index})
(:Chunk)-[:NEXT_CHUNK]->(:Chunk)
(:__Entity__:Party {name, ...})-[:FROM_CHUNK]->(:Chunk)
(:__Entity__:Party)-[:PARTY_TO {role}]->(:__Entity__:Agreement)      # extracted facts
(:Session {id, title})-[:LAST_MESSAGE]->(:Message {role, content})   # chat history
```

For each upload:

1. **Schema:** the LLM proposes node and relationship types from a sample of the document
   (start, middle and end), using legal-domain guidance. The prompt lists the types already
   in the graph, so new documents reuse the same labels. SimpleKGPipeline's built-in
   `schema="EXTRACTED"` mode would send the whole document in one prompt, which overflows a
   local model, so the app runs the same library component on a sample.
2. **Chunks:** the PDF is loaded as Markdown (`pymupdf4llm`, so tables keep their header row
   and columns), split into chunks of about 1,200 characters and embedded with
   `nomic-embed-text`. The document and all its chunks are written to Neo4j straight away, so
   its text is searchable before entity extraction starts.
3. **Entities:** each chunk goes to the LLM with a legal extraction prompt. Ollama constrains
   the answer to the node/relationship JSON format, and a node or relationship that still
   doesn't fit (for example one cut off at `EXTRACTION_MAX_TOKENS`) is dropped on its own
   rather than discarding the whole chunk. The backend log reports each one it drops. A
   chunk's entities and relationships are written to Neo4j as soon as that chunk is done,
   one transaction per chunk. If ingestion stops part way (crash, restart, Ollama failure), the document is
   listed as *incomplete*. Everything written so far stays usable, and uploading the same
   PDF again continues with the remaining chunks only.
4. **Entity resolution:** entities with the same label and name are merged across all
   documents. A party named in two contracts therefore becomes one node linked to both.

When you ask a question, the chunks are searched with the vector index (`chunk_embeddings`)
and the fulltext index (`chunk_fulltext`). For each match, the retriever adds the entities
and relationships linked to that chunk. The LLM sees only that context. The system prompt
tells it to refuse with *"I can't find that in the uploaded documents."* when the context
doesn't contain the answer, to use no outside legal knowledge, to cite file names, and not to
give legal advice. The prompts live in `backend/app/prompts.py`.

## Configuration

All settings are in `backend/.env`. See `backend/.env.example` for the full list.

| Setting | Default | Notes |
| --- | --- | --- |
| `NEO4J_URI` / `NEO4J_USERNAME` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` | `neo4j://localhost:7687`, `neo4j`, –, `neo4j` | From Neo4j Desktop's connection details |
| `LLM_MODEL` | `qwen2.5:7b` | Any Ollama chat model |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` | `nomic-embed-text:latest` / `768` | Must match a pulled model name exactly (`ollama list`). Changing the model after ingesting requires dropping the `chunk_embeddings` index and re-ingesting |
| `EMBEDDING_QUERY_PREFIX` / `EMBEDDING_DOCUMENT_PREFIX` | `"search_query: "` / `"search_document: "` | Task prefixes the embedding model was trained with. Change them with the model (embeddinggemma: `"task: search result \| query: "` / `"title: none \| text: "`) |
| `OLLAMA_NUM_CTX` | `16384` | Context window for both extraction and chat |
| `OLLAMA_THINK` | `false` | Thinking mode, for models that have one such as Gemma 4 (slower; not useful for JSON extraction) |
| `OLLAMA_TIMEOUT_SECONDS` | `900` | Seconds to wait for a chat answer |
| `EXTRACTION_MAX_TOKENS` / `EXTRACTION_TIMEOUT_SECONDS` | `4096` / `180` | Limits per extraction call. A chunk that times out is skipped (logged as a warning) so one looping generation cannot fail or stall a whole document. It is retried when the same PDF is uploaded again. After 3 timeouts in a row the job stops, keeping its progress |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1200` / `150` | Characters |
| `EXTRACTION_CONCURRENCY` | `2` | Parallel LLM calls per document. `start.sh` sets Ollama's `OLLAMA_NUM_PARALLEL` to the same value (see [Parallel model calls](#parallel-model-calls)) |
| `RETRIEVAL_TOP_K` | `6` | Chunks retrieved per question |
| `HISTORY_WINDOW` | `10` | Earlier messages used for follow-up questions |
| `LOG_MODEL_CALLS` | `false` | Log every model request and reply to `backend/data/model_calls.jsonl` (see [Model call log](#model-call-log)) |

### Parallel model calls

Ollama runs one request per model at a time unless `OLLAMA_NUM_PARALLEL` is set (the
llama.cpp runner, used by `qwen2.5`, defaults to 1). Extra extraction calls would then just
wait in Ollama's queue. `start.sh` keeps `OLLAMA_NUM_PARALLEL` equal to
`EXTRACTION_CONCURRENCY`:

- If it starts `ollama serve` itself, it passes the value in the environment.
- If the macOS Ollama app is running, it stores the value with `launchctl setenv` and
  restarts the app when the value is missing or different (launchd forgets it on reboot).
  Other apps using Ollama lose their loaded models at that moment.
- A server started another way, or on another host, is left alone. Set the variable there.

Each parallel slot gets its own `OLLAMA_NUM_CTX` context, so memory grows with the value. To
check it took effect: `grep -o 'OLLAMA_NUM_PARALLEL:[0-9]*' ~/.ollama/logs/server.log | tail -1`,
and after a model call `grep n_slots ~/.ollama/logs/server.log | tail -1`.

### Model call log

With `LOG_MODEL_CALLS=true`, every request to Ollama is written to
`backend/data/model_calls.jsonl`, one JSON object per line:

- `purpose`: `schema`, `extraction`, `chat` (answers and history summaries),
  `document_embedding` or `query_embedding`. `context` says where the call came from
  (`document`, `chunk`, `conversation`).
- `request`: the exact messages, options and output format sent. Embedding calls keep their
  input texts. The vectors themselves are not logged.
- `response`: the model's full reply and why it stopped (`done_reason`, `length` means it hit
  `EXTRACTION_MAX_TOKENS`).
- `metrics`: Ollama's token counts and timings (`load_s` above zero means the model was
  loaded for that call). `wall_s` also includes time spent waiting in Ollama's queue.
- `error`: set instead of `response` when a call fails or times out.

The backend log also gets a one-line summary per call. The file rotates at 50 MB and keeps 5
old files. It contains the full text of your documents, like the database does. Examples:

```bash
tail -f backend/data/model_calls.jsonl | jq -c '{purpose, context, wall_s, metrics, error}'
jq -r 'select(.context.chunk == 12) | .response.content' backend/data/model_calls.jsonl
```

## REST API

Interactive docs are at <http://localhost:8000/docs>.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Status of Neo4j, APOC, indexes, Ollama, models, ingestion queue |
| POST | `/api/documents` | Upload a PDF (multipart field `file`); returns 202 and queues it. Returns 409 if the same file is already ingested. An `incomplete` document with the same content is resumed instead |
| GET | `/api/documents` | Documents with status (`queued`, `processing`, `done`, `incomplete`, `failed`), stage, chunk and entity counts |
| GET | `/api/graph?document_id=&types=&limit=500` | Entity graph for the UI |
| GET | `/api/graph/meta` | Entity types and documents, for filters |
| GET/POST | `/api/conversations` | List / create conversations |
| GET | `/api/conversations/{id}?include_contexts=false` | A conversation with its messages. `include_contexts=true` adds each answer's full context text and a `no_answer` flag |
| POST | `/api/conversations/{id}/messages` | Ask a question (`{"content": "..."}`); returns the answer, sources and subgraph |
| POST | `/api/ask` | Ask one question outside any conversation (`{"question": "..."}`), with no history and nothing saved. Returns the answer, `no_answer`, the full `contexts`, sources, subgraph and model settings. Used by the evaluation tool |

## Scripts

```bash
# Ingest one PDF from the command line (same pipeline as the API; resumes an unfinished one)
.venv/bin/python backend/scripts/ingest_pdf.py path/to/contract.pdf

# End-to-end check against a running server: health, upload, question, follow-up, refusal
.venv/bin/python backend/scripts/smoke_test.py --pdf path/to/contract.pdf \
  --question "Who are the parties to the agreement?"
```

## Evaluating answer quality (Ragas)

`evaluation/` holds a separate tool that grades the app's answers with [Ragas](https://docs.ragas.io/)
metrics (faithfulness, answer relevancy, context precision and recall, factual correctness),
plus checks for refusals and citations. A local Ollama model is the judge. It has its own
virtualenv and a Streamlit dashboard with charts at <http://localhost:8501>, and talks to the
app only through the REST API.

```bash
bash evaluation/setup.sh     # once
bash evaluation/start.sh     # with the app running
```

It evaluates either a test set of questions (with optional reference answers) or the answers
already in the chat history. Every answer stores the full context the model saw, so it can be
checked for faithfulness later. See [evaluation/README.md](evaluation/README.md).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Neo4j pill is red | Start the DBMS in Neo4j Desktop. Check `NEO4J_URI` and `NEO4J_PASSWORD` in `backend/.env`. |
| APOC pill is red | Neo4j Desktop → your DBMS → Plugins → install APOC, then restart the DBMS. Ingestion needs it. |
| LLM / Embeddings pill is red | `ollama pull qwen2.5:7b` and `ollama pull nomic-embed-text:latest`. The names in `backend/.env` must match `ollama list` exactly. |
| `setup.sh` says "invalid model name" | `LLM_MODEL` or `EMBEDDING_MODEL` in `backend/.env` contains a space, quote or hidden character. The script prints the exact value it read. |
| A document is marked *incomplete* | Ingestion stopped part way (see the error under it and the backend log), or some chunks timed out (limits: `EXTRACTION_TIMEOUT_SECONDS`, `EXTRACTION_MAX_TOKENS`). Its text is searchable and the entities found so far are in the graph. Upload the same PDF again to process only the remaining chunks. |
| Extraction calls run one at a time | Ollama was started without `OLLAMA_NUM_PARALLEL`. Start the app with `bash start.sh`, which sets it (see [Parallel model calls](#parallel-model-calls)). |
| `ollama ps` shows a smaller context than `OLLAMA_NUM_CTX` | Ollama's MLX runner keeps the context size from whichever app loaded the model first. Ingestion detects this, reloads the model with your setting, and logs a warning. |
| "No text found in the PDF" | The PDF is scanned images. Run OCR on it first (e.g. `ocrmypdf in.pdf out.pdf`). |
| Few entities extracted | Some chunks may have produced invalid JSON and were skipped. See the backend log. A smaller `CHUNK_SIZE` can help. |
| Answers are slow | Each follow-up question makes two LLM calls (history summary and answer). The first call after idle also loads the model. |

## Known limitations

- Documents can be added but not deleted.
- Page numbers are not kept. Citations give the file name and excerpt number.
- Because the schema is extracted per document, labels can still differ slightly between
  documents (for example `Party` and `Company`). Telling the model which types already exist
  reduces this but does not remove it.
- Jobs that are queued when the server stops are lost. Upload those files again. A document
  that was being processed keeps its progress and is listed as incomplete. Uploading it
  again resumes it.
- The server must run as a single process, because the ingestion queue is in memory.
- There is no authentication. It binds to `127.0.0.1` by default. Don't expose it to a network as it is.
