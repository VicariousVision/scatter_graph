# Product

**Legal GraphRAG** is a local, single-user question-answering app for legal PDFs (contracts, judgments, statutes, etc.).

- Each uploaded PDF is turned into a Neo4j knowledge graph of parties, agreements, clauses, obligations and similar entities. Entities with the same label and name are merged across documents.
- Users chat with a local model (Qwen 2.5 by default, via Ollama). It answers **only** from the retrieved graph context and cites source file names and excerpts.
- The UI shows an upload panel, a chat, and a graph view (per-answer subgraph and the full graph).

## Product rules to preserve

- **Grounded answers only.** The model must not use outside legal knowledge or give legal advice. When the context lacks the answer it replies with the `NO_ANSWER` string in `backend/app/prompts.py`. Don't weaken this behavior.
- **Fully local.** Models run in Ollama and data stays in the local Neo4j. Don't add cloud LLM or hosted-service dependencies.
- **No authentication.** The server binds to `127.0.0.1` by default and must not be exposed to a network as it is.
- **Known limitations (by design for now):** documents cannot be deleted, page numbers are not kept, the ingestion queue is in memory (jobs are lost on restart), and the server must run as a single process.
