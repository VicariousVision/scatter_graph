# Answer evaluation (Ragas)

A separate tool that measures how good Legal GraphRAG's answers are: whether they stick to the
retrieved documents (faithfulness), answer the question, retrieve the right passages, match a
reference answer, refuse when they should, and cite their sources. It uses
[Ragas](https://docs.ragas.io/) metrics graded by a local Ollama model, and shows the results in
a Streamlit dashboard with charts.

It runs separately from the app:

- its own virtualenv (`evaluation/.venv`) and pinned `requirements.txt`, so Ragas never touches the app's dependencies;
- its own dashboard at <http://localhost:8501>, next to the app's UI at <http://localhost:8000>;
- it talks to the app only through the REST API (`POST /api/ask`, `GET /api/conversations/...`), and never to Neo4j directly;
- it stays local: the judge and embeddings run in Ollama, and Ragas and Streamlit telemetry are turned off.

## Setup and start

```bash
bash evaluation/setup.sh      # evaluation/.venv, evaluation/.env, pulls the judge models
bash start.sh                 # the app, in another terminal (needed to run evaluations)
bash evaluation/start.sh      # dashboard: http://localhost:8501
```

Check that the app, Ollama and the judge work before a long run:

```bash
cd evaluation && .venv/bin/python -m ragas_eval check --judge-call
```

## What you can evaluate

| Source | What happens | Metrics available |
| --- | --- | --- |
| **Test set** | Each question is sent to `POST /api/ask` (single turn, nothing saved in the app's chat). Answer time is measured. | All, including those that need a reference answer |
| **Chat history** | Answers you already got in the app's chat are graded, with the exact context the model saw. | Those without a reference answer |

Answers given before the app started storing contexts have no context text, so the
context-based metrics skip them (the dashboard says why). Ask those questions again.
Follow-up questions are graded on their own text, without the conversation before them. They
are tagged `follow-up` so you can compare them with first questions.

## Test sets

Test sets live in `evaluation/testsets/` as JSONL, one test case per line. Only `question` is
required. Create and edit them on the dashboard's **Test sets** page (table editor, CSV/JSONL
import, or questions picked from the chat history), or in a text editor.

```json
{"id": "term-notice", "question": "How much notice is needed to terminate the lease?", "reference": "Either party may terminate with three months' written notice (clause 14.2).", "expected_sources": ["lease.pdf"], "tags": ["termination"]}
{"id": "off-topic", "question": "What is the capital of France?", "expect_no_answer": true, "tags": ["refusal"]}
```

| Field | Meaning |
| --- | --- |
| `id` | Stable name, used to compare a question across runs. Filled in (`q1`, `q2`, …) if missing. |
| `question` | What to ask the app. |
| `reference` | The correct answer, written by you from the documents. Unlocks the reference metrics. |
| `expect_no_answer` | `true` when the documents don't contain the answer, so the app must reply with its refusal. A `reference` implies `false`. |
| `expected_sources` | File names the answer should come from. |
| `tags` | Labels for grouping results (the dashboard shows scores per tag). |
| `notes` | Free text, not used for scoring. |

`starter.jsonl` holds generic contract questions without references, plus two off-topic
questions the app must refuse. It works with any uploaded documents. Replace or extend it
with questions and reference answers for your own documents.

## Metrics

| Metric | Group | Needs | Judge work per answer |
| --- | --- | --- | --- |
| Faithfulness | Answer | context | 2 calls |
| Answer relevancy | Answer | – | 1 call + embeddings |
| Response groundedness (off by default) | Answer | context | 2 calls |
| Factual correctness | Answer | reference | 4 calls |
| Semantic similarity | Answer | reference | embeddings only |
| Context precision (no reference) | Retrieval | context | 1 call per excerpt (6 by default) |
| Context relevance (off by default) | Retrieval | context | 2 calls |
| Context recall | Retrieval | reference, context | 1 call |
| Context precision (off by default) | Retrieval | reference, context | 1 call per excerpt |
| Expected sources retrieved | Retrieval | `expected_sources` | none |
| Refusal correct | Product rules | `expect_no_answer` or `reference` | none |
| Cites a source | Product rules | – | none |
| Citations valid | Product rules | a citation | none |

All scores run from 0 to 1, higher is better. The dashboard explains each metric (hover a
score card, or open *What each metric measures* on the New evaluation page).

Refusals ("I can't find that in the uploaded documents.") are not graded by the answer
metrics, because there is no answer to grade. *Refusal correct* and the false/missed refusal
counts cover them instead.

`python -m ragas_eval metrics` lists the metric keys for the command line.

## Dashboard

- **Results:** score cards (with the change from the previous run of the same source), mean
  scores with 95% intervals, a heatmap of every answer × metric (hover grey cells to see why a
  metric was skipped), refusal outcomes against expectations, scores per tag, score
  distributions, histograms, a scatter plot of any two metrics, answer times, and a table of
  answers. Select a row to see the answer, the reference, every score with its reason, and the
  retrieved excerpts exactly as the model saw them. Download as CSV or JSONL.
- **Compare runs:** means per metric and run, the trend over time, and per-question changes
  between two runs of the same test set.
- **New evaluation:** pick a test set or conversations, the metrics and the judge model, and
  start. Runs work in the background: you can close the browser tab, and stop or resume a run.
- **Test sets:** create and edit test sets.

## Command line

Run from `evaluation/`:

```bash
.venv/bin/python -m ragas_eval run --testset starter.jsonl
.venv/bin/python -m ragas_eval run --testset contracts.jsonl --metrics faithfulness,context_recall --limit 10
.venv/bin/python -m ragas_eval run --chat                      # all conversations
.venv/bin/python -m ragas_eval run --chat --conversation <id>
.venv/bin/python -m ragas_eval resume <run-id>                 # continue a stopped or failed run
.venv/bin/python -m ragas_eval list
```

Results go to `evaluation/runs/<run-id>/` (`run.json`, `samples.jsonl`, `log.txt`) and appear
in the dashboard. The folder is git-ignored.

## Configuration

All settings are optional and live in `evaluation/.env` (see `.env.example`). The main ones:

| Setting | Default | Notes |
| --- | --- | --- |
| `EVAL_APP_URL` | `http://localhost:8000` | The app under test |
| `EVAL_JUDGE_MODEL` | `gemma4:e4b-mlx` | Ollama model that grades answers. Can be changed per run in the dashboard |
| `EVAL_EMBEDDING_MODEL` | `embeddinggemma-2:latest` | For answer relevancy and semantic similarity |
| `EVAL_JUDGE_NUM_CTX` | `16384` | Judge prompts contain every retrieved excerpt. Keep equal to the app's `OLLAMA_NUM_CTX` if the judge is the same model |
| `EVAL_JUDGE_FORMAT` | `json` | `schema` also constrains output to the metric's JSON schema |
| `EVAL_JUDGE_TIMEOUT_SECONDS` / `EVAL_JUDGE_MAX_TOKENS` | `300` / `4096` | Limits per judge call |
| `EVAL_SCORING_CONCURRENCY` | `1` | Raise only if Ollama runs with `OLLAMA_NUM_PARALLEL` > 1 |

## Reading the results with a local judge

- **Self-grading.** By default the judge is the same small model that wrote the answers.
  Models grade their own answers generously, and a 4B model makes mistakes as a judge. Treat
  the scores as a way to compare runs (a prompt change, a different `RETRIEVAL_TOP_K`, a new
  model) under the same judge, not as absolute quality. A larger or different judge model
  gives more trustworthy scores, but needs memory next to the app's model.
- **Judge failures** (invalid JSON after the retries, timeouts) are recorded per metric and
  shown in orange in the heatmap. The other metrics still get scores. Resume the run to retry them.
- **Speed.** Each judge call takes seconds on a laptop. The New evaluation page estimates the
  number of calls. Context precision costs one call per retrieved excerpt.
- **Few questions, wide intervals.** With 10 questions a mean score moves a lot from one run
  to the next. The interval lines on the mean-score chart show this.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "Cannot reach the app" | Start the app with `bash start.sh` in the project root, or set `EVAL_APP_URL`. |
| "The app can't answer questions yet" | The app's status bar shows which part is missing (Neo4j, indexes, Ollama, models). |
| "Not pulled in Ollama" | `ollama pull <model>`, or pick an installed model on the New evaluation page. |
| Many orange cells ("gave no valid JSON") | The judge model struggles with Ragas's JSON output. Try `EVAL_JUDGE_FORMAT=schema`, or a larger judge model. |
| "did not answer within 300 s" | Raise `EVAL_JUDGE_TIMEOUT_SECONDS`, or check that Ollama isn't swapping (two large models loaded at once). |
| Context metrics skipped on chat answers | Those answers were saved before contexts were stored. Ask them again in the app, or put the questions in a test set. |
| A run shows "interrupted" | Its process ended without finishing (sleep, restart, crash). Resume it on the Run details tab; finished work is kept. |
