"""Ragas evaluation dashboard for Legal GraphRAG.

Start it with `bash evaluation/start.sh` and open http://localhost:8501. It reads runs from
evaluation/runs/, starts new runs as background processes, and edits the test sets in
evaluation/testsets/. It talks to the app only through the app's REST API.
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import httpx
import pandas as pd
import streamlit as st

from ragas_eval import charts, runs, testsets
from ragas_eval.clients import AppClient, AppError, chat_blockers, model_installed, ollama_models
from ragas_eval.config import get_settings
from ragas_eval.metrics import METRICS, TESTSET_ONLY, default_metrics, estimate_judge_calls
from ragas_eval.runner import summarize

st.set_page_config(page_title="Legal GraphRAG evaluation", page_icon="⚖️", layout="wide")
SETTINGS = get_settings()
PHASES = {"queued": "Waiting", "answering": "Asking the app", "collecting": "Reading chat history", "scoring": "Scoring", "done": "Done"}
STATUS_ICONS = {"done": "✅", "running": "⏳", "queued": "⏳", "failed": "❌", "cancelled": "⏹️", "interrupted": "⚠️"}


# ---- shared helpers ------------------------------------------------------------------------


@st.cache_data(ttl=10, show_spinner=False)
def system_status() -> dict[str, Any]:
    status: dict[str, Any] = {"health": None, "app_error": None, "models": None, "ollama_error": None}
    try:
        with AppClient(SETTINGS.app_url, timeout=5) as app:
            status["health"] = app.health()
    except AppError as exc:
        status["app_error"] = str(exc)
    try:
        status["models"] = ollama_models(SETTINGS.ollama_host)
    except httpx.HTTPError:
        status["ollama_error"] = f"Ollama is not reachable at {SETTINGS.ollama_host}."
    return status


@st.cache_data(ttl=15, show_spinner=False)
def conversation_list() -> tuple[list[dict[str, Any]], Optional[str]]:
    try:
        with AppClient(SETTINGS.app_url, timeout=10) as app:
            return app.conversations(), None
    except AppError as exc:
        return [], str(exc)


@st.cache_data(ttl=30, show_spinner="Reading conversations…")
def conversation_questions(ids: tuple[str, ...]) -> tuple[list[dict[str, str]], Optional[str]]:
    """User questions from conversations, each with the app's answer, for building test sets."""
    found: list[dict[str, str]] = []
    try:
        with AppClient(SETTINGS.app_url, timeout=30) as app:
            for conversation_id in ids:
                conversation = app.conversation(conversation_id)
                messages = conversation.get("messages", [])
                for i, m in enumerate(messages):
                    if m["role"] == "user":
                        reply = messages[i + 1]["content"] if i + 1 < len(messages) and messages[i + 1]["role"] == "assistant" else ""
                        found.append({"question": m["content"], "app answer": reply, "conversation": conversation.get("title", "")})
    except AppError as exc:
        return found, str(exc)
    return found, None


def when(stamp: Optional[str]) -> str:
    try:
        return datetime.fromisoformat(stamp or "").astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return stamp or "?"


def source_text(run: dict[str, Any]) -> str:
    source = run.get("source") or {}
    if source.get("type") == "testset":
        limit = f", first {source['limit']}" if source.get("limit") else ""
        return f"test set {source.get('testset')}{limit}"
    convs = source.get("conversations")
    return "all chat history" if convs in (None, "all") else f"{len(convs)} conversation(s)"


def run_label(run: dict[str, Any]) -> str:
    status = runs.effective_status(run)
    return f"{STATUS_ICONS.get(status, '•')} {run.get('name')} · {when(run.get('created_at'))}"


def previous_comparable(run: dict[str, Any], all_runs: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The latest earlier finished run with the same source, for KPI deltas."""
    for other in all_runs:  # newest first
        if (
            other["id"] != run["id"]
            and (other.get("created_at") or "") < (run.get("created_at") or "")
            and other.get("status") == "done"
            and other.get("source") == run.get("source")
        ):
            return other
    return None


def score_columns(keys: list[str]) -> dict[str, Any]:
    return {
        k: st.column_config.ProgressColumn(METRICS[k].label, help=METRICS[k].description, min_value=0.0, max_value=1.0, format="%.2f")
        for k in keys
    }


def sidebar() -> None:
    status = system_status()
    with st.sidebar:
        st.caption("SYSTEM")
        health = status["health"]
        if health is None:
            st.error(status["app_error"], icon=":material/cloud_off:")
        elif chat_blockers(health):
            st.warning("App reachable, but it can't answer yet: " + "; ".join(chat_blockers(health)), icon=":material/warning:")
        else:
            st.success(f"App ready at {SETTINGS.app_url}", icon=":material/check_circle:")
        if status["models"] is None:
            st.error(status["ollama_error"], icon=":material/cloud_off:")
        else:
            for role, model in (("Judge", SETTINGS.judge_model), ("Embeddings", SETTINGS.embedding_model)):
                if model_installed(model, status["models"]):
                    st.caption(f"{role}: `{model}`")
                else:
                    st.warning(f"{role} model `{model}` is not pulled. Run `ollama pull {model}`.")
        if st.button("Refresh status", icon=":material/refresh:", width="stretch"):
            system_status.clear()
            conversation_list.clear()
            st.rerun()


# ---- Results -------------------------------------------------------------------------------


@st.fragment(run_every=3)
def live_progress(run_id: str) -> None:
    try:
        run = runs.read_run(runs.run_dir(run_id))
    except FileNotFoundError:
        return
    if runs.effective_status(run) not in runs.ACTIVE:
        st.rerun()  # finished: redraw the whole page with the final results
    p = run.get("progress") or {}
    done, total = int(p.get("done") or 0), int(p.get("total") or 0)
    label = f"**{PHASES.get(p.get('phase'), p.get('phase', ''))}** · {done} of {total} · {p.get('message', '')}"
    st.progress(min(done / total, 1.0) if total else 0.0, text=label)
    left, right = st.columns([1, 5])
    if left.button("Stop run", key=f"stop-{run_id}", icon=":material/stop_circle:"):
        if runs.stop(run):
            st.toast("Stopping… finished work is kept.")
    if right.button("Refresh results", key=f"refresh-{run_id}", icon=":material/refresh:"):
        st.rerun()


def kpi_row(means: pd.DataFrame, previous: Optional[dict[str, Any]]) -> None:
    before = ((previous or {}).get("summary") or {}).get("metrics") or {}
    rows = means.to_dict("records")
    for start in range(0, len(rows), 5):
        columns = st.columns(5)
        for column, row in zip(columns, rows[start : start + 5]):
            old = (before.get(row["key"]) or {}).get("mean")
            delta = f"{row['mean'] - old:+.2f}" if old is not None else None
            spec = METRICS[row["key"]]
            column.metric(
                spec.label,
                f"{row['mean']:.2f}",
                delta=delta,
                help=f"{spec.description}\n\nScored on {row['count']} answer(s)."
                + (f" Change is against the run of {when(previous.get('created_at'))}." if previous and delta else ""),
                border=True,
            )


def outcome_row(summary: dict[str, Any]) -> None:
    latency = summary.get("latency") or {}
    items = [
        ("Answers", summary.get("answered", 0), "Questions the app answered or refused (excludes app errors)."),
        ("Refused", summary.get("refusals", 0), "Answers that are the app's 'can't find that' reply."),
        ("False refusals", summary.get("false_refusals", 0), "Refused, although the test case expects an answer."),
        ("Missed refusals", summary.get("missed_refusals", 0), "Answered, although the test case expects a refusal."),
        ("App errors", summary.get("app_errors", 0), "Questions the app failed on (see the Answers tab)."),
        ("Median answer time", f"{latency['median']:.1f} s" if latency.get("median") is not None else "–", "Time for the app to answer, test set runs only."),
    ]
    for column, (label, value, help_text) in zip(st.columns(len(items)), items):
        column.metric(label, value, help=help_text)


def answer_detail(sample: dict[str, Any], keys: list[str]) -> None:
    st.markdown(f"#### {sample.get('question')}")
    facts = [f"Outcome: **{charts.outcome(sample)}**", f"Expected: **{charts.expected(sample)}**"]
    if sample.get("tags"):
        facts.append("Tags: " + ", ".join(sample["tags"]))
    if sample.get("latency_s") is not None:
        facts.append(f"Answered in {sample['latency_s']:.1f} s")
    if sample.get("conversation_title"):
        facts.append(f"Conversation: {sample['conversation_title']} (question {sample.get('turn')})")
    st.caption(" · ".join(facts))
    if sample.get("app_error"):
        st.error(sample["app_error"])

    left, right = st.columns(2)
    with left:
        st.markdown("**App's answer**")
        with st.container(border=True):
            st.markdown(sample.get("answer") or "_No answer._")
    with right:
        st.markdown("**Reference answer**")
        with st.container(border=True):
            st.markdown(sample.get("reference") or "_The test case has no reference answer._")

    scores, skipped, errors, timings = (sample.get(k) or {} for k in ("scores", "skipped", "errors", "timings"))
    table = pd.DataFrame(
        [
            {
                "Metric": METRICS[k].label,
                "Score": scores.get(k),
                "State": "scored" if k in scores else "error" if k in errors else "skipped" if k in skipped else "pending",
                "Note": errors.get(k) or skipped.get(k) or "",
                "Seconds": timings.get(k),
            }
            for k in keys
        ]
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f"),
            "Note": st.column_config.TextColumn("Note", width="large"),
            "Seconds": st.column_config.NumberColumn("Seconds", format="%.1f"),
        },
    )

    contexts = sample.get("contexts")
    sources = sample.get("sources") or []
    if contexts is None:
        st.info("No context text is stored for this answer, so context-based metrics were skipped.")
    elif not contexts:
        st.info("Nothing was retrieved for this question.")
    else:
        st.markdown(f"**Retrieved context** ({len(contexts)} excerpts, in rank order, exactly as the model saw them)")
        for i, text in enumerate(contexts):
            source = sources[i] if i < len(sources) else {}
            title = f"{i + 1}. {source.get('file_name', 'excerpt')}"
            if source.get("chunk_index") is not None:
                title += f" #{source['chunk_index'] + 1}"
            if source.get("score") is not None:
                title += f" · retrieval score {source['score']:.3f}"
            with st.expander(title):
                st.code(text, language=None, wrap_lines=True)


def run_details(run: dict[str, Any], status: str) -> None:
    path = Path(run["dir"])
    left, right = st.columns(2)
    with left:
        st.markdown("**Source**")
        st.write(source_text(run))
        st.markdown("**Metrics**")
        st.write(", ".join(METRICS[k].label for k in run.get("metrics", []) if k in METRICS))
        st.markdown("**Judge**")
        st.json(run.get("judge") or {}, expanded=False)
        st.markdown("**App under test**")
        st.json(run.get("app") or {}, expanded=False)
    with right:
        st.markdown("**Timeline**")
        st.write(f"Created {when(run.get('created_at'))}, started {when(run.get('started_at'))}, finished {when(run.get('finished_at'))}")
        if run.get("error"):
            st.error(run["error"])
        if status in ("failed", "cancelled", "interrupted"):
            if st.button("Resume this run", icon=":material/play_arrow:", type="primary"):
                runs.start_background(path)
                st.rerun()
        with st.popover("Delete run", icon=":material/delete:"):
            st.write("This removes the run folder and its results.")
            if st.button("Delete permanently", type="primary", disabled=status in runs.ACTIVE):
                shutil.rmtree(path)
                st.session_state.pop("selected_run", None)
                st.rerun()
        st.markdown("**Log** (last lines)")
        st.code(runs.read_log(path, 8000) or "(empty)", language=None)
    st.caption(f"Files: `{path}`")


def page_results() -> None:
    st.title("Results")
    all_runs = runs.list_runs()
    if not all_runs:
        st.info("No evaluation runs yet. Start one on **New evaluation**.")
        return
    by_id = {r["id"]: r for r in all_runs}
    ids = list(by_id)
    wanted = st.session_state.get("selected_run")
    run_id = st.selectbox("Run", ids, index=ids.index(wanted) if wanted in ids else 0, format_func=lambda i: run_label(by_id[i]))
    st.session_state["selected_run"] = run_id
    run = by_id[run_id]
    status = runs.effective_status(run)
    judge = (run.get("judge") or {}).get("model", "?")
    app_model = (run.get("app") or {}).get("llm_model", "?")
    st.caption(f"{source_text(run)} · status **{status}** · judge `{judge}` · app model `{app_model}`")
    if status in runs.ACTIVE:
        live_progress(run_id)
    elif status == "interrupted":
        st.warning("This run's process stopped without finishing (for example, the computer slept or restarted). Resume it on the Run details tab.")
    elif status == "failed" and run.get("error"):
        st.error(run["error"])

    samples = runs.read_samples(Path(run["dir"]))
    if not samples:
        st.info("No answers collected yet.")
        return
    keys = [k for k in run.get("metrics", []) if k in METRICS]
    cells = charts.cells_frame(samples, keys)
    scored = cells[cells["state"] == "scored"]
    frame = charts.samples_frame(samples, keys)
    means = charts.metric_means(scored, keys)
    summary = summarize(samples, keys)

    if not means.empty:
        kpi_row(means, previous_comparable(run, all_runs))
    outcome_row(summary)

    overview, spread, answers, details = st.tabs(["Overview", "Distributions", "Answers", "Run details"])
    with overview:
        if means.empty:
            st.info("No scores yet.")
        else:
            left, right = st.columns([3, 2])
            with left:
                st.markdown("**Mean score per metric** (line: 95% interval)")
                st.altair_chart(charts.means_chart(means), width="stretch")
            with right:
                if summary["expectations_set"]:
                    st.markdown("**Refusals: expected vs. actual**")
                    st.altair_chart(charts.refusal_chart(frame), width="stretch")
                else:
                    st.markdown("**What the app did**")
                    st.bar_chart(frame["outcome"].value_counts(), horizontal=True, height=200)
                    st.caption("Add expect_no_answer or reference answers to test cases to check refusals.")
        st.markdown("**Every answer and metric**")
        st.caption("Grey: skipped (hover for why). Orange: the judge failed. Blue: not scored yet.")
        st.altair_chart(charts.heatmap(cells, keys), width="stretch")
        tags = charts.tag_heatmap(scored, keys)
        if tags is not None:
            st.markdown("**Mean score by tag**")
            st.altair_chart(tags, width="stretch")

    with spread:
        if scored.empty:
            st.info("No scores yet.")
        else:
            st.markdown("**Score spread per metric** (box: quartiles; ticks: individual answers)")
            st.altair_chart(charts.distributions(scored, keys), width="stretch")
            present = [k for k in keys if k in set(scored["key"])]
            left, right = st.columns(2)
            with left:
                metric = st.selectbox("Histogram of", [METRICS[k].label for k in present])
                st.altair_chart(charts.histogram(scored, metric), width="stretch")
            with right:
                if len(present) >= 2:
                    x_default = present.index("faithfulness") if "faithfulness" in present else 0
                    y_default = present.index("answer_relevancy") if "answer_relevancy" in present else int(x_default == 0)
                    a, b, c = st.columns(3)
                    x_key = a.selectbox("X", present, index=x_default, format_func=lambda k: METRICS[k].label)
                    y_key = b.selectbox("Y", present, index=y_default, format_func=lambda k: METRICS[k].label)
                    color = c.selectbox("Colour by", ["outcome", "tags", "expected"])
                    st.altair_chart(charts.scatter(frame, x_key, y_key, color), width="stretch")
                else:
                    st.caption("Pick two or more metrics to compare them in a scatter plot.")
        if frame["latency_s"].notna().any():
            st.markdown("**Time to answer**")
            st.altair_chart(charts.latency_chart(frame), width="stretch")

    with answers:
        left, middle = st.columns([2, 2])
        show = left.segmented_control(
            "Show", ["All", "Low scores", "Refused", "Problems"], default="All", key=f"show-{run_id}"
        ) or "All"
        sort_options = ["n"] + [k for k in keys if k in frame]
        sort_key = middle.selectbox(
            "Sort by", sort_options, format_func=lambda k: "Question order" if k == "n" else f"{METRICS[k].label} (lowest first)"
        )
        view = frame
        if show == "Low scores":
            view = frame[(frame[[k for k in keys if k in frame]] < 0.5).any(axis=1)]
        elif show == "Refused":
            view = frame[frame["outcome"] == "refused"]
        elif show == "Problems":
            view = frame[(frame["problems"] > 0) | (frame["outcome"] == "app error")]
        view = view.sort_values(sort_key, na_position="last").reset_index(drop=True)
        columns = ["n", "question", "outcome", "expected", "tags"] + [k for k in keys if k in view] + ["latency_s", "problems"]
        event = st.dataframe(
            view[columns],
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"table-{run_id}-{show}-{sort_key}",
            column_config={
                "n": st.column_config.NumberColumn("#", width="small"),
                "question": st.column_config.TextColumn("Question", width="large"),
                "latency_s": st.column_config.NumberColumn("Seconds", format="%.1f"),
                "problems": st.column_config.NumberColumn("Errors", help="Metrics the judge failed on"),
                **score_columns([k for k in keys if k in view]),
            },
        )
        rows = event.selection.rows if event is not None else []
        st.caption("Select a row to see the answer, its scores and the context it was based on.")
        left, right = st.columns(2)
        left.download_button(
            "Download scores (CSV)", frame.drop(columns=["label"]).to_csv(index=False), file_name=f"{run_id}.csv", mime="text/csv", icon=":material/download:"
        )
        right.download_button(
            "Download everything (JSONL)", (Path(run["dir"]) / runs.SAMPLES_FILE).read_bytes(), file_name=f"{run_id}.jsonl", mime="application/jsonl", icon=":material/download:"
        )
        if rows:
            sample_id = view.iloc[rows[0]]["sample_id"]
            sample = next(s for s in samples if s["sample_id"] == sample_id)
            st.divider()
            answer_detail(sample, keys)

    with details:
        run_details(run, status)


# ---- Compare runs --------------------------------------------------------------------------


def page_compare() -> None:
    st.title("Compare runs")
    finished = [r for r in runs.list_runs() if ((r.get("summary") or {}).get("metrics"))]
    if not finished:
        st.info("Finished runs appear here.")
        return
    by_id = {r["id"]: r for r in finished}
    chosen = st.multiselect("Runs", list(by_id), default=list(by_id)[:3], format_func=lambda i: run_label(by_id[i]))
    if not chosen:
        return
    selected = sorted((by_id[i] for i in chosen), key=lambda r: r.get("created_at") or "")
    if len({str(r.get("source")) for r in selected}) > 1 or len({(r.get("judge") or {}).get("model") for r in selected}) > 1:
        st.caption("These runs differ in source or judge model, so their scores are not directly comparable.")

    def label(run: dict[str, Any]) -> str:
        return f"{run.get('name')} ({when(run.get('created_at'))})"

    table = []
    for run in selected:
        app = run.get("app") or {}
        row: dict[str, Any] = {
            "Run": label(run),
            "Source": source_text(run),
            "Judge": (run.get("judge") or {}).get("model"),
            "App model": app.get("llm_model"),
            "Top-k": app.get("retrieval_top_k"),
            "Answers": (run.get("summary") or {}).get("answered"),
            "Refused": (run.get("summary") or {}).get("refusals"),
        }
        for key, stats in ((run.get("summary") or {}).get("metrics") or {}).items():
            if key in METRICS:
                row[key] = stats.get("mean")
        table.append(row)
    frame = pd.DataFrame(table)
    keys = [k for k in METRICS if k in frame]
    st.dataframe(frame, hide_index=True, column_config=score_columns(keys))

    long = charts.runs_long(selected, label)
    order = [label(r) for r in selected]
    st.markdown("**Mean score per metric and run**")
    st.altair_chart(charts.compare_bars(long, order), width="stretch")
    if len(selected) >= 2:
        st.markdown("**Trend over time**")
        st.altair_chart(charts.trend(long), width="stretch")

    if len(selected) == 2 and all((r.get("source") or {}).get("type") == "testset" for r in selected):
        older, newer = selected
        if (older["source"].get("testset")) == (newer["source"].get("testset")):
            st.markdown(f"**Change per question** ({label(newer)} minus {label(older)})")
            common = [k for k in older.get("metrics", []) if k in newer.get("metrics", []) and k in METRICS]
            deltas = charts.question_deltas(runs.read_samples(Path(older["dir"])), runs.read_samples(Path(newer["dir"])), common)
            st.dataframe(
                deltas,
                hide_index=True,
                column_config={METRICS[k].label: st.column_config.NumberColumn(format="%+.2f") for k in common},
            )


# ---- New evaluation ------------------------------------------------------------------------


@st.fragment(run_every=3)
def unfinished_runs() -> None:
    shown = 0
    for run in runs.list_runs():
        status = runs.effective_status(run)
        if status not in (*runs.ACTIVE, "interrupted", "cancelled", "failed") or shown >= 6:
            continue
        shown += 1
        with st.container(border=True):
            st.markdown(f"{STATUS_ICONS.get(status, '•')} **{run.get('name')}** · {status} · {when(run.get('created_at'))} · {source_text(run)}")
            p = run.get("progress") or {}
            if status in runs.ACTIVE:
                done, total = int(p.get("done") or 0), int(p.get("total") or 0)
                st.progress(min(done / total, 1.0) if total else 0.0, text=f"{PHASES.get(p.get('phase'), '')} · {done} of {total} · {p.get('message', '')}")
                if st.button("Stop", key=f"stop-new-{run['id']}", icon=":material/stop_circle:"):
                    runs.stop(run)
                    st.toast("Stopping… finished work is kept.")
            else:
                if run.get("error"):
                    st.caption(f"Error: {run['error']}")
                else:
                    st.caption(p.get("message") or "")
                if st.button("Resume", key=f"resume-{run['id']}", icon=":material/play_arrow:"):
                    runs.start_background(Path(run["dir"]))
                    st.rerun(scope="fragment")
    if not shown:
        st.caption("Nothing running.")


def page_new() -> None:
    st.title("New evaluation")
    status = system_status()
    health = status["health"]
    if health is None:
        st.warning(f"{status['app_error']} Runs need the app.")
    elif chat_blockers(health):
        st.warning("The app can't answer questions yet: " + "; ".join(chat_blockers(health)))

    kind = st.radio(
        "What to evaluate",
        ["Test set", "Chat history"],
        horizontal=True,
        captions=["Ask the app each question in a test set (nothing is saved in the app)", "Grade answers already given in the app's chat"],
    )
    chat = kind == "Chat history"
    questions: Optional[int] = None
    with_reference = 0
    if not chat:
        names = testsets.list_testsets()
        if not names:
            st.info("No test sets yet. Create one on the **Test sets** page.")
            return
        name = st.selectbox("Test set", names)
        try:
            cases = testsets.load(name)
        except testsets.TestsetError as exc:
            st.error(str(exc))
            return
        if not cases:
            st.info("This test set is empty. Add questions on the **Test sets** page.")
            return
        limit = int(st.number_input("Only the first N questions (0 = all)", min_value=0, max_value=len(cases), value=0, step=1))
        used = cases[:limit] if limit else cases
        questions, with_reference = len(used), sum(bool(c.reference) for c in used)
        expectations = sum(c.expected_refusal is not None for c in used)
        st.caption(f"{questions} questions · {with_reference} with a reference answer · {expectations} with a refusal expectation")
        source: dict[str, Any] = {"type": "testset", "testset": name, "limit": limit or None}
        default_name = Path(name).stem
    else:
        convs, error = conversation_list()
        if error:
            st.error(error)
            return
        if not convs:
            st.info("No conversations yet. Ask questions in the app first.")
            return
        titles = {c["id"]: f"{c['title']} ({when(c.get('updated_at'))})" for c in convs}
        everything = st.toggle(f"All {len(convs)} conversations", value=True)
        chosen = [] if everything else st.multiselect("Conversations", list(titles), format_func=titles.get)
        if not everything and not chosen:
            st.info("Pick at least one conversation.")
            return
        source = {"type": "chat", "conversations": "all" if everything else chosen}
        default_name = "chat history"
        st.caption(
            "Follow-up questions were answered with the conversation history but are scored on their own text "
            "(tagged 'follow-up'). Answers saved before the app stored contexts skip the context-based metrics."
        )

    options = [k for k in METRICS if not (chat and k in TESTSET_ONLY)]
    keys = st.multiselect(
        "Metrics", options, default=default_metrics(chat), format_func=lambda k: f"{METRICS[k].label} · {METRICS[k].group}"
    )
    with st.expander("What each metric measures"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Metric": s.label,
                        "Group": s.group,
                        "Needs a reference": "yes" if s.needs_reference else "",
                        "Judge work per question": s.cost,
                        "What it measures": s.description,
                    }
                    for s in METRICS.values()
                ]
            ),
            hide_index=True,
            column_config={"What it measures": st.column_config.TextColumn(width="large")},
        )

    installed = status["models"] or []
    left, right = st.columns(2)
    judge_options = installed if SETTINGS.judge_model in installed else [SETTINGS.judge_model, *installed]
    embed_options = installed if SETTINGS.embedding_model in installed else [SETTINGS.embedding_model, *installed]
    judge_model = left.selectbox("Judge model", judge_options, index=judge_options.index(SETTINGS.judge_model))
    embedding_model = right.selectbox("Embedding model", embed_options, index=embed_options.index(SETTINGS.embedding_model))
    app_model = ((health or {}).get("models") or {}).get("llm")
    if judge_model == app_model:
        st.caption(
            "The judge is the same model that wrote the answers, and models tend to grade their own answers "
            "generously. Use a different (ideally larger) model as the judge if you have one."
        )
    run_name = st.text_input("Run name", value=default_name)
    if questions is not None and keys:
        calls = estimate_judge_calls(keys, questions, with_reference, SETTINGS.answer_relevancy_strictness)
        st.caption(f"About {calls} judge calls, plus one app answer per question. Local models take several seconds per call.")

    if st.button("Start evaluation", type="primary", icon=":material/play_arrow:", disabled=not keys):
        path = runs.create_run(
            {
                "name": run_name.strip() or default_name,
                "source": source,
                "metrics": keys,
                "judge": {"model": judge_model, "embedding_model": embedding_model},
            }
        )
        runs.start_background(path)
        st.session_state["selected_run"] = path.name
        st.success(f"Started **{run_name}**. Follow it below, or open **Results** to watch it.")

    st.divider()
    st.subheader("Running and unfinished runs")
    unfinished_runs()


# ---- Test sets -----------------------------------------------------------------------------

EDITOR_COLUMNS = ["id", "question", "reference", "expect", "expected_sources", "tags", "notes"]


def cases_frame(cases: list[testsets.EvalCase]) -> pd.DataFrame:
    rows = [
        {
            "id": c.id,
            "question": c.question,
            "reference": c.reference,
            "expect": None if c.expect_no_answer is None else ("refusal" if c.expect_no_answer else "answer"),
            "expected_sources": "; ".join(c.expected_sources),
            "tags": "; ".join(c.tags),
            "notes": c.notes,
        }
        for c in cases
    ]
    frame = pd.DataFrame(rows, columns=EDITOR_COLUMNS).astype(object)
    return frame.where(frame.notna(), None)


def _clean(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def editor_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for record in frame.to_dict("records"):
        row = {k: _clean(v) for k, v in record.items()}
        expect = row.pop("expect", None)
        row["expect_no_answer"] = None if expect is None else expect == "refusal"
        rows.append(row)
    return rows


def format_help() -> None:
    with st.expander("Test set format"):
        st.markdown(
            """
Each line of a `.jsonl` file in `evaluation/testsets/` is one test case. Only `question` is required.

| Field | Meaning |
| --- | --- |
| `id` | Stable name for the question, used to compare runs. Filled in (`q1`, `q2`, …) if empty. |
| `question` | What to ask the app. |
| `reference` | The correct answer, written from the documents. Enables factual correctness, semantic similarity, context recall and context precision. |
| `expect_no_answer` | `true` if the documents don't contain the answer, so the app should refuse. A reference answer implies `false`. |
| `expected_sources` | File names the answer should come from (list, or `a.pdf; b.pdf` in CSV). Enables *Expected sources retrieved*. |
| `tags` | Labels for grouping results, e.g. `termination`, `dates`. |
| `notes` | Anything for yourself; not used in scoring. |

CSV files use the same column names.
"""
        )
        st.code(
            '{"id": "term-notice", "question": "How much notice is needed to terminate the lease?", '
            '"reference": "Either party may terminate with three months\' written notice (clause 14.2).", '
            '"expected_sources": ["lease.pdf"], "tags": ["termination"]}\n'
            '{"id": "off-topic", "question": "What is the capital of France?", "expect_no_answer": true, "tags": ["refusal"]}',
            language="json",
            wrap_lines=True,
        )


def page_testsets() -> None:
    st.title("Test sets")
    st.caption("Questions to ask the app, with optional reference answers and expectations. Saved as JSONL in `evaluation/testsets/`.")
    names = testsets.list_testsets()
    new_label = "➕ New test set"
    options = names + [new_label]
    wanted = st.session_state.get("testset")
    choice = st.selectbox("Test set", options, index=options.index(wanted) if wanted in options else 0)
    st.session_state["testset"] = choice

    if choice == new_label:
        new_name = st.text_input("Name", placeholder="contracts-v1")
        if st.button("Create", type="primary", disabled=not new_name.strip()):
            try:
                path = testsets.path_for(new_name)
                if path.exists():
                    st.error(f"{path.name} already exists.")
                else:
                    testsets.save(path.name, [])
                    st.session_state["testset"] = path.name
                    st.rerun()
            except testsets.TestsetError as exc:
                st.error(str(exc))
        format_help()
        return

    try:
        cases = testsets.load(choice)
    except testsets.TestsetError as exc:
        st.error(f"{exc} Fix the file in a text editor, or replace it by importing a valid file below.")
        cases = []
    version_key = f"version-{choice}"
    version = st.session_state.setdefault(version_key, 0)

    st.caption(f"{len(cases)} questions · {sum(bool(c.reference) for c in cases)} with a reference answer. Add rows at the bottom of the table.")
    edited = st.data_editor(
        cases_frame(cases),
        num_rows="dynamic",
        hide_index=True,
        key=f"editor-{choice}-{version}",
        column_config={
            "id": st.column_config.TextColumn("id", help="Stable id; filled in if empty", width="small"),
            "question": st.column_config.TextColumn("question", required=True, max_chars=4000, width="large"),
            "reference": st.column_config.TextColumn("reference", help="Correct answer, from the documents", width="large"),
            "expect": st.column_config.SelectboxColumn(
                "expect", options=["answer", "refusal"], help="Should the app answer or refuse? Empty: not set (a reference implies 'answer')."
            ),
            "expected_sources": st.column_config.TextColumn("expected_sources", help="File names, separated by ';'"),
            "tags": st.column_config.TextColumn("tags", help="Labels, separated by ';'"),
            "notes": st.column_config.TextColumn("notes"),
        },
    )
    left, middle, _ = st.columns([1, 1, 3])
    if left.button("Save", type="primary", icon=":material/save:"):
        try:
            saved = testsets.from_rows(editor_rows(edited))
            testsets.save(choice, saved)
            st.session_state[version_key] = version + 1
            st.toast(f"Saved {len(saved)} questions to {choice}")
            st.rerun()
        except testsets.TestsetError as exc:
            st.error(str(exc))
    middle.download_button("Download", testsets.to_jsonl(cases), file_name=choice, mime="application/jsonl", icon=":material/download:")

    with st.expander("Import questions from a file"):
        upload = st.file_uploader("JSONL, JSON array or CSV", type=["jsonl", "json", "csv"], key=f"upload-{choice}-{version}")
        if upload is not None:
            try:
                imported = testsets.parse(upload.name, upload.getvalue())
            except testsets.TestsetError as exc:
                st.error(str(exc))
            else:
                mode = st.radio(f"{len(imported)} questions read. Add them how?", ["Append", "Replace"], horizontal=True)
                if st.button("Import", type="primary"):
                    if mode == "Append":
                        taken = {c.id for c in cases}
                        for case in imported:
                            if case.id in taken:
                                case.id = ""  # gets the next free id
                        combined = cases + imported
                    else:
                        combined = imported
                    try:
                        testsets.save(choice, testsets.from_rows([c.to_json() for c in combined]))
                        st.session_state[version_key] = version + 1
                        st.rerun()
                    except testsets.TestsetError as exc:
                        st.error(str(exc))

    with st.expander("Add questions from the app's chat history"):
        st.caption("Questions you have asked in the app. Write the reference answers yourself afterwards; don't copy the app's answers.")
        convs, error = conversation_list()
        if error:
            st.warning(error)
        elif not convs:
            st.caption("No conversations yet.")
        else:
            titles = {c["id"]: c["title"] for c in convs}
            picked = st.multiselect("Conversations", list(titles), format_func=titles.get, key=f"chat-{choice}")
            if picked:
                found, error = conversation_questions(tuple(picked))
                if error:
                    st.warning(error)
                existing = {c.question.strip().casefold() for c in cases}
                fresh = [f for f in found if f["question"].strip().casefold() not in existing]
                if not fresh:
                    st.caption("All questions from these conversations are already in the test set.")
                else:
                    table = pd.DataFrame([{"add": True, **f} for f in fresh])
                    picks = st.data_editor(
                        table,
                        hide_index=True,
                        disabled=["question", "app answer", "conversation"],
                        key=f"chat-picks-{choice}-{version}",
                        column_config={"app answer": st.column_config.TextColumn(width="large")},
                    )
                    selected = [row["question"] for row in picks.to_dict("records") if row["add"]]
                    if st.button(f"Add {len(selected)} question(s)", disabled=not selected):
                        added = [testsets.EvalCase(question=q, tags=["from chat"]) for q in dict.fromkeys(selected)]
                        try:
                            testsets.save(choice, testsets.from_rows([c.to_json() for c in cases + added]))
                            st.session_state[version_key] = version + 1
                            st.rerun()
                        except testsets.TestsetError as exc:
                            st.error(str(exc))
    format_help()


# ---- navigation ----------------------------------------------------------------------------

sidebar()
page = st.navigation(
    [
        st.Page(page_results, title="Results", icon=":material/insights:", default=True),
        st.Page(page_compare, title="Compare runs", icon=":material/compare_arrows:", url_path="compare"),
        st.Page(page_new, title="New evaluation", icon=":material/play_circle:", url_path="new"),
        st.Page(page_testsets, title="Test sets", icon=":material/checklist:", url_path="testsets"),
    ]
)
page.run()
