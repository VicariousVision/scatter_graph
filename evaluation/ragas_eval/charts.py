"""Tables (pandas) and charts (Altair) for the dashboard. No Streamlit calls here."""

from __future__ import annotations

import math
from typing import Any, Optional

import altair as alt
import pandas as pd

from .metrics import METRICS

# A questions x metrics table passes Altair's default 5,000-row limit at a few hundred questions.
alt.data_transformers.disable_max_rows()

SCORE = alt.Scale(domain=[0, 1])
SCORE_COLORS = alt.Scale(domain=[0, 0.5, 1], range=["#d73027", "#fee08b", "#1a9850"])
OUTCOMES = ["answered", "refused", "app error"]
EXPECTED = ["answer", "refusal", "not set"]


def outcome(sample: dict[str, Any]) -> str:
    if sample.get("app_error"):
        return "app error"
    return "refused" if sample.get("no_answer") else "answered"


def expected(sample: dict[str, Any]) -> str:
    value = sample.get("expect_no_answer")
    return "not set" if value is None else ("refusal" if value else "answer")


def sample_label(n: int, question: str, width: int = 70) -> str:
    text = " ".join(question.split())
    return f"{n}. {text[:width]}{'…' if len(text) > width else ''}"


def metric_order(keys: list[str]) -> list[str]:
    return [METRICS[k].label for k in keys]


# ---- tables ------------------------------------------------------------------------------


def samples_frame(samples: list[dict[str, Any]], keys: list[str]) -> pd.DataFrame:
    """One row per answer, one column per metric (NaN when not scored)."""
    rows = []
    for n, s in enumerate(samples, start=1):
        row: dict[str, Any] = {
            "n": n,
            "sample_id": s["sample_id"],
            "label": sample_label(n, s.get("question") or ""),
            "question": s.get("question") or "",
            "answer": s.get("answer") or "",
            "outcome": outcome(s),
            "expected": expected(s),
            "tags": ", ".join(s.get("tags") or []),
            "latency_s": s.get("latency_s"),
            "problems": len(s.get("errors") or {}),
        }
        scores = s.get("scores") or {}
        for key in keys:
            row[key] = scores.get(key)
        rows.append(row)
    frame = pd.DataFrame(rows)
    for key in keys + ["latency_s"]:
        if key in frame:
            frame[key] = pd.to_numeric(frame[key], errors="coerce")
    return frame


def cells_frame(samples: list[dict[str, Any]], keys: list[str]) -> pd.DataFrame:
    """One row per answer and metric, with its state: scored, skipped, error or pending."""
    rows = []
    for n, s in enumerate(samples, start=1):
        label = sample_label(n, s.get("question") or "")
        scores, skipped, errors = s.get("scores") or {}, s.get("skipped") or {}, s.get("errors") or {}
        for key in keys:
            spec = METRICS[key]
            if key in scores:
                state, note = "scored", ""
            elif key in errors:
                state, note = "error", errors[key]
            elif key in skipped:
                state, note = "skipped", skipped[key]
            else:
                state, note = "pending", "Not scored yet."
            rows.append(
                {
                    "n": n,
                    "label": label,
                    "question": s.get("question") or "",
                    "key": key,
                    "metric": spec.label,
                    "group": spec.group,
                    "state": state,
                    "score": scores.get(key),
                    "note": note,
                    "outcome": outcome(s),
                    "tags": list(s.get("tags") or []),
                }
            )
    columns = ["n", "label", "question", "key", "metric", "group", "state", "score", "note", "outcome", "tags"]
    frame = pd.DataFrame(rows, columns=columns)
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce")
    return frame


def metric_means(scored: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mean, count and a normal-approximation 95% interval per metric."""
    rows = []
    for key in keys:
        values = scored.loc[scored["key"] == key, "score"].dropna()
        if values.empty:
            continue
        n, mean = len(values), float(values.mean())
        half = 1.96 * float(values.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
        spec = METRICS[key]
        rows.append(
            {
                "key": key,
                "metric": spec.label,
                "group": spec.group,
                "mean": mean,
                "low": max(0.0, mean - half),
                "high": min(1.0, mean + half),
                "count": n,
            }
        )
    return pd.DataFrame(rows, columns=["key", "metric", "group", "mean", "low", "high", "count"])


def runs_long(selected: list[dict[str, Any]], label: Any) -> pd.DataFrame:
    """Metric means per run, from each run's stored summary."""
    rows = []
    for run in selected:
        for key, stats in ((run.get("summary") or {}).get("metrics") or {}).items():
            if key in METRICS and stats.get("mean") is not None:
                rows.append(
                    {
                        "run": label(run),
                        "created": run.get("created_at"),
                        "key": key,
                        "metric": METRICS[key].label,
                        "mean": stats["mean"],
                        "count": stats.get("count", 0),
                    }
                )
    frame = pd.DataFrame(rows, columns=["run", "created", "key", "metric", "mean", "count"])
    frame["created"] = pd.to_datetime(frame["created"], utc=True, errors="coerce").dt.tz_localize(None)
    return frame


def question_deltas(older: list[dict[str, Any]], newer: list[dict[str, Any]], keys: list[str]) -> pd.DataFrame:
    """Per-question score change between two runs of the same test set (newer minus older)."""
    before = {s["sample_id"]: s for s in older}
    rows = []
    for s in newer:
        old = before.get(s["sample_id"])
        if old is None:
            continue
        row: dict[str, Any] = {"id": s["sample_id"], "question": s.get("question") or ""}
        for key in keys:
            a, b = (old.get("scores") or {}).get(key), (s.get("scores") or {}).get(key)
            row[METRICS[key].label] = None if a is None or b is None else round(b - a, 4)
        rows.append(row)
    return pd.DataFrame(rows)


# ---- charts ------------------------------------------------------------------------------


def means_chart(means: pd.DataFrame) -> alt.LayerChart:
    order = list(means["metric"])
    base = alt.Chart(means).encode(y=alt.Y("metric:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    bars = base.mark_bar(opacity=0.85, cornerRadiusEnd=3).encode(
        x=alt.X("mean:Q", scale=SCORE, title="Mean score"),
        color=alt.Color("group:N", title=None, legend=alt.Legend(orient="bottom")),
        tooltip=[
            alt.Tooltip("metric:N", title="Metric"),
            alt.Tooltip("mean:Q", format=".3f", title="Mean"),
            alt.Tooltip("low:Q", format=".3f", title="95% low"),
            alt.Tooltip("high:Q", format=".3f", title="95% high"),
            alt.Tooltip("count:Q", title="Answers scored"),
        ],
    )
    interval = base.mark_rule(strokeWidth=2, color="#333").encode(
        x=alt.X("low:Q", scale=SCORE, title="Mean score"), x2="high:Q"
    )
    labels = base.mark_text(align="left", dx=6, dy=-9, fontSize=11).encode(
        x=alt.X("mean:Q", scale=SCORE, title="Mean score"), text=alt.Text("mean:Q", format=".2f")
    )
    return (bars + interval + labels).properties(height=max(140, 38 * len(order)))


def heatmap(cells: pd.DataFrame, keys: list[str]) -> alt.LayerChart:
    """Every answer x metric. Grey cells were skipped (hover for the reason); orange failed."""
    order = metric_order(keys)
    cells = cells.drop(columns=["tags"])  # lists aren't needed in the chart data
    rows = list(dict.fromkeys(cells.sort_values("n")["label"]))
    x = alt.X("metric:N", sort=order, title=None, axis=alt.Axis(orient="top", labelAngle=-35, labelLimit=200))
    y = alt.Y("label:N", sort=rows, title=None, axis=alt.Axis(labelLimit=340))
    tooltip = [
        alt.Tooltip("question:N", title="Question"),
        alt.Tooltip("metric:N", title="Metric"),
        alt.Tooltip("score:Q", format=".3f", title="Score"),
        alt.Tooltip("state:N", title="State"),
        alt.Tooltip("note:N", title="Note"),
    ]
    unscored = (
        alt.Chart(cells[cells["state"] != "scored"])
        .mark_rect(stroke="white", strokeWidth=1)
        .encode(
            x=x,
            y=y,
            color=alt.Color(
                "state:N",
                scale=alt.Scale(domain=["skipped", "error", "pending"], range=["#e6e6e6", "#f4a582", "#c6dbef"]),
                title="Not scored",
            ),
            tooltip=tooltip,
        )
    )
    scored = cells[cells["state"] == "scored"]
    filled = (
        alt.Chart(scored)
        .mark_rect(stroke="white", strokeWidth=1)
        .encode(x=x, y=y, color=alt.Color("score:Q", scale=SCORE_COLORS, title="Score"), tooltip=tooltip)
    )
    text = alt.Chart(scored).mark_text(fontSize=10).encode(x=x, y=y, text=alt.Text("score:Q", format=".2f"), tooltip=tooltip)
    return (unscored + filled + text).resolve_scale(color="independent").properties(height=max(160, 24 * len(rows)))


def distributions(scored: pd.DataFrame, keys: list[str]) -> alt.LayerChart:
    order = [m for m in metric_order(keys) if m in set(scored["metric"])]
    scored = scored.drop(columns=["tags"])
    y = alt.Y("metric:N", sort=order, title=None, axis=alt.Axis(labelLimit=260))
    box = (
        alt.Chart(scored)
        .mark_boxplot(extent="min-max", size=20, opacity=0.45)
        .encode(x=alt.X("score:Q", scale=SCORE, title="Score"), y=y, color=alt.Color("group:N", title=None, legend=alt.Legend(orient="bottom")))
    )
    ticks = (
        alt.Chart(scored)
        .mark_tick(color="#222", opacity=0.55, thickness=1.5, size=16)
        .encode(
            x=alt.X("score:Q", scale=SCORE, title="Score"),
            y=y,
            tooltip=[alt.Tooltip("label:N", title="Question"), alt.Tooltip("score:Q", format=".3f", title="Score")],
        )
    )
    return (box + ticks).properties(height=max(140, 40 * len(order)))


def histogram(scored: pd.DataFrame, metric: str) -> alt.Chart:
    return (
        alt.Chart(scored.loc[scored["metric"] == metric, ["metric", "score"]])
        .mark_bar(opacity=0.85)
        .encode(
            x=alt.X("score:Q", bin=alt.Bin(extent=[0, 1], step=0.1), title=metric),
            y=alt.Y("count():Q", title="Answers"),
            tooltip=[alt.Tooltip("count():Q", title="Answers")],
        )
        .properties(height=260)
    )


def scatter(frame: pd.DataFrame, x_key: str, y_key: str, color: str) -> alt.Chart:
    columns = list(dict.fromkeys(["label", "outcome", "tags", "expected", x_key, y_key]))
    data = frame.dropna(subset=[x_key, y_key])[columns]
    return (
        alt.Chart(data)
        .mark_circle(size=110, opacity=0.8)
        .encode(
            x=alt.X(f"{x_key}:Q", scale=SCORE, title=METRICS[x_key].label),
            y=alt.Y(f"{y_key}:Q", scale=SCORE, title=METRICS[y_key].label),
            color=alt.Color(f"{color}:N", title=color.capitalize()),
            tooltip=[
                alt.Tooltip("label:N", title="Question"),
                alt.Tooltip(f"{x_key}:Q", format=".3f", title=METRICS[x_key].label),
                alt.Tooltip(f"{y_key}:Q", format=".3f", title=METRICS[y_key].label),
                alt.Tooltip("outcome:N", title="Outcome"),
            ],
        )
        .properties(height=360)
    )


def refusal_chart(frame: pd.DataFrame) -> alt.LayerChart:
    """What the test cases expected against what the app did."""
    counts = frame.groupby(["expected", "outcome"]).size().reset_index(name="answers")
    base = alt.Chart(counts).encode(
        x=alt.X("outcome:N", sort=OUTCOMES, title="What the app did", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("expected:N", sort=EXPECTED, title="What the test case expected"),
    )
    rect = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("answers:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=[alt.Tooltip("expected:N"), alt.Tooltip("outcome:N"), alt.Tooltip("answers:Q")],
    )
    text = base.mark_text(fontSize=18, fontWeight="bold").encode(text="answers:Q")
    return (rect + text).properties(height=220)


def tag_heatmap(scored: pd.DataFrame, keys: list[str]) -> Optional[alt.LayerChart]:
    tagged = scored.explode("tags").dropna(subset=["tags"])
    tagged = tagged[tagged["tags"].astype(str).str.len() > 0]
    if tagged.empty:
        return None
    means = tagged.groupby(["tags", "metric"], as_index=False).agg(mean=("score", "mean"), answers=("score", "size"))
    base = alt.Chart(means).encode(
        x=alt.X("metric:N", sort=metric_order(keys), title=None, axis=alt.Axis(orient="top", labelAngle=-35, labelLimit=200)),
        y=alt.Y("tags:N", title="Tag"),
    )
    rect = base.mark_rect(stroke="white").encode(
        color=alt.Color("mean:Q", scale=SCORE_COLORS, title="Mean"),
        tooltip=[alt.Tooltip("tags:N", title="Tag"), alt.Tooltip("metric:N"), alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("answers:Q")],
    )
    text = base.mark_text(fontSize=11).encode(text=alt.Text("mean:Q", format=".2f"))
    return (rect + text).properties(height=max(120, 30 * means["tags"].nunique()))


def latency_chart(frame: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(frame.dropna(subset=["latency_s"])[["latency_s", "outcome"]])
        .mark_bar(opacity=0.85)
        .encode(
            x=alt.X("latency_s:Q", bin=alt.Bin(maxbins=20), title="Seconds to answer"),
            y=alt.Y("count():Q", title="Questions"),
            color=alt.Color("outcome:N", sort=OUTCOMES, title="Outcome"),
            tooltip=[alt.Tooltip("count():Q", title="Questions"), alt.Tooltip("outcome:N")],
        )
        .properties(height=240)
    )


def compare_bars(long: pd.DataFrame, run_order: list[str]) -> alt.Chart:
    order = [METRICS[k].label for k in METRICS if METRICS[k].label in set(long["metric"])]
    return (
        alt.Chart(long)
        .mark_bar()
        .encode(
            x=alt.X("metric:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30, labelLimit=180)),
            xOffset=alt.XOffset("run:N", sort=run_order),
            y=alt.Y("mean:Q", scale=SCORE, title="Mean score"),
            color=alt.Color("run:N", sort=run_order, title="Run", legend=alt.Legend(orient="bottom", columns=1, labelLimit=500)),
            tooltip=[alt.Tooltip("run:N"), alt.Tooltip("metric:N"), alt.Tooltip("mean:Q", format=".3f"), alt.Tooltip("count:Q", title="Answers")],
        )
        .properties(height=340)
    )


def trend(long: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(long)
        .mark_line(point=True)
        .encode(
            x=alt.X("created:T", title="Run started"),
            y=alt.Y("mean:Q", scale=SCORE, title="Mean score"),
            color=alt.Color("metric:N", title="Metric"),
            tooltip=[alt.Tooltip("run:N"), alt.Tooltip("metric:N"), alt.Tooltip("mean:Q", format=".3f")],
        )
        .properties(height=320)
    )
