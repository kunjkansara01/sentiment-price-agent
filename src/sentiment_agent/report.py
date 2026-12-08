"""A single self-contained HTML report (plotly.js is loaded from the CDN)."""

from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version
from plotly.subplots import make_subplots

from sentiment_agent.analysis.model import NAIVE, Validation, summarize_checks
from sentiment_agent.config import AppConfig

COLORS = {"bullish": "#257de0", "bearish": "#f47230", "neutral": "#9c9c9c"}
SOURCE_COLORS = {"lihkg": "#00b894", "naver": "#6a4ce2", "telegram": "#f2a600"}
SOURCE_LABELS = {"lihkg": "LIHKG", "naver": "Naver boards", "telegram": "Telegram"}
ARROWS = {"bullish": "▲", "bearish": "▼", "neutral": "■"}
INK, GRID, FONT = "#22262b", "#e8eaed", "system-ui, -apple-system, 'Segoe UI', sans-serif"
DASH = "–"

CSS = """
:root { --ink:#22262b; --muted:#667085; --line:#e4e7ec; --bg:#f6f7f9; --card:#fff; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 FONT_STACK; }
main { max-width:1240px; margin:0 auto; padding:24px 16px 56px; }
h1 { font-size:26px; margin:0 0 4px; } h2 { font-size:20px; margin:36px 0 12px; }
h3 { font-size:16px; margin:0 0 2px; }
.meta, .muted { color:var(--muted); font-size:13px; }
.banner { background:#fff4e5; border:1px solid #f2a600; border-radius:8px; padding:10px 14px;
  margin:14px 0; font-weight:600; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px;
  margin-bottom:16px; min-width:0; }
.grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 520px), 1fr));
  gap:16px; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:13.5px; }
th, td { padding:7px 10px; border-bottom:1px solid var(--line); text-align:right;
  white-space:nowrap; }
th { color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase;
  letter-spacing:.03em; }
th.l, td.l { text-align:left; }
.chip { display:inline-block; padding:1px 8px; border-radius:999px; color:#fff; font-size:12px;
  font-weight:600; }
.extras { margin:6px 0 0; padding:0; list-style:none; font-size:13px; color:var(--muted); }
.extras b { color:var(--ink); font-weight:600; }
.quote { white-space:normal; overflow-wrap:anywhere; }
ul.notes { margin:8px 0 0; padding-left:20px; } ul.notes li { margin-bottom:4px; }
""".replace("FONT_STACK", FONT)


# --------------------------------------------------------------------------- formatting


def fmt_price(value: float | None) -> str:
    if value is None or pd.isna(value):
        return DASH
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:,.2f}"


def fmt_num(value: float | None, digits: int = 2, signed: bool = False, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return DASH
    return f"{value:{'+' if signed else ''}.{digits}f}{suffix}"


def fmt_share(value: float | None) -> str:
    return DASH if value is None else f"{value * 100:.0f}%"


def chip(direction: str) -> str:
    return (
        f'<span class="chip" style="background:{COLORS[direction]}">'
        f"{ARROWS[direction]} {direction}</span>"
    )


def _direction_of_change(pct: float | None) -> str:
    if not pct:
        return "neutral"
    return "bullish" if pct > 0 else "bearish"


def _table(headers: list[tuple[str, bool]], rows: list[list[str]]) -> str:
    """``headers`` are (label, left-aligned?) pairs; cells are already-escaped HTML."""
    left = [is_left for _, is_left in headers]
    head = "".join(f'<th class="{"l" if lf else ""}">{escape(h)}</th>' for h, lf in headers)
    body = "".join(
        "<tr>"
        + "".join(f'<td class="{"l" if left[i] else ""}">{c}</td>' for i, c in enumerate(row))
        + "</tr>"
        for row in rows
    )
    return (
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _figure_html(fig: go.Figure) -> str:
    config = {"displayModeBar": False, "responsive": True}
    return fig.to_html(full_html=False, include_plotlyjs=False, config=config)


def _style(fig: go.Figure, height: int, **layout: Any) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        font={"family": FONT, "size": 12, "color": INK},
        paper_bgcolor="white",
        plot_bgcolor="white",
        **layout,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#b8bcc4", automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#b8bcc4", automargin=True)
    return fig


# --------------------------------------------------------------------------- exchange charts


def ranked(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Most mentioned first, then strongest sentiment."""
    return sorted(
        records, key=lambda r: (-r["mentions"], -abs(r["sentiment_score"] or 0.0), r["ticker"])
    )


def ranking_table(records: list[dict[str, Any]]) -> str:
    headers = [
        ("#", False), ("Ticker", True), ("Name", True), ("Price", False), ("Mentions", False),
        ("Sentiment", False), ("Direction", True), ("Bull / bear", False),
        ("Long / short", False), ("Support / resistance", False),
        ("Crowd S / R", False), ("n+1 forecast", False), ("Hype", False),
    ]  # fmt: skip
    rows = []
    for rank, r in enumerate(ranked(records), start=1):
        change = r["predicted_change_pct"]
        forecast = (
            f"{fmt_price(r['predicted_price'])} ({fmt_num(change, 2, True, '%')})"
            if r["predicted_price"] is not None
            else DASH
        )
        rows.append(
            [
                str(rank),
                f"<b>{escape(r['ticker'])}</b>",
                escape(r["name"]),
                fmt_price(r["current_price"]),
                f"{r['mentions']:,}",
                fmt_num(r["sentiment_score"], 2, True),
                chip(r["direction"]),
                f"{fmt_share(r['bullish_share'])} / {fmt_share(r['bearish_share'])}",
                f"{r['long_positions']} / {r['short_positions']}",
                f"{fmt_price(r['support'])} / {fmt_price(r['resistance'])}",
                f"{fmt_price(r['crowd_support'])} / {fmt_price(r['crowd_resistance'])}",
                forecast,
                fmt_num(r["hype"], 1, suffix="×"),
            ]
        )
    return _table(headers, rows)


def sentiment_chart(records: list[dict[str, Any]]) -> go.Figure:
    order = ranked(records)[::-1]  # plotly draws the first bar at the bottom
    scores = [r["sentiment_score"] or 0.0 for r in order]
    limit = max(0.3, max((abs(s) for s in scores), default=0.0) * 1.7)
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=[f"{r['ticker']} {r['name']}" for r in order],
            orientation="h",
            marker_color=[COLORS[r["direction"]] for r in order],
            text=[f"{s:+.2f} {r['direction']}" for s, r in zip(scores, order, strict=True)],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>sentiment %{x:+.3f}<extra></extra>",
        )
    )
    return _style(
        fig, 60 + 44 * len(order), showlegend=False,
        yaxis={"ticksuffix": "  "},
        xaxis={"range": [-limit, limit], "title": "sentiment score (−1 to +1)"},
    )  # fmt: skip


def mentions_chart(records: list[dict[str, Any]]) -> go.Figure:
    order = ranked(records)[::-1]
    fig = go.Figure()
    for source in dict.fromkeys(s for r in order for s in r["mentions_by_source"]):
        counts = [r["mentions_by_source"].get(source, 0) for r in order]
        fig.add_bar(
            x=counts,
            y=[f"{r['ticker']} {r['name']}" for r in order],
            orientation="h",
            name=SOURCE_LABELS.get(source, source),
            marker_color=SOURCE_COLORS.get(source, COLORS["neutral"]),
            text=[str(c) if c else "" for c in counts],
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate="%{y}<br>" + SOURCE_LABELS.get(source, source) + ": %{x}<extra></extra>",
        )
    return _style(
        fig, 90 + 44 * len(order), barmode="stack",
        legend={"orientation": "h", "y": 1.0, "yanchor": "bottom", "x": 0, "traceorder": "normal"},
        xaxis={"title": "posts in the window"}, yaxis={"ticksuffix": "  "},
    )  # fmt: skip


# --------------------------------------------------------------------------- ticker chart


def ticker_chart(record: dict[str, Any], rows: pd.DataFrame, tz: str) -> go.Figure:
    """Price with levels and the n+1 marker; sentiment per bar underneath (shared x)."""
    local = rows["bar_end"].dt.tz_convert(tz)
    labels = local.dt.strftime("%m-%d %H:%M").tolist()
    axis = [*labels, "n+1"]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.05
    )
    fig.add_scatter(
        x=labels, y=rows["close"], mode="lines", name="Close", line={"color": INK, "width": 2},
        hovertemplate="%{x}<br>close %{y:,.2f}<extra></extra>", row=1, col=1,
    )  # fmt: skip

    level_styles = [
        ("support", "Support", "technical", SOURCE_COLORS["lihkg"], "dash"),
        ("resistance", "Resistance", "technical", SOURCE_COLORS["naver"], "dash"),
        ("crowd_support", "Support", "crowd", SOURCE_COLORS["lihkg"], "dot"),
        ("crowd_resistance", "Resistance", "crowd", SOURCE_COLORS["naver"], "dot"),
    ]
    for key, label, origin, color, dash in level_styles:
        level = record.get(key)
        if level is None:
            continue
        fig.add_scatter(
            x=[axis[0], axis[-1]], y=[level, level], mode="lines",
            name=f"{label} {fmt_price(level)} ({origin})",
            line={"color": color, "width": 1.5, "dash": dash}, hoverinfo="name", row=1, col=1,
        )  # fmt: skip

    if record.get("predicted_price") is not None and labels:
        change = record["predicted_change_pct"]
        color = COLORS[_direction_of_change(change)]
        fig.add_scatter(
            x=[labels[-1], "n+1"], y=[rows["close"].iloc[-1], record["predicted_price"]],
            mode="lines", line={"color": color, "width": 1.5, "dash": "dot"},
            showlegend=False, hoverinfo="skip", row=1, col=1,
        )  # fmt: skip
        fig.add_scatter(
            x=["n+1"], y=[record["predicted_price"]], mode="markers",
            name=f"n+1 forecast {fmt_price(record['predicted_price'])} "
                 f"({fmt_num(change, 2, True, '%')})",
            marker={"color": color, "size": 12, "symbol": "diamond",
                    "line": {"color": "white", "width": 1}},
            hovertemplate="n+1 forecast %{y:,.2f}<extra></extra>", row=1, col=1,
        )  # fmt: skip

    sentiment = rows["sent_w"].to_numpy(float)
    tones = ["bullish" if s > 0 else "bearish" if s < 0 else "neutral" for s in sentiment]
    fig.add_bar(
        x=labels, y=sentiment, marker_color=[COLORS[t] for t in tones],
        customdata=list(zip(tones, rows["mentions"].astype(int), strict=True)), showlegend=False,
        hovertemplate="%{x}<br>sentiment %{y:+.2f} (%{customdata[0]})"
                      "<br>%{customdata[1]} posts<extra></extra>",
        row=2, col=1,
    )  # fmt: skip

    step = max(1, -(-len(labels) // 5))  # at most 5 ticks, on two lines: fits a phone screen
    ticks = labels[::step]
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=axis)
    fig.update_xaxes(
        tickmode="array",
        tickvals=ticks,
        ticktext=[str(t).replace(" ", "<br>") for t in ticks],
        tickangle=0,
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="price", row=1, col=1)
    fig.update_yaxes(title_text="sentiment", range=[-1.05, 1.05], row=2, col=1)
    return _style(
        fig, 430, bargap=0.15,
        legend={"orientation": "h", "y": -0.12, "yanchor": "top", "x": 0, "font": {"size": 11}},
    )  # fmt: skip


def ticker_card(record: dict[str, Any], panel: pd.DataFrame, tz: str) -> str:
    rows = panel[(panel["ticker"] == record["ticker"]) & panel["in_window"].astype(bool)]
    extras = [
        f"<li><b>Hype</b> {fmt_num(record['hype'], 1, suffix='×')} "
        "(last-24h mentions vs the window's daily average)</li>",
        f"<li><b>News</b> {record['news_count']} items, sentiment "
        f"{fmt_num(record['news_sentiment'], 2, True)}; crowd minus news "
        f"{fmt_num(record['crowd_news_gap'], 2, True)}</li>",
    ]
    if record["verified_holder_sentiment"] is not None:
        extras.append(
            "<li><b>Verified holders</b> sentiment "
            f"{fmt_num(record['verified_holder_sentiment'], 2, True)} "
            f"vs all posters {fmt_num(record['sentiment_score'], 2, True)}</li>"
        )
    top = record.get("top_post")
    if top:
        source = SOURCE_LABELS.get(top["source"], top["source"])
        extras.append(
            f'<li class="quote"><b>Highest-weight post</b> ({escape(source)}, weight '
            f"{top['weight']}): “{escape(top['text'])}”</li>"
        )
    chart = (
        _figure_html(ticker_chart(record, rows, tz))
        if len(rows)
        else '<p class="muted">No price bars inside the window.</p>'
    )
    return (
        f'<div class="card"><h3>{escape(record["ticker"])} · {escape(record["name"])} '
        f"{chip(record['direction'])}</h3>"
        f'<div class="muted">Last close {fmt_price(record["current_price"])} · '
        f"{record['mentions']:,} posts · bar times in {escape(tz)}</div>"
        f'{chart}<ul class="extras">{"".join(extras)}</ul></div>'
    )


# --------------------------------------------------------------------------- model sections


def validation_section(validation: Validation) -> str:
    rows = []
    for s in validation.scores:
        accuracy = DASH if s.directional_accuracy is None else f"{s.directional_accuracy:.1%}"
        used = "used for forecast" if s.name == validation.selected else ""
        if s.name != NAIVE and not s.credited:
            used = "not credited"
        rows.append(
            [
                f"<b>{escape(s.name)}</b>", fmt_num(s.mae_pct, 4), fmt_num(s.rmse_pct, 4), accuracy,
                DASH if s.name == NAIVE else fmt_num(s.skill_pct, 1, True, "%"),
                fmt_num(s.t_stat, 2, True), used,
            ]
        )  # fmt: skip
    table = (
        _table(
            [
                ("Model", True),
                ("MAE %", False),
                ("RMSE %", False),
                ("Directional accuracy", False),
                ("Skill vs naive", False),
                ("t-stat", False),
                ("Status", True),
            ],
            rows,
        )  # fmt: skip
        if rows
        else ""
    )
    notes = "".join(f"<li>{escape(n)}</li>" for n in validation.notes)
    folds = "".join(
        f"<li>Fold {i}: train {f['train_rows']} bars up to {escape(f['train_end'][:16])}Z, "
        f"test {f['test_rows']} bars {escape(f['test_start'][:16])}Z to "
        f"{escape(f['test_end'][:16])}Z</li>"
        for i, f in enumerate(validation.folds, start=1)
    )
    return (
        f'<div class="card">{table}<ul class="notes">{notes}</ul>'
        + (f'<details><summary class="muted">Fold boundaries</summary><ul class="notes muted">'
           f"{folds}</ul></details>" if folds else "")
        + "</div>"
    )  # fmt: skip


def checks_section(checks: pd.DataFrame, limit: int = 40) -> str:
    stats = summarize_checks(checks)
    if not stats["resolved"]:
        return (
            '<div class="card muted">No earlier prediction has resolved yet. Each run logs its '
            "n+1 forecasts; run again after the next bar closes (or run "
            "<code>sentiment-agent check</code>) to score them.</div>"
        )
    accuracy = stats["directional_accuracy"]
    lead = (
        f"{stats['resolved']} earlier forecasts resolved: MAE {stats['mae_pct']:.3f}% against "
        f"{stats['naive_mae_pct']:.3f}% for the naive baseline"
        + (
            f"; direction right in {accuracy:.0%} of {stats['directional_calls']} "
            "directional calls."
            if accuracy is not None
            else "; no directional calls (naive forecasts predict no move)."
        )
    )
    recent = checks.sort_values("bar_end", ascending=False).head(limit)
    rows = []
    for r in recent.to_dict("records"):
        hit = r["direction_hit"]
        rows.append(
            [
                f"<b>{escape(r['ticker'])}</b>",
                f"{pd.Timestamp(r['bar_end']):%Y-%m-%d %H:%M}",
                escape(str(r["model"])),
                fmt_price(r["last_close"]), fmt_price(r["pred_price"]),
                fmt_price(r["actual_close"]),
                fmt_num(r["error_pct"], 3, True, "%"), fmt_num(r["naive_error_pct"], 3, True, "%"),
                DASH if hit is None or pd.isna(hit) else ("hit" if hit else "miss"),
            ]
        )  # fmt: skip
    table = _table(
        [("Ticker", True), ("Forecast made at (UTC)", True), ("Model", True),
         ("Last close", False), ("Predicted", False), ("Actual", False), ("Error", False),
         ("Naive error", False), ("Direction", True)],
        rows,
    )  # fmt: skip
    more = f" Showing the latest {limit}." if len(checks) > limit else ""
    return f'<div class="card"><p style="margin-top:0">{escape(lead)}{more}</p>{table}</div>'


# --------------------------------------------------------------------------- page


def render_report(
    *,
    config: AppConfig,
    now: datetime,
    demo: bool,
    summary: list[dict[str, Any]],
    panel: pd.DataFrame,
    validation: Validation,
    checks: pd.DataFrame,
    warnings: list[str],
) -> str:
    parts = [
        "<h1>Sentiment → next-bar price report</h1>",
        f'<div class="meta">As of {now:%Y-%m-%d %H:%M} UTC · {config.bar_interval} bars · '
        f"{config.lookback_days}-day social window · forecast model: "
        f"<b>{escape(validation.selected)}</b></div>",
    ]
    if demo:
        parts.append(
            '<div class="banner">⚠ SIMULATED DATA: demo mode. Prices, posts and news are '
            "synthetic and seeded; nothing on this page describes a real market.</div>"
        )
    for name, exchange in config.exchanges.items():
        records = [r for r in summary if r["exchange"] == name]
        sources = " + ".join(SOURCE_LABELS.get(s.kind, s.kind) for s in exchange.sources)
        parts += [
            f"<h2>{escape(name)} <span class='muted'>· {escape(sources)}</span></h2>",
            f'<div class="card">{ranking_table(records)}'
            '<div class="muted" style="margin-top:8px">Ranked by mentions, then by absolute '
            "sentiment. Support / resistance are price swing levels; crowd S / R are the levels "
            "posters mention most.</div></div>",
            '<div class="grid">'
            f'<div class="card"><h3>Sentiment score by ticker</h3>'
            f"{_figure_html(sentiment_chart(records))}</div>"
            f'<div class="card"><h3>Mentions by source</h3>'
            f"{_figure_html(mentions_chart(records))}</div></div>",
            '<div class="grid">'
            + "".join(ticker_card(r, panel, exchange.timezone) for r in ranked(records))
            + "</div>",
        ]
    parts += [
        "<h2>Model validation (out of sample)</h2>",
        validation_section(validation),
        "<h2>Prediction checks</h2>",
        checks_section(checks),
        "<h2>Run warnings</h2>",
        '<div class="card">'
        + (
            '<ul class="notes">' + "".join(f"<li>{escape(w)}</li>" for w in warnings) + "</ul>"
            if warnings
            else '<span class="muted">None.</span>'
        )
        + "</div>",
        '<p class="muted">Not investment advice. A 10-day window is a small sample; read the '
        "validation table before trusting any forecast.</p>",
    ]
    cdn = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Sentiment price report</title><style>{CSS}</style>"
        f'<script src="{cdn}" charset="utf-8"></script></head>'
        f"<body><main>{''.join(parts)}</main></body></html>"
    )
