"""The LangGraph workflow.

START -> fetch_prices, fetch_social, fetch_news   (parallel)
      -> analyze -> build_features -> [enough labelled rows?]
           yes -> model     (walk-forward + predict)
           no  -> baseline  (naive last-price forecast)
      -> check_predictions -> summarize -> report -> END

Every external dependency is injected through ``Deps``, so the demo and the
tests run the same graph with different sources. A failing source adds a
warning and the run continues.
"""

from __future__ import annotations

import json
import operator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from sentiment_agent.analysis.features import build_panel, news_frame, posts_frame
from sentiment_agent.analysis.model import (
    NAIVE,
    Validation,
    append_predictions,
    load_predictions,
    predict_next,
    score_predictions,
    summarize_checks,
    training_rows,
    validate,
)
from sentiment_agent.analysis.sentiment import Analyzer, TextItem
from sentiment_agent.analysis.summary import build_summary
from sentiment_agent.config import AppConfig
from sentiment_agent.ingest.news import NewsIngestor, NewsSearch
from sentiment_agent.ingest.prices import PriceSource, fetch_bars
from sentiment_agent.ingest.social import ActorRunner, SocialIngestor
from sentiment_agent.models import NewsItem, Post
from sentiment_agent.report import render_report


@dataclass
class Deps:
    config: AppConfig
    prices: PriceSource
    analyzer: Analyzer
    now: datetime
    out_dir: Path
    predictions_path: Path
    runner: ActorRunner | None = None
    news_search: NewsSearch | None = None
    demo: bool = False
    raw_dir: Path | None = None  # where raw actor and news rows are saved
    from_cache: bool = False  # read those rows back instead of scraping


class PipelineState(TypedDict, total=False):
    bars: dict[str, pd.DataFrame]
    posts: list[Post]
    news: list[NewsItem]
    post_table: pd.DataFrame
    news_table: pd.DataFrame
    panel: pd.DataFrame
    validation: Validation
    predictions: pd.DataFrame
    checks: pd.DataFrame
    summary: list[dict[str, Any]]
    report_path: str
    warnings: Annotated[list[str], operator.add]


def build_graph(deps: Deps):  # noqa: C901 - a flat list of small node functions
    config = deps.config

    def fetch_prices(state: PipelineState) -> PipelineState:
        bars, warnings = {}, []
        for _, exchange, asset in config.assets():
            try:
                frame = fetch_bars(
                    deps.prices, asset.ticker, exchange, config.bar_interval,
                    deps.now, config.lookback_days,
                )  # fmt: skip
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"prices/{asset.ticker}: failed ({type(exc).__name__}: {exc})")
                continue
            if frame.empty:
                warnings.append(f"prices/{asset.ticker}: no bars returned")
            bars[asset.ticker] = frame
        return {"bars": bars, "warnings": warnings}

    def fetch_social(state: PipelineState) -> PipelineState:
        if deps.runner is None and not deps.from_cache:
            return {"posts": [], "warnings": ["social: skipped, APIFY_TOKEN is not set"]}
        ingestor = SocialIngestor(deps.runner, config, deps.raw_dir, deps.from_cache)
        posts, warnings = ingestor.fetch(deps.now)
        return {"posts": posts, "warnings": warnings}

    def fetch_news(state: PipelineState) -> PipelineState:
        if deps.news_search is None and not deps.from_cache:
            return {"news": [], "warnings": ["news: skipped, EXA_API_KEY is not set"]}
        ingestor = NewsIngestor(deps.news_search, config, deps.raw_dir, deps.from_cache)
        news, warnings = ingestor.fetch(deps.now)
        return {"news": news, "warnings": warnings}

    def analyze(state: PipelineState) -> PipelineState:
        posts, news = state["posts"], state["news"]
        items = [TextItem(p.id, p.ticker, p.text) for p in posts]
        items += [TextItem(n.id, n.ticker, f"{n.title}\n{n.text}") for n in news]
        signals, warnings = deps.analyzer.analyze(items)
        return {
            "post_table": posts_frame(posts, signals, config),
            "news_table": news_frame(news, signals),
            "warnings": warnings,
        }

    def build_features(state: PipelineState) -> PipelineState:
        panel = build_panel(
            state["bars"], state["post_table"], state["news_table"], config, deps.now
        )
        return {"panel": panel}

    def enough_data(state: PipelineState) -> str:
        labelled = len(training_rows(state["panel"]))
        return "model" if labelled >= config.model.min_train_rows else "baseline"

    def model(state: PipelineState) -> PipelineState:
        validation = validate(state["panel"], config.model.n_folds)
        return {
            "validation": validation,
            "predictions": predict_next(state["panel"], validation.selected),
        }

    def baseline(state: PipelineState) -> PipelineState:
        labelled = len(training_rows(state["panel"]))
        note = (
            f"Only {labelled} labelled bars inside the {config.lookback_days}-day window "
            f"(minimum {config.model.min_train_rows}): no model was trained and the n+1 "
            "forecast is the naive last price."
        )
        return {
            "validation": Validation(n_rows=labelled, notes=[note]),
            "predictions": predict_next(state["panel"], NAIVE),
            "warnings": [f"model: {note}"],
        }

    def check_predictions(state: PipelineState) -> PipelineState:
        predictions = state["predictions"]
        if predictions.empty:
            log = load_predictions(deps.predictions_path)
        else:
            log = append_predictions(
                deps.predictions_path, predictions, deps.now, config.bar_interval
            )
        log = log[log["interval"] == config.bar_interval]
        return {"checks": score_predictions(log, state["bars"])}

    def summarize(state: PipelineState) -> PipelineState:
        summary = build_summary(
            config, state["bars"], state["post_table"], state["news_table"],
            state["predictions"], deps.now,
        )  # fmt: skip
        payload = {
            "as_of": deps.now.isoformat(),
            "demo": deps.demo,
            "bar_interval": config.bar_interval,
            "validation": state["validation"].to_dict(),
            "prediction_checks": summarize_checks(state["checks"]),
            "warnings": state.get("warnings", []),
            "tickers": summary,
        }
        deps.out_dir.mkdir(parents=True, exist_ok=True)
        (deps.out_dir / "summary.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {"summary": summary}

    def report(state: PipelineState) -> PipelineState:
        html = render_report(
            config=config,
            now=deps.now,
            demo=deps.demo,
            summary=state["summary"],
            panel=state["panel"],
            validation=state["validation"],
            checks=state["checks"],
            warnings=state.get("warnings", []),
        )
        path = deps.out_dir / "report.html"
        path.write_text(html, encoding="utf-8")
        return {"report_path": str(path)}

    graph = StateGraph(PipelineState)
    fetchers = {"fetch_prices": fetch_prices, "fetch_social": fetch_social,
                "fetch_news": fetch_news}  # fmt: skip
    for name, node in fetchers.items():
        graph.add_node(name, node)
        graph.add_edge(START, name)
    for name, node in [
        ("analyze", analyze), ("build_features", build_features), ("model", model),
        ("baseline", baseline), ("check_predictions", check_predictions),
        ("summarize", summarize), ("report", report),
    ]:  # fmt: skip
        graph.add_node(name, node)
    graph.add_edge(list(fetchers), "analyze")
    graph.add_edge("analyze", "build_features")
    graph.add_conditional_edges(
        "build_features", enough_data, {"model": "model", "baseline": "baseline"}
    )
    graph.add_edge("model", "check_predictions")
    graph.add_edge("baseline", "check_predictions")
    graph.add_edge("check_predictions", "summarize")
    graph.add_edge("summarize", "report")
    graph.add_edge("report", END)
    return graph.compile()


def run_pipeline(deps: Deps) -> PipelineState:
    return build_graph(deps).invoke({"warnings": []})
