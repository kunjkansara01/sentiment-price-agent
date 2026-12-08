"""One summary record per ticker (this is what ``summary.json`` and the report show)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from sentiment_agent.analysis.levels import crowd_level, technical_levels
from sentiment_agent.analysis.lexicon import direction_of
from sentiment_agent.config import AppConfig


def _clean(value: Any, digits: int = 4) -> Any:
    """JSON-safe number: None instead of NaN, rounded floats."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else round(float(value), digits)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _weighted(frame: pd.DataFrame) -> float | None:
    if frame.empty:
        return None
    return float(np.average(frame["sentiment"], weights=frame["weight"]))


def _flatten(column: pd.Series) -> list[float]:
    return [float(v) for values in column for v in values]


def build_summary(
    config: AppConfig,
    bars: Mapping[str, pd.DataFrame],
    posts: pd.DataFrame,
    news: pd.DataFrame,
    predictions: pd.DataFrame,
    now: datetime,
) -> list[dict[str, Any]]:
    window_start = pd.Timestamp(now - timedelta(days=config.lookback_days))
    day_ago = pd.Timestamp(now - timedelta(hours=24))
    by_ticker = predictions.set_index("ticker").to_dict("index") if len(predictions) else {}
    records = []
    for name, exchange, asset in config.assets():
        p = posts[posts["ticker"] == asset.ticker]
        n = news[news["ticker"] == asset.ticker]
        ticker_bars = bars.get(asset.ticker)
        has_bars = ticker_bars is not None and not ticker_bars.empty
        price = float(ticker_bars["close"].iloc[-1]) if has_bars else None

        score = _weighted(p)
        news_score = float(n["sentiment"].mean()) if len(n) else None
        support = resistance = None
        if has_bars:
            in_window = ticker_bars[ticker_bars["bar_end"] >= window_start]
            support, resistance = technical_levels(in_window if len(in_window) else ticker_bars)
        crowd_support = crowd_level(_flatten(p["support"]), price or 0.0)
        crowd_resistance = crowd_level(_flatten(p["resistance"]), price or 0.0)

        daily_average = len(p) / config.lookback_days
        last_day = int((p["ts"] >= day_ago).sum()) if len(p) else 0
        top_post = None
        if len(p):
            top = p.loc[p["weight"].idxmax()]
            top_post = {
                "source": top["source"],
                "text": str(top["text"])[:200],
                "url": top["url"],
                "weight": _clean(top["weight"], 2),
                "sentiment": _clean(top["sentiment"], 2),
            }
        prediction = by_ticker.get(asset.ticker)
        record = {
            "ticker": asset.ticker,
            "name": asset.name,
            "exchange": name,
            "current_price": price,
            "last_bar_end": ticker_bars["bar_end"].iloc[-1].isoformat() if has_bars else None,
            "mentions": int(len(p)),
            "mentions_by_source": {
                s.kind: int((p["source"] == s.kind).sum()) for s in exchange.sources
            },
            "sentiment_score": score,
            "direction": direction_of(score) if score is not None else "neutral",
            "bullish_share": float((p["direction"] == "bullish").mean()) if len(p) else None,
            "bearish_share": float((p["direction"] == "bearish").mean()) if len(p) else None,
            "long_positions": int((p["position"] == "long").sum()),
            "short_positions": int((p["position"] == "short").sum()),
            "support": support,
            "resistance": resistance,
            "crowd_support": crowd_support[0],
            "crowd_support_mentions": crowd_support[1],
            "crowd_resistance": crowd_resistance[0],
            "crowd_resistance_mentions": crowd_resistance[1],
            "predicted_price": prediction["pred_price"] if prediction else None,
            "predicted_change_pct": (
                (math.exp(prediction["pred_return"]) - 1) * 100 if prediction else None
            ),
            "prediction_model": prediction["model"] if prediction else None,
            # creative extras
            "hype": last_day / daily_average if daily_average else None,
            "verified_holder_sentiment": _weighted(p[p["verified_holder"].astype(bool)]),
            "news_count": int(len(n)),
            "news_sentiment": news_score,
            "crowd_news_gap": (
                score - news_score if score is not None and news_score is not None else None
            ),
            "top_post": top_post,
        }
        records.append({k: _clean(v) for k, v in record.items()})
    return records
