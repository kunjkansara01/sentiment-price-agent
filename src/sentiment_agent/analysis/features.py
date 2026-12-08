"""Post-to-bar alignment, per-bar features and the n+1 target.

Leakage rules enforced here:
* a post or news item belongs to the first bar with ``bar_end >= ts``;
* the features of bar n only use posts, news and prices known at ``bar_end(n)``
  (every rolling statistic looks backwards);
* the target of bar n is ``log(close[n+1] / close[n])``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from sentiment_agent.config import AppConfig
from sentiment_agent.models import NewsItem, Post, Signal

FEATURES = [
    "sent_w", "sent_ema", "sent_disp", "bull_share", "log_mentions", "mention_z",
    "forum_sent", "chat_sent", "sent_x_mentions", "news_sent", "news_count",
    "ret_1", "ret_3", "volatility", "volume_z",
]  # fmt: skip
POST_COLUMNS = [
    "id", "ticker", "exchange", "source", "role", "ts", "text", "url", "sentiment",
    "direction", "position", "support", "resistance", "weight", "verified_holder",
]  # fmt: skip
NEWS_COLUMNS = ["id", "ticker", "ts", "title", "url", "sentiment"]
VERIFIED_HOLDER_BOOST = 1.25


def engagement_weight(post: Post) -> float:
    """1 + log1p(likes + reposts + replies + views/100) + 0.5*log1p(followers/1000)."""
    weight = 1.0 + math.log1p(post.likes + post.reposts + post.replies + post.views / 100)
    weight += 0.5 * math.log1p((post.followers or 0) / 1000)
    return weight * (VERIFIED_HOLDER_BOOST if post.verified_holder else 1.0)


def posts_frame(
    posts: list[Post], signals: Mapping[str, Signal], config: AppConfig
) -> pd.DataFrame:
    rows = []
    for post in posts:
        signal = signals[post.id]
        rows.append(
            {
                **post.model_dump(include={"id", "ticker", "exchange", "source", "ts", "text"}),
                "url": post.url,
                "role": config.exchanges[post.exchange].role_of(post.source),
                "sentiment": signal.sentiment,
                "direction": signal.direction,
                "position": signal.position,
                "support": signal.support,
                "resistance": signal.resistance,
                "weight": engagement_weight(post),
                "verified_holder": post.verified_holder,
            }
        )
    return pd.DataFrame(rows, columns=POST_COLUMNS)


def news_frame(news: list[NewsItem], signals: Mapping[str, Signal]) -> pd.DataFrame:
    rows = [
        {**item.model_dump(include={"id", "ticker", "ts", "title", "url"}),
         "sentiment": signals[item.id].sentiment}
        for item in news
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=NEWS_COLUMNS)


def _epoch(values: pd.Series) -> np.ndarray:
    """Seconds since the Unix epoch, independent of the datetime resolution."""
    stamps = pd.to_datetime(values, utc=True)
    return ((stamps - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)


def assign_bars(ts: pd.Series, bar_ends: pd.Series) -> np.ndarray:
    """Index of the first bar with ``bar_end >= ts``; ``len(bar_ends)`` if none yet."""
    return np.searchsorted(_epoch(bar_ends), _epoch(ts), side="left")


def _wmean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.average(values, weights=weights)) if len(values) else 0.0


def _zscore(series: pd.Series, window: int = 24, min_periods: int = 6) -> pd.Series:
    rolling = series.rolling(window, min_periods=min_periods)
    z = (series - rolling.mean()) / rolling.std()
    return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def ticker_features(
    bars: pd.DataFrame, posts: pd.DataFrame, news: pd.DataFrame, decay_hours: float
) -> pd.DataFrame:
    """One row per bar of a single ticker: features plus ``target``."""
    n = len(bars)
    out = bars[["bar_start", "bar_end", "close"]].reset_index(drop=True).copy()
    cols = {k: np.zeros(n) for k in ("sent_w", "sent_disp", "mentions", "forum_sent", "chat_sent")}
    cols["bull_share"] = np.full(n, 0.5)

    if n and len(posts):
        bar_index = assign_bars(posts["ts"], bars["bar_end"])
        for i, group in posts.assign(_bar=bar_index).groupby("_bar"):
            if i >= n:  # written after the last finished bar: not usable yet
                continue
            s, w = group["sentiment"].to_numpy(float), group["weight"].to_numpy(float)
            mean = _wmean(s, w)
            cols["sent_w"][i] = mean
            cols["sent_disp"][i] = math.sqrt(_wmean((s - mean) ** 2, w))
            cols["mentions"][i] = len(group)
            cols["bull_share"][i] = float((group["direction"] == "bullish").mean())
            for role in ("forum", "chat"):
                mask = (group["role"] == role).to_numpy()
                cols[f"{role}_sent"][i] = _wmean(s[mask], w[mask])
    for name, values in cols.items():
        out[name] = values

    out["sent_ema"] = out["sent_w"].ewm(span=6, adjust=False).mean()
    out["log_mentions"] = np.log1p(out["mentions"])
    out["mention_z"] = _zscore(out["mentions"])
    out["sent_x_mentions"] = out["sent_w"] * out["log_mentions"]

    news_sent, news_count = np.zeros(n), np.zeros(n)
    if n and len(news):
        age_h = (_epoch(bars["bar_end"])[:, None] - _epoch(news["ts"])[None, :]) / 3600.0
        decay = np.where(age_h >= 0, np.exp(-np.clip(age_h, 0, None) / decay_hours), 0.0)
        news_count = decay.sum(axis=1)
        weighted = decay @ news["sentiment"].to_numpy(float)
        news_sent = np.divide(weighted, news_count, out=np.zeros(n), where=news_count > 0)
    out["news_sent"], out["news_count"] = news_sent, news_count

    log_close = np.log(out["close"])
    out["ret_1"] = log_close.diff()
    out["ret_3"] = log_close.diff(3)
    out["volatility"] = out["ret_1"].rolling(12, min_periods=4).std()
    out["volume_z"] = _zscore(bars["volume"].reset_index(drop=True))
    out[FEATURES] = out[FEATURES].fillna(0.0)
    out["target"] = log_close.shift(-1) - log_close
    return out


def build_panel(
    bars: Mapping[str, pd.DataFrame],
    posts: pd.DataFrame,
    news: pd.DataFrame,
    config: AppConfig,
    now: datetime,
) -> pd.DataFrame:
    """Pooled panel across tickers, sorted by time. ``in_window`` marks trainable bars."""
    frames = []
    for name, _, asset in config.assets():
        ticker_bars = bars.get(asset.ticker)
        if ticker_bars is None or ticker_bars.empty:
            continue
        frame = ticker_features(
            ticker_bars,
            posts[posts["ticker"] == asset.ticker],
            news[news["ticker"] == asset.ticker],
            config.news.decay_hours,
        )
        frame.insert(0, "ticker", asset.ticker)
        frame.insert(0, "exchange", name)
        frames.append(frame)
    if not frames:
        return pd.DataFrame(
            columns=["exchange", "ticker", "bar_start", "bar_end", "close", *FEATURES,
                     "mentions", "target", "in_window"]
        )  # fmt: skip
    panel = pd.concat(frames, ignore_index=True)
    window_start = pd.Timestamp(now - timedelta(days=config.lookback_days))
    panel["in_window"] = panel["bar_end"] >= window_start
    return panel.sort_values(["bar_end", "ticker"], kind="stable").reset_index(drop=True)
