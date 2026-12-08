"""Alignment and leakage tests: the part of the pipeline reviewers should probe hardest."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from conftest import make_bars, make_news, make_posts
from sentiment_agent.analysis.features import (
    FEATURES,
    assign_bars,
    build_panel,
    engagement_weight,
    news_frame,
    posts_frame,
    ticker_features,
)
from sentiment_agent.config import AppConfig
from sentiment_agent.models import NewsItem, Post, Signal

BARS = make_bars(40)  # bar i ends at 2026-11-10 02:00 + i hours


def end(i: int) -> pd.Timestamp:
    return BARS["bar_end"].iloc[i]


def test_post_at_the_close_belongs_to_that_bar_one_second_later_to_the_next() -> None:
    ts = pd.Series([end(3), end(3) + pd.Timedelta(seconds=1), end(39) + pd.Timedelta(seconds=1)])
    assert assign_bars(ts, BARS["bar_end"]).tolist() == [3, 4, 40]


def test_features_land_on_the_right_bar() -> None:
    posts = make_posts(
        [
            {"ts": end(3) - pd.Timedelta(minutes=5), "sentiment": 1.0, "direction": "bullish",
             "weight": 3.0},
            {"ts": end(3), "sentiment": -1.0, "direction": "bearish", "weight": 1.0,
             "role": "chat", "source": "telegram"},
            {"ts": end(3) + pd.Timedelta(seconds=1), "sentiment": -1.0, "direction": "bearish"},
            {"ts": end(39) + pd.Timedelta(hours=2), "sentiment": 1.0},  # after the last bar
        ]
    )  # fmt: skip
    out = ticker_features(BARS, posts, make_news([]), decay_hours=24)
    assert out["mentions"].tolist()[:6] == [0, 0, 0, 2, 1, 0]
    assert out["mentions"].sum() == 3  # the post after the last bar is not used
    assert out["sent_w"].iloc[3] == pytest.approx(0.5)  # (3*1 + 1*-1) / 4
    assert out["sent_disp"].iloc[3] == pytest.approx(math.sqrt(0.75))
    assert out["bull_share"].iloc[3] == 0.5 and out["bull_share"].iloc[0] == 0.5
    assert out["forum_sent"].iloc[3] == 1.0 and out["chat_sent"].iloc[3] == -1.0
    assert out["sent_w"].iloc[4] == -1.0 and out["forum_sent"].iloc[4] == -1.0
    assert out["sent_x_mentions"].iloc[3] == pytest.approx(0.5 * math.log(3))
    assert out["sent_ema"].iloc[2] == 0.0 and out["sent_ema"].iloc[3] > 0


def test_target_is_the_next_bar_log_return() -> None:
    out = ticker_features(BARS, make_posts([]), make_news([]), decay_hours=24)
    close = BARS["close"]
    assert out["target"].iloc[0] == pytest.approx(math.log(close[1] / close[0]))
    assert out["ret_1"].iloc[1] == pytest.approx(math.log(close[1] / close[0]))
    assert np.isnan(out["target"].iloc[-1])  # n+1 is not known for the latest bar
    assert not out[FEATURES].isna().any().any()


def _features(bars: pd.DataFrame, posts: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    return ticker_features(bars, posts, news, decay_hours=24)


def test_no_look_ahead_from_future_posts_news_or_prices() -> None:
    rng = np.random.default_rng(1)
    bars = make_bars(40, closes=100 * np.exp(np.cumsum(rng.normal(0, 0.01, 40))))
    post_rows = [
        {"ts": bars["bar_end"].iloc[i] - pd.Timedelta(minutes=10),
         "sentiment": float(rng.uniform(-1, 1)), "weight": float(rng.uniform(1, 3))}
        for i in range(40) for _ in range(2)
    ]  # fmt: skip
    news_rows = [{"ts": bars["bar_end"].iloc[i] - pd.Timedelta(minutes=30), "sentiment": 0.5}
                 for i in range(0, 40, 5)]  # fmt: skip
    base = _features(bars, make_posts(post_rows), make_news(news_rows))
    k = 25  # everything that changes below happens in bar k or later

    changed_posts = [dict(r) for r in post_rows]
    for row in changed_posts:
        if row["ts"] > bars["bar_end"].iloc[k - 1]:
            row["sentiment"] = -row["sentiment"]
    changed_posts.append({"ts": bars["bar_end"].iloc[k], "sentiment": 1.0, "weight": 50.0})
    changed_news = [*news_rows, {"ts": bars["bar_end"].iloc[k] - pd.Timedelta(minutes=1),
                                 "sentiment": -1.0}]  # fmt: skip
    after = _features(bars, make_posts(changed_posts), make_news(changed_news))
    pd.testing.assert_frame_equal(base[FEATURES].iloc[:k], after[FEATURES].iloc[:k])
    assert not base[FEATURES].iloc[k:].equals(after[FEATURES].iloc[k:])

    shocked = bars.copy()
    shocked.loc[k:, ["close", "volume"]] *= 1.5
    after = _features(shocked, make_posts(post_rows), make_news(news_rows))
    pd.testing.assert_frame_equal(base[FEATURES].iloc[:k], after[FEATURES].iloc[:k])
    # The target of bar k-1 is the return into bar k, so it is the first one allowed to change.
    pd.testing.assert_series_equal(base["target"].iloc[: k - 1], after["target"].iloc[: k - 1])
    assert base["target"].iloc[k - 1] != after["target"].iloc[k - 1]


def test_news_sentiment_decays_and_never_precedes_publication() -> None:
    news = make_news([{"ts": end(10) - pd.Timedelta(minutes=1), "sentiment": 1.0}])
    out = ticker_features(BARS, make_posts([]), news, decay_hours=24)
    assert (out["news_count"].iloc[:10] == 0).all() and (out["news_sent"].iloc[:10] == 0).all()
    assert out["news_sent"].iloc[10] == pytest.approx(1.0)
    assert out["news_count"].iloc[10] > out["news_count"].iloc[20] > 0  # decays with age
    assert out["news_count"].iloc[34] == pytest.approx(math.exp(-(24 + 1 / 60) / 24))


def _post(**kwargs) -> Post:
    base = {"id": "p", "source": "naver", "exchange": "KRX", "ticker": "005930.KS",
            "ts": datetime(2026, 11, 10, tzinfo=timezone.utc), "text": "t"}  # fmt: skip
    return Post(**{**base, **kwargs})


def test_engagement_weight() -> None:
    assert engagement_weight(_post()) == 1.0
    weight = engagement_weight(_post(likes=3, reposts=1, replies=2, views=400, followers=9000))
    assert weight == pytest.approx(1 + math.log1p(10) + 0.5 * math.log1p(9))
    assert engagement_weight(_post(likes=3, verified_holder=True)) == pytest.approx(
        1.25 * engagement_weight(_post(likes=3))
    )


def test_frames_from_models(config: AppConfig) -> None:
    post = _post(id="naver:1", verified_holder=True, likes=2)
    signal = Signal(sentiment=0.4, direction="bullish", position="long", support=[70000.0])
    frame = posts_frame([post], {"naver:1": signal}, config)
    row = frame.iloc[0]
    assert row["role"] == "forum" and row["sentiment"] == 0.4 and row["position"] == "long"
    assert row["support"] == [70000.0] and row["weight"] == pytest.approx(1.25 * (1 + math.log(3)))
    assert posts_frame([], {}, config).empty

    item = NewsItem(id="news:1", ticker="005930.KS", ts=post.ts, title="Samsung rallies")
    news = news_frame([item], {"news:1": signal})
    assert news.iloc[0]["sentiment"] == 0.4 and news.iloc[0]["title"] == "Samsung rallies"


def test_build_panel_marks_the_training_window(config: AppConfig) -> None:
    one = config.select(["0700.HK", "9988.HK"])
    now = (BARS["bar_end"].iloc[-1] + pd.Timedelta(minutes=5)).to_pydatetime()
    short = one.model_copy(update={"lookback_days": 1})
    panel = build_panel({"0700.HK": BARS, "9988.HK": BARS.iloc[:0]}, make_posts([]),
                        make_news([]), short, now)  # fmt: skip
    assert set(panel["ticker"]) == {"0700.HK"} and len(panel) == 40
    assert panel["bar_end"].is_monotonic_increasing
    assert panel["in_window"].sum() == 24  # only the last 24 hourly bars are inside one day
    assert not panel["in_window"].iloc[0] and panel["in_window"].iloc[-1]
    assert build_panel({}, make_posts([]), make_news([]), short, now).empty
