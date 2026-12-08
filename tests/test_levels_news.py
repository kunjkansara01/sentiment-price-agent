from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import make_bars
from sentiment_agent.analysis.levels import crowd_level, swing_points, technical_levels
from sentiment_agent.config import AppConfig
from sentiment_agent.ingest.news import ExaSearch, NewsIngestor, normalize_news

NOW = datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc)
START = NOW - timedelta(days=10)

# --------------------------------------------------------------------------- levels

ZIGZAG = np.array([10, 9, 8, 7, 8, 9, 10, 11, 12, 11, 10, 9, 10, 11, 10.5], dtype=float)


def test_swing_points() -> None:
    assert swing_points(ZIGZAG, order=2, kind="low") == [7.0, 9.0]
    assert swing_points(ZIGZAG, order=2, kind="high") == [12.0]
    assert swing_points(ZIGZAG[:3], order=2) == []


def test_technical_levels_bracket_the_last_close() -> None:
    bars = make_bars(len(ZIGZAG), closes=ZIGZAG)
    bars["low"], bars["high"] = ZIGZAG, ZIGZAG
    support, resistance = technical_levels(bars, order=2)
    assert (support, resistance) == (9.0, 12.0)  # nearest swing low below / high above 10.5
    assert technical_levels(bars.iloc[:0]) == (None, None)
    top = make_bars(3, closes=[1, 2, 3])
    top["low"], top["high"] = top["close"], top["close"]
    assert technical_levels(top) == (1.0, None)  # at the high: nothing above to call resistance


def test_crowd_level_clusters_nearby_mentions() -> None:
    level, count = crowd_level([480, 481, 482, 500, 5, 4800], price=490)
    assert level == pytest.approx(481.0) and count == 3  # 5 and 4800 are outside the band
    assert crowd_level([], price=490) == (None, 0)
    assert crowd_level([480], price=0) == (None, 0)
    assert crowd_level([75000, 80000, 80500], price=78000) == (pytest.approx(80250.0), 2)


# --------------------------------------------------------------------------- news


def test_normalize_news_filters_and_dedupes(config: AppConfig) -> None:
    asset = config.exchanges["HKEX"].assets[0]
    rows = [
        {"title": "Tencent rallies", "url": "https://a/1", "publishedDate": "2026-11-18T02:00:00Z",
         "text": "body"},
        {"title": "Tencent rallies (dup)", "url": "https://a/1",
         "publishedDate": "2026-11-18T03:00:00Z"},
        {"title": "No date", "url": "https://a/2", "publishedDate": None},
        {"title": "Too old", "url": "https://a/3", "publishedDate": "2026-10-01T00:00:00Z"},
        {"title": "From the future", "url": "https://a/4", "publishedDate": "2026-11-20"},
        {"title": "Bad date", "url": "https://a/5", "publishedDate": "yesterday-ish"},
        {"title": None, "url": "https://a/6", "publishedDate": "2026-11-18T02:00:00Z"},
        {"title": "Naive date is UTC", "url": None, "publishedDate": "2026-11-17T05:00:00"},
    ]  # fmt: skip
    items = normalize_news(rows, asset, START, NOW)
    assert [i.title for i in items] == ["Tencent rallies", "Naive date is UTC"]
    assert items[0].ts == datetime(2026, 11, 18, 2, tzinfo=timezone.utc)
    assert items[0].ticker == "0700.HK" and items[0].text == "body"
    assert items[1].ts.hour == 5 and items[0].id != items[1].id


class FakeSearch:
    def __init__(self) -> None:
        self.queries = []

    def search(self, query, since, num_results):
        self.queries.append((query, since, num_results))
        if "9988.HK" in query:
            raise ConnectionError("down")
        return [{"title": f"News for {query}", "url": f"https://n/{len(self.queries)}",
                 "publishedDate": "2026-11-18T02:00:00Z", "text": ""}]  # fmt: skip


def test_news_ingestor_continues_after_a_failed_asset(config: AppConfig) -> None:
    two = config.select(["0700.HK", "9988.HK"])
    search = FakeSearch()
    news, warnings = NewsIngestor(search, two).fetch(NOW)
    assert [n.ticker for n in news] == ["0700.HK"]
    assert warnings == ["news/9988.HK: failed (ConnectionError: down)"]
    query, since, num_results = search.queries[0]
    assert "Tencent" in query and since == START
    assert num_results == two.news.results_per_asset


def test_news_rows_are_saved_and_replayed_without_a_search(config: AppConfig, tmp_path) -> None:
    one = config.select(["0700.HK"])
    search, raw = FakeSearch(), tmp_path / "raw"
    live, _ = NewsIngestor(search, one, raw_dir=raw).fetch(NOW)
    assert (raw / "news_0700.HK.json").exists()
    cached, warnings = NewsIngestor(None, one, raw_dir=raw, from_cache=True).fetch(NOW)
    assert cached == live and warnings == [] and len(search.queries) == 1

    _, warnings = NewsIngestor(None, one, raw_dir=tmp_path / "x", from_cache=True).fetch(NOW)
    assert "no cached rows" in warnings[0]
    _, warnings = NewsIngestor(None, one).fetch(NOW)
    assert "EXA_API_KEY is not set" in warnings[0]


def test_exa_search_wrapper() -> None:
    seen = {}

    class FakeExa:
        def search(self, query, **kwargs):
            seen.update(kwargs, query=query)
            result = SimpleNamespace(title="T", url="https://x", published_date="2026-11-18",
                                     text="body")  # fmt: skip
            return SimpleNamespace(results=[result, SimpleNamespace(title="only title")])

    rows = ExaSearch("key", client=FakeExa()).search("Tencent stock", START, 3)
    assert rows[0] == {"title": "T", "url": "https://x", "publishedDate": "2026-11-18",
                       "text": "body"}  # fmt: skip
    assert rows[1]["publishedDate"] is None and rows[1]["title"] == "only title"
    assert seen["num_results"] == 3 and seen["category"] == "news"
    assert seen["contents"] == {"text": {"max_characters": 1000}}
    assert seen["start_published_date"] == "2026-11-09T12:00:00.000Z"
