"""Adapters against real row shapes.

The files in ``fixtures/live`` are single rows saved from live runs on 2026-12-08, with
authors, ids and free text replaced by placeholders. Field names and value formats are real.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from sentiment_agent.config import AppConfig
from sentiment_agent.ingest.news import ExaSearch, normalize_news
from sentiment_agent.ingest.social import (
    AssetMatcher,
    LihkgAdapter,
    NaverAdapter,
    TelegramAdapter,
)

LIVE = Path(__file__).parent / "fixtures" / "live"


def load(name: str):
    return json.loads((LIVE / name).read_text(encoding="utf-8"))


def test_lihkg_search_row(config: AppConfig) -> None:
    row = load("lihkg_search_row.json")
    # Search rows are thread listings: a title, no body, and the keyword in source_query.
    assert row["source_mode"] == "search" and row["content"] is None and row["own_text"] is None
    (post,) = LihkgAdapter().normalize([row], "HKEX", config.exchanges["HKEX"])
    assert post.ticker == "0700.HK" and post.text == row["title"]
    assert post.ts == datetime(2026, 10, 21, 7, 8, 34, tzinfo=timezone.utc)  # "…Z" is UTC
    assert post.likes == 7 and post.replies == 36 and post.followers is None

    row["source_query"] = "not a configured keyword"  # falls back to matching the title
    (post,) = LihkgAdapter().normalize([row], "HKEX", config.exchanges["HKEX"])
    assert post.ticker == "0700.HK"


def test_naver_post_row(config: AppConfig) -> None:
    row = load("naver_post_row.json")
    (post,) = NaverAdapter().normalize([row], "KRX", config.exchanges["KRX"])
    assert post.ticker == "005930.KS" and post.id == "naver:100000001"
    assert post.ts == datetime(2026, 12, 8, 6, 49, 51, tzinfo=timezone.utc)  # 15:49:51+09:00
    assert post.views == 1 and post.likes == 0 and post.verified_holder is False
    assert post.text == "PLACEHOLDER 제목\nPLACEHOLDER 본문"


def test_telegram_profile_and_message_rows(config: AppConfig) -> None:
    profile, message = load("telegram_rows.json")
    # The profile row names its channel in "username"; "subscribers" is already a number.
    assert profile["username"] == message["channelUsername"] and profile["subscribers"] == 57756
    posts = TelegramAdapter().normalize([profile, message], "KRX", config.exchanges["KRX"])
    assert {p.ticker for p in posts} == {"005930.KS", "000660.KS"}  # one message, two assets
    post = posts[0]
    assert post.ts == datetime(2026, 12, 7, 23, 59, 33, tzinfo=timezone.utc)
    assert post.followers == 57756 and post.views == 3110
    assert post.likes == 0 and post.replies == 0  # commentCount arrives as null


def test_exa_result(config: AppConfig) -> None:
    result = load("exa_result.json")
    client = SimpleNamespace(search=lambda query, **kw: SimpleNamespace(
        results=[SimpleNamespace(**result)]))  # fmt: skip
    now = datetime(2026, 12, 8, 7, 0, tzinfo=timezone.utc)
    rows = ExaSearch("key", client=client).search("Tencent", now - timedelta(days=10), 3)
    assert rows[0]["publishedDate"] == "2026-12-08T05:29:44.000Z" and rows[0]["text"]
    asset = config.exchanges["HKEX"].assets[0]
    (item,) = normalize_news(rows, asset, now - timedelta(days=10), now)
    assert item.ts == datetime(2026, 12, 8, 5, 29, 44, tzinfo=timezone.utc)
    assert item.title.startswith("Why is Tencent")


def test_matching_ignores_links_and_numbers_that_are_not_codes(config: AppConfig) -> None:
    """Both false matches were found in the first full live run."""
    kr = AssetMatcher(config.exchanges["KRX"].assets)
    assert kr.match("삼성전자 실적 https://n.news.naver.com/article/1") == [
        config.exchanges["KRX"].assets[0]
    ]
    assert kr.match("본문: m.stock.naver.com/item/1") == []
    assert [a.ticker for a in kr.match("네이버 신고가")] == ["035420.KS"]
    hk = AssetMatcher(config.exchanges["HKEX"].assets)
    assert hk.match("即時價: 22.700 成交 1,810 萬 提供約700套住宅 19988") == []
    assert [a.ticker for a in hk.match("9988 今日升 3%")] == ["9988.HK"]

    row = load("lihkg_search_row.json")
    row.update(source_query="9988", title="村屋9988呎天台")  # numeric keyword, unrelated thread
    assert len(LihkgAdapter().normalize([row], "HKEX", config.exchanges["HKEX"])) == 1
    row.update(title="村屋 19988 呎天台")
    assert LihkgAdapter().normalize([row], "HKEX", config.exchanges["HKEX"]) == []
