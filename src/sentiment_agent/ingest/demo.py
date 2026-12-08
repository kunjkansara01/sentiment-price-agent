"""A deterministic synthetic world for ``--demo`` and the end-to-end tests.

Nothing here is real market data. The world is served in the *raw* shapes of
the real actors, Exa and yfinance, so the demo exercises the same adapters and
pipeline as a live run.

Planted effect: each asset has a slow "crowd mood" series. Posts written during
bar n are worded according to mood[n], and the return of bar n+1 is
``BETA * mood[n] + noise``. The effect is weak on purpose.
"""

from __future__ import annotations

import zlib
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from sentiment_agent.config import AppConfig, Asset, Exchange

DEMO_NOW = datetime(2026, 11, 19, 6, 5, tzinfo=timezone.utc)  # a Thursday, both markets open
BETA = 0.003  # return of bar n+1 per unit of mood at bar n
NOISE = 0.0035  # hourly return noise (std)
HISTORY_DAYS, FUTURE_DAYS, POST_DAYS = 45, 7, 16

# Bar start times as Yahoo serves them for 1h bars (HK bars stay on the half hour).
SESSION_STARTS = {
    "HKEX": ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"],
    "KRX": ["09:00", "10:00", "11:00", "12:00", "13:00", "14:00"],
}
BASE_PRICES = {
    "0700.HK": 520.0, "9988.HK": 135.0, "3690.HK": 120.0, "1810.HK": 42.0, "0005.HK": 98.0,
    "005930.KS": 95000.0, "000660.KS": 520000.0, "373220.KS": 410000.0,
    "035420.KS": 245000.0, "005380.KS": 268000.0,
}  # fmt: skip
POST_RATE = {"forum": 2.0, "chat": 1.4}  # mean posts per bar per asset at neutral mood

PHRASES = {
    "zh": {
        "bullish": ["睇好，今日有機會突破", "業績利好，準備上車", "強勢反彈，再創新高", "大戶增持，爆升在即"],
        "bearish": ["睇淡，隨時插水", "利淡消息，走貨先", "弱勢下跌，又創新低", "大戶減持，小心暴跌"],
        "neutral": ["今日成交一般，觀望", "有冇人知幾時出業績？", "橫行緊，等消息"],
        "long": "我今朝入咗貨，揸住等",
        "short": "已經開咗淡倉",
        "levels": "支持位 {support}，阻力位 {resistance}",
    },
    "ko": {
        "bullish": ["호재 떴다, 내일 급등 간다", "저평가 구간, 매수 기회", "외국인 매수세 강세, 반등 시작", "신고가 돌파 가즈아"],
        "bearish": ["악재 터졌다, 급락 조심", "고평가다, 매도 추천", "기관 매도 폭탄, 하락 지속", "신저가 찍겠네, 손절했다"],
        "neutral": ["오늘 거래량 별로네요, 관망", "실적 발표 언제인가요?", "횡보 중, 지켜봅니다"],
        "long": "어제 풀매수했습니다, 보유 중",
        "short": "공매도 들어갑니다",
        "levels": "지지선 {support} 저항선 {resistance}",
    },
}  # fmt: skip
NEWS_TITLES = {
    "bullish": ["{name} shares rally as analysts upgrade outlook", "{name} gains on strong growth"],
    "bearish": ["{name} shares slide amid regulatory concerns", "{name} falls after earnings miss"],
    "neutral": ["{name} holds steady ahead of results", "What to watch for {name} this week"],
}

Row = dict[str, Any]


def demo_channel(exchange_name: str) -> str:
    return f"demo_{exchange_name.lower()}_stocks"


def demo_config(config: AppConfig) -> AppConfig:
    """Same config, with the Telegram placeholders swapped for the demo channel."""
    exchanges = {}
    for name, exchange in config.exchanges.items():
        sources = [
            s.model_copy(update={"channels": [demo_channel(name)]}) if s.kind == "telegram" else s
            for s in exchange.sources
        ]
        exchanges[name] = exchange.model_copy(update={"sources": sources})
    return config.model_copy(update={"exchanges": exchanges})


def _polarity(value: float) -> str:
    return "bullish" if value > 0.25 else "bearish" if value < -0.25 else "neutral"


def _fmt_level(value: float) -> str:
    return f"{value:,.0f}" if value >= 1000 else f"{value:.1f}"


class DemoWorld:
    """Prices, posts and news for every configured asset, generated once from a seed."""

    def __init__(self, config: AppConfig, anchor: datetime = DEMO_NOW, seed: int = 12) -> None:
        self.config = config
        self.anchor = anchor
        self.seed = seed
        self.prices: dict[str, pd.DataFrame] = {}
        self.posts: dict[str, list[Row]] = {}
        self.news: dict[str, list[Row]] = {}
        for name, exchange, asset in config.assets():
            self._build_asset(name, exchange, asset)

    # ------------------------------------------------------------------ generation

    def _build_asset(self, name: str, exchange: Exchange, asset: Asset) -> None:
        rng = np.random.default_rng([self.seed, zlib.crc32(asset.ticker.encode())])
        first = (self.anchor - timedelta(days=HISTORY_DAYS)).date()
        last = (self.anchor + timedelta(days=FUTURE_DAYS)).date()
        clock = SESSION_STARTS.get(name, SESSION_STARTS["KRX"])
        starts = pd.DatetimeIndex(
            [
                pd.Timestamp(f"{day.date()} {hm}", tz=exchange.timezone)
                for day in pd.bdate_range(first, last)
                for hm in clock
            ]
        )
        n = len(starts)

        mood = np.zeros(n)
        shocks = rng.normal(0.0, 0.3, n)
        for t in range(1, n):
            mood[t] = 0.85 * mood[t - 1] + shocks[t]
        mood = np.clip(mood, -1.0, 1.0)

        returns = rng.normal(0.0, NOISE, n)
        returns[1:] += BETA * mood[:-1]  # mood at bar n moves the return of bar n+1
        base = BASE_PRICES.get(asset.ticker, 100.0)
        decimals = 0 if base >= 1000 else 2
        close = np.round(base * np.exp(np.cumsum(returns)), decimals)
        open_ = np.r_[base, close[:-1]]
        wiggle = np.abs(rng.normal(0.0, 0.001, (2, n)))
        self.prices[asset.ticker] = pd.DataFrame(
            {
                "Open": open_,
                "High": np.maximum(open_, close) * (1 + wiggle[0]),
                "Low": np.minimum(open_, close) * (1 - wiggle[1]),
                "Close": close,
                "Volume": np.round(rng.lognormal(13.0, 0.4, n) * (1 + np.abs(mood))),
            },
            index=starts.rename("Datetime"),
        )

        lang = "zh" if exchange.timezone == "Asia/Hong_Kong" else "ko"
        posts: list[Row] = []
        news: list[Row] = []
        post_from = pd.Timestamp(self.anchor - timedelta(days=POST_DAYS))
        for t in range(1, n):
            if starts[t] < post_from:
                continue
            new_day = starts[t].date() != starts[t - 1].date()
            for source in exchange.sources:
                rate = POST_RATE[source.role] * (1 + 1.5 * abs(mood[t]))
                for _ in range(rng.poisson(rate)):
                    if new_day and rng.random() < 0.5:  # overnight chatter
                        gap = (starts[t] - starts[t - 1]).total_seconds() / 60 - 70
                        ts = starts[t] - pd.Timedelta(minutes=float(rng.uniform(1, gap)))
                    else:
                        ts = starts[t] + pd.Timedelta(minutes=float(rng.uniform(1, 28)))
                    posts.append(
                        self._make_post(rng, asset, source.kind, lang, ts, mood[t], close[t])
                    )
            if rng.random() < 0.3:
                tone = _polarity(mood[t] + rng.normal(0, 0.4))
                title = str(rng.choice(NEWS_TITLES[tone])).format(name=asset.name)
                ts = starts[t] + pd.Timedelta(minutes=5)
                news.append(
                    {
                        "title": title,
                        "url": f"https://news.example/{asset.code}/{len(news)}",
                        "publishedDate": ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                        "text": f"{title}. (Simulated article for the demo.)",
                    }
                )
        for seq, post in enumerate(posts):
            post["seq"] = seq
        self.posts[asset.ticker] = posts
        self.news[asset.ticker] = news

    @staticmethod
    def _make_post(
        rng: np.random.Generator,
        asset: Asset,
        kind: str,
        lang: str,
        ts: pd.Timestamp,
        mood: float,
        price: float,
    ) -> Row:
        tone = _polarity(mood + rng.normal(0.0, 0.5))
        bank = PHRASES[lang]
        title = f"{asset.keywords[0]} {rng.choice(bank[tone])}"
        extras = []
        if tone != "neutral" and rng.random() < 0.15:
            extras.append(bank["long" if tone == "bullish" else "short"])
        if rng.random() < 0.12:
            extras.append(
                bank["levels"].format(
                    support=_fmt_level(price * 0.97), resistance=_fmt_level(price * 1.03)
                )
            )
        return {
            "kind": kind,
            "ts": ts.tz_convert("UTC"),
            "title": title,
            "body": " ".join(extras),
            "likes": int(rng.geometric(0.15)) - 1,
            "replies": int(rng.geometric(0.25)) - 1,
            "views": int(rng.lognormal(5.5, 1.0)),
            "verified": bool(rng.random() < 0.3),
            "author": f"user{int(rng.integers(1000, 9999))}",
        }

    # ------------------------------------------------------------------ lookups

    def window(self, ticker: str, kind: str, start: datetime, now: datetime) -> list[Row]:
        """Posts of one source inside (start, now], newest first."""
        hits = [p for p in self.posts[ticker] if p["kind"] == kind and start < p["ts"] <= now]
        return sorted(hits, key=lambda p: p["ts"], reverse=True)


class DemoActorRunner:
    """Answers actor runs from the demo world, in each actor's raw output shape."""

    def __init__(self, world: DemoWorld, now: datetime) -> None:
        self._world = world
        self._now = now

    def run(self, actor_id: str, run_input: Row) -> list[Row]:
        if run_input.get("mode") == "search":
            return self._lihkg(run_input)
        if "stocks" in run_input:
            return self._naver(run_input)
        if "channels" in run_input:
            return self._telegram(run_input)
        raise ValueError(f"demo world cannot serve actor {actor_id}")

    def _lihkg(self, run_input: Row) -> list[Row]:
        start = self._now - timedelta(days=int(str(run_input["dateFrom"]).rstrip("d")))
        rows: list[Row] = []
        for keyword in run_input["keywords"]:
            for _, exchange, asset in self._world.config.assets():
                if keyword not in asset.keywords:
                    continue
                slot = asset.keywords.index(keyword)
                posts = [
                    p
                    for p in self._world.window(asset.ticker, "lihkg", start, self._now)
                    if p["seq"] % len(asset.keywords) == slot
                ]
                for p in posts[: run_input["maxItems"]]:
                    thread_id = f"{asset.code}{p['seq']:05d}"
                    rows.append(
                        {
                            "thread_id": thread_id,
                            "title": p["title"],
                            "content": p["body"],
                            "own_text": p["body"],
                            "author": p["author"],
                            "category": "財經台",
                            "reply_count": p["replies"],
                            "like_count": p["likes"],
                            "dislike_count": 0,
                            "created_at": p["ts"].tz_convert(exchange.timezone).isoformat(),
                            "thread_url": f"https://lihkg.com/thread/{thread_id}",
                            "source_mode": "search",
                            "source_query": keyword,
                        }
                    )
        return rows

    def _naver(self, run_input: Row) -> list[Row]:
        by_code = {a.code: (e, a) for _, e, a in self._world.config.assets()}
        rows: list[Row] = []
        for code in run_input["stocks"]:
            if code not in by_code:
                rows.append(
                    {"type": "notice", "code": "no_results", "message": "no posts", "input": code}
                )
                continue
            exchange, asset = by_code[code]
            start = pd.Timestamp(run_input["dateFrom"], tz=exchange.timezone)
            posts = self._world.window(asset.ticker, "naver", start, self._now)
            for p in posts[: run_input["maxResults"]]:
                post_id = f"{code}{p['seq']:05d}"
                rows.append(
                    {
                        "type": "post",
                        "stockCode": code,
                        "stockName": asset.keywords[0],
                        "postId": post_id,
                        "url": f"https://m.stock.naver.com/domestic/stock/{code}/discussion/{post_id}",
                        "title": p["title"],
                        "text": p["body"],
                        "writtenAt": p["ts"].tz_convert(exchange.timezone).isoformat(),
                        "author": p["author"],
                        "isHolderVerified": p["verified"],
                        "views": p["views"],
                        "likes": p["likes"],
                        "dislikes": 0,
                    }
                )
        return rows

    def _telegram(self, run_input: Row) -> list[Row]:
        start = self._now - timedelta(days=run_input["lastNDays"])
        keywords = [k.casefold() for k in run_input.get("keywords") or []]
        rows: list[Row] = []
        for name, exchange in self._world.config.exchanges.items():
            channel = demo_channel(name)
            if channel not in run_input["channels"]:
                continue
            if run_input.get("includeChannelInfo"):
                rows.append(
                    {
                        "rowType": "profile",
                        "channelUsername": channel,
                        "title": f"{name} demo chat",
                        "subscribers": 48200,
                        "subscriberCount": "48.2K",
                    }
                )
            messages: list[Row] = []
            for index, asset in enumerate(exchange.assets):
                for p in self._world.window(asset.ticker, "telegram", start, self._now):
                    text = f"{p['title']} {p['body']}".strip()
                    if keywords and not any(k in text.casefold() for k in keywords):
                        continue
                    message_id = index * 100000 + p["seq"]
                    messages.append(
                        {
                            "rowType": "message",
                            "messageId": message_id,
                            "channelUsername": channel,
                            "text": text,
                            "date": p["ts"].isoformat(),
                            "views": p["views"] * 10,
                            "totalReactions": p["likes"],
                            "commentCount": p["replies"] or None,
                            "url": f"https://t.me/{channel}/{message_id}",
                        }
                    )
            messages.sort(key=lambda m: m["date"], reverse=True)
            rows.extend(messages[: run_input["maxMessages"]])
        return rows


class DemoNews:
    """Exa-shaped rows from the demo world."""

    def __init__(self, world: DemoWorld, now: datetime) -> None:
        self._world = world
        self._now = now

    def search(self, query: str, since: datetime, num_results: int) -> list[Row]:
        for _, _, asset in self._world.config.assets():
            if asset.ticker in query:
                rows = [
                    r
                    for r in self._world.news[asset.ticker]
                    if since <= pd.Timestamp(r["publishedDate"]) <= self._now
                ]
                return rows[::-1][:num_results]
        return []


class DemoPrices:
    """yfinance-shaped frames. Like yfinance, it never returns bars from the future."""

    def __init__(self, world: DemoWorld, now: datetime) -> None:
        self._world = world
        self._now = now

    def history(self, ticker: str, start: datetime, end: datetime, interval: str) -> pd.DataFrame:
        frame = self._world.prices[ticker]
        stop = min(pd.Timestamp(end), pd.Timestamp(self._now))
        frame = frame[(frame.index >= pd.Timestamp(start)) & (frame.index <= stop)]
        if interval == "1d":
            frame = frame.groupby(frame.index.normalize()).agg(
                {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
            )
            frame.index.name = "Date"
        return frame
