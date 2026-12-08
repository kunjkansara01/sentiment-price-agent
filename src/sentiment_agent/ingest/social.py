"""Social ingestion: run Apify actors and normalise their rows into ``Post``.

Each source has one adapter with two pure functions: ``build_input`` (config ->
actor input) and ``normalize`` (raw dataset rows -> posts). The only thing that
talks to the network is ``ApifyRunner``, behind the ``ActorRunner`` protocol.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from sentiment_agent.config import AppConfig, Asset, Exchange, Source
from sentiment_agent.ingest.budget import SpendLedger
from sentiment_agent.models import Post, to_utc

Row = dict[str, Any]
SETTLE_POLL_SECONDS = 5.0


class ActorRunner(Protocol):
    def run(self, actor_id: str, run_input: Row) -> list[Row]: ...


class ApifyRunner:
    """Runs an actor synchronously and returns its default dataset."""

    def __init__(
        self,
        token: str,
        client: Any | None = None,
        max_charge_usd: float | None = None,
        ledger: SpendLedger | None = None,
        settle_seconds: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if client is None:
            from apify_client import ApifyClient

            client = ApifyClient(token)
        self._client = client
        self._max_charge_usd = max_charge_usd
        self._ledger = ledger
        self._settle_seconds = settle_seconds
        self._sleep = sleep

    def run(self, actor_id: str, run_input: Row) -> list[Row]:
        cap = self._max_charge_usd
        if self._ledger is not None:
            self.reconcile()  # earlier runs may have been booked higher since
            cap = self._ledger.reserve(actor_id, cap)  # raises BudgetExceeded when used up
        options: Row = {}
        if cap is not None:  # hard spend cap for pay-per-event actors
            options["max_total_charge_usd"] = Decimal(str(cap))
        try:
            run = self._client.actor(actor_id).call(run_input=run_input, **options)
        except Exception as exc:
            # An API error means the run was rejected before it started: nothing was charged.
            # Anything else (network, timeout) keeps the worst case on the books.
            if self._ledger is not None and type(exc).__name__ == "ApifyApiError":
                self._ledger.settle(0.0, "rejected by the API before the run started")
            raise
        if self._ledger is not None:
            charged = self._settled_charge(run)
            basis = "reported by the run"
            if charged is None:
                charged, basis = cap or 0.0, "run reported no cost: worst case assumed"
            self._ledger.settle(charged, basis, run_id=_field(run, "id", "id"))
            print(
                f"apify: {actor_id} charged ${charged:.3f}; "
                f"total ${self._ledger.spent_usd:.2f} of ${self._ledger.budget_usd:.2f}",
                file=sys.stderr,
            )
        if run is None:
            raise RuntimeError(f"actor {actor_id} returned no run")
        # apify-client v3 returns a model object, v1/v2 return a dict.
        dataset_id = _field(run, "default_dataset_id", "defaultDatasetId")
        if not dataset_id:
            raise RuntimeError(f"actor {actor_id} run has no default dataset")
        return [dict(item) for item in self._client.dataset(dataset_id).iterate_items()]

    def _settled_charge(self, run: Any) -> float | None:
        """Apify books a run's charges some seconds after it finishes: re-read until stable."""
        run_id, charged = _field(run, "id", "id"), run_charge_usd(run)
        waited, stable = 0.0, 0
        while run_id and waited < self._settle_seconds and not (charged and stable >= 2):
            self._sleep(SETTLE_POLL_SECONDS)
            waited += SETTLE_POLL_SECONDS
            latest = run_charge_usd(self._client.run(run_id).get())
            stable = stable + 1 if latest == charged else 0
            charged = latest
        return charged

    def reconcile(self) -> None:
        """Re-read the cost of recent runs, in case Apify booked more after we looked."""
        if self._ledger is None:
            return
        for index, run_id in self._ledger.open_runs():
            try:
                charged = run_charge_usd(self._client.run(run_id).get())
            except Exception:  # noqa: BLE001 - the ledger keeps the last known figure
                continue
            if charged is not None:
                self._ledger.update(index, charged)


def _field(obj: Any, snake: str, camel: str) -> Any:
    """Read a field from an apify-client v3 model object or a v1/v2 dict."""
    return obj.get(camel) if isinstance(obj, dict) else getattr(obj, snake, None)


def run_charge_usd(run: Any) -> float | None:
    """What a run cost so far. ``usageTotalUsd`` already includes the pay-per-event charges
    (checked on live runs), so the two are never added; the larger one is used."""
    events = _field(run, "event_usage", "eventUsage")
    usage = _field(run, "usage_total_usd", "usageTotalUsd")
    if events is None and usage is None:
        return None
    event_total = sum(
        float(_field(event, "event_total_usd", "eventTotalUsd") or 0.0)
        for event in (events or {}).values()
    )
    return max(float(usage or 0.0), event_total)


# --------------------------------------------------------------------------- helpers


def _int(value: Any) -> int:
    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 0


URL = re.compile(r"https?://\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|kr|me)\b\S*", re.I)


def _term_pattern(term: str) -> str:
    escaped = re.escape(term)
    if term.isdigit():
        # A stock code must stand alone: not part of "17000", "22.700" or "1,810".
        return rf"(?<![0-9A-Za-z])(?<![0-9][.,]){escaped}(?![0-9A-Za-z])(?![.,][0-9])"
    if term.isascii():
        # "HSBC" must not match "HSBCX".
        return rf"(?<![0-9A-Za-z]){escaped}(?![0-9A-Za-z])"
    return escaped


class AssetMatcher:
    """Finds which configured assets a text mentions. Links are ignored: live Telegram
    data showed "NAVER" matching mostly inside naver.com URLs."""

    def __init__(self, assets: list[Asset]) -> None:
        self._patterns = [
            (asset, re.compile("|".join(_term_pattern(t) for t in asset.match_terms), re.I))
            for asset in assets
        ]

    def match(self, text: str) -> list[Asset]:
        text = URL.sub(" ", text)
        return [asset for asset, pattern in self._patterns if pattern.search(text)]


def _join(*parts: Any) -> str:
    return "\n".join(str(p).strip() for p in parts if p and str(p).strip())


# --------------------------------------------------------------------------- adapters


class LihkgAdapter:
    """claude_code_reviewer/lihkg-scraper-en, search mode (one search per keyword)."""

    kind = "lihkg"

    def build_input(self, exchange: Exchange, source: Source, now: datetime, days: int) -> Row:
        keywords = list(dict.fromkeys(k for a in exchange.assets for k in a.keywords))
        return {
            "mode": "search",
            "keywords": keywords,
            "order": "desc_create_time",
            "maxItems": source.max_items,
            "dateFrom": f"{days}d",
        }

    def normalize(self, rows: list[Row], name: str, exchange: Exchange) -> list[Post]:
        by_query = {k.casefold(): a for a in exchange.assets for k in a.keywords}
        matcher = AssetMatcher(exchange.assets)
        posts: list[Post] = []
        for row in rows:
            thread_id, created = row.get("thread_id"), row.get("created_at")
            if not thread_id or not created or row.get("reply_id"):
                continue
            text = _join(row.get("title"), row.get("own_text") or row.get("content"))
            if not text:
                continue
            # Prefer the search keyword that produced the row; fall back to the text. A numeric
            # keyword ("9988") also finds unrelated numbers, so those rows must match in the text.
            query = str(row.get("source_query", ""))
            asset = None if query.isdigit() else by_query.get(query.casefold())
            for hit in [asset] if asset else matcher.match(text):
                posts.append(
                    Post(
                        id=f"lihkg:{thread_id}:{hit.ticker}",
                        source=self.kind,
                        exchange=name,
                        ticker=hit.ticker,
                        ts=to_utc(created, exchange.timezone),
                        text=text,
                        likes=_int(row.get("like_count")),
                        replies=_int(row.get("reply_count")),
                        followers=None,  # LIHKG exposes no follower counts
                        author=row.get("author"),
                        url=row.get("thread_url"),
                    )
                )
        return posts


class NaverAdapter:
    """hgservices/naver-stock-discussion-scraper (종목토론실)."""

    kind = "naver"

    def build_input(self, exchange: Exchange, source: Source, now: datetime, days: int) -> Row:
        local_start = pd.Timestamp(now).tz_convert(exchange.timezone) - timedelta(days=days)
        return {
            "stocks": [a.code for a in exchange.assets],
            "dateFrom": local_start.strftime("%Y-%m-%d"),  # the actor reads this in Korea time
            "maxResults": source.max_items,
        }

    def normalize(self, rows: list[Row], name: str, exchange: Exchange) -> list[Post]:
        by_code = {a.code: a for a in exchange.assets}
        posts: list[Post] = []
        for row in rows:
            if row.get("type") != "post":  # "notice" rows carry errors, not posts
                continue
            asset = by_code.get(str(row.get("stockCode", "")))
            text = _join(row.get("title"), row.get("text"))
            if asset is None or not text or not row.get("writtenAt") or not row.get("postId"):
                continue
            posts.append(
                Post(
                    id=f"naver:{row['postId']}",
                    source=self.kind,
                    exchange=name,
                    ticker=asset.ticker,
                    ts=to_utc(row["writtenAt"], exchange.timezone),
                    text=text,
                    likes=_int(row.get("likes")),
                    views=_int(row.get("views")),
                    followers=None,
                    verified_holder=bool(row.get("isHolderVerified")),
                    author=row.get("author"),
                    url=row.get("url"),
                )
            )
        return posts


class TelegramAdapter:
    """automation-lab/telegram-scraper. One message can mention several assets."""

    kind = "telegram"

    def build_input(self, exchange: Exchange, source: Source, now: datetime, days: int) -> Row:
        keywords = list(dict.fromkeys(t for a in exchange.assets for t in a.match_terms))
        return {
            "channels": source.live_channels,
            "maxMessages": source.max_items,
            "lastNDays": days,
            "keywords": keywords,
            "includeChannelInfo": True,
        }

    def normalize(self, rows: list[Row], name: str, exchange: Exchange) -> list[Post]:
        matcher = AssetMatcher(exchange.assets)
        messages = [r for r in rows if r.get("rowType") == "message"]
        subscribers = self._subscribers(rows, messages)
        posts: list[Post] = []
        for row in messages:
            text, channel = row.get("text"), str(row.get("channelUsername") or "")
            if not text or not row.get("date") or row.get("messageId") is None:
                continue
            for asset in matcher.match(text):
                posts.append(
                    Post(
                        id=f"telegram:{channel}:{row['messageId']}:{asset.ticker}",
                        source=self.kind,
                        exchange=name,
                        ticker=asset.ticker,
                        ts=to_utc(row["date"], "UTC"),
                        text=text,
                        likes=_int(row.get("totalReactions")),
                        replies=_int(row.get("commentCount")),
                        views=_int(row.get("views")),
                        followers=subscribers.get(channel.casefold()),
                        author=channel or None,
                        url=row.get("url"),
                    )
                )
        return posts

    @staticmethod
    def _subscribers(rows: list[Row], messages: list[Row]) -> dict[str, int]:
        """Channel subscribers from profile rows, keyed by lower-cased username."""
        channels = {str(m.get("channelUsername") or "").casefold() for m in messages} - {""}
        out: dict[str, int] = {}
        for row in rows:
            if row.get("rowType") != "profile" or row.get("subscribers") is None:
                continue
            username = row.get("channelUsername") or row.get("username")
            if username:
                out[str(username).lstrip("@").casefold()] = _int(row["subscribers"])
            elif len(channels) == 1:  # profile row without a username, single channel run
                out[next(iter(channels))] = _int(row["subscribers"])
        return out


ADAPTERS = {a.kind: a for a in (LihkgAdapter(), NaverAdapter(), TelegramAdapter())}


# --------------------------------------------------------------------------- ingestor


class SocialIngestor:
    """Runs every configured source; a failing source becomes a warning, not a crash."""

    def __init__(
        self,
        runner: ActorRunner | None,
        config: AppConfig,
        raw_dir: Path | None = None,
        from_cache: bool = False,
    ) -> None:
        self._runner = runner
        self._config = config
        self._raw_dir = raw_dir
        self._from_cache = from_cache

    def _rows(self, label: str, actor_id: str, run_input: Row) -> list[Row]:
        """Raw rows from the actor, saved to ``raw_dir``; or the saved rows with ``from_cache``."""
        path = self._raw_dir / f"{label.replace('/', '_')}.json" if self._raw_dir else None
        if self._from_cache:
            if path is None or not path.exists():
                raise FileNotFoundError(f"no cached rows at {path}; run once without --from-cache")
            return json.loads(path.read_text(encoding="utf-8"))
        if self._runner is None:
            raise RuntimeError("APIFY_TOKEN is not set")
        rows = self._runner.run(actor_id, run_input)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rows, ensure_ascii=False, default=str), encoding="utf-8")
        return rows

    def fetch(self, now: datetime) -> tuple[list[Post], list[str]]:
        days = self._config.lookback_days
        start = now - timedelta(days=days)
        posts: dict[str, Post] = {}
        warnings: list[str] = []
        for name, exchange in self._config.exchanges.items():
            for source in exchange.sources:
                label = f"{name}/{source.kind}"
                adapter = ADAPTERS[source.kind]
                if source.kind == "telegram" and not source.live_channels:
                    warnings.append(
                        f"{label}: skipped, no Telegram channels configured "
                        "(replace the REPLACE_ME placeholders in config/assets.yaml)"
                    )
                    continue
                try:
                    rows = self._rows(
                        label, source.actor_id, adapter.build_input(exchange, source, now, days)
                    )
                    found = adapter.normalize(rows, name, exchange)
                except Exception as exc:  # noqa: BLE001 - any source failure is non-fatal
                    warnings.append(f"{label}: failed ({type(exc).__name__}: {exc})")
                    continue
                kept = [p for p in found if start <= p.ts <= now]
                if not kept:
                    warnings.append(f"{label}: returned no posts inside the {days}-day window")
                for post in kept:
                    posts.setdefault(post.id, post)
        return sorted(posts.values(), key=lambda p: p.ts), warnings
