"""News ingestion with Exa (exa.com)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from sentiment_agent.config import AppConfig, Asset
from sentiment_agent.models import NewsItem, to_utc

Row = dict[str, Any]


class NewsSearch(Protocol):
    def search(self, query: str, since: datetime, num_results: int) -> list[Row]:
        """Return rows with ``title``, ``url``, ``publishedDate`` and ``text``."""
        ...


class ExaSearch:
    """Thin wrapper over ``exa_py.Exa.search`` (exa-py 2.x returns contents from search)."""

    def __init__(self, api_key: str, client: Any | None = None) -> None:
        if client is None:
            from exa_py import Exa

            client = Exa(api_key)
        self._client = client

    def search(self, query: str, since: datetime, num_results: int) -> list[Row]:
        response = self._client.search(
            query,
            num_results=num_results,
            start_published_date=since.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
            category="news",
            contents={"text": {"max_characters": 1000}},
        )
        return [
            {
                "title": getattr(r, "title", None),
                "url": getattr(r, "url", None),
                "publishedDate": getattr(r, "published_date", None),
                "text": getattr(r, "text", None),
            }
            for r in response.results
        ]


def normalize_news(rows: list[Row], asset: Asset, start: datetime, now: datetime) -> list[NewsItem]:
    """Keep dated items inside the window. Undated news cannot be aligned safely."""
    items: dict[str, NewsItem] = {}
    for row in rows:
        title, published = row.get("title"), row.get("publishedDate")
        if not title or not published:
            continue
        try:
            ts = to_utc(published, "UTC")
        except (ValueError, TypeError):
            continue
        if not start <= ts <= now:
            continue
        key = hashlib.sha1(f"{asset.ticker}|{row.get('url') or title}".encode()).hexdigest()[:16]
        items.setdefault(
            key,
            NewsItem(
                id=f"news:{key}",
                ticker=asset.ticker,
                ts=ts,
                title=str(title),
                text=str(row.get("text") or ""),
                url=row.get("url"),
            ),
        )
    return list(items.values())


class NewsIngestor:
    def __init__(
        self,
        search: NewsSearch | None,
        config: AppConfig,
        raw_dir: Path | None = None,
        from_cache: bool = False,
    ) -> None:
        self._search = search
        self._config = config
        self._raw_dir = raw_dir
        self._from_cache = from_cache

    def _rows(self, asset: Asset, start: datetime) -> list[Row]:
        """Raw rows from the search, saved to ``raw_dir``; or the saved rows with ``from_cache``."""
        path = self._raw_dir / f"news_{asset.ticker}.json" if self._raw_dir else None
        if self._from_cache:
            if path is None or not path.exists():
                raise FileNotFoundError(f"no cached rows at {path}; run once without --from-cache")
            return json.loads(path.read_text(encoding="utf-8"))
        if self._search is None:
            raise RuntimeError("EXA_API_KEY is not set")
        query = f"{asset.name} ({asset.ticker}) stock news"
        rows = self._search.search(query, start, self._config.news.results_per_asset)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rows, ensure_ascii=False, default=str), encoding="utf-8")
        return rows

    def fetch(self, now: datetime) -> tuple[list[NewsItem], list[str]]:
        start = now - timedelta(days=self._config.lookback_days)
        news: list[NewsItem] = []
        warnings: list[str] = []
        for _, _, asset in self._config.assets():
            try:
                rows = self._rows(asset, start)
            except Exception as exc:  # noqa: BLE001 - news is optional
                warnings.append(f"news/{asset.ticker}: failed ({type(exc).__name__}: {exc})")
                continue
            news.extend(normalize_news(rows, asset, start, now))
        return news, warnings
