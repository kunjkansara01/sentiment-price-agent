"""Core records passed between pipeline stages."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator

Direction = Literal["bullish", "bearish", "neutral"]
Position = Literal["long", "short", "none"]


def to_utc(value: Any, tz: str) -> datetime:
    """Parse a timestamp and return an aware UTC datetime.

    Strings/datetimes without an offset are read in ``tz`` (the exchange
    timezone). Numbers are Unix epochs in seconds or milliseconds.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        unit = "ms" if abs(value) > 1e11 else "s"
        ts = pd.Timestamp(value, unit=unit, tz="UTC")
    else:
        ts = pd.Timestamp(value)
        if ts is pd.NaT:
            raise ValueError(f"not a timestamp: {value!r}")
        ts = ts.tz_localize(tz) if ts.tzinfo is None else ts
    return ts.tz_convert("UTC").floor("us").to_pydatetime()


def _require_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    return value.astimezone(timezone.utc)


class Post(BaseModel):
    id: str
    source: str
    exchange: str
    ticker: str
    ts: datetime
    text: str
    likes: int = 0
    reposts: int = 0
    replies: int = 0
    views: int = 0
    followers: int | None = None
    verified_holder: bool = False
    author: str | None = None
    url: str | None = None

    _utc = field_validator("ts")(_require_utc)


class NewsItem(BaseModel):
    id: str
    ticker: str
    ts: datetime
    title: str
    text: str = ""
    url: str | None = None

    _utc = field_validator("ts")(_require_utc)


class Signal(BaseModel):
    """What the sentiment engine extracted from one piece of text."""

    sentiment: float = Field(ge=-1.0, le=1.0)
    direction: Direction
    position: Position = "none"
    support: list[float] = []
    resistance: list[float] = []
    engine: Literal["llm", "lexicon"] = "lexicon"
