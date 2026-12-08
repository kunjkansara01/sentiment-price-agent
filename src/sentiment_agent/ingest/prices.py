"""Price bars. Every bar gets ``bar_end``: the UTC time its close became known."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any, Protocol

import pandas as pd

from sentiment_agent.config import Exchange

INTERVALS = {"1h": pd.Timedelta(hours=1), "1d": pd.Timedelta(days=1)}
# Extra history before the social window so rolling features are warmed up.
WARMUP_DAYS = {"1h": 20, "1d": 120}
BAR_COLUMNS = ["bar_start", "bar_end", "open", "high", "low", "close", "volume"]


class PriceSource(Protocol):
    def history(
        self, ticker: str, start: datetime, end: datetime, interval: str
    ) -> pd.DataFrame: ...


class YFinanceSource:
    """Thin wrapper over ``yfinance.Ticker(...).history``."""

    def __init__(self, ticker_factory: Callable[[str], Any] | None = None) -> None:
        if ticker_factory is None:
            import yfinance

            ticker_factory = yfinance.Ticker
        self._factory = ticker_factory

    def history(self, ticker: str, start: datetime, end: datetime, interval: str) -> pd.DataFrame:
        return self._factory(ticker).history(
            start=start, end=end, interval=interval, auto_adjust=True
        )


def _naive_utc(index: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(index.tz_convert("UTC").tz_localize(None))


def to_bars(
    raw: pd.DataFrame | None, interval: str, tz: str, session_close: str, now: datetime
) -> pd.DataFrame:
    """Turn a yfinance-style OHLCV frame into bars with UTC ``bar_start``/``bar_end``.

    * intraday: ``bar_end = start + interval``, capped at the session close and at
      the next bar's start (the last bar of a session can be shorter);
    * daily: ``bar_end`` is the local session close of that date.

    Bars that have not finished by ``now`` are dropped: their close is not known yet.
    A naive index is read in the exchange timezone.
    """
    if raw is None or raw.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    raw = raw.dropna(subset=["Close"])
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    local = pd.DatetimeIndex(raw.index)
    local = local.tz_localize(tz) if local.tz is None else local.tz_convert(tz)

    hours, minutes = (int(x) for x in session_close.split(":"))
    session_end = local.normalize() + pd.Timedelta(hours=hours, minutes=minutes)
    start = _naive_utc(local)
    if interval == "1d":
        end = _naive_utc(session_end)
    else:
        close = _naive_utc(session_end)
        candidates = pd.DataFrame(
            {
                "full": start + INTERVALS[interval],
                "session": close.where(close > start),  # ignore closes already passed
                "next": start.shift(-1),
            }
        )
        end = candidates.min(axis=1)

    bars = pd.DataFrame(
        {
            "bar_start": start.dt.tz_localize("UTC"),
            "bar_end": end.dt.tz_localize("UTC"),
            "open": raw["Open"].to_numpy(dtype=float),
            "high": raw["High"].to_numpy(dtype=float),
            "low": raw["Low"].to_numpy(dtype=float),
            "close": raw["Close"].to_numpy(dtype=float),
            "volume": raw["Volume"].to_numpy(dtype=float),
        }
    )
    return bars[bars["bar_end"] <= pd.Timestamp(now)].reset_index(drop=True)


def fetch_bars(
    source: PriceSource,
    ticker: str,
    exchange: Exchange,
    interval: str,
    now: datetime,
    lookback_days: int,
) -> pd.DataFrame:
    start = now - timedelta(days=lookback_days + WARMUP_DAYS[interval])
    raw = source.history(ticker, start, now + timedelta(days=1), interval)
    return to_bars(raw, interval, exchange.timezone, exchange.session_close, now)
