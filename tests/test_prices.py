from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from sentiment_agent.config import AppConfig
from sentiment_agent.ingest.prices import BAR_COLUMNS, YFinanceSource, fetch_bars, to_bars

LATER = datetime(2026, 12, 1, tzinfo=timezone.utc)


def raw(index: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(index)
    values = [100.0 + i for i in range(n)]
    return pd.DataFrame(
        {"Open": values, "High": values, "Low": values, "Close": values, "Volume": [10] * n},
        index=index,
    )


def local_ends(bars: pd.DataFrame, tz: str) -> list[str]:
    return bars["bar_end"].dt.tz_convert(tz).dt.strftime("%H:%M").tolist()


def test_intraday_bar_end_hong_kong() -> None:
    index = pd.DatetimeIndex(
        [f"2026-11-18 {t}" for t in ("09:30", "10:30", "11:30", "13:00", "14:00", "15:00")],
        tz="Asia/Hong_Kong",
    )
    bars = to_bars(raw(index), "1h", "Asia/Hong_Kong", "16:00", LATER)
    assert list(bars.columns) == BAR_COLUMNS
    assert str(bars["bar_end"].dt.tz) == "UTC"
    # start + 1h, except 11:30 (lunch) keeps +1h and 15:00 is capped by the 16:00 close
    assert local_ends(bars, "Asia/Hong_Kong") == ["10:30", "11:30", "12:30", "14:00", "15:00",
                                                  "16:00"]  # fmt: skip
    assert bars["bar_start"].iloc[0] == pd.Timestamp("2026-11-18 01:30", tz="UTC")
    assert (bars["bar_end"].iloc[:-1].to_numpy() <= bars["bar_start"].iloc[1:].to_numpy()).all()


def test_last_korean_bar_is_capped_at_the_session_close() -> None:
    index = pd.DatetimeIndex(["2026-11-18 14:00", "2026-11-18 15:00"], tz="Asia/Seoul")
    bars = to_bars(raw(index), "1h", "Asia/Seoul", "15:30", LATER)
    assert local_ends(bars, "Asia/Seoul") == ["15:00", "15:30"]


def test_unfinished_bar_is_dropped() -> None:
    index = pd.DatetimeIndex(["2026-11-18 13:00", "2026-11-18 14:00"], tz="Asia/Hong_Kong")
    now = datetime(2026, 11, 18, 6, 30, tzinfo=timezone.utc)  # 14:30 in Hong Kong
    bars = to_bars(raw(index), "1h", "Asia/Hong_Kong", "16:00", now)
    assert local_ends(bars, "Asia/Hong_Kong") == ["14:00"]


def test_naive_intraday_index_is_read_in_exchange_time() -> None:
    bars = to_bars(raw(pd.DatetimeIndex(["2026-11-18 09:00"])), "1h", "Asia/Seoul", "15:30", LATER)
    assert bars["bar_start"].iloc[0] == pd.Timestamp("2026-11-18 00:00", tz="UTC")


def test_daily_bar_end_is_the_local_session_close() -> None:
    bars = to_bars(
        raw(pd.DatetimeIndex(["2026-11-17", "2026-11-18"])), "1d", "Asia/Hong_Kong", "16:00", LATER
    )
    assert bars["bar_end"].tolist() == [
        pd.Timestamp("2026-11-17 08:00", tz="UTC"),
        pd.Timestamp("2026-11-18 08:00", tz="UTC"),
    ]
    # Before today's close, today's daily bar is not final and must not be used.
    now = datetime(2026, 11, 18, 7, 0, tzinfo=timezone.utc)
    assert len(to_bars(raw(pd.DatetimeIndex(["2026-11-17", "2026-11-18"])), "1d",
                       "Asia/Hong_Kong", "16:00", now)) == 1  # fmt: skip


def test_empty_and_dirty_input() -> None:
    assert list(to_bars(pd.DataFrame(), "1h", "Asia/Seoul", "15:30", LATER).columns) == BAR_COLUMNS
    assert to_bars(None, "1h", "Asia/Seoul", "15:30", LATER).empty
    frame = raw(pd.DatetimeIndex(["2026-11-18 10:00", "2026-11-18 09:00", "2026-11-18 10:00"],
                                 tz="Asia/Seoul"))  # fmt: skip
    frame.iloc[1, frame.columns.get_loc("Close")] = float("nan")
    bars = to_bars(frame, "1h", "Asia/Seoul", "15:30", LATER)
    assert len(bars) == 1 and bars["close"].iloc[0] == 102.0  # NaN dropped, duplicate keeps last


class FakeSource:
    def __init__(self) -> None:
        self.calls = []

    def history(self, ticker, start, end, interval):
        self.calls.append((ticker, start, end, interval))
        return raw(pd.DatetimeIndex(["2026-11-18 09:00"], tz="Asia/Seoul"))


def test_fetch_bars_requests_window_plus_warmup(config: AppConfig) -> None:
    source = FakeSource()
    now = datetime(2026, 11, 19, tzinfo=timezone.utc)
    bars = fetch_bars(source, "005930.KS", config.exchanges["KRX"], "1h", now, 10)
    ticker, start, end, interval = source.calls[0]
    assert (ticker, interval) == ("005930.KS", "1h")
    assert (now - start).days == 30 and end > now
    assert len(bars) == 1


def test_yfinance_source_is_a_thin_wrapper() -> None:
    seen = {}

    class FakeTicker:
        def __init__(self, symbol: str) -> None:
            seen["symbol"] = symbol

        def history(self, **kwargs):
            seen.update(kwargs)
            return "frame"

    start, end = datetime(2026, 11, 1), datetime(2026, 11, 2)
    assert YFinanceSource(FakeTicker).history("0700.HK", start, end, "1h") == "frame"
    assert seen == {"symbol": "0700.HK", "start": start, "end": end, "interval": "1h",
                    "auto_adjust": True}  # fmt: skip
