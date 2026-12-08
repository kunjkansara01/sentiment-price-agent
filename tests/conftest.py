"""Shared fixtures and small builders. Every test runs offline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from sentiment_agent.analysis.features import FEATURES, NEWS_COLUMNS, POST_COLUMNS
from sentiment_agent.config import AppConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config() -> AppConfig:
    return load_config(ROOT / "config" / "assets.yaml")


def make_bars(n: int, start: str = "2026-11-10 01:00", closes: Any = None) -> pd.DataFrame:
    """``n`` consecutive hourly bars in UTC."""
    starts = pd.date_range(start, periods=n, freq="h", tz="UTC")
    close = np.asarray(closes if closes is not None else 100 + np.arange(n) * 0.5, dtype=float)
    return pd.DataFrame(
        {
            "bar_start": starts,
            "bar_end": starts + pd.Timedelta(hours=1),
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": 1000.0 + np.arange(n),
        }
    )


def make_posts(rows: list[dict[str, Any]]) -> pd.DataFrame:
    defaults = {
        "ticker": "0700.HK", "exchange": "HKEX", "source": "lihkg", "role": "forum",
        "text": "", "url": None, "sentiment": 0.0, "direction": "neutral", "position": "none",
        "support": [], "resistance": [], "weight": 1.0, "verified_holder": False,
    }  # fmt: skip
    full = [{**defaults, "id": f"p{i}", **row} for i, row in enumerate(rows)]
    frame = pd.DataFrame(full, columns=POST_COLUMNS)
    if len(frame):
        frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    return frame


def make_news(rows: list[dict[str, Any]]) -> pd.DataFrame:
    full = [
        {"id": f"n{i}", "ticker": "0700.HK", "title": "t", "url": None, "sentiment": 0.0, **row}
        for i, row in enumerate(rows)
    ]
    frame = pd.DataFrame(full, columns=NEWS_COLUMNS)
    if len(frame):
        frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    return frame


def make_panel(
    n_times: int = 120, tickers: int = 5, effect: float = 0.0, noise: float = 0.003, seed: int = 0
) -> pd.DataFrame:
    """A pooled panel where ``target = effect * sent_w + noise``."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-11-01", periods=n_times, freq="h", tz="UTC")
    frames = []
    for k in range(tickers):
        frame = pd.DataFrame(rng.normal(size=(n_times, len(FEATURES))), columns=FEATURES)
        frame["target"] = effect * frame["sent_w"] + rng.normal(0, noise, n_times)
        frame["bar_end"] = times
        frame["bar_start"] = times - pd.Timedelta(hours=1)
        frame["close"] = 100.0 + k
        frame["ticker"] = f"T{k}"
        frame["exchange"] = "X"
        frame["mentions"] = 1.0
        frame["in_window"] = True
        frame.loc[n_times - 1, "target"] = np.nan  # the latest bar has no label yet
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["bar_end", "ticker"], kind="stable").reset_index(drop=True)
