"""Support and resistance: from price swings, and from what the crowd says."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def swing_points(values: np.ndarray, order: int = 3, kind: str = "low") -> list[float]:
    """Local extremes: lower (or higher) than the ``order`` bars on each side."""
    points = []
    for i in range(order, len(values) - order):
        window = values[i - order : i + order + 1]
        extreme = window.min() if kind == "low" else window.max()
        if values[i] == extreme:
            points.append(float(values[i]))
    return points


def technical_levels(bars: pd.DataFrame, order: int = 3) -> tuple[float | None, float | None]:
    """Nearest swing low below and swing high above the last close."""
    if bars.empty:
        return None, None
    price = float(bars["close"].iloc[-1])
    lows = bars["low"].to_numpy(float)
    highs = bars["high"].to_numpy(float)
    below = [v for v in [*swing_points(lows, order, "low"), lows.min()] if v < price]
    above = [v for v in [*swing_points(highs, order, "high"), highs.max()] if v > price]
    return (max(below) if below else None, min(above) if above else None)


def crowd_level(
    mentions: Iterable[float], price: float, tolerance: float = 0.01, band: float = 0.3
) -> tuple[float | None, int]:
    """The most-mentioned level: cluster mentions within ``tolerance`` of each other.

    Mentions further than ``band`` from the price are dropped as noise (typos,
    share counts, other tickers). Returns ``(level, number of mentions)``.
    """
    values = sorted(v for v in mentions if price > 0 and abs(v / price - 1) <= band)
    if not values:
        return None, 0
    clusters: list[list[float]] = [[values[0]]]
    for value in values[1:]:
        if value <= clusters[-1][0] * (1 + tolerance):
            clusters[-1].append(value)
        else:
            clusters.append([value])
    best = max(clusters, key=len)
    return float(np.mean(best)), len(best)
