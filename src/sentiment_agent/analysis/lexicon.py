"""Keyword sentiment for Cantonese/Chinese, Korean and English.

This is the offline fallback for the LLM analyzer. It is deliberately simple:
count bullish and bearish terms, look for stated positions, and pull price
levels that follow a support/resistance word.
"""

from __future__ import annotations

import re

from sentiment_agent.models import Signal

BULLISH = [
    # Cantonese / Chinese
    "看好", "睇好", "買入", "买入", "入貨", "上車", "爆升", "升穿", "突破", "反彈", "反弹",
    "大升", "利好", "抄底", "加倉", "加仓", "強勢", "强势", "新高", "增持", "起飛", "牛",
    # Korean
    "매수", "상승", "급등", "떡상", "호재", "반등", "돌파", "가즈아", "강세", "신고가",
    "저평가", "오른다", "상한가",
    # English
    "bullish", "buy", "buying", "long", "rally", "rallies", "surge", "surges", "soar",
    "soars", "breakout", "upgrade", "upgrades", "beat", "beats", "strong", "moon",
    "undervalued", "rebound", "rebounds", "gain", "gains", "growth", "outperform",
    "record high", "jump", "jumps",
]  # fmt: skip

BEARISH = [
    "看淡", "睇淡", "沽", "跌穿", "暴跌", "大跌", "插水", "利淡", "走貨", "止蝕", "止损",
    "弱勢", "弱势", "新低", "減持", "减持", "做空", "崩盤", "崩盘", "下跌", "蟹", "熊",
    "매도", "하락", "급락", "떡락", "악재", "폭락", "손절", "약세", "신저가", "고평가",
    "물렸", "내린다", "하한가",
    "bearish", "sell", "selling", "short", "crash", "crashes", "plunge", "plunges", "drop",
    "drops", "dump", "downgrade", "downgrades", "miss", "misses", "weak", "overvalued",
    "slump", "slumps", "fall", "falls", "loss", "losses", "underperform", "concern",
    "concerns", "slide", "slides",
]  # fmt: skip

LONG_TERMS = [
    "買咗", "买了", "入咗", "已買入", "已买入", "上咗車", "持有", "揸住", "加倉", "加仓", "好倉",
    "매수했", "샀", "보유", "풀매수", "들고",
    "i bought", "i'm long", "im long", "i am long", "holding", "my long", "bought",
]  # fmt: skip

SHORT_TERMS = [
    "沽空", "短倉", "淡倉", "做空", "空單",
    "공매도", "숏쳤", "숏 잡", "숏포지션",
    "i'm short", "im short", "i am short", "shorted", "shorting", "my short",
]  # fmt: skip

DIRECTION_THRESHOLD = 0.15


def _compile(terms: list[str]) -> re.Pattern[str]:
    parts = []
    for term in sorted(terms, key=len, reverse=True):
        escaped = re.escape(term)
        parts.append(rf"\b{escaped}\b" if term.isascii() else escaped)
    return re.compile("|".join(parts), re.I)


_BULL, _BEAR = _compile(BULLISH), _compile(BEARISH)
_LONG, _SHORT = _compile(LONG_TERMS), _compile(SHORT_TERMS)

_NUMBER = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\d.,]*\s*%)"
_GAP = r"[^\d\n]{0,12}?"
_SUPPORT = re.compile(
    r"(?:支持位|支撐位|支撑位|支持|支撐|支撑|support|지지선|지지)" + _GAP + _NUMBER, re.I
)
_RESISTANCE = re.compile(
    r"(?:阻力位|阻力|壓力位|压力位|resistance|저항선|저항)" + _GAP + _NUMBER, re.I
)


def direction_of(score: float) -> str:
    if score > DIRECTION_THRESHOLD:
        return "bullish"
    if score < -DIRECTION_THRESHOLD:
        return "bearish"
    return "neutral"


def score_text(text: str) -> float:
    """(bullish - bearish) / (bullish + bearish) term counts, 0 when nothing matches."""
    bull, bear = len(_BULL.findall(text)), len(_BEAR.findall(text))
    return (bull - bear) / (bull + bear) if bull + bear else 0.0


def detect_position(text: str) -> str:
    longs, shorts = len(_LONG.findall(text)), len(_SHORT.findall(text))
    if longs > shorts:
        return "long"
    if shorts > longs:
        return "short"
    return "none"


def _levels(pattern: re.Pattern[str], text: str) -> list[float]:
    return [float(m.group(1).replace(",", "")) for m in pattern.finditer(text)]


def extract_levels(text: str) -> tuple[list[float], list[float]]:
    """Numbers that follow a support / resistance word, e.g. ``지지선 75,000``."""
    return _levels(_SUPPORT, text), _levels(_RESISTANCE, text)


def analyze_text(text: str) -> Signal:
    score = score_text(text)
    support, resistance = extract_levels(text)
    return Signal(
        sentiment=score,
        direction=direction_of(score),
        position=detect_position(text),
        support=support,
        resistance=resistance,
        engine="lexicon",
    )
