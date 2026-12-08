from __future__ import annotations

import pytest

from sentiment_agent.analysis.lexicon import (
    analyze_text,
    detect_position,
    direction_of,
    extract_levels,
    score_text,
)


@pytest.mark.parametrize(
    ("text", "direction"),
    [
        ("騰訊 爆升 睇好", "bullish"),
        ("隨時插水，睇淡", "bearish"),
        ("삼성전자 급등 호재", "bullish"),
        ("폭락이다 손절", "bearish"),
        ("Strong rally after the upgrade", "bullish"),
        ("Shares plunge after downgrade", "bearish"),
        ("今日天氣幾好", "neutral"),
        ("利好 but also 利淡", "neutral"),
    ],
)
def test_sentiment_direction(text: str, direction: str) -> None:
    signal = analyze_text(text)
    assert signal.direction == direction and signal.engine == "lexicon"
    assert -1.0 <= signal.sentiment <= 1.0


def test_score_is_a_balance_of_term_counts() -> None:
    assert score_text("rally rally crash") == pytest.approx(1 / 3)
    assert score_text("nothing here") == 0.0
    assert score_text("the buyer is here") == 0.0  # whole words only
    assert direction_of(0.1) == "neutral" and direction_of(-0.2) == "bearish"


@pytest.mark.parametrize(
    ("text", "position"),
    [
        ("我今朝入咗貨，揸住等", "long"),
        ("已經開咗淡倉", "short"),
        ("어제 풀매수했습니다, 보유 중", "long"),
        ("공매도 들어갑니다", "short"),
        ("I bought more today", "long"),
        ("I'm short here", "short"),
        ("睇好 但未入", "none"),
    ],
)
def test_position_detection(text: str, position: str) -> None:
    assert detect_position(text) == position


def test_level_extraction() -> None:
    assert extract_levels("지지선 75,000 저항선 80,500원") == ([75000.0], [80500.0])
    assert extract_levels("支持位 480.5，阻力位 520") == ([480.5], [520.0])
    assert extract_levels("Support at 1,234.5 and resistance near 1,300") == ([1234.5], [1300.0])
    assert extract_levels("支持 5% 升幅") == ([], [])  # a percentage is not a price level
    assert extract_levels("no levels 123") == ([], [])


def test_levels_and_position_end_up_in_the_signal() -> None:
    signal = analyze_text("騰訊 睇好，已買入。支持位 480，阻力位 520")
    assert signal.position == "long"
    assert signal.support == [480.0] and signal.resistance == [520.0]
