from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from conftest import make_bars, make_panel
from sentiment_agent.analysis.model import (
    LOG_COLUMNS,
    NAIVE,
    append_predictions,
    load_predictions,
    predict_next,
    score_predictions,
    summarize_checks,
    training_rows,
    validate,
    walk_forward_folds,
)

RUN_TS = datetime(2026, 11, 12, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- folds


def test_folds_are_strictly_time_ordered_and_expanding() -> None:
    times = make_panel(n_times=50, tickers=3)["bar_end"]
    folds = walk_forward_folds(times, n_folds=4)
    assert len(folds) == 4
    previous_test_end, previous_train_size = None, 0
    for train, test in folds:
        assert times.iloc[train].max() < times.iloc[test].min()  # no overlap, no shuffling
        assert len(train) > previous_train_size  # expanding window
        if previous_test_end is not None:
            assert times.iloc[test].min() > previous_test_end
        previous_test_end, previous_train_size = times.iloc[test].max(), len(train)
    tested = np.concatenate([test for _, test in folds])
    assert len(set(tested)) == len(tested) == 3 * 30  # the last 60% of the timeline, once each
    # all tickers of one timestamp stay on the same side of every split
    for train, test in folds:
        assert not set(times.iloc[train]) & set(times.iloc[test])


def test_folds_with_too_little_data() -> None:
    assert walk_forward_folds(pd.Series(pd.to_datetime(["2026-11-01"], utc=True)), 4) == []
    few = pd.Series(pd.date_range("2026-11-01", periods=4, freq="h", tz="UTC"))
    assert len(walk_forward_folds(few, 4)) == 3  # never more folds than test timestamps


def test_training_rows_keep_only_labelled_bars_inside_the_window() -> None:
    panel = make_panel(n_times=10, tickers=2)
    panel.loc[panel["bar_end"] < panel["bar_end"].unique()[3], "in_window"] = False
    rows = training_rows(panel)
    assert len(rows) == 2 * (10 - 3 - 1)  # minus warm-up bars, minus the unlabelled last bar
    assert rows["target"].notna().all() and rows["in_window"].all()


# --------------------------------------------------------------------------- validation


def test_planted_signal_beats_naive() -> None:
    result = validate(make_panel(effect=0.004, seed=1), n_folds=4)
    assert result.selected != NAIVE
    best = next(s for s in result.scores if s.name == result.selected)
    naive = result.scores[0]
    assert best.credited and best.skill_pct > 5 and best.mae_pct < naive.mae_pct
    assert best.directional_accuracy > 0.6
    assert naive.name == NAIVE and naive.directional_accuracy is None and naive.skill_pct == 0
    assert len(result.folds) == 4 and result.n_test_rows == 5 * 72
    assert "beat the naive baseline" in result.notes[0]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pure_noise_is_not_credited(seed: int) -> None:
    result = validate(make_panel(effect=0.0, seed=seed), n_folds=4)
    assert result.selected == NAIVE
    assert not any(s.credited for s in result.scores)
    assert "No model beat the naive" in result.notes[0]


def test_validate_without_enough_rows() -> None:
    result = validate(make_panel(n_times=2, tickers=1))
    assert result.selected == NAIVE and result.scores == []
    assert "Not enough labelled bars" in result.notes[0]
    assert validate(make_panel().iloc[:0]).n_rows == 0


# --------------------------------------------------------------------------- prediction


def test_naive_prediction_is_the_last_close() -> None:
    preds = predict_next(make_panel(n_times=20, tickers=3), NAIVE)
    assert preds["ticker"].tolist() == ["T0", "T1", "T2"]
    assert (preds["pred_return"] == 0).all()
    assert preds["pred_price"].tolist() == preds["last_close"].tolist() == [100.0, 101.0, 102.0]
    assert predict_next(make_panel().iloc[:0]).empty


def test_model_prediction_uses_the_latest_bar_and_the_return_formula() -> None:
    panel = make_panel(effect=0.004, seed=1)
    preds = predict_next(panel, "ridge")
    assert len(preds) == 5 and (preds["bar_end"] == panel["bar_end"].max()).all()
    assert np.isfinite(preds["pred_return"]).all() and (preds["pred_return"] != 0).any()
    expected = preds["last_close"] * np.exp(preds["pred_return"])
    assert preds["pred_price"].tolist() == pytest.approx(expected.tolist())
    # the planted effect is positive, so the forecast follows the latest sentiment
    latest = panel.groupby("ticker").tail(1).sort_values("ticker")
    assert np.corrcoef(latest["sent_w"], preds["pred_return"])[0, 1] > 0.9


# --------------------------------------------------------------------------- prediction checks


def _prediction(ticker: str, bar_end: pd.Timestamp, last: float, ret: float) -> dict:
    return {"exchange": "X", "ticker": ticker, "bar_end": bar_end, "last_close": last,
            "pred_return": ret, "pred_price": last * math.exp(ret), "model": "ridge"}  # fmt: skip


def test_only_resolved_predictions_are_scored_and_the_maths_is_right(tmp_path) -> None:
    bars = make_bars(5, closes=[100, 100, 100, 101, 99])
    ends = bars["bar_end"]
    preds = pd.DataFrame(
        [
            _prediction("UP", ends.iloc[2], 100.0, math.log(1.02)),  # next close is 101
            _prediction("DOWN", ends.iloc[2], 100.0, -0.01),  # called down, went up
            _prediction("FLAT", ends.iloc[2], 100.0, 0.0),  # naive: no directional call
            _prediction("LATEST", ends.iloc[4], 99.0, 0.01),  # n+1 has not closed
            _prediction("NODATA", ends.iloc[2], 100.0, 0.01),
        ]
    )
    path = tmp_path / "log" / "predictions.csv"
    log = append_predictions(path, preds, RUN_TS, "1h")
    assert list(log.columns) == LOG_COLUMNS and path.exists()

    price_bars = {t: bars for t in ("UP", "DOWN", "FLAT", "LATEST")}
    checks = score_predictions(load_predictions(path), price_bars).set_index("ticker")
    assert set(checks.index) == {"UP", "DOWN", "FLAT"}  # unresolved and unknown are left out
    up = checks.loc["UP"]
    assert up["actual_close"] == 101.0 and up["actual_bar_end"] == ends.iloc[3]
    assert up["error_pct"] == pytest.approx((102 / 101 - 1) * 100)
    assert up["naive_error_pct"] == pytest.approx((100 / 101 - 1) * 100)
    assert up["direction_hit"] is True and checks.loc["DOWN", "direction_hit"] is False
    assert checks.loc["FLAT", "direction_hit"] is None
    assert checks.loc["FLAT", "error_pct"] == checks.loc["FLAT", "naive_error_pct"]

    stats = summarize_checks(checks.reset_index())
    assert stats["resolved"] == 3 and stats["directional_calls"] == 2
    assert stats["directional_accuracy"] == 0.5
    assert stats["naive_mae_pct"] == pytest.approx(abs(100 / 101 - 1) * 100)
    assert summarize_checks(checks.iloc[:0]) == {"resolved": 0}


def test_log_keeps_the_first_forecast_for_a_bar(tmp_path) -> None:
    path = tmp_path / "predictions.csv"
    bar_end = pd.Timestamp("2026-11-10 03:00", tz="UTC")
    append_predictions(path, pd.DataFrame([_prediction("A", bar_end, 100.0, 0.01)]), RUN_TS, "1h")
    later = pd.DataFrame(
        [
            _prediction("A", bar_end, 100.0, -0.05),  # same bar again: must not overwrite
            _prediction("A", bar_end + pd.Timedelta(hours=1), 101.0, 0.0),
        ]
    )
    log = append_predictions(path, later, RUN_TS, "1h")
    assert len(log) == 2 and log["pred_return"].tolist() == [0.01, 0.0]
    assert len(append_predictions(path, later, RUN_TS, "1d")) == 4  # other interval, other key
    assert load_predictions(tmp_path / "missing.csv").empty
