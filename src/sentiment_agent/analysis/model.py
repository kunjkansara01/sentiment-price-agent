"""Walk-forward validation, the n+1 prediction and the prediction log.

Validation is an expanding walk-forward over a pooled panel, split on time.
Hyper-parameters are fixed up front: nothing is tuned on test folds. A model is
only "credited" (used for the forecast) when its out-of-sample absolute error
is lower than the naive "price unchanged" baseline by a statistically
meaningful margin; otherwise the forecast is the naive one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sentiment_agent.analysis.features import FEATURES

NAIVE = "naive"
T_CRITICAL = 1.645  # one-sided 5% for the paired error-difference test
MIN_TRAIN_FRACTION = 0.4

MODELS: dict[str, Callable[[], Any]] = {
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    "gbr": lambda: GradientBoostingRegressor(
        n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0
    ),
}
LOG_COLUMNS = [
    "run_ts", "exchange", "ticker", "interval", "bar_end", "last_close",
    "pred_return", "pred_price", "model",
]  # fmt: skip
CHECK_COLUMNS = [
    *LOG_COLUMNS, "actual_bar_end", "actual_close", "error_pct", "naive_error_pct",
    "direction_hit",
]  # fmt: skip
PREDICTION_COLUMNS = ["exchange", "ticker", "bar_end", "last_close", "pred_return",
                      "pred_price", "model"]  # fmt: skip


@dataclass
class ModelScore:
    name: str
    mae_pct: float
    rmse_pct: float
    directional_accuracy: float | None  # None when the model never predicts a move
    skill_pct: float  # MAE improvement over naive, in percent
    t_stat: float | None
    credited: bool


@dataclass
class Validation:
    selected: str = NAIVE
    n_rows: int = 0
    n_test_rows: int = 0
    scores: list[ModelScore] = field(default_factory=list)
    folds: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- validation


def training_rows(panel: pd.DataFrame) -> pd.DataFrame:
    """Labelled bars inside the social window, in time order."""
    if panel.empty:
        return panel
    rows = panel[panel["in_window"].astype(bool) & panel["target"].notna()]
    return rows.sort_values("bar_end", kind="stable").reset_index(drop=True)


def walk_forward_folds(
    times: pd.Series, n_folds: int, min_train_fraction: float = MIN_TRAIN_FRACTION
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding folds split on unique timestamps: train is strictly before test."""
    unique = np.sort(times.unique())
    first_test = int(len(unique) * min_train_fraction)
    n_folds = min(n_folds, len(unique) - first_test)
    if first_test < 1 or n_folds < 1:
        return []
    values = times.to_numpy()
    folds = []
    for block in np.array_split(unique[first_test:], n_folds):
        train = np.flatnonzero(values < block[0])
        test = np.flatnonzero((values >= block[0]) & (values <= block[-1]))
        folds.append((train, test))
    return folds


def _error_pct(pred_return: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Predicted price over actual price minus one, in percent."""
    return (np.exp(pred_return - target) - 1.0) * 100.0


def _score(name: str, pred: np.ndarray, target: np.ndarray) -> ModelScore:
    err, naive_err = _error_pct(pred, target), _error_pct(np.zeros_like(target), target)
    mae, naive_mae = float(np.abs(err).mean()), float(np.abs(naive_err).mean())
    moved = (pred != 0) & (target != 0)
    hit = float((np.sign(pred[moved]) == np.sign(target[moved])).mean()) if moved.any() else None
    t_stat = None
    if name != NAIVE:
        diff = np.abs(naive_err) - np.abs(err)
        spread = diff.std(ddof=1) if len(diff) > 1 else 0.0
        t_stat = float(diff.mean() / (spread / np.sqrt(len(diff)))) if spread > 0 else 0.0
    skill = (1.0 - mae / naive_mae) * 100.0 if naive_mae > 0 else 0.0
    return ModelScore(
        name=name,
        mae_pct=mae,
        rmse_pct=float(np.sqrt((err**2).mean())),
        directional_accuracy=hit,
        skill_pct=skill,
        t_stat=t_stat,
        credited=bool(t_stat is not None and skill > 0 and t_stat > T_CRITICAL),
    )


def validate(panel: pd.DataFrame, n_folds: int = 4) -> Validation:
    rows = training_rows(panel)
    folds = walk_forward_folds(rows["bar_end"], n_folds) if len(rows) else []
    result = Validation(n_rows=len(rows))
    if not folds:
        result.notes.append("Not enough labelled bars for walk-forward validation.")
        return result

    x, y = rows[FEATURES].to_numpy(float), rows["target"].to_numpy(float)
    predictions = {name: np.full(len(rows), np.nan) for name in MODELS}
    tested = np.zeros(len(rows), dtype=bool)
    for train, test in folds:
        tested[test] = True
        for name, make in MODELS.items():
            predictions[name][test] = make().fit(x[train], y[train]).predict(x[test])
        result.folds.append(
            {
                "train_rows": len(train),
                "test_rows": len(test),
                "train_end": rows["bar_end"].iloc[train[-1]].isoformat(),
                "test_start": rows["bar_end"].iloc[test[0]].isoformat(),
                "test_end": rows["bar_end"].iloc[test[-1]].isoformat(),
            }
        )

    result.n_test_rows = int(tested.sum())
    result.scores = [_score(NAIVE, np.zeros(tested.sum()), y[tested])]
    result.scores += [_score(name, pred[tested], y[tested]) for name, pred in predictions.items()]
    credited = [s for s in result.scores if s.credited]
    if credited:
        best = min(credited, key=lambda s: s.mae_pct)
        result.selected = best.name
        result.notes.append(
            f"{best.name} beat the naive baseline out of sample (MAE {best.mae_pct:.3f}% vs "
            f"{result.scores[0].mae_pct:.3f}%, skill {best.skill_pct:+.1f}%, t={best.t_stat:.2f}) "
            "and is used for the n+1 forecast."
        )
    else:
        result.notes.append(
            "No model beat the naive 'price unchanged' baseline out of sample by a meaningful "
            "margin, so the n+1 forecast is the last price. Sentiment added no measurable "
            "predictive value in this window."
        )
    result.notes.append(
        f"{len(folds)} expanding walk-forward folds over {len(rows)} pooled bars "
        f"({result.n_test_rows} out-of-sample). The t-statistic is a paired test on absolute "
        "errors and ignores autocorrelation, so treat it as indicative."
    )
    return result


# --------------------------------------------------------------------------- prediction


def predict_next(panel: pd.DataFrame, model_name: str = NAIVE) -> pd.DataFrame:
    """Forecast the next bar's close for the latest bar of every ticker."""
    if panel.empty:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    latest = panel.sort_values("bar_end", kind="stable").groupby("ticker").tail(1)
    pred_return = np.zeros(len(latest))
    if model_name != NAIVE:
        train = training_rows(panel)
        model = MODELS[model_name]().fit(train[FEATURES].to_numpy(float), train["target"])
        pred_return = model.predict(latest[FEATURES].to_numpy(float))
    out = latest[["exchange", "ticker", "bar_end"]].copy()
    out["last_close"] = latest["close"].to_numpy(float)
    out["pred_return"] = pred_return
    out["pred_price"] = out["last_close"] * np.exp(pred_return)
    out["model"] = model_name
    return out.sort_values("ticker").reset_index(drop=True)


# --------------------------------------------------------------------------- prediction log


def load_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.read_csv(path, dtype={"ticker": str})
    log["bar_end"] = pd.to_datetime(log["bar_end"], utc=True)
    return log


def append_predictions(
    path: Path, predictions: pd.DataFrame, run_ts: datetime, interval: str
) -> pd.DataFrame:
    """Add this run's forecasts to the log. A bar that is already logged keeps its
    first forecast, so re-running cannot overwrite a prediction after the fact."""
    new = predictions.assign(run_ts=run_ts.isoformat(), interval=interval)[LOG_COLUMNS]
    old = load_predictions(path)
    log = new if old.empty else pd.concat([old, new], ignore_index=True)
    log["bar_end"] = pd.to_datetime(log["bar_end"], utc=True)
    log = log.drop_duplicates(["ticker", "interval", "bar_end"], keep="first")
    path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(path, index=False)
    return log.reset_index(drop=True)


def score_predictions(log: pd.DataFrame, bars: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Score logged forecasts whose next bar has closed. Unresolved ones are left out."""
    rows = []
    for record in log.to_dict("records"):
        ticker_bars = bars.get(record["ticker"])
        if ticker_bars is None or ticker_bars.empty:
            continue
        later = ticker_bars[ticker_bars["bar_end"] > record["bar_end"]]
        if later.empty:
            continue  # the n+1 bar has not closed yet
        actual = float(later["close"].iloc[0])
        move = actual - record["last_close"]
        called = np.sign(record["pred_return"])
        rows.append(
            {
                **record,
                "actual_bar_end": later["bar_end"].iloc[0],
                "actual_close": actual,
                "error_pct": (record["pred_price"] / actual - 1.0) * 100.0,
                "naive_error_pct": (record["last_close"] / actual - 1.0) * 100.0,
                "direction_hit": bool(called == np.sign(move)) if called and move else None,
            }
        )
    return pd.DataFrame(rows, columns=CHECK_COLUMNS)


def summarize_checks(checks: pd.DataFrame) -> dict[str, Any]:
    if checks.empty:
        return {"resolved": 0}
    hits = checks["direction_hit"].dropna()
    return {
        "resolved": int(len(checks)),
        "mae_pct": float(checks["error_pct"].abs().mean()),
        "naive_mae_pct": float(checks["naive_error_pct"].abs().mean()),
        "directional_calls": int(len(hits)),
        "directional_accuracy": float(hits.astype(bool).mean()) if len(hits) else None,
    }
