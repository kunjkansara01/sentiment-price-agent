"""End-to-end runs of the real graph on the synthetic world (no network, no tokens)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta

import pandas as pd
import pytest

from conftest import ROOT
from sentiment_agent import cli
from sentiment_agent.analysis.model import NAIVE
from sentiment_agent.analysis.sentiment import LexiconAnalyzer, LLMAnalyzer
from sentiment_agent.config import AppConfig, ModelConfig, Secrets
from sentiment_agent.graph import run_pipeline
from sentiment_agent.ingest.demo import DEMO_NOW, DemoActorRunner, DemoWorld, demo_config
from sentiment_agent.ingest.social import ApifyRunner


@pytest.fixture(scope="module")
def demo_run(config: AppConfig, tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    deps = cli.demo_deps(config, DEMO_NOW, out)
    return deps, run_pipeline(deps), out


def test_demo_run_writes_all_outputs(demo_run) -> None:
    deps, state, out = demo_run
    html = (out / "report.html").read_text(encoding="utf-8")
    assert state["report_path"] == str(out / "report.html")
    assert "SIMULATED DATA" in html and "cdn.plot.ly" in html
    assert ">nan<" not in html.lower() and "NaN" not in html
    for _, _, asset in deps.config.assets():
        assert asset.ticker in html

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["demo"] is True and len(summary["tickers"]) == 10
    record = summary["tickers"][0]
    assert record["mentions"] > 50 and len(record["mentions_by_source"]) == 2
    assert record["current_price"] and record["predicted_price"]
    assert record["support"] < record["current_price"]
    assert record["top_post"]["text"] and record["hype"] is not None
    assert record["long_positions"] + record["short_positions"] > 0
    korean = [t for t in summary["tickers"] if t["exchange"] == "KRX"]
    assert all(t["verified_holder_sentiment"] is not None for t in korean)

    log = pd.read_csv(deps.predictions_path)
    assert len(log) == 10 and set(log["interval"]) == {"1h"}
    assert state["warnings"] == []


def test_demo_takes_the_model_path_and_validates_out_of_sample(demo_run) -> None:
    _, state, _ = demo_run
    validation = state["validation"]
    assert [s.name for s in validation.scores] == ["naive", "ridge", "gbr"]
    assert len(validation.folds) == 4 and validation.n_rows >= 400
    assert set(state["panel"]["exchange"]) == {"HKEX", "KRX"}
    # every training label comes from a bar that closed before "now"
    assert state["panel"]["bar_end"].max() <= pd.Timestamp(DEMO_NOW)
    assert state["predictions"]["model"].eq(validation.selected).all()


def test_demo_is_deterministic(demo_run, config: AppConfig, tmp_path) -> None:
    _, _, out = demo_run
    run_pipeline(cli.demo_deps(config, DEMO_NOW, tmp_path))
    first = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    second = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert first == second


def test_later_run_scores_the_earlier_predictions(demo_run, config: AppConfig) -> None:
    _, _, out = demo_run
    later = cli.demo_deps(config, DEMO_NOW + timedelta(hours=24), out)
    state = run_pipeline(later)
    checks = state["checks"]
    assert len(checks) == 10  # the ten forecasts of the first run, now resolved
    assert (checks["actual_bar_end"] > checks["bar_end"]).all()
    assert "earlier forecasts resolved" in (out / "report.html").read_text(encoding="utf-8")


def test_low_data_routes_to_the_baseline(config: AppConfig, tmp_path) -> None:
    small = config.select(["0700.HK"]).model_copy(
        update={"model": ModelConfig(min_train_rows=10_000)}
    )
    state = run_pipeline(cli.demo_deps(small, DEMO_NOW, tmp_path))
    assert state["validation"].selected == NAIVE and state["validation"].scores == []
    assert state["predictions"]["model"].tolist() == [NAIVE]
    assert state["predictions"]["pred_price"].iloc[0] == state["predictions"]["last_close"].iloc[0]
    assert any(w.startswith("model: Only") for w in state["warnings"])
    assert "naive last price" in (tmp_path / "report.html").read_text(encoding="utf-8")


class BrokenPrices:
    def history(self, *args):
        raise ConnectionError("yahoo is down")


def test_run_survives_missing_sources(config: AppConfig, tmp_path) -> None:
    deps = cli.demo_deps(config.select(["005930.KS"]), DEMO_NOW, tmp_path)
    state = run_pipeline(replace(deps, runner=None, news_search=None, prices=BrokenPrices()))
    warnings = " | ".join(state["warnings"])
    assert "APIFY_TOKEN is not set" in warnings and "EXA_API_KEY is not set" in warnings
    assert "prices/005930.KS: failed (ConnectionError" in warnings
    assert state["predictions"].empty and state["summary"][0]["current_price"] is None
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "No price bars inside the window" in html and "yahoo is down" in html


def test_demo_runner_serves_real_actor_shapes(config: AppConfig) -> None:
    demo = demo_config(config)
    runner = DemoActorRunner(DemoWorld(demo), DEMO_NOW)
    naver = runner.run("x", {"stocks": ["005930", "000000"], "dateFrom": "2026-11-09",
                             "maxResults": 5})  # fmt: skip
    assert [r["type"] for r in naver] == ["post"] * 5 + ["notice"]
    assert naver[0]["writtenAt"].endswith("+09:00")
    lihkg = runner.run("x", {"mode": "search", "keywords": ["騰訊"], "maxItems": 3,
                             "dateFrom": "10d"})  # fmt: skip
    assert len(lihkg) == 3 and {"thread_id", "created_at", "source_query"} <= set(lihkg[0])
    with pytest.raises(ValueError):
        runner.run("x", {"unknown": True})


# --------------------------------------------------------------------------- CLI


def test_cli_demo_run_then_check(tmp_path, capsys) -> None:
    out = str(tmp_path / "out")
    assert cli.main(["run", "--demo", "--out", out, "--tickers", "0700.HK", "005930.KS"]) == 0
    printed = capsys.readouterr().out
    assert "0700.HK" in printed and "report:" in printed and "note:" in printed
    assert (tmp_path / "out" / "report.html").exists()

    assert cli.main(["check", "--demo", "--out", out]) == 0
    printed = capsys.readouterr().out
    assert "6 logged, 4 resolved, 2 pending" in printed and "vs naive" in printed


def test_cli_check_with_an_empty_log(tmp_path, capsys) -> None:
    assert cli.main(["check", "--demo", "--out", str(tmp_path)]) == 0
    assert "No predictions logged" in capsys.readouterr().out


def test_cli_daily_bars_with_as_of(tmp_path, capsys, config: AppConfig) -> None:
    daily = tmp_path / "daily.yaml"
    daily.write_text(
        json.dumps(config.model_copy(update={"bar_interval": "1d"}).model_dump()), encoding="utf-8"
    )  # JSON is valid YAML
    args = ["run", "--demo", "--config", str(daily), "--out", str(tmp_path / "o"),
            "--as-of", "2026-11-19T10:00:00Z", "--tickers", "0700.HK"]  # fmt: skip
    assert cli.main(args) == 0
    assert "naive" in capsys.readouterr().out  # ~7 daily bars: far too few to train on


def test_live_deps_follow_the_available_secrets(config: AppConfig, tmp_path) -> None:
    none = cli.live_deps(config, Secrets(_env_file=None, apify_token=None, exa_api_key=None,
                                         llm_api_key=None), DEMO_NOW, tmp_path)  # fmt: skip
    assert none.runner is None and none.news_search is None and not none.demo
    assert isinstance(none.analyzer, LexiconAnalyzer)
    assert none.predictions_path.name == "predictions.csv"

    full = cli.live_deps(config, Secrets(_env_file=None, apify_token="a", exa_api_key="b",
                                         llm_api_key="c"), DEMO_NOW, tmp_path)  # fmt: skip
    assert isinstance(full.runner, ApifyRunner) and full.news_search is not None
    assert isinstance(full.analyzer, LLMAnalyzer)
    assert full.raw_dir == tmp_path / "raw" and not full.from_cache

    cached = cli.live_deps(config, Secrets(_env_file=None, apify_token="a", exa_api_key="b",
                                           llm_api_key=None), DEMO_NOW, tmp_path,
                           from_cache=True)  # fmt: skip
    assert cached.from_cache and cached.runner is None and cached.news_search is None


def test_from_cache_rebuilds_the_same_result_without_scraping(config: AppConfig, tmp_path) -> None:
    small = config.select(["0700.HK", "005930.KS"])
    first = replace(cli.demo_deps(small, DEMO_NOW, tmp_path / "a"), raw_dir=tmp_path / "raw")
    scraped = run_pipeline(first)
    assert {p.name for p in (tmp_path / "raw").iterdir()} == {
        "HKEX_lihkg.json", "HKEX_telegram.json", "KRX_naver.json", "KRX_telegram.json",
        "news_0700.HK.json", "news_005930.KS.json",
    }  # fmt: skip

    again = replace(cli.demo_deps(small, DEMO_NOW, tmp_path / "b"), raw_dir=tmp_path / "raw",
                    runner=None, news_search=None, from_cache=True)  # fmt: skip
    rebuilt = run_pipeline(again)
    assert rebuilt["summary"] == scraped["summary"] and rebuilt["warnings"] == scraped["warnings"]


def test_cli_accepts_from_cache(tmp_path, capsys, monkeypatch) -> None:
    for name in ("APIFY_TOKEN", "EXA_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here, and nothing cached
    monkeypatch.setattr(cli, "YFinanceSource", lambda: BrokenPrices())
    args = ["run", "--from-cache", "--config", str(ROOT / "config" / "assets.yaml"),
            "--out", str(tmp_path / "out"), "--tickers", "0700.HK"]  # fmt: skip
    assert cli.main(args) == 0
    captured = capsys.readouterr()
    assert "no cached rows" in captured.err and "apify spend: $0.00 of $4.00" in captured.out
