from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from sentiment_agent.config import AppConfig, Secrets, load_config

LIHKG = {"kind": "lihkg", "role": "forum", "actor_id": "a/lihkg"}
TELEGRAM = {"kind": "telegram", "role": "chat", "actor_id": "a/tg", "channels": ["REPLACE_ME_x"]}
ASSET = {"ticker": "0700.HK", "name": "Tencent", "keywords": ["騰訊"]}


def _raw(sources: list[dict]) -> dict:
    exchange = {"timezone": "Asia/Hong_Kong", "sources": sources, "assets": [ASSET]}
    return {"exchanges": {"HKEX": exchange}}


def test_loads_shipped_yaml(config: AppConfig) -> None:
    assert set(config.exchanges) == {"HKEX", "KRX"}
    assert config.bar_interval == "1h" and config.lookback_days == 10
    for exchange in config.exchanges.values():
        assert len(exchange.assets) == 5
        assert len({s.kind for s in exchange.sources}) == 2
    assert len(config.assets()) == 10
    assert config.exchanges["KRX"].assets[0].code == "005930"
    assert config.exchanges["KRX"].role_of("naver") == "forum"


def test_load_config_from_path(tmp_path) -> None:
    path = tmp_path / "assets.yaml"
    path.write_text(yaml.safe_dump(_raw([LIHKG, TELEGRAM]), allow_unicode=True), encoding="utf-8")
    assert load_config(path).exchanges["HKEX"].assets[0].name == "Tencent"


def test_rejects_exchange_with_one_source() -> None:
    with pytest.raises(ValidationError, match="at least 2 different social sources"):
        AppConfig.model_validate(_raw([LIHKG]))


def test_rejects_two_sources_of_the_same_kind() -> None:
    with pytest.raises(ValidationError, match="at least 2"):
        AppConfig.model_validate(_raw([TELEGRAM, TELEGRAM]))


def test_rejects_unknown_source_kind() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate(_raw([LIHKG, {**TELEGRAM, "kind": "twitter"}]))


def test_placeholder_channels_are_not_live(config: AppConfig) -> None:
    telegram = next(s for s in config.exchanges["HKEX"].sources if s.kind == "telegram")
    assert telegram.live_channels == telegram.channels  # the shipped config has real channels
    shipped = telegram.model_copy(update={"channels": ["REPLACE_ME_a", "REPLACE_ME_b"]})
    assert shipped.live_channels == []
    live = telegram.model_copy(update={"channels": ["real_channel", "REPLACE_ME_x"]})
    assert live.live_channels == ["real_channel"]


def test_select_restricts_tickers_and_limits(config: AppConfig) -> None:
    small = config.select(["0700.HK"], max_items=5)
    assert list(small.exchanges) == ["HKEX"]
    assert [a.ticker for a in small.exchanges["HKEX"].assets] == ["0700.HK"]
    assert all(s.max_items == 5 for s in small.exchanges["HKEX"].sources)
    with pytest.raises(ValueError, match="none of the tickers"):
        config.select(["NOPE"])


def test_secrets_come_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("APIFY_TOKEN", "tok")
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    secrets = Secrets(_env_file=None)
    assert secrets.apify_token == "tok" and secrets.exa_api_key is None
