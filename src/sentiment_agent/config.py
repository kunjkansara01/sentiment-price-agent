"""Typed configuration: YAML for everything public, environment for secrets."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PLACEHOLDER_PREFIX = "REPLACE_ME"
DEFAULT_CONFIG_PATH = Path("config/assets.yaml")

SourceKind = Literal["lihkg", "naver", "telegram"]
SourceRole = Literal["forum", "chat"]


class Asset(BaseModel):
    ticker: str
    name: str
    keywords: list[str] = Field(min_length=1)
    cashtags: list[str] = []

    @property
    def code(self) -> str:
        """Exchange code without the Yahoo suffix, e.g. ``005930``."""
        return self.ticker.split(".")[0]

    @property
    def match_terms(self) -> list[str]:
        return [*self.keywords, *self.cashtags, self.ticker]


class Source(BaseModel):
    kind: SourceKind
    role: SourceRole
    actor_id: str
    max_items: int = Field(100, gt=0)
    channels: list[str] = []

    @property
    def live_channels(self) -> list[str]:
        """Channels that are real, i.e. not shipped placeholders."""
        return [c for c in self.channels if not c.startswith(PLACEHOLDER_PREFIX)]


class Exchange(BaseModel):
    timezone: str
    session_close: str = "16:00"
    sources: list[Source]
    assets: list[Asset] = Field(min_length=1)

    @model_validator(mode="after")
    def _two_distinct_sources(self) -> Exchange:
        if len({s.kind for s in self.sources}) < 2:
            raise ValueError("each exchange needs at least 2 different social sources")
        return self

    def role_of(self, kind: str) -> str:
        return next(s.role for s in self.sources if s.kind == kind)


class NewsConfig(BaseModel):
    results_per_asset: int = Field(8, gt=0)
    decay_hours: float = Field(24.0, gt=0)


class ModelConfig(BaseModel):
    n_folds: int = Field(4, ge=2)
    min_train_rows: int = Field(60, ge=10)


class LLMConfig(BaseModel):
    batch_size: int = Field(20, gt=0)
    max_chars: int = Field(600, gt=0)
    timeout_seconds: float = Field(120.0, gt=0)  # per request
    max_minutes: float | None = Field(None, gt=0)  # per run; the rest falls back to keywords


class AppConfig(BaseModel):
    lookback_days: int = Field(10, gt=0)
    bar_interval: Literal["1h", "1d"] = "1h"
    max_charge_usd_per_run: float | None = Field(None, gt=0)  # Apify spend cap per actor run
    apify_budget_usd: float | None = Field(None, gt=0)  # total across all runs (local ledger)
    news: NewsConfig = NewsConfig()
    model: ModelConfig = ModelConfig()
    llm: LLMConfig = LLMConfig()
    exchanges: dict[str, Exchange] = Field(min_length=1)

    def assets(self) -> list[tuple[str, Exchange, Asset]]:
        return [
            (name, exchange, asset)
            for name, exchange in self.exchanges.items()
            for asset in exchange.assets
        ]

    def select(self, tickers: list[str] | None = None, max_items: int | None = None) -> AppConfig:
        """Copy restricted to some tickers and/or with smaller scrape limits (smoke tests)."""
        exchanges: dict[str, Exchange] = {}
        for name, exchange in self.exchanges.items():
            assets = [a for a in exchange.assets if tickers is None or a.ticker in tickers]
            if not assets:
                continue
            sources = [
                s.model_copy(update={"max_items": min(s.max_items, max_items)}) if max_items else s
                for s in exchange.sources
            ]
            exchanges[name] = exchange.model_copy(update={"assets": assets, "sources": sources})
        if not exchanges:
            raise ValueError(f"none of the tickers {tickers} are in the config")
        return self.model_copy(update={"exchanges": exchanges})


class Secrets(BaseSettings):
    """Read from the environment or a local ``.env`` file; never from YAML."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    apify_token: str | None = None
    exa_api_key: str | None = None
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    with open(path, encoding="utf-8") as fh:
        return AppConfig.model_validate(yaml.safe_load(fh))
