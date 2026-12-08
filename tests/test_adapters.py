"""Each normalizer on hand-written raw rows shaped like the real actor output."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

from sentiment_agent.config import AppConfig
from sentiment_agent.ingest.budget import BudgetExceeded, SpendLedger
from sentiment_agent.ingest.social import (
    ApifyRunner,
    AssetMatcher,
    LihkgAdapter,
    NaverAdapter,
    SocialIngestor,
    TelegramAdapter,
    run_charge_usd,
)
from sentiment_agent.models import Post, to_utc

NOW = datetime(2026, 11, 19, 16, 0, tzinfo=timezone.utc)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- timestamps


def test_to_utc_handles_offsets_naive_and_epochs() -> None:
    assert to_utc("2026-11-10T09:00:00+08:00", "UTC") == utc(2026, 11, 10, 1)
    assert to_utc("2026-11-10T09:00:00", "Asia/Seoul") == utc(2026, 11, 10, 0)  # naive -> KST
    assert to_utc("2026-11-10T01:00:00Z", "Asia/Seoul") == utc(2026, 11, 10, 1)
    assert to_utc(1_762_736_400, "UTC") == to_utc(1_762_736_400_000, "UTC")
    with pytest.raises(ValueError):
        to_utc(None, "UTC")


def test_post_requires_aware_timestamp() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        Post(id="x", source="lihkg", exchange="HKEX", ticker="0700.HK",
             ts=datetime(2026, 11, 10), text="t")  # fmt: skip


def test_matcher_respects_number_boundaries(config: AppConfig) -> None:
    matcher = AssetMatcher(config.exchanges["HKEX"].assets)
    assert [a.ticker for a in matcher.match("今日買1810")] == ["1810.HK"]
    assert [a.ticker for a in matcher.match("0700.HK 升")] == ["0700.HK"]
    assert [a.ticker for a in matcher.match("$0700 to the moon")] == ["0700.HK"]
    assert matcher.match("成交 17000 手") == []
    assert {a.ticker for a in matcher.match("hsbc 同 小米")} == {"0005.HK", "1810.HK"}


# --------------------------------------------------------------------------- LIHKG


def test_lihkg_build_input(config: AppConfig) -> None:
    hk = config.exchanges["HKEX"]
    run_input = LihkgAdapter().build_input(hk, hk.sources[0], NOW, 10)
    assert run_input["mode"] == "search" and run_input["order"] == "desc_create_time"
    assert run_input["dateFrom"] == "10d" and run_input["maxItems"] == hk.sources[0].max_items
    assert "騰訊" in run_input["keywords"] and "HSBC" in run_input["keywords"]


def test_lihkg_normalize(config: AppConfig) -> None:
    rows = [
        {  # naive timestamp -> read as Hong Kong time
            "thread_id": "1", "title": "騰訊 爆升", "own_text": "睇好", "content": "引用 睇好",
            "created_at": "2026-11-10T09:00:00", "like_count": 5, "reply_count": 2,
            "source_query": "騰訊", "thread_url": "https://lihkg.com/thread/1", "author": "a",
        },
        {  # explicit offset, null counts
            "thread_id": "2", "title": "Tencent?", "own_text": None, "content": None,
            "created_at": "2026-11-10T09:00:00+08:00", "like_count": None, "reply_count": None,
            "source_query": "tencent",
        },
        {"thread_id": "3", "title": "no time", "source_query": "騰訊"},  # missing created_at
        {  # unknown query -> fall back to the text, which names two assets
            "thread_id": "4", "title": "小米 定 阿里巴巴 好", "created_at": "2026-11-11T10:00:00Z",
            "source_query": "5",
        },
        {"thread_id": "5", "reply_id": "9", "content": "騰訊",
         "created_at": "2026-11-11T10:00:00Z"},
        {"thread_id": "6", "title": "", "created_at": "2026-11-11T10:00:00Z",
         "source_query": "騰訊"},
    ]  # fmt: skip
    posts = LihkgAdapter().normalize(rows, "HKEX", config.exchanges["HKEX"])
    by_id = {p.id: p for p in posts}
    assert set(by_id) == {
        "lihkg:1:0700.HK", "lihkg:2:0700.HK", "lihkg:4:1810.HK", "lihkg:4:9988.HK",
    }  # fmt: skip
    first = by_id["lihkg:1:0700.HK"]
    assert first.ts == utc(2026, 11, 10, 1)
    assert first.text == "騰訊 爆升\n睇好"  # own_text wins over quoted content
    assert (first.likes, first.replies, first.followers) == (5, 2, None)
    second = by_id["lihkg:2:0700.HK"]
    assert second.ts == utc(2026, 11, 10, 1) and second.likes == 0 and second.replies == 0


# --------------------------------------------------------------------------- Naver


def test_naver_build_input_uses_korea_date(config: AppConfig) -> None:
    kr = config.exchanges["KRX"]
    run_input = NaverAdapter().build_input(kr, kr.sources[0], NOW, 10)
    # NOW is 01:00 on the 20th in Seoul, so ten days back is the 10th.
    assert run_input["dateFrom"] == "2026-11-10"
    assert run_input["stocks"][0] == "005930" and len(run_input["stocks"]) == 5


def test_naver_normalize(config: AppConfig) -> None:
    rows = [
        {
            "type": "post", "stockCode": "005930", "postId": "42", "title": "삼전 가즈아",
            "text": "풀매수", "writtenAt": "2026-11-08T15:29:55+09:00", "author": "개미",
            "isHolderVerified": True, "views": 320, "likes": 7, "dislikes": 1, "url": "u",
        },
        {"type": "notice", "code": "no_results", "message": "none", "input": "000000"},
        {"type": "post", "stockCode": "999999", "postId": "1", "title": "x",
         "writtenAt": "2026-11-08T15:29:55+09:00"},
        {"type": "post", "stockCode": "000660", "postId": "2", "title": "x"},  # no timestamp
    ]  # fmt: skip
    posts = NaverAdapter().normalize(rows, "KRX", config.exchanges["KRX"])
    assert len(posts) == 1
    post = posts[0]
    assert post.id == "naver:42" and post.ticker == "005930.KS"
    assert post.ts == utc(2026, 11, 8, 6, 29, 55)
    assert post.verified_holder and post.views == 320 and post.likes == 7
    assert post.followers is None


# --------------------------------------------------------------------------- Telegram


def test_telegram_build_input_skips_placeholders(config: AppConfig) -> None:
    kr = config.exchanges["KRX"]
    source = kr.sources[1].model_copy(update={"channels": ["real", "REPLACE_ME_x"]})
    run_input = TelegramAdapter().build_input(kr, source, NOW, 10)
    assert run_input["channels"] == ["real"] and run_input["lastNDays"] == 10
    assert run_input["includeChannelInfo"] is True and "$005930" in run_input["keywords"]


def test_telegram_normalize(config: AppConfig) -> None:
    rows = [
        {"rowType": "profile", "channelUsername": "KR_Stocks", "subscribers": 48200},
        {
            "rowType": "message", "messageId": 7, "channelUsername": "kr_stocks",
            "text": "삼성전자 매수, 하이닉스도 강세", "date": "2026-11-12T03:04:05+00:00",
            "views": 5000, "totalReactions": 12, "commentCount": None, "url": "https://t.me/x/7",
        },
        {"rowType": "message", "messageId": 8, "channelUsername": "kr_stocks",
         "text": "오늘 날씨 좋네요", "date": "2026-11-12T03:04:05+00:00"},
        {"rowType": "message", "messageId": 9, "channelUsername": "kr_stocks", "text": None,
         "date": "2026-11-12T03:04:05+00:00"},
        {"rowType": "comment", "parentMessageId": 7, "text": "삼성전자"},
    ]  # fmt: skip
    posts = TelegramAdapter().normalize(rows, "KRX", config.exchanges["KRX"])
    assert {p.ticker for p in posts} == {"005930.KS", "000660.KS"}  # one message, two assets
    assert len({p.id for p in posts}) == 2
    for post in posts:
        assert post.followers == 48200  # channel subscribers, matched case-insensitively
        assert post.ts == utc(2026, 11, 12, 3, 4, 5)
        assert (post.likes, post.replies, post.views) == (12, 0, 5000)


def test_telegram_profile_without_username_uses_the_single_channel(config: AppConfig) -> None:
    rows = [
        {"rowType": "profile", "subscribers": 900},
        {"rowType": "message", "messageId": 1, "channelUsername": "solo", "text": "네이버 호재",
         "date": "2026-11-12T03:00:00+00:00"},
    ]  # fmt: skip
    posts = TelegramAdapter().normalize(rows, "KRX", config.exchanges["KRX"])
    assert posts[0].followers == 900


# --------------------------------------------------------------------------- ingestor


class FakeRunner:
    def __init__(self, rows: dict[str, list[dict]], fail: tuple[str, ...] = ()) -> None:
        self.rows, self.fail, self.calls = rows, fail, []

    def run(self, actor_id: str, run_input: dict) -> list[dict]:
        self.calls.append(actor_id)
        if actor_id in self.fail:
            raise RuntimeError("boom")
        return self.rows.get(actor_id, [])


def _lihkg_row(thread_id: str, when: datetime) -> dict:
    return {"thread_id": thread_id, "title": "騰訊 升", "created_at": when.isoformat(),
            "source_query": "騰訊"}  # fmt: skip


def _with_placeholder_channels(config: AppConfig) -> AppConfig:
    exchanges = {
        name: ex.model_copy(
            update={
                "sources": [
                    s.model_copy(update={"channels": ["REPLACE_ME_x"]}) if s.channels else s
                    for s in ex.sources
                ]
            }
        )
        for name, ex in config.exchanges.items()
    }
    return config.model_copy(update={"exchanges": exchanges})


def test_ingestor_filters_window_dedupes_and_warns(config: AppConfig) -> None:
    hk = _with_placeholder_channels(config.select(["0700.HK"]))
    lihkg = hk.exchanges["HKEX"].sources[0].actor_id
    rows = [
        _lihkg_row("1", NOW - timedelta(days=1)),
        _lihkg_row("1", NOW - timedelta(days=1)),  # duplicate
        _lihkg_row("2", NOW - timedelta(days=30)),  # before the window
        _lihkg_row("3", NOW + timedelta(hours=1)),  # after "now"
    ]
    runner = FakeRunner({lihkg: rows})
    posts, warnings = SocialIngestor(runner, hk).fetch(NOW)
    assert [p.id for p in posts] == ["lihkg:1:0700.HK"]
    assert runner.calls == [lihkg]  # Telegram placeholders are never sent to Apify
    assert len(warnings) == 1 and "REPLACE_ME" in warnings[0]


def test_ingestor_survives_a_failing_source(config: AppConfig) -> None:
    kr = config.select(["005930.KS"])
    naver = kr.exchanges["KRX"].sources[0].actor_id
    posts, warnings = SocialIngestor(FakeRunner({}, fail=(naver,)), kr).fetch(NOW)
    assert posts == []
    assert any("KRX/naver: failed (RuntimeError: boom)" in w for w in warnings)


def test_ingestor_warns_when_a_source_is_empty(config: AppConfig) -> None:
    hk = config.select(["0700.HK"])
    _, warnings = SocialIngestor(FakeRunner({}), hk).fetch(NOW)
    assert any("returned no posts" in w for w in warnings)


# --------------------------------------------------------------------------- ApifyRunner


class FakeApify:
    def __init__(self, run: object) -> None:
        self._run, self.seen = run, {}

    def actor(self, actor_id: str) -> FakeApify:
        self.seen["actor"] = actor_id
        return self

    def call(self, run_input: dict, **options: object) -> object:
        self.seen["input"] = run_input
        self.seen.update(options)
        return self._run

    def dataset(self, dataset_id: str) -> FakeApify:
        self.seen["dataset"] = dataset_id
        return self

    def iterate_items(self):
        yield {"a": 1}
        yield {"a": 2}


@pytest.mark.parametrize(
    "run", [SimpleNamespace(default_dataset_id="ds1"), {"defaultDatasetId": "ds1"}]
)
def test_apify_runner_reads_v3_objects_and_v2_dicts(run: object) -> None:
    client = FakeApify(run)
    rows = ApifyRunner("token", client=client).run("me/actor", {"x": 1})
    assert rows == [{"a": 1}, {"a": 2}]
    assert client.seen == {"actor": "me/actor", "input": {"x": 1}, "dataset": "ds1"}


def test_apify_runner_passes_the_spend_cap() -> None:
    client = FakeApify({"defaultDatasetId": "ds1"})
    ApifyRunner("token", client=client, max_charge_usd=0.5).run("me/actor", {})
    assert client.seen["max_total_charge_usd"] == Decimal("0.5")


# --------------------------------------------------------------------------- budget ledger


def test_ledger_books_the_worst_case_then_the_real_charge(tmp_path) -> None:
    ledger = SpendLedger(tmp_path / "nested" / "spend.json", budget_usd=1.0)
    assert ledger.spent_usd == 0 and ledger.remaining_usd == 1.0
    assert ledger.reserve("a/one", 0.4) == 0.4
    assert ledger.spent_usd == 0.4  # on the books before the run finishes
    ledger.settle(0.1, "reported by the run")
    assert ledger.spent_usd == 0.1
    assert ledger.reserve("a/two", None) == 0.9  # no cap asked for: all that is left
    ledger.settle(0.3, "reported by the run")
    assert ledger.reserve("a/three", 0.9) == pytest.approx(0.6)  # capped at what is left
    saved = json.loads(ledger.path.read_text(encoding="utf-8"))
    assert saved["budget_usd"] == 1.0 and [r["actor"] for r in saved["runs"]][:2] == [
        "a/one",
        "a/two",
    ]


def test_ledger_refuses_a_run_when_the_budget_is_used_up(tmp_path) -> None:
    ledger = SpendLedger(tmp_path / "spend.json", budget_usd=0.5)
    ledger.reserve("a/one", 0.5)
    with pytest.raises(BudgetExceeded, match="budget used up"):
        ledger.reserve("a/two", 0.1)
    assert SpendLedger(ledger.path, 0.5).spent_usd == 0.5  # survives a restart


def test_runner_caps_each_run_at_what_is_left_and_records_the_charge(tmp_path, capsys) -> None:
    ledger = SpendLedger(tmp_path / "spend.json", budget_usd=1.0)
    run = SimpleNamespace(
        default_dataset_id="ds1",
        usage_total_usd=0.70,  # already includes the event charges: never added together
        event_usage={"result": SimpleNamespace(event_total_usd=0.69)},
    )
    client = FakeApify(run)
    runner = ApifyRunner("token", client=client, max_charge_usd=0.8, ledger=ledger)
    runner.run("me/actor", {})
    assert client.seen["max_total_charge_usd"] == Decimal("0.8")
    assert ledger.spent_usd == pytest.approx(0.70)
    assert "total $0.70 of $1.00" in capsys.readouterr().err

    runner.run("me/actor", {})  # only $0.30 left: the cap shrinks to fit
    assert client.seen["max_total_charge_usd"] == Decimal("0.3")
    with pytest.raises(BudgetExceeded):
        runner.run("me/actor", {})


class LaggingApify(FakeApify):
    """Like Apify: the cost of a finished run keeps rising for a few seconds."""

    def __init__(self, costs: list[float]) -> None:
        super().__init__(SimpleNamespace(id="run1", default_dataset_id="ds1", usage_total_usd=0.0))
        self.costs, self.reads = costs, 0

    def run(self, run_id: str) -> LaggingApify:
        assert run_id == "run1"
        return self

    def get(self) -> object:
        cost = self.costs[min(self.reads, len(self.costs) - 1)]
        self.reads += 1
        return SimpleNamespace(usage_total_usd=cost, event_usage=None)


def test_runner_waits_for_the_cost_to_settle_and_reconciles_later(tmp_path) -> None:
    ledger = SpendLedger(tmp_path / "spend.json", budget_usd=1.0)
    client, naps = LaggingApify([0.0, 0.005, 0.02, 0.02, 0.02, 0.05]), []
    runner = ApifyRunner("t", client=client, max_charge_usd=0.5, ledger=ledger, sleep=naps.append)
    runner.run("me/actor", {})
    assert ledger.spent_usd == 0.02 and len(naps) == 5  # stable for two more reads
    runner.reconcile()  # Apify booked more afterwards
    assert ledger.spent_usd == 0.05

    slow = LaggingApify([0.0])  # never reports a cost: give up after settle_seconds
    naps.clear()
    ApifyRunner("t", client=slow, ledger=SpendLedger(tmp_path / "b.json", 1.0),
                settle_seconds=20, sleep=naps.append).run("me/actor", {})  # fmt: skip
    assert len(naps) == 4


def test_runner_keeps_the_worst_case_when_the_cost_is_unknown(tmp_path) -> None:
    ledger = SpendLedger(tmp_path / "spend.json", budget_usd=1.0)
    ApifyRunner("t", client=FakeApify({"defaultDatasetId": "d"}), max_charge_usd=0.2,
                ledger=ledger).run("me/actor", {})  # fmt: skip
    assert ledger.spent_usd == 0.2
    lagging = {"usageTotalUsd": 0.1, "eventUsage": {"e": {"eventTotalUsd": 0.2}}}
    assert run_charge_usd(lagging) == pytest.approx(0.2)  # the larger figure, not the sum


def test_runner_books_nothing_for_a_run_the_api_rejected(tmp_path) -> None:
    class ApifyApiError(Exception):
        pass

    class Rejecting(FakeApify):
        def call(self, run_input: dict, **options: object) -> object:
            raise self._run

    ledger = SpendLedger(tmp_path / "spend.json", budget_usd=1.0)
    with pytest.raises(ApifyApiError):
        ApifyRunner("t", client=Rejecting(ApifyApiError("bad input")), max_charge_usd=0.2,
                    ledger=ledger).run("me/actor", {})  # fmt: skip
    assert ledger.spent_usd == 0
    with pytest.raises(TimeoutError):  # unknown outcome: the worst case stays on the books
        ApifyRunner("t", client=Rejecting(TimeoutError()), max_charge_usd=0.2,
                    ledger=ledger).run("me/actor", {})  # fmt: skip
    assert ledger.spent_usd == 0.2


# --------------------------------------------------------------------------- raw cache


def test_raw_rows_are_saved_and_replayed_without_a_runner(config: AppConfig, tmp_path) -> None:
    hk = _with_placeholder_channels(config.select(["0700.HK"]))
    lihkg = hk.exchanges["HKEX"].sources[0].actor_id
    runner = FakeRunner({lihkg: [_lihkg_row("1", NOW - timedelta(days=1))]})
    raw = tmp_path / "raw"
    live, _ = SocialIngestor(runner, hk, raw_dir=raw).fetch(NOW)
    assert json.loads((raw / "HKEX_lihkg.json").read_text(encoding="utf-8"))[0]["thread_id"] == "1"

    cached, warnings = SocialIngestor(None, hk, raw_dir=raw, from_cache=True).fetch(NOW)
    assert cached == live and len(runner.calls) == 1  # no second scrape
    assert len(warnings) == 1 and "REPLACE_ME" in warnings[0]

    _, warnings = SocialIngestor(None, hk, raw_dir=tmp_path / "empty", from_cache=True).fetch(NOW)
    assert any("no cached rows" in w for w in warnings)
    _, warnings = SocialIngestor(None, hk).fetch(NOW)
    assert any("APIFY_TOKEN is not set" in w for w in warnings)


@pytest.mark.parametrize("run", [None, {}])
def test_apify_runner_raises_without_a_dataset(run: object) -> None:
    with pytest.raises(RuntimeError):
        ApifyRunner("token", client=FakeApify(run)).run("me/actor", {})
