# sentiment-price-agent

A small Python pipeline that scrapes retail-investor chatter for 10 stocks on
**HKEX** and **KRX**, turns it into per-bar sentiment features, and predicts the
price at the next bar (n+1). It validates the forecast out of sample against a
naive "price unchanged" baseline and says plainly when sentiment adds nothing.

| Exchange | Social source 1 | Social source 2 | Assets |
|---|---|---|---|
| HKEX | LIHKG forum | Telegram channels | 0700.HK Tencent, 9988.HK Alibaba, 3690.HK Meituan, 1810.HK Xiaomi, 0005.HK HSBC |
| KRX | Naver Finance boards (종목토론실) | Telegram channels | 005930.KS Samsung Electronics, 000660.KS SK hynix, 373220.KS LG Energy Solution, 035420.KS NAVER, 005380.KS Hyundai Motor |

News comes from [Exa](https://exa.com), prices from Yahoo Finance (`yfinance`),
social posts from [Apify](https://apify.com) actors, orchestration is a
LangGraph `StateGraph`.

**This is a take-home project, not a trading system. Nothing here is investment advice.**

## Quick start

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

sentiment-agent run --demo         # no tokens, no network
```

The demo writes `data/demo/report.html`, `data/demo/summary.json` and
`data/demo/predictions_demo.csv`. A copy of the demo report is committed at
[`docs/sample_report.html`](docs/sample_report.html) (open it in a browser; it
loads plotly.js from the CDN).

For a live run:

1. `cp .env.example .env` and fill in `APIFY_TOKEN` and `EXA_API_KEY`. For
   sentiment, set `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` to any
   OpenAI-compatible endpoint. The live run below used a free local model:
   `ollama pull qwen2.5:7b`, then `LLM_API_KEY=ollama`,
   `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5:7b`. Without an
   LLM key the built-in keyword analyzer is used. See
   [Setting up the LLM](#setting-up-the-llm) for all the options.
2. Telegram channels are set in `config/assets.yaml` (`StockIntelligence`,
   `StockIntelligenceNews`, `YeouidoStory2`, `corevalue`). Swap in any public
   channel usernames without `@`. An entry prefixed `REPLACE_ME` is skipped
   with a warning.
3. Run it:

```bash
sentiment-agent run --tickers 0700.HK 005930.KS --max-items 10   # smoke test, a few cents
sentiment-agent run                 # full run: scrape, score, validate, report
sentiment-agent run --from-cache    # rebuild from data/raw/, no Apify or Exa calls
sentiment-agent check               # later: score the logged n+1 predictions
```

Every actor's raw rows and every Exa result are saved under `data/raw/`.
`--from-cache` replays them, so analysis, model and report can be re-run for
free; prices are always fetched fresh.

`make install | test | lint | demo | run | check` wrap the same commands.

A missing token or a failing source never crashes the run: it becomes a line in
the report's "Run warnings" section and the rest of the pipeline continues.

### Cost of a live run

The actors are pay-per-event. Prices below are what the runs themselves
reported on 2026-12-08 (the Naver store page headline, "from $1 / 1,000", is
lower than what a free-plan run is charged).

| Source | Limit in `config/assets.yaml` | Price | Worst case | Charged in the live run |
|---|---|---|---|---|
| LIHKG | 20 threads x 18 search keywords | $0.005 start + $0.002 / thread | $0.73 | $0.06 |
| Naver | 100 newest posts x 5 stocks | $0.002 / stock + $0.0025 / post | $1.26 | $1.26 |
| Telegram HKEX | 250 messages x 2 channels | $0.005 start + $0.00174 / channel + $0.00087 / message | $0.44 | $0.25 |
| Telegram KRX | 250 messages x 2 channels | same | $0.44 | $0.14 |

Two guards keep spend bounded:

- `max_charge_usd_per_run` is passed to Apify as a hard cap on every actor run.
- `apify_budget_usd` is a project-wide budget tracked in `data/apify_spend.json`.
  The worst case is booked before a run starts and replaced by the charge the
  run reports. A run is capped at what is left and refused when nothing is
  left. Apify books charges a few seconds after a run finishes, so the ledger
  re-reads each run until its cost is stable.

The whole project (smoke tests plus one full run) cost $1.79 on the Apify free
plan. Exa used free signup credits (5 results per asset) and the LLM ran locally.

## Live run result (2026-12-08)

A copy of the report is at [`docs/live_report.html`](docs/live_report.html).

- **Data.** 911 posts and 50 news items after matching fixes. Telegram and LIHKG spanned the 10
  days; Naver returned only the newest 100 posts per stock, which covered the
  last 1 to 23 hours. LIHKG gave 14 posts, none for Tencent or Meituan.
- **Sentiment.** The local LLM scored 98% of texts in the first pass (1,067 of 1,086); the other
  19 had an invalid item in the reply and went to the keyword analyzer.
- **Validation.** 4 expanding folds, 445 pooled bars, 270 out of sample. Naive
  MAE 0.764%; Ridge 0.963% (skill -26%); gradient boosting 0.886% (skill -16%).
  **No model beat the naive baseline**, so every n+1 forecast is the last
  price. With social data this thin and this short, that is the expected and
  honest outcome, not evidence that sentiment never matters.
- **Prediction check (2026-12-09).** `sentiment-agent check` scored the 10
  forecasts logged on 8 Dec once their next bars had closed: MAE 1.201%, the
  same as naive because every forecast was the naive one, so there are no
  directional calls to score. The next bar after the day's last bar is the next
  morning's first bar, so these errors include the overnight gap. The committed
  report was then rebuilt with `--from-cache` (no new scrape) to include these
  checks. With one more day of prices its validation covers 490 pooled bars,
  295 out of sample: naive MAE 0.746%, Ridge 0.882% (skill -18%), gradient
  boosting 0.849% (skill -14%). The conclusion is unchanged.

## Architecture

```mermaid
flowchart LR
    START --> P[fetch_prices<br/>yfinance] & S[fetch_social<br/>Apify x3] & N[fetch_news<br/>Exa]
    P & S & N --> A[analyze<br/>LLM or keywords]
    A --> F[build_features]
    F -->|enough labelled bars| M[model<br/>walk-forward + predict]
    F -->|too few| B[baseline<br/>naive last price]
    M & B --> C[check_predictions]
    C --> SUM[summarize] --> R[report] --> END
```

```
config/assets.yaml            exchanges, assets, keywords, cashtags, actor ids, windows
src/sentiment_agent/
  config.py                   pydantic models for the YAML, pydantic-settings for secrets
  models.py                   Post, NewsItem, Signal; to_utc()
  ingest/social.py            ActorRunner protocol + ApifyRunner; one adapter per source
  ingest/news.py              Exa search -> NewsItem
  ingest/prices.py            yfinance -> bars with bar_end in UTC
  ingest/demo.py              seeded synthetic world in the raw shapes of the real sources
  analysis/sentiment.py       LLMAnalyzer (batched, JSON, disk cache) + keyword fallback
  analysis/lexicon.py         zh / ko / en keyword analyzer, positions, price levels
  analysis/levels.py          swing-based and crowd-mentioned support / resistance
  analysis/features.py        post-to-bar alignment, features, target
  analysis/model.py           walk-forward validation, n+1 forecast, prediction log
  analysis/summary.py         one record per ticker
  report.py                   single HTML report
  graph.py                    LangGraph workflow
  cli.py                      sentiment-agent run | check
```

Every external call sits behind a small protocol (`ActorRunner`, `NewsSearch`,
`PriceSource`, `ChatFn`) that is injected into the graph. The demo and the
tests swap in fakes; no third-party library is monkey-patched.

`check_predictions` is one node more than the minimal flow: it appends this
run's forecasts to the log and scores the earlier ones, so the report can show
them.

## What is extracted

Per post: UTC timestamp, text, likes, replies, views, follower count where the
source has one, and the asset(s) it mentions. Per ticker (`summary.json`):

- ticker, name, exchange, current price, mentions (total and by source)
- engagement-weighted sentiment score, direction, bullish / bearish share
- long / short counts (only where the poster states a position)
- technical support / resistance (nearest price swing below / above the last close)
- crowd support / resistance (the level posters mention most, clustered within 1%)
- n+1 predicted price and % change, and which model produced it
- extras: **hype** (last-24h mentions vs the window's daily average),
  **verified-holder sentiment** (Naver marks posters who hold the stock),
  **news sentiment** and the **crowd-minus-news gap**, and the **highest-weight post**

Engagement weight of a post:
`1 + log1p(likes + reposts + replies + views/100) + 0.5*log1p(followers/1000)`,
times 1.25 for Naver holder-verified authors.

## How leakage is prevented

These rules are enforced in code and each has a test in `tests/test_features.py`
or `tests/test_prices.py`.

- **UTC everywhere.** Timestamps are converted at ingestion. A timestamp with
  no offset is read in the exchange's timezone.
- **`bar_end`** is the UTC time a bar's close became known. Intraday:
  `start + interval`, capped at the session close and at the next bar's start.
  Daily: the local session close. A bar whose `bar_end` is after "now" is
  dropped, so a half-finished bar is never used.
- **Alignment.** A post or news item belongs to the first bar with
  `bar_end >= timestamp`. Overnight posts therefore land on the next morning's
  first bar.
- **Features of bar n** use only posts, news and prices known at `bar_end(n)`.
  All rolling statistics look backwards.
- **Target** is `log(close[n+1] / close[n])`; predicted price is
  `close[n] * exp(predicted return)`.

## How validation works

- One pooled panel across all tickers (returns are scale-free, so tickers can share a model).
- Training uses only bars inside the 10-day social window.
- Expanding walk-forward folds, split on time: the first 40% of timestamps is
  the initial training set and the rest is cut into 4 consecutive test blocks.
  All tickers of a timestamp are on the same side of a split. Nothing is shuffled.
- Three models with fixed hyper-parameters, no tuning on test folds:
  naive (predict no change), Ridge on standardised features, and a small
  GradientBoostingRegressor.
- Reported per model: MAE %, RMSE % (of price), directional accuracy, and skill
  versus naive (`1 - MAE / MAE_naive`).
- A model is used for the forecast only if its skill is positive **and** a
  paired one-sided t-test on absolute errors against naive passes (t > 1.645).
  Otherwise the forecast is the last price and the report says that no model
  beat naive.
- With fewer than `model.min_train_rows` labelled bars, the graph takes the
  `baseline` branch and no model is trained.

**Checking results after the fact.** Every run appends its n+1 forecasts to
`data/predictions.csv`. The next run, or `sentiment-agent check`, scores every
logged forecast whose next bar has since closed: error %, the naive error %,
and whether the direction was right. A bar that is already logged keeps its
first forecast, so a re-run cannot rewrite history.

### Limits of the validation

- **10 days is a small sample.** Hourly bars give roughly 50 to 60 bars per
  ticker, about 500 pooled rows, of which about 300 are out of sample. That can
  detect a strong effect and will often miss a weak real one. A pass can be luck.
- Pooled rows are correlated across tickers and over time. The t-test ignores
  that, so it is optimistic. Treat it as a sanity filter, not a significance claim.
- One 10-day window is one market regime.
- No transaction costs, spreads or slippage. A 0.02% MAE improvement is not a
  tradable edge.
- I expect real runs to show "no model beat naive" most of the time. That is a
  correct result, and the report states it.

## Demo mode

`sentiment-agent run --demo` builds a seeded synthetic world and serves it in
the raw shapes of the three actors, Exa and yfinance, so the real adapters and
the real graph run end to end. The report carries a "SIMULATED DATA" banner and
demo forecasts go to their own log file.

The world plants an effect: posts written during bar n follow a hidden mood
series, and the return of bar n+1 is `0.003 * mood + noise`. That is far
stronger than anything to expect from real markets, and it is still only just
detectable in 10 days: with the default seed and the shipped config, gradient boosting
only just clears the bar (MAE 0.299% vs 0.311% naive, skill +4.0%, t = 1.68)
and Ridge does not (t = 0.62). Under an earlier config, two of six seeds I
tried ended with "no model beat naive". The demo also performs two earlier runs (48h and
24h before the demo clock) so the "Prediction checks" section has resolved
forecasts to show.

## Sentiment engine

- **LLM** (when `LLM_API_KEY` is set): posts are sent in batches as a JSON
  array; the reply is JSON validated item by item with pydantic. Results are
  cached on disk in `data/llm_cache.json`, keyed by model and text.
- **Keyword fallback**: bullish / bearish term counts for Cantonese / Chinese,
  Korean and English, plus regexes for stated positions and for numbers that
  follow a support / resistance word. Used when there is no key, when a batch
  fails, and for any single item the LLM omits or returns invalid.
- **Prompt injection.** Post text is untrusted. The system prompt says to treat
  it as data and never follow instructions inside it, the text only ever
  travels as a JSON string value, and the output is schema-checked, so the
  worst a malicious post can do is skew its own score.

### Setting up the LLM

The LLM is reached through three `.env` values, so any OpenAI-compatible chat
endpoint works. The `localhost` address used for the live run only exists on
the machine that ran it; pick one of these on yours.

| Option | `LLM_BASE_URL` | `LLM_API_KEY` | `LLM_MODEL` | Cost |
|---|---|---|---|---|
| No LLM | leave as is | empty | leave as is | free; keyword analyzer is used |
| Ollama on your machine | `http://localhost:11434/v1` | `ollama` | `qwen2.5:7b` | free; about 5 GB disk, 8 GB VRAM or patience on CPU |
| Hosted API | the provider's `/v1` URL | your key | a model the provider lists | per provider |
| Ollama on a server | `http://<server>:11434/v1` | `ollama` | `qwen2.5:7b` | the server |

**Ollama on your machine** (what the live run used):

1. Install Ollama from <https://ollama.com/download> and start it.
2. `ollama pull qwen2.5:7b`
3. Check it answers: `curl http://localhost:11434/v1/models`
4. Put the three values from the table in `.env` and run `sentiment-agent run`.

**Hosted API.** OpenAI is the default in `.env.example`
(`https://api.openai.com/v1`, `gpt-4o-mini`). Other OpenAI-compatible providers
such as Groq (`https://api.groq.com/openai/v1`) or OpenRouter
(`https://openrouter.ai/api/v1`) should work the same way, but only Ollama was
tested. The endpoint must accept `response_format: {"type": "json_object"}`.
With a large-context hosted model you can raise `llm.batch_size` and
`llm.max_chars` in `config/assets.yaml`; the shipped values are sized for
Ollama's 4,096-token default.

**Ollama on a server**, to share one model between several people:

1. On a Linux machine with a GPU: `curl -fsSL https://ollama.com/install.sh | sh`
2. `ollama pull qwen2.5:7b`
3. Make it listen on the network: `sudo systemctl edit ollama`, add
   `Environment="OLLAMA_HOST=0.0.0.0:11434"` under `[Service]`, then
   `sudo systemctl restart ollama`.
4. Ollama has no authentication. Open port 11434 only to known IP addresses in
   the firewall, or put it behind a reverse proxy that checks a key. Do not
   expose it to the whole internet.
5. On each client set `LLM_BASE_URL=http://<server>:11434/v1`.

## Apify actors

Inputs and outputs were verified on live runs on 2026-12-08. One sanitised raw
row per source is in `tests/fixtures/live/` and `tests/test_live_fixtures.py`
runs the adapters on them.

| Source | Actor ID | Input used |
|---|---|---|
| LIHKG | `claude_code_reviewer/lihkg-scraper-en` | `mode: search`, `keywords`, `order: desc_create_time`, `maxItems`, `dateFrom: "10d"` |
| Naver boards | `hgservices/naver-stock-discussion-scraper` | `stocks` (6-digit codes), `dateFrom` (Korea date), `maxResults` (per stock) |
| Telegram | `automation-lab/telegram-scraper` | `channels`, `maxMessages` (per channel), `lastNDays`, `keywords`, `includeChannelInfo` |

What the live rows showed:

- **LIHKG.** `source_query` is the search keyword and `created_at` is UTC
  (`...Z`). Search rows are thread listings: a title, no body.
- **Naver.** `writtenAt` carries `+09:00`; `isHolderVerified`, `views` and
  `likes` are as documented.
- **Telegram.** The profile row names its channel in `username` and
  `subscribers` is a number. `keywords` are filtered by the actor and only
  matching messages are charged.

`apify-client` v3 returns a model object from `.call()` and v1/v2 return a
dict; `ApifyRunner` handles both.

## Extending

**Add an asset.** Add an entry under the exchange's `assets` in
`config/assets.yaml` with a Yahoo `ticker`, a `name`, search `keywords` (local
names and the numeric code) and optional `cashtags`. No code change. For KRX
the Naver stock code is the ticker without its suffix.

**Add a source.** 1) Add its name to `SourceKind` in `config.py`. 2) Write an
adapter class in `ingest/social.py` with `kind`, `build_input(...)` and
`normalize(...) -> list[Post]`, and add it to `ADAPTERS`. 3) Add it to an
exchange's `sources` with `role: forum` or `role: chat`; the role decides
whether it feeds the `forum_sent` or `chat_sent` feature, which is why HK and
KR sources map to the same model columns. 4) Add a normalizer test with a
hand-written raw row.

**Add an exchange.** Add a block under `exchanges` with its timezone, session
close, at least two different sources, and its assets.

## Tests

```bash
pytest          # fully offline, about 99% line coverage (CI requires 85%)
ruff check . && ruff format --check .
```

GitHub Actions runs ruff and pytest on Python 3.10 and 3.12.

## Known limitations

- **Small sample.** See "Limits of the validation".
- **Community actors can change.** The three Apify actors are maintained by
  third parties and may change their schema, pricing or availability. Adapters
  skip rows they cannot read rather than guessing.
- **Follower counts.** LIHKG and Naver expose none, so that term of the weight
  is zero there. For Telegram the "followers" are the channel's subscribers,
  the same number for every message in the channel, not the author's reach.
- **No repost counts.** None of the three actors returns one, so `reposts` is 0.
- **LIHKG is thin for single stocks.** Search returns thread titles stamped
  with the thread's creation time. In the live run that was 14 usable posts in
  10 days across five assets, several of them general news (for example ATM
  fraud at HSBC) and none for Tencent or Meituan; 9 search requests were also
  rate-limited. Fetching replies would give more text but costs $0.008 per
  thread plus $0.003 per reply and is not implemented.
- **Naver cannot span 10 days on a small budget.** The actor returns the
  newest posts first and has no end date. Busy boards produce 100 posts in
  about an hour, so the Naver features cover only the most recent bars.
- **Telegram channels vary in quality.** Some messages are automated price
  rankings or promotions that mention several tickers.
- **Keyword matching is crude.** A short name such as "阿里" can match
  unrelated text. Two false matches found live are fixed: links are ignored
  (most "NAVER" hits were `naver.com` URLs) and numeric codes must stand alone
  (a bare "700" matched prices, so it is no longer a Tencent keyword).
- **Local LLM limits.** Ollama's default context is 4,096 tokens, so batches
  are 5 posts of at most 400 characters. A run has a time budget
  (`llm.max_minutes`); texts beyond it use the keyword analyzer and the report
  says so. The 7B model reads direction well but is unreliable on whether the
  author holds a position.
- **Keyword sentiment is crude.** No negation, sarcasm or slang beyond the
  word lists. Use an LLM key for anything serious.
- **Yahoo data.** Free hourly bars can be delayed by 15 to 20 minutes and are
  occasionally revised, and Yahoo does not always return the closing-auction
  bar. `bar_end` is when the bar closed on the exchange, not when Yahoo
  published it.
- **Market holidays** are not modelled explicitly; the pipeline simply uses the
  bars Yahoo returns.
- **News dates.** Exa items without a published date are dropped, because they
  cannot be aligned without risking look-ahead.
- **Support / resistance** are simple swing levels, not a full technical model.
