# Rocca engine

Turns a client's brokerage account (via SnapTrade), their preferences and optional news (Massive)
into **proposed** trades, plus an optional plain-English explanation written by an AI, and answers
the client's questions about their portfolio (`POST /chat`).
**It never places trades:** the app shows the proposal and the client approves.

Use it as an **HTTP API** (FastAPI, with Swagger docs) or as a **Python function**: same engine,
same inputs, same output.

> **New to this?** Start with [SETUP.md](SETUP.md): step-by-step, no programming experience needed.

## Quick start

**1. Install** (once)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Keys** (once): `cp .env.example .env`, then fill in `MASSIVE_API_KEY` (prices) and one AI
key, e.g. a free `GROQ_API_KEY`. See [Keys and AI providers](#keys-and-ai-providers).

**3. Run** from the repo root (the folder with this README):

```bash
python3 -m api                  # HTTP API + Swagger: open http://127.0.0.1:8000/docs
python3 -m scripts.quickstart   # the whole engine on the sample account, printed in the terminal
bash run_tests.sh               # every suite should print "... PASSED"
```

The API and the quickstart read `.env` themselves. The tests read keys from the environment:
run `set -a; source .env; set +a` first to include the live AI check.
On Windows, type `python` instead of `python3`.

## HTTP API

```bash
python3 -m api                  # options: --port 8080, --no-reload
```

| URL | What |
|---|---|
| http://127.0.0.1:8000/docs | **Swagger**: try every endpoint in the browser ("Try it out" comes pre-filled with the samples) |
| http://127.0.0.1:8000/redoc | The same documentation, for reading |
| http://127.0.0.1:8000/openapi.json | OpenAPI spec, to generate a client for the app |

### Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Status, AI in use and its tier (`free`, `paid`, `local`, `none`), whether the Massive key is set, price file summary (never key values) |
| POST | `/recommendations` | **Proposed trades for one account** (`recommend_for_client()`) |
| POST | `/checkup` | **Check-up of one account**: a level, insights and the next move, with the full recommendation. No AI (`engine/checkup.py`) |
| POST | `/explanations` | AI text for a recommendation already computed (write it again without recomputing) |
| POST | `/chat` | **Answers the client's question** about the account sent: computes the recommendation, then the AI answers from it and names the charts to draw (`show`) |
| GET | `/prices` | What the server's price file holds |
| POST | `/prices/refresh` | Downloads or resumes prices from Massive into the price file |

Typical flow:
1. `GET /health`: check the AI (a `free` tier can make an answer wait up to a minute) and the prices.
2. `POST /prices/refresh` if the price file is missing (a fresh server returns 409 until then).
3. `POST /recommendations` with the SnapTrade positions and balances and the client's preferences.
   Tickers with no prices are listed in `coverage.unpriced`, and their download starts in the
   background (`coverage.fetching`): ask again in a few minutes to include them.
4. Show `client_explanation` only when `client_explanation_checks` pass (see [Output](#output)).
5. `POST /chat` with the conversation so far and the same account data, for the client's questions.

For a home screen, `POST /checkup` takes the same body as step 3 (without the AI options) and
returns a short check-up with that recommendation inside: one call for both.

```bash
curl -s http://127.0.0.1:8000/recommendations -H 'Content-Type: application/json' -d '{
  "positions": [{"symbol": {"symbol": {"symbol": "AAPL"}}, "units": 20, "price": 92.0}],
  "balances": [{"currency": {"code": "USD"}, "cash": 1500}],
  "preferences": {"risk_profile": "moderate"}}'
```

The body of `POST /recommendations` takes the fields described in
[Inputs](#inputs): `positions`, `balances`, `preferences`, `news`, `prices`, `explain`,
`score_news_with_llm`, `client_name`, `candidates`.

### Errors

Every error is `{"detail": "...", "code": "..."}`. `detail` is for developers and logs; show the
client a message chosen from `code`. Validation errors never echo the request back.

| HTTP | `code` | When | What to do |
|---|---|---|---|
| 401 | `unauthorized` | `ROCCA_ENGINE_API_KEY` is set and `X-API-Key` is missing or wrong | Send the key |
| 409 | `prices_missing` | No price file on the server | Call `POST /prices/refresh`, or send `prices` in the request |
| 422 | `invalid_input` | Invalid input, e.g. a target of `60` instead of `0.60`, an unknown preference key, or positions in a format the engine does not recognise | `detail` says what to fix |
| 502 | `ai_not_configured` | No AI key on the server | Add one to `.env` |
| 502 | `ai_rate_limited` | The AI provider asks to wait longer than the engine waits (e.g. a free tier's daily limit). `retry_after_seconds` when the provider says | Try later, or use a paid tier |
| 502 | `ai_provider_error` | The AI provider failed or did not answer in time | Try again |
| 503 | `massive_not_configured` | `MASSIVE_API_KEY` not set (`/prices/refresh`) | Add it to `.env` and restart the API |
| 500 | `internal` | A bug. The log has the stack, never the request body | Report it |

**AI timing.** Answers the app waits for (`/chat`, `/explanations`, `explain`) take at most about
75 s: at most 2 attempts of 30 s, including the wait a free tier's rate limit asks for. Responses
carry `ai: {provider, model, tier, waited_seconds, elapsed_seconds, input_tokens, output_tokens}` so
the app can say why it took long, and count each user's tokens per provider and model. The token
counts are what the provider reported for the answer that succeeded (refused attempts use none),
or `null` when it doesn't report usage.

### Security

Fields accept JSON only, never file paths. Set `ROCCA_ENGINE_API_KEY` whenever the API is reachable
from a network: every endpoint then requires the header `X-API-Key` (Swagger: "Authorize"). Without
it the API is open, which is fine only on 127.0.0.1. Call it from a server, never from a browser
(the key would be public): it sends no CORS headers on purpose.

## Inputs

The same for the API body and the Python function. **All percentages are fractions**
(0.15 = 15%); a value such as `15` is rejected with a clear error. Samples of every input are in
`samples/`.

### Account (SnapTrade)

| Field | Source |
|---|---|
| `positions` | SnapTrade `GET /accounts/{accountId}/positions/all` (`{"results": [...]}`, or the `results` list), as returned. The older `GET /accounts/{accountId}/positions` list and holdings response still work |
| `balances` | SnapTrade `GET /accounts/{accountId}/balances`, as returned |

The app's back end calls SnapTrade and passes the responses on; the engine does not call
SnapTrade. Crypto, options, bonds, short positions and non-USD holdings are ignored with a warning;
money-market funds (`cash_equivalent`) count as cash; `cash` items are skipped (the balances carry
the cash). To analyse several accounts together, concatenate their positions and balances. Positions
in a format the engine does not recognise are an error (422), never an all-cash account.

### Preferences

All keys optional.

| Key | Values | Default | Meaning |
|---|---|---|---|
| `risk_profile` | `conservative`, `moderate`, `aggressive` | `moderate` | Target volatility 6.5% / 11% / 16% |
| `targets` | `{name or ticker: fraction}` | none | e.g. `{"S&P 500": 0.60, "NVDA": 0.20, "BND": 0.15}`; the rest stays in cash. Names such as "S&P 500", "Nasdaq 100", "Total market", "International", "Bonds" and "Gold" map to ETFs |
| `target_tolerance` | fraction | `0.05` | Signals may tilt each target by up to this much; `0` = exact |
| `untargeted_holdings` | `sell`, `keep` | `sell` | What to do with holdings that are not in the targets |
| `limits` | `{"max_weight": f, "per_ticker": {ticker: f}}` | 25% per single stock | Caps per holding, e.g. `{"per_ticker": {"TSLA": 0.05}}` |
| `locked` | `[tickers]` | `[]` | Never traded |

With `targets`, the targets drive the mix and `risk_profile` only shapes the small tilts within
the tolerance. Without targets, the model picks the mix (VTI, VXUS, BND, GLD and the holdings) to
reach the profile's volatility.

### Prices

Daily **dividend-adjusted** closes, one column per ticker. They must cover every ticker the
client holds or targets, plus VTI, VXUS, BND and GLD, with at least 13 months of history (6 is the
minimum; tickers with less are reported as "frozen" and not traded).

- **API:** uses the server's price file (`ROCCA_PRICES_PATH`, default `data/prices.csv`), built
  with `POST /prices/refresh`; or send `prices` as `{ticker: {"YYYY-MM-DD": close}}`.
- **Python:** a pandas DataFrame indexed by date, or a CSV path.
- **Command line:** on the free plan some tickers may hit the rate limit; run the same command
  again and it resumes from `data/cache`.

```bash
python3 -m engine.market_data --tickers AAPL,NVDA,TSLA,VOO,VTI,VXUS,BND,GLD --start 2023-01-01 \
  --out data/prices.csv --cache data/cache
```

### News (optional)

`news`: the Massive `GET /v2/reference/news` response, as returned. By default the vendor's
sentiment labels are used; `score_news_with_llm: true` has the AI score each article instead.

### Options

| Field | Default | Meaning |
|---|---|---|
| `explain` | `false` | Also write the client-facing text with the AI (sends the holdings to the AI provider) |
| `score_news_with_llm` | `false` | Score news with the AI instead of the vendor's labels |
| `client_name` | none | Used in the AI text |
| `candidates` | VTI, VXUS, BND, GLD | Assets the model may buy when the client sets no targets |

## Output

| Field | Meaning |
|---|---|
| `status` | `"ok"`, or a reason no recommendation was possible (e.g. `"insufficient_data"`) |
| `trades` | List of `{ticker, action: BUY/SELL, shares, amount_usd, price}`; proposals only |
| `assets` | Per ticker: current/target weights, `reason_codes`, news headlines used |
| `current`, `after_trades` | Risk before/after: volatility, effective number of positions, cash, risk contribution |
| `allocation_mode` | `"user_targets"` (client's targets) or `"model"` (model picks the mix) |
| `coverage` | `unpriced`: tickers with no price data, left out of the analysis; `frozen`: too little history, held as they are; `fetching`: unpriced tickers being downloaded now |
| `warnings`, `model_notes` | Caveats the app or the AI should pass on |
| `client_explanation` | Plain-English proposal (only with `explain`; `explain_style: "simple"` for no jargon). Paragraphs, bullets and **bold**, no tables |
| `client_explanation_checks` | Automatic checks on that text |
| `ai` | Which AI wrote the text, its tier and how long it waited (only with `explain`) |

### Check-up

`POST /checkup` returns `{status, level, insights, next_move, recommendation}`. Each insight
compares the account **now** with the account **after the proposed trades** (the client's plan as
the engine resolved it), so an account with nothing to trade is never flagged, and a plan the
limits can't reach isn't held against the client.

| Field | Meaning |
|---|---|
| `level` | `on_track` (no trades), `worth_a_look`, or `needs_attention` (two or more `attention` insights). Null when `status` isn't `"ok"` |
| `insights` | `{code, severity, params}`, most important first. Codes and fractions only: the app writes the words |
| `next_move` | The largest proposed trade with its `reason_codes`, `trade_count` (all trades) and `moved_usd` (their sum). Null when none |
| `recommendation` | Exactly what `POST /recommendations` returns |

| Code | Severity | When | `params` |
|---|---|---|---|
| `risk_above_plan` | attention | Volatility now is over 1.25× the plan's | `current_vol`, `plan_vol` |
| `risk_below_plan` | info | Under 0.6× the plan's | same |
| `risk_on_plan` | ok | In between | same |
| `concentrated` | attention | The holding furthest above its size cap (broad funds excluded; a holding outside the client's targets is judged by the default 25% cap) | `ticker`, `weight`, `risk_share`, `cap`, `cap_is_yours` |
| `few_holdings` | info | Effective number of positions under 3, and the plan spreads the money at least 0.5 more | `effective_n`, `plan_effective_n` |
| `high_cash` | info | Cash more than 5 points above the plan's | `cash_weight`, `plan_cash_weight` |
| `on_plan` | ok | No trades proposed | none |

The thresholds are constants at the top of `engine/checkup.py`.

### Chat

`POST /chat` takes `messages` (the conversation, oldest first, ending with the client's question;
at most 20), the same account fields as `/recommendations`, `style` (`standard` or `simple`) and an
optional `portfolio_label` ("All accounts"). It returns `answer` (plain text with short paragraphs,
bullets and **bold**), `show` (up to two charts among `risk`, `risk_sources`, `trades`, `mix`),
`checks` (`forbidden_phrases` must be empty before showing the answer), `ai` and the full
`recommendation`, so the app draws the charts from the model's numbers, never the AI's. Nothing is
stored: send the conversation each time. The client's name is never sent to the AI.

**Before showing `client_explanation` to a client**, check `client_explanation_checks`: every
traded ticker mentioned (`missing_traded_tickers` empty), no promissory wording
(`forbidden_phrases` empty), disclaimer present (`has_disclaimer` true). If a check fails, show
the trades without the text and log it, or call `POST /explanations` to write it again.

## Python: one function

```python
from engine.rocca_api import recommend_for_client

result = recommend_for_client(
    positions=positions,          # SnapTrade positions (list, or path to JSON)
    balances=balances,            # SnapTrade balances (list, or path to JSON)
    preferences={"risk_profile": "moderate",
                 "targets": {"S&P 500": 0.60, "NVDA": 0.20, "BND": 0.15}},
    prices=prices_df,             # DataFrame or CSV path
    news=massive_news_json,       # optional (dict or path)
    explain=True,                 # optional: the AI writes the client-facing proposal
)
result["trades"]                  # proposed trades (nothing is executed)
```

Runs in about a second (most of it calibrating the risk level). `tests/test_api.py` shows complete
calls.

## Command line

| Command | What it does |
|---|---|
| `python3 -m scripts.quickstart` | The whole engine on the sample account: prices (`data/prices.csv`, else Massive, else labelled DEMO prices), trades, risk, warnings and the AI text. Saves `quickstart_output.json`; `--no-ai` skips the AI |
| `python3 -m scripts.run_recommendation ...` | One recommendation from JSON files (below) |
| `python3 -m engine.market_data ...` | Builds the price file from Massive (see [Prices](#prices)) |
| `python3 -m engine.llm_client which` | Which AI will be used |

```bash
python3 -m scripts.run_recommendation --snaptrade-positions samples/snaptrade_positions.json \
  --snaptrade-balances samples/snaptrade_balances.json --preferences samples/preferences.json \
  --prices data/prices.csv --news samples/massive_news_sample.json --explain --out proposal.json
```

## Deploy

Run it on a server next to the app, with `ROCCA_ENGINE_API_KEY` set and the app holding the same key.
The only state is the price file (`ROCCA_PRICES_PATH`, default `data/prices.csv`, plus `data/cache`):
it must survive restarts, and a new server answers 409 until `POST /prices/refresh` has run.

**Container (recommended):** the `Dockerfile` runs `uvicorn` without reload on `$PORT`. Mount a
volume on `/app/data`. Works as is on Railway, Render, Fly or Cloud Run with a volume.

```bash
docker build -t rocca-engine .
docker run -p 8000:8000 --env-file .env -v rocca-data:/app/data rocca-engine
```

**Vercel (Python functions):** possible, but not ready yet. It would need:
- the price file in external storage (e.g. Vercel Blob), since the function's disk is read-only
  apart from `/tmp`, which does not persist;
- a daily Vercel Cron calling `POST /prices/refresh`, because background downloads after a
  response (`coverage.fetching`) are not reliable on serverless;
- a check that numpy and pandas fit the function size limit, and acceptance of a cold start of a
  few seconds.

## Keys and AI providers

Keys live in `.env` (copy `.env.example`). **Never commit `.env` or a key**; share keys only
through a password manager, never via GitHub, chat or email.

| Key | Used for | Required? |
|---|---|---|
| `MASSIVE_API_KEY` | Daily prices (`POST /prices/refresh`, the quickstart, `engine.market_data`) | Only if prices come from Massive |
| One AI key (table below) | The client text (`explain`) and optional AI news scoring | Only for the AI parts |

The AI provider is chosen by whichever key is in `.env` (`engine/llm_client.py`):

| Provider | `.env` | Cost | Default model |
|---|---|---|---|
| Groq | `GROQ_API_KEY` | free tier, no card, rate-limited | `openai/gpt-oss-120b` |
| OpenRouter | `OPENROUTER_API_KEY` | free `:free` models, about 50 requests/day | `openrouter/free` (picks a free model) |
| Ollama | `ROCCA_LLM_PROVIDER=ollama` | free, runs locally | `llama3.1` |
| Anthropic | `ANTHROPIC_API_KEY` | paid | `claude-sonnet-5-5` |
| Any OpenAI-compatible API | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | varies | `LLM_MODEL` |

`LLM_MODEL` changes the model. `GET /health` or `python3 -m engine.llm_client which` shows which AI
will be used.

**Rate limits:** free tiers limit tokens per minute (Groq: 8,000, about one client explanation per
minute). When the provider says how long to wait, the engine waits (up to 60 s) and retries; a
longer limit, such as a daily one, returns the provider's error at once (HTTP 502 in the API).

**Privacy:** free tiers may use prompts to improve their models, and the prompt contains the
client's holdings. Use free tiers for testing with sample data; for real client data use a paid
tier with a no-training data policy, or Ollama (nothing leaves the machine). Smaller free models
also follow instructions less reliably, which is why `client_explanation_checks` exists.

## Project layout

| Path | Role |
|---|---|
| `api/` | HTTP API (FastAPI): `main.py` endpoints, `schemas.py` request/response models and Swagger examples, `prices.py` price file |
| `engine/rocca_api.py` | **Entry point** of the engine: `recommend_for_client()` |
| `engine/portfolio_model.py` | The model: risk estimate, risk-level calibration, optimiser, trades, reason codes |
| `engine/checkup.py` | The check-up read off a recommendation (`checkup_from()`) |
| `engine/snaptrade_adapter.py` | SnapTrade positions/balances to holdings, cash, prices |
| `engine/news_ingest.py`, `engine/news_signal.py` | Massive news to per-ticker scores (AI or vendor sentiment) |
| `engine/llm_client.py` | The two AI calls and the explanation prompt |
| `engine/market_data.py` | Daily prices from Massive (dividend-adjusted) |
| `engine/env.py` | Loads `.env` |
| `scripts/` | `quickstart.py` and `run_recommendation.py` (command line) |
| `tests/`, `run_tests.sh` | Tests; they also document expected behaviour |
| `samples/` | Sample SnapTrade account, preferences and Massive news |

## Model status

- **Tested:** unit tests on every component, and a 20-year walk-forward backtest on real prices
  (2006-2026): the model matched SPY's return with about 70% of its volatility and half its worst
  drawdown. Those figures used a fixed list of today's large caps, so they are optimistic.
- **Defaults** (`engine.portfolio_model.ModelConfig`): risk profiles defined by target volatility
  (6.5% / 11% / 16%); cash capped at 10% when the model picks the mix; no momentum tilt; risk model
  = EWMA volatilities with 3-year correlations. All can be changed per call via `ModelConfig`.
- Not in this package (kept in the research repository): multi-account tax-aware placement,
  learned return signals, the evaluation harness and the point-in-time universe.

Not investment, tax or legal advice. Proposals must be reviewed and approved by the client.
