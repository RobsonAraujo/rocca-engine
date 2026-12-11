# Rocca engine

Turns a client's brokerage account (via SnapTrade), their preferences and optional news (Massive)
into **proposed** trades, plus an optional plain-English explanation written by an AI.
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
| GET | `/health` | Status, AI in use, whether the Massive key is set, price file summary (never key values) |
| POST | `/recommendations` | **Proposed trades for one account** (`recommend_for_client()`) |
| POST | `/explanations` | AI text for a recommendation already computed (write it again without recomputing) |
| GET | `/prices` | What the server's price file holds |
| POST | `/prices/refresh` | Downloads or resumes prices from Massive into the price file |

Typical flow:
1. `GET /health`: check the AI and the price file.
2. `POST /prices/refresh` if the price file is missing or lacks the client's tickers.
3. `POST /recommendations` with the SnapTrade positions and balances and the client's preferences.
4. Show `client_explanation` only when `client_explanation_checks` pass (see [Output](#output)).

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

| Code | When | What to do |
|---|---|---|
| 409 | No price file on the server | Call `POST /prices/refresh`, or send `prices` in the request |
| 422 | Invalid input, e.g. a target of `60` instead of `0.60`, or an unknown preference key | The message says what to fix |
| 502 | AI not configured, or the AI provider returned an error (e.g. a rate limit longer than 60 s) | The message includes the provider's error |
| 503 | `MASSIVE_API_KEY` not set (`/prices/refresh`) | Add it to `.env` and restart the API |

### Security

Fields accept JSON only, never file paths. The API listens on 127.0.0.1 (this computer only) and
has **no login yet**: add authentication before exposing it to a network.

## Inputs

The same for the API body and the Python function. **All percentages are fractions**
(0.15 = 15%); a value such as `15` is rejected with a clear error. Samples of every input are in
`samples/`.

### Account (SnapTrade)

| Field | Source |
|---|---|
| `positions` | SnapTrade `GET /accounts/{accountId}/positions`, as returned |
| `balances` | SnapTrade `GET /accounts/{accountId}/balances`, as returned |

The app's back end calls SnapTrade and passes the responses on; the engine does not call
SnapTrade. Crypto, options, short positions and non-USD holdings are ignored with a warning;
money-market funds count as cash.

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
| `warnings`, `model_notes` | Caveats the app or the AI should pass on |
| `client_explanation` | Plain-English proposal (only with `explain`) |
| `client_explanation_checks` | Automatic checks on that text |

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
