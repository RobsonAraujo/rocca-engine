# Rocca engine

> **New to this?** Start with [SETUP.md](SETUP.md): step-by-step, no programming experience needed.

Python engine that turns a client's brokerage account (via SnapTrade), their preferences and
optional news (Massive) into **proposed** trades, plus an optional plain-English explanation
written by an LLM. It never places trades: the app shows the proposal and the client approves.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add GROQ_API_KEY (free AI) and MASSIVE_API_KEY (prices)
set -a; source .env; set +a     # or load .env with your framework's secrets handling
bash run_tests.sh               # every suite should print "... PASSED"
python quickstart.py            # full result on the sample account in under a minute
```

Keys are read from environment variables only. **Never commit `.env` or a key.**

## Quickstart (one command)

```bash
python quickstart.py
```
Loads keys from `.env`, gets prices (`data/prices.csv` if present, else downloads them from Massive
when `MASSIVE_API_KEY` is set, else uses clearly labelled DEMO prices), runs the engine on the
sample account in `samples/`, and prints the proposed trades, risk before/after, warnings and,
with an AI key set (e.g. a free `GROQ_API_KEY`), the AI-written explanation for the client. Output is also saved to
`quickstart_output.json`. `--no-ai` skips the AI call.

## Keys

| Key | Used for | Required? |
|---|---|---|
| `MASSIVE_API_KEY` | daily prices via `market_data.py` / `quickstart.py` | only if prices come from Massive |
| one AI key: `GROQ_API_KEY` or `OPENROUTER_API_KEY` (free tiers), or `ANTHROPIC_API_KEY` (paid), or `ROCCA_LLM_PROVIDER=ollama` (free, local) | AI explanation (`explain=True`) and optional AI news scoring | only for the AI parts |

Put them in `.env` (copy `.env.example`). Never commit `.env`; share keys only through a password
manager, never via GitHub, chat or email.

## Integration: one function

```python
from rocca_api import recommend_for_client

result = recommend_for_client(
    positions=positions,          # SnapTrade GET /accounts/{id}/positions  (list, or path to JSON)
    balances=balances,            # SnapTrade GET /accounts/{id}/balances   (list, or path to JSON)
    preferences={                 # from the app (all keys optional)
        "risk_profile": "moderate",                      # conservative | moderate | aggressive
        "targets": {"S&P 500": 0.60, "NVDA": 0.20, "BND": 0.15},   # fractions; rest = cash
        "target_tolerance": 0.05,                        # signals may tilt each target +/- 5 points
        "untargeted_holdings": "sell",                   # or "keep"
        "limits": {"max_weight": 0.25, "per_ticker": {"TSLA": 0.05}},
        "locked": ["AAPL"],                              # never trade these
    },
    prices=prices_df,             # pandas DataFrame (or CSV path), see "Prices" below
    news=massive_news_json,       # optional: Massive /v2/reference/news response (dict or path)
    explain=True,                 # optional: LLM writes the client-facing proposal
    score_news_with_llm=False,    # optional: LLM scores each article (else vendor sentiment)
)
```

Runs in about a second (most of it calibrating the risk level). Samples of every input are in
`samples/`; `test_api.py` shows complete calls.

**All percentages are fractions** (0.15 = 15%). A value such as `15` is rejected with a clear error.

### Prices

A DataFrame indexed by date (daily), one column per ticker, **dividend-adjusted** closing prices.
It must include every ticker the client holds or targets, plus VTI, VXUS, BND and GLD (used when
the client has no targets), with at least 13 months of history (6 is the minimum; tickers with
less are reported as "frozen" and not traded). `market_data.py` builds this file from Massive:

```bash
python market_data.py --tickers AAPL,NVDA,TSLA,VOO,VTI,VXUS,BND,GLD --start 2023-01-01 --out data/prices.csv
```

### Output (main fields)

| Field | Meaning |
|---|---|
| `status` | `"ok"`, or a reason no recommendation was possible |
| `trades` | list of `{ticker, action: BUY/SELL, shares, amount_usd, price}`; proposals only |
| `assets` | per ticker: current/target weights, `reason_codes`, news headlines used |
| `current`, `after_trades` | risk before/after: volatility, effective number of positions, cash, risk contribution |
| `allocation_mode` | `"user_targets"` (client's targets) or `"model"` (model picks the mix) |
| `warnings`, `model_notes` | caveats the app/LLM should pass on |
| `client_explanation` | plain-English proposal (only with `explain=True`) |
| `client_explanation_checks` | automatic checks on that text (see below) |

**Before showing `client_explanation` to a client**, check `client_explanation_checks`: every
traded ticker mentioned (`missing_traded_tickers` empty), no promissory wording
(`forbidden_phrases` empty), disclaimer present (`has_disclaimer` true). If a check fails, show
the trades without the text and log it.

## The AI

`llm_client.py` holds the two LLM calls: `explain_recommendation()` (the client proposal) and
`make_score_fn()` (news scoring). The provider is chosen by whichever key is in `.env`:

| Provider | `.env` | Cost | Default model |
|---|---|---|---|
| Groq | `GROQ_API_KEY` | free tier, no card, rate-limited | `llama-3.3-70b-versatile` |
| OpenRouter | `OPENROUTER_API_KEY` | free `:free` models, about 50 requests/day | `openrouter/free` (picks a free model) |
| Ollama | `ROCCA_LLM_PROVIDER=ollama` | free, runs locally | `llama3.1` |
| Anthropic | `ANTHROPIC_API_KEY` | paid | `claude-sonnet-5-5` |
| Any OpenAI-compatible API | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | varies | `LLM_MODEL` |

`python llm_client.py which` shows which AI will be used. `LLM_MODEL` changes the model.

**Privacy:** free tiers may use prompts to improve their models, and the prompt contains the
client's holdings. Use free tiers for testing with sample data; for real client data use a paid
tier with a no-training data policy, or Ollama (nothing leaves the machine). Smaller free models
also follow instructions less reliably, which is why `client_explanation_checks` exists: show the
text only when the checks pass.

## Command line (same engine)

```bash
python run_recommendation.py --snaptrade-positions samples/snaptrade_positions.json \
  --snaptrade-balances samples/snaptrade_balances.json --preferences samples/preferences.json \
  --prices data/prices.csv --news samples/massive_news_sample.json --explain --out proposal.json
```

## Files

| File | Role |
|---|---|
| `rocca_api.py` | **Entry point** for the back end |
| `portfolio_model.py` | The model: risk estimate, risk-level calibration, optimiser, trades, reason codes |
| `snaptrade_adapter.py` | SnapTrade positions/balances to holdings, cash, prices |
| `news_ingest.py`, `news_signal.py` | Massive news to per-ticker scores (LLM or vendor sentiment) |
| `llm_client.py` | The two LLM calls and the explanation prompt |
| `market_data.py` | Daily prices from Massive (dividend-adjusted) |
| `run_recommendation.py` | Command-line version |
| `test_*.py`, `run_tests.sh` | Tests; they also document expected behaviour |

## Model status

- **Tested:** unit tests on every component, and a 20-year walk-forward backtest on real prices
  (2006-2026): the model matched SPY's return with about 70% of its volatility and half its worst
  drawdown. Those figures used a fixed list of today's large caps, so they are optimistic.
- **Defaults** (`portfolio_model.ModelConfig`): risk profiles defined by target volatility
  (6.5% / 11% / 16%); cash capped at 10% when the model picks the mix; no momentum tilt; risk model
  = EWMA volatilities with 3-year correlations. All can be changed per call via `ModelConfig`.
- Not in this package (kept in the research repository): multi-account tax-aware placement,
  learned return signals, the evaluation harness and the point-in-time universe.

Not investment, tax or legal advice. Proposals must be reviewed and approved by the client.
