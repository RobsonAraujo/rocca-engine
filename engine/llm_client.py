"""
llm_client.py
=============

The two places where an LLM plugs into the model:

  1. make_score_fn()          -> scores news articles (fills samples/news_item.schema.json)
  2. explain_recommendation() -> turns the model's JSON output into a client-facing proposal

Which AI is used (set in .env; the first match wins unless ROCCA_LLM_PROVIDER is set):

  provider     key variable         free?                      default model
  anthropic    ANTHROPIC_API_KEY    paid                       claude-sonnet-5-5 / claude-haiku-5-5
  groq         GROQ_API_KEY         free tier, no card         openai/gpt-oss-120b
  openrouter   OPENROUTER_API_KEY   free models (":free")      openrouter/free (picks a free model)
  ollama       (none)               free, runs on your machine llama3.1   (data never leaves it)
  custom       LLM_API_KEY          any OpenAI-compatible API  LLM_MODEL, with LLM_BASE_URL

Override the model with LLM_MODEL (all tasks) or ROCCA_EXPLAIN_MODEL / ROCCA_SCORING_MODEL.
Free tiers are rate-limited and may use your prompts to improve their models: fine for testing
with sample data; for real client data use a paid tier or a local model (ollama).

CLI:
    python -m engine.llm_client explain recommendation.json      # prints the client text
    python -m engine.llm_client which                            # which AI would be used
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Callable, Optional

SCORING_MODEL = os.environ.get("ROCCA_SCORING_MODEL", "claude-haiku-5-5")   # Anthropic defaults
EXPLAIN_MODEL = os.environ.get("ROCCA_EXPLAIN_MODEL", "claude-sonnet-5-5")

PRESETS = {
    "anthropic": {"key_env": "ANTHROPIC_API_KEY"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "model": "openai/gpt-oss-120b"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
                   "model": "openrouter/free"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": None, "model": "llama3.1"},
    "custom": {"base_url": None, "key_env": "LLM_API_KEY", "model": None},
}
NO_AI_MESSAGE = ("No AI configured. Put ONE of these in .env: ANTHROPIC_API_KEY (paid), "
                 "GROQ_API_KEY or OPENROUTER_API_KEY (free tiers), or ROCCA_LLM_PROVIDER=ollama "
                 "(free, local). See SETUP.md.")


def provider() -> Optional[str]:
    """The AI provider to use, from ROCCA_LLM_PROVIDER or from whichever key is set."""
    p = os.environ.get("ROCCA_LLM_PROVIDER", "").strip().lower()
    if p:
        if p not in PRESETS:
            raise RuntimeError(f"ROCCA_LLM_PROVIDER={p!r} is not one of {sorted(PRESETS)}")
        return p
    for name in ("anthropic", "groq", "openrouter"):
        if os.environ.get(PRESETS[name]["key_env"]):
            return name
    if os.environ.get("LLM_BASE_URL"):
        return "custom"
    return None


def llm_configured() -> bool:
    try:
        p = provider()
    except RuntimeError:
        return False
    if p is None:
        return False
    key_env = PRESETS[p]["key_env"]
    if p == "custom" and not os.environ.get("LLM_BASE_URL"):
        return False
    return key_env is None or bool(os.environ.get(key_env)) or p == "custom"


def _model(kind: str) -> str:
    """kind: 'explain' or 'scoring'."""
    p = provider()
    task_env = "ROCCA_EXPLAIN_MODEL" if kind == "explain" else "ROCCA_SCORING_MODEL"
    if p == "anthropic" or p is None:
        return EXPLAIN_MODEL if kind == "explain" else SCORING_MODEL
    m = os.environ.get(task_env) or os.environ.get("LLM_MODEL") or PRESETS[p].get("model")
    if not m:
        raise RuntimeError("Set LLM_MODEL in .env to the model name your provider offers.")
    return m


def describe_provider() -> str:
    if not llm_configured():
        return "none"
    p = provider()
    return f"{p} (explain: {_model('explain')}, news scoring: {_model('scoring')})"

EXPLAIN_SYSTEM_PROMPT = """\
You are Rocca, an investing assistant. You receive the JSON output of a portfolio model and
write a short proposal for the client in plain English. The client may be a beginner.

Facts
- Use ONLY facts, numbers and tickers that appear in the JSON. Never invent figures, prices,
  forecasts or reasons. If something is not in the JSON, do not say it.
- Round sensibly: percentages to one decimal place, dollars to whole dollars.
- Expected returns in the JSON are uncertain model estimates. Never present them as predictions
  or promises. Prefer describing risk (volatility, concentration, risk contribution) over return.

What to write (use these headings, keep the whole thing under about 350 words)
1. "In short": two or three sentences: what the proposal does and the main reason.
2. "Proposed trades": one line per trade: action, ticker, approximate dollar amount, and the
   reason in plain words, taken from that asset's reason_codes.
3. "What changes": risk before vs after (volatility, effective number of positions, cash),
   from "current" and "after_trades" (or the household equivalents).
4. "Taxes": only if a tax_summary is present: estimated tax, and whether losses are used.
   Say these are estimates based on stated assumptions.
5. "Good to know": the most important warnings and model_notes, in plain words.

Reason codes in plain words
- exceeds_max_position_size: above the default 25% limit for one company
- exceeds_user_limit: above a limit the client set
- high_risk_contribution: carries much more of the portfolio's risk than its size suggests
- adds_diversification: new holding that spreads risk
- rebalance_to_target: moves back toward the client's own target
- not_in_target_allocation: not part of the client's plan
- model_tilt_within_tolerance: signals nudged this slightly away from the target
- strong_recent_trend / weak_recent_trend: price trend over the past year (a weak signal)
- positive_news_flow / negative_news_flow: recent news, as scored; mention a headline if given
- elevated_event_risk: a scheduled event (e.g. earnings) soon; the model treats it as riskier
- change_below_trade_threshold: too small a change to be worth trading
- locked_by_user: the client asked not to trade it

Tone and limits
- Friendly, calm, plain. No jargon without a short explanation.
- These are PROPOSALS: nothing happens until the client approves.
- Do not say "you should", "guaranteed", "will rise", "can't lose" or similar. Do not give tax
  or legal advice; suggest asking a tax professional for tax questions.
- End with one line: "This is not investment advice. Review the proposal before approving."
"""

FORBIDDEN = ["guarantee", "will rise", "can't lose", "cannot lose", "risk-free return", "you should"]


def _client():
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("pip install anthropic") from e
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("Set ANTHROPIC_API_KEY in the environment (e.g. in .env).")
    return anthropic.Anthropic()


MAX_RETRY_WAIT = 60.0      # seconds: the longest wait a provider may ask for before we give up
_WAIT_IN_TEXT = re.compile(r"try again in ((?:\d+(?:\.\d+)?(?:h|ms|m|s))+)", re.I)
_WAIT_UNITS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


def _retry_wait(r, attempt: int) -> Optional[float]:
    """Seconds to wait before retrying a failed call: what the provider asks for (Retry-After
    header, or e.g. "Please try again in 8.75s" in Groq's message), at least a short back-off.
    None when the provider asks for longer than MAX_RETRY_WAIT (e.g. a daily limit): give up."""
    backoff = 3.0 * (attempt + 1)
    asked = None
    try:
        asked = float((getattr(r, "headers", None) or {}).get("retry-after"))
    except (TypeError, ValueError):
        m = _WAIT_IN_TEXT.search(getattr(r, "text", "") or "")
        if m:
            asked = sum(float(n) * _WAIT_UNITS[u.lower()]
                        for n, u in re.findall(r"(\d+(?:\.\d+)?)(h|ms|m|s)", m.group(1), re.I))
    if asked is None:
        return backoff
    wait = max(backoff, asked + 0.5)
    return wait if wait <= MAX_RETRY_WAIT else None


def _call_openai_compatible(p: str, model: str, prompt: str, system: Optional[str], max_tokens: int) -> str:
    import time
    import requests
    base = (os.environ.get("LLM_BASE_URL") if p == "custom" else PRESETS[p]["base_url"]) or ""
    key_env = PRESETS[p]["key_env"]
    key = os.environ.get(key_env) if key_env else None
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.2}
    url = base.rstrip("/") + "/chat/completions"
    for attempt in range(3):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=120)
        except requests.RequestException as e:
            raise RuntimeError(f"{p}: cannot reach {base} ({type(e).__name__})") from e
        if r.status_code in (429, 500, 502, 503) and attempt < 2:     # free tiers: wait and retry
            wait = _retry_wait(r, attempt)
            if wait is not None:                    # None: asks for too long; report it below
                time.sleep(wait)
                continue
        if r.status_code != 200:
            raise RuntimeError(f"{p} API error {r.status_code}: {r.text[:300]}")
        text = (r.json().get("choices") or [{}])[0].get("message", {}).get("content") or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # reasoning models
    raise RuntimeError(f"{p} API error 429: rate limit reached; wait and retry")


def _call(model: Optional[str], prompt: str, system: Optional[str] = None, max_tokens: int = 4000,
          client=None, kind: str = "explain") -> str:
    if client is not None:                                     # injected client (tests): Anthropic-style
        kw = {"model": model or (EXPLAIN_MODEL if kind == "explain" else SCORING_MODEL),
              "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
        if system:
            kw["system"] = system
        msg = client.messages.create(**kw)
        return "".join(getattr(b, "text", "") for b in msg.content)
    p = provider()
    if p is None or not llm_configured():
        raise RuntimeError(NO_AI_MESSAGE)
    model = model or _model(kind)
    if p == "anthropic":
        kw = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
        if system:
            kw["system"] = system
        msg = _client().messages.create(**kw)
        return "".join(getattr(b, "text", "") for b in msg.content)
    return _call_openai_compatible(p, model, prompt, system, max_tokens)


# ---------------------------------------------------------------------------
# 1. News scoring
# ---------------------------------------------------------------------------
def make_score_fn(model: Optional[str] = None, client=None) -> Callable[[str], str]:
    """Returns score_fn(prompt) -> reply text, for news_ingest.news_signal_from_file()."""
    def score_fn(prompt: str) -> str:
        return _call(model, prompt, max_tokens=8000, client=client, kind="scoring")
    return score_fn


# ---------------------------------------------------------------------------
# 2. Client explanation
# ---------------------------------------------------------------------------
def _compact(out: dict) -> dict:
    """Keep what the explanation needs; drop bulky internals (config, value series)."""
    drop = {"config", "solver_iterations", "value_series"}
    return {k: v for k, v in out.items() if k not in drop}


def explain_recommendation(out: dict, model: Optional[str] = None, client=None,
                           client_name: Optional[str] = None) -> dict:
    """Returns {"text": ..., "checks": {...}}. checks flags problems for a human/QA to review."""
    who = f"The client's name is {client_name}. " if client_name else ""
    prompt = (who + "Here is the portfolio model's output. Write the proposal.\n\n```json\n"
              + json.dumps(_compact(out), indent=1, default=str) + "\n```")
    text = _call(model, prompt, system=EXPLAIN_SYSTEM_PROMPT, max_tokens=2000, client=client, kind="explain")
    return {"text": text, "checks": check_explanation(text, out)}


def check_explanation(text: str, out: dict) -> dict:
    """Cheap automatic checks on the LLM's text. Not a substitute for review."""
    low = text.lower()
    traded = sorted({t["ticker"] for t in out.get("trades", [])})
    known = set(traded) | {a.get("ticker") for a in out.get("assets", [])} | \
        {a.get("ticker") for a in (out.get("household_analysis") or {}).get("assets", [])}
    mentioned = set(re.findall(r"\b[A-Z]{2,5}\b", text))
    common = {"ETF", "IRA", "USD", "US", "LLC", "AI", "CEO", "FAQ", "OK", "IN", "ROTH", "SEC", "S", "P"}
    return {
        "missing_traded_tickers": [t for t in traded if t not in text],
        "unknown_tickers_mentioned": sorted(m for m in mentioned - known - common if len(m) <= 5)[:10],
        "forbidden_phrases": [f for f in FORBIDDEN if f in low],
        "has_disclaimer": "not investment advice" in low,
        "word_count": len(text.split()),
    }


def _main(argv=None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if argv[:1] == ["which"]:
        print(describe_provider() if llm_configured() else NO_AI_MESSAGE)
        return 0
    if len(argv) != 2 or argv[0] != "explain":
        print("usage: python -m engine.llm_client explain recommendation.json | python -m engine.llm_client which",
              file=sys.stderr)
        return 2
    out = json.load(open(argv[1]))
    res = explain_recommendation(out)
    print(res["text"])
    print("\n--- checks ---\n" + json.dumps(res["checks"], indent=1), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(_main())
