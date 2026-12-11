"""The chat: context sent to the AI, reply parsing, checks, typed AI errors and the time budget.
No network: a fake client and a fake HTTP provider."""
import json
import os

from engine import llm_client as lc
from engine import portfolio_model as pm
from engine.rocca_api import recommend_for_client

TK = ["AAPL", "TSLA", "NVDA", "VOO", "BND", "VTI", "VXUS", "GLD"]
prices = pm._synthetic_prices(TK)
out = recommend_for_client("samples/snaptrade_positions.json", "samples/snaptrade_balances.json",
                           json.load(open("samples/preferences.json")), prices)
assert out["status"] == "ok" and out["trades"]


class _Block:
    def __init__(self, text): self.text = text
class _Usage:
    def __init__(self, i, o): self.input_tokens, self.output_tokens = i, o
class _Msg:
    def __init__(self, text, usage=None):
        self.content = [_Block(text)]
        if usage:
            self.usage = _Usage(*usage)
class FakeClient:
    def __init__(self, reply, usage=None):
        self.reply, self.usage, self.calls, self.messages = reply, usage, [], self
    def create(self, **kw):
        self.calls.append(kw)
        return _Msg(self.reply, self.usage)


# 1. answer + charts; the SHOW line is removed from the text; unknown charts dropped
fake = FakeClient("Your portfolio swings about **30%** a year. NVDA carries most of the risk.\n\n"
                  "SHOW: risk, risk_sources, sparkles")
res = lc.chat_about_portfolio(out, [{"role": "user", "content": "How risky is my portfolio?"}],
                              portfolio_label="All accounts", client=fake)
assert res["answer"].startswith("Your portfolio swings") and "SHOW" not in res["answer"], res
assert res["show"] == ["risk", "risk_sources"], res["show"]
assert res["checks"] == {"forbidden_phrases": [], "unknown_tickers_mentioned": [], "word_count": 13}, res["checks"]
assert set(res["ai"]) == {"provider", "model", "tier", "waited_seconds", "elapsed_seconds",
                          "input_tokens", "output_tokens"}
# a client that doesn't report usage: no token counts, rather than a guess
assert res["ai"]["input_tokens"] is None and res["ai"]["output_tokens"] is None
# an Anthropic-style client reports them on the message
res = lc.chat_about_portfolio(out, [{"role": "user", "content": "q"}],
                              client=FakeClient("NVDA carries most of the risk.\nSHOW: risk", (1834, 212)))
assert (res["ai"]["input_tokens"], res["ai"]["output_tokens"]) == (1834, 212), res["ai"]
for bad in (-1, True, "12", 1.5):         # only non-negative integers count
    assert lc._count(bad) is None

# 2. what the AI receives: the data in the system prompt, conversation as turns, no client name
call = fake.calls[-1]
assert call["system"].startswith(lc.CHAT_SYSTEM_PROMPT)
ctx = json.loads(call["system"].split("```json\n", 1)[1].rsplit("\n```", 1)[0])
assert ctx["portfolio"] == "All accounts" and ctx["trades"] == out["trades"]
assert {"config", "position_limits", "solver_iterations"}.isdisjoint(ctx), "internals are not sent"
nvda = next(a for a in ctx["assets"] if a["ticker"] == "NVDA")
assert nvda["current_value_usd"] == round(nvda["current_weight"] * out["portfolio_value_usd"])
assert "momentum_zscore" not in nvda
assert call["messages"] == [{"role": "user", "content": "How risky is my portfolio?"}]

# 3. conversation clean-up: leading assistant turns dropped, same-role turns merged
msgs = lc._chat_messages([{"role": "assistant", "content": "Hi!"}, {"role": "user", "content": "a"},
                          {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"},
                          {"role": "user", "content": "d"}])
assert msgs == [{"role": "user", "content": "a\n\nb"}, {"role": "assistant", "content": "c"},
                {"role": "user", "content": "d"}], msgs
for bad in ([], [{"role": "assistant", "content": "x"}], [{"role": "user", "content": "q"},
                                                          {"role": "assistant", "content": "a"}]):
    try:
        lc._chat_messages(bad)
        raise AssertionError("should need a final user question")
    except ValueError:
        pass

# 4. simple style, forbidden phrases flagged, invented tickers flagged
fake = FakeClient("You should buy ZZZZ now.\nSHOW:")
res = lc.chat_about_portfolio(out, [{"role": "user", "content": "q"}], style="simple", client=fake)
assert fake.calls[-1]["system"].split("Portfolio model output")[0].rstrip().endswith(lc.SIMPLE_STYLE.strip())
assert res["checks"]["forbidden_phrases"] == ["you should"] and res["checks"]["unknown_tickers_mentioned"] == ["ZZZZ"]
assert res["show"] == []

# 5. no recommendation possible: no charts; no trades: no trade chart
assert lc._parse_chat_reply("x\nSHOW: risk", {"status": "insufficient_data"}) == ("x", [])
assert lc._parse_chat_reply("x\n**SHOW:** trades, mix", {"status": "ok", "trades": []}) == ("x", ["mix"])
try:
    lc.chat_about_portfolio(out, [{"role": "user", "content": "q"}], client=FakeClient("SHOW: risk"))
    raise AssertionError("an empty answer is an error")
except RuntimeError:
    pass

# 6. explanation: no tables asked for, simple style, AI meta returned
fake = FakeClient("**In short**\nSells TSLA, AAPL and NVDA; buys VOO and BND.\n\nThis is not investment advice.")
res = lc.explain_recommendation(out, client=fake, style="simple")
assert "No Markdown tables" in lc.EXPLAIN_SYSTEM_PROMPT
assert fake.calls[-1]["system"] == lc.EXPLAIN_SYSTEM_PROMPT + lc.SIMPLE_STYLE
assert res["checks"]["has_disclaimer"] and res["ai"]["tier"] == "paid"

# 7. typed errors and tiers, with a fake OpenAI-compatible provider
import time as _time
import requests as _requests
AI_VARS = ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "ROCCA_LLM_PROVIDER",
           "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "ROCCA_EXPLAIN_MODEL", "ROCCA_SCORING_MODEL")
saved = {k: os.environ.pop(k) for k in list(os.environ) if k in AI_VARS}


class _Resp:
    def __init__(self, code, payload, headers=None):
        self.status_code, self._p, self.headers = code, payload, headers or {}
        self.text = json.dumps(payload)
    def json(self): return self._p


def _seq(*responses):
    it = iter(responses)
    def post(url, headers=None, json=None, timeout=None):
        sent.append({"url": url, "json": json, "timeout": timeout})
        return next(it)
    return post


sent, slept = [], []
ok = _Resp(200, {"choices": [{"message": {"content": "Your risk is mostly NVDA.\nSHOW: risk_sources"}}]})
orig = (_requests.post, _time.sleep)
_time.sleep = slept.append
try:
    assert lc.ai_tier() == "none"
    try:
        lc.chat_about_portfolio(out, [{"role": "user", "content": "q"}])
        raise AssertionError("no AI configured")
    except lc.AINotConfigured as e:
        assert "No AI configured" in str(e)

    os.environ["GROQ_API_KEY"] = "test-key"
    assert lc.ai_tier() == "free"
    # a short rate limit: waits, retries, reports the wait
    _requests.post = _seq(_Resp(429, {"error": {"message": "Please try again in 7s."}}), ok)
    res = lc.chat_about_portfolio(out, [{"role": "user", "content": "Where is my risk?"}])
    assert res["show"] == ["risk_sources"] and res["ai"]["tier"] == "free" and res["ai"]["waited_seconds"] == 7.5
    assert slept == [7.5] and all(c["timeout"] <= lc.INTERACTIVE_TIMEOUT for c in sent[-2:])
    assert sent[-1]["json"]["messages"][0]["role"] == "system"
    assert res["ai"]["input_tokens"] is None, "no usage in the answer: no counts"
    # token usage: read from the answer that succeeded; the refused attempt used none
    ok_usage = _Resp(200, {"choices": [{"message": {"content": "Mostly NVDA.\nSHOW: risk"}}],
                           "usage": {"prompt_tokens": 2051, "completion_tokens": 187, "total_tokens": 2238}})
    _requests.post = _seq(_Resp(429, {"error": {"message": "Please try again in 1s."}}), ok_usage)
    res = lc.chat_about_portfolio(out, [{"role": "user", "content": "Where is my risk?"}])
    assert (res["ai"]["input_tokens"], res["ai"]["output_tokens"]) == (2051, 187), res["ai"]
    sent.clear(); slept.clear()
    # a daily limit: no waiting, a typed error with the provider's wait
    sent.clear(); slept.clear()
    _requests.post = _seq(_Resp(429, {"error": {"message": "Rate limit reached on requests per day. "
                                                           "Please try again in 12m3s."}}))
    try:
        lc.chat_about_portfolio(out, [{"role": "user", "content": "q"}])
        raise AssertionError("should give up")
    except lc.AIRateLimited as e:
        assert e.retry_after_seconds == 723.0 and isinstance(e, RuntimeError) and not slept
    # interactive calls: 2 attempts at most, then a typed rate-limit error
    sent.clear()
    _requests.post = _seq(_Resp(429, {}), _Resp(429, {}))
    try:
        lc.chat_about_portfolio(out, [{"role": "user", "content": "q"}])
        raise AssertionError("should give up")
    except lc.AIRateLimited:
        assert len(sent) == 2
    # any other provider error: a plain RuntimeError (the API maps it to ai_provider_error)
    _requests.post = _seq(_Resp(400, {"error": "bad model"}))
    try:
        lc.chat_about_portfolio(out, [{"role": "user", "content": "q"}])
        raise AssertionError("should fail")
    except RuntimeError as e:
        assert not isinstance(e, (lc.AIRateLimited, lc.AINotConfigured)) and "400" in str(e)
    del os.environ["GROQ_API_KEY"]
    os.environ["ROCCA_LLM_PROVIDER"] = "ollama"
    assert lc.ai_tier() == "local"
finally:
    _requests.post, _time.sleep = orig
    for k in AI_VARS:
        os.environ.pop(k, None)
    os.environ.update(saved)

print("ALL CHAT CHECKS PASSED")
