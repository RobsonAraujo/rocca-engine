"""LLM integration tests.

OFFLINE part (always runs): a fake LLM checks the plumbing: prompt building, reply parsing,
explanation checks.
LIVE part (runs only if an AI is configured: ANTHROPIC_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY or
ROCCA_LLM_PROVIDER=ollama): real calls to score the sample news and explain a sample recommendation.
"""
import json
import os
import sys

from engine import llm_client as lc
from engine import news_ingest as ni
from engine import portfolio_model as pm

TK = ["AAPL", "TSLA", "NVDA", "VOO", "BND", "VTI", "MSFT"]
prices = pm._synthetic_prices(TK)
AS_OF = "2026-11-27T21:00:00+00:00"
NEWS = "samples/massive_news_sample.json"
CFG = pm.ModelConfig(target_weights={"S&P 500": 0.6, "NVDA": 0.2, "BND": 0.15})
H = {"AAPL": 20, "TSLA": 25, "NVDA": 10}


# ---------------- offline: fake client --------------------------------------------
class _Block:
    def __init__(self, text): self.text = text
class _Msg:
    def __init__(self, text): self.content = [_Block(text)]
class FakeClient:
    """Mimics anthropic.Anthropic().messages.create."""
    def __init__(self): self.calls = []; self.messages = self
    def create(self, **kw):
        self.calls.append(kw)
        if kw.get("system"):                                   # explanation request
            return _Msg("In short\nThis proposal sells TSLA and AAPL and buys VOO and BND to match "
                        "your plan. NVDA is trimmed.\n\nThis is not investment advice. "
                        "Review the proposal before approving.")
        prompt = kw["messages"][0]["content"]                  # scoring request
        arts = json.loads(prompt[prompt.index("Articles:\n") + 10: prompt.rindex("\n\nReturn ONLY")])
        return _Msg("```json\n" + json.dumps([{
            "ticker": "NVDA", "published_at": a["published_at"], "source": a["source"], "url": a["url"],
            "headline": a["headline"], "event_type": "earnings", "direction": 0.6, "confidence": 0.8,
            "novelty": 0.9, "horizon": "weeks", "scheduled_event_date": None, "summary": "Beat."}
            for a in arts if "NVDA" in a["tickers"]]) + "\n```")

fake = FakeClient()
sig = ni.news_signal_from_file(NEWS, TK, AS_OF, score_fn=lc.make_score_fn(client=fake))
assert sig.score["NVDA"] > 0 and not sig.notes, "LLM path used, not the vendor fallback"
assert fake.calls[0]["model"] == lc.SCORING_MODEL
out = pm.recommend(H, 1500, prices, CFG, news=sig)
res = lc.explain_recommendation(out, client=fake)
print("offline checks:", res["checks"])
assert res["checks"]["has_disclaimer"] and not res["checks"]["forbidden_phrases"]
assert fake.calls[-1]["system"] == lc.EXPLAIN_SYSTEM_PROMPT
assert '"config"' not in fake.calls[-1]["messages"][0]["content"], "bulky internals are not sent"
# ---------------- offline: free OpenAI-compatible providers (fake HTTP) -------------
import time as _time
import requests as _requests
_saved_env = {k: os.environ.pop(k) for k in list(os.environ)
              if k in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "ROCCA_LLM_PROVIDER",
                       "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "ROCCA_EXPLAIN_MODEL", "ROCCA_SCORING_MODEL")}
assert not lc.llm_configured() and lc.describe_provider() == "none"

class _Resp:
    def __init__(self, code, payload): self.status_code, self._p = code, payload; self.text = json.dumps(payload)
    def json(self): return self._p
sent = []
def _fake_post(url, headers=None, json=None, timeout=None):
    sent.append((url, headers, json))
    if len(sent) == 1:
        return _Resp(429, {"error": "rate limited"})                         # first call: rate limit
    return _Resp(200, {"choices": [{"message": {"content":
        "<think>internal</think>In short: sell TSLA, buy VOO. This is not investment advice. "
        "Review the proposal before approving."}}]})
_orig_post, _orig_sleep = _requests.post, _time.sleep
_requests.post, _time.sleep = _fake_post, (lambda s: None)
try:
    os.environ["GROQ_API_KEY"] = "test-key"
    assert lc.provider() == "groq" and lc.llm_configured()
    res = lc.explain_recommendation(out)
    url, headers, body = sent[-1]
    assert len(sent) == 2, "retried once after 429"
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert headers["Authorization"] == "Bearer test-key"
    assert body["model"] == "openai/gpt-oss-120b" and body["messages"][0]["role"] == "system"
    assert "<think>" not in res["text"] and res["checks"]["has_disclaimer"]
    os.environ["LLM_MODEL"] = "some-other-model"
    lc.explain_recommendation(out); assert sent[-1][2]["model"] == "some-other-model"
    del os.environ["LLM_MODEL"], os.environ["GROQ_API_KEY"]
    os.environ["OPENROUTER_API_KEY"] = "or-key"
    lc.make_score_fn()("Articles:\n[]\n\nReturn ONLY the JSON array.")
    assert sent[-1][0].startswith("https://openrouter.ai/api/v1") and sent[-1][2]["model"] == "openrouter/free"
    del os.environ["OPENROUTER_API_KEY"]
    os.environ["ROCCA_LLM_PROVIDER"] = "ollama"
    assert lc.llm_configured() and "llama3.1" in lc.describe_provider()
    del os.environ["ROCCA_LLM_PROVIDER"]

    # rate limits: wait what the provider asks for (header or message), at least a short back-off;
    # give up at once when it asks for longer than MAX_RETRY_WAIT (e.g. a daily limit)
    class _R:
        def __init__(self, text, headers=None): self.text, self.headers = text, headers
    assert lc._retry_wait(_R('{"error": "rate limited"}'), 0) == 3.0
    assert lc._retry_wait(_R("Please try again in 8.7525s. Need more tokens?"), 0) == 8.7525 + 0.5
    assert lc._retry_wait(_R("Please try again in 0m45s."), 0) == 45.5
    assert lc._retry_wait(_R("Please try again in 520ms."), 1) == 6.0
    assert lc._retry_wait(_R("x", {"retry-after": "20"}), 0) == 20.5
    assert lc._retry_wait(_R("Please try again in 12m3s."), 0) is None
    assert lc._retry_wait(_Resp(429, {"error": "rate limited"}), 0) == 3.0      # no headers at all

    def _seq(*responses):
        it = iter(responses)
        def post(url, headers=None, json=None, timeout=None):
            sent.append((url, headers, json))
            return next(it)
        return post
    _ok = _Resp(200, {"choices": [{"message": {"content": "In short. This is not investment advice."}}]})
    slept = []
    _time.sleep = slept.append
    os.environ["GROQ_API_KEY"] = "test-key"
    sent.clear()
    _requests.post = _seq(_Resp(429, {"error": {"message": "Please try again in 8.7525s."}}), _ok)
    lc.explain_recommendation(out)
    assert len(sent) == 2 and slept == [8.7525 + 0.5], slept             # waited what Groq asked
    sent.clear(); slept.clear()
    _requests.post = _seq(_Resp(429, {"error": {"message": "Rate limit reached on requests per day "
                                                           "(RPD). Please try again in 12m3s."}}))
    try:
        lc.explain_recommendation(out)
        raise AssertionError("should give up when asked to wait too long")
    except RuntimeError as e:
        assert "429" in str(e) and "12m3s" in str(e), e
    assert len(sent) == 1 and not slept, "no pointless waiting"
    del os.environ["GROQ_API_KEY"]
finally:
    _requests.post, _time.sleep = _orig_post, _orig_sleep
    for k in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "ROCCA_LLM_PROVIDER", "LLM_MODEL"):
        os.environ.pop(k, None)
    os.environ.update(_saved_env)
print("OFFLINE LLM CHECKS PASSED")

# ---------------- live --------------------------------------------------------------
if not lc.llm_configured():
    print("LIVE LLM TEST SKIPPED (configure an AI in .env to run it)")
    sys.exit(0)

print(f"\nLIVE: using {lc.describe_provider()}")
print("LIVE: scoring news ...")
sig = ni.news_signal_from_file(NEWS, TK, AS_OF, score_fn=lc.make_score_fn())
print("  scores:", {k: v for k, v in sig.score.items() if v}, "| rejected:", sig.rejected)
assert not sig.rejected, "the LLM produced items that fail the schema"
assert sig.n_items["NVDA"] >= 1, "the NVDA article should be scored"
assert sig.score["NVDA"] > 0, "a record-revenue beat should score positive for NVDA"

print("LIVE: explaining the recommendation ...")
out = pm.recommend(H, 1500, prices, CFG, news=sig)
res = lc.explain_recommendation(out, client_name="Alex")
print("\n" + res["text"] + "\n")
print("checks:", json.dumps(res["checks"], indent=1))
c = res["checks"]
assert not c["missing_traded_tickers"], "every proposed trade should be mentioned"
assert not c["forbidden_phrases"], "advice-like or promissory language"
assert c["has_disclaimer"]
assert c["word_count"] < 600
if c["unknown_tickers_mentioned"]:
    print("REVIEW: tickers not in the model output were mentioned:", c["unknown_tickers_mentioned"])
print("\nLIVE LLM CHECKS PASSED")
