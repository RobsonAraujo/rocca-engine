"""HTTP API: the API key, the error format ({"detail", "code"}), background price fills and
POST /chat. No network: a fake AI provider and a fake price download."""
import json
import os
import tempfile
import time as _time

import requests as _requests
from fastapi.testclient import TestClient

from api import prices as price_store
from api.main import app
from engine import portfolio_model as pm

AI_VARS = ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "ROCCA_LLM_PROVIDER",
           "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "ROCCA_EXPLAIN_MODEL", "ROCCA_SCORING_MODEL")
saved = {k: os.environ.pop(k) for k in list(os.environ)
         if k in AI_VARS + ("ROCCA_ENGINE_API_KEY", "MASSIVE_API_KEY")}

client = TestClient(app)
POS = json.load(open("samples/snaptrade_positions.json"))
BAL = json.load(open("samples/snaptrade_balances.json"))
PREFS = json.load(open("samples/preferences.json"))
TK = ["AAPL", "TSLA", "NVDA", "VOO", "BND", "VTI", "VXUS", "GLD"]
ASK = [{"role": "user", "content": "How risky is my portfolio?"}]


class _Resp:
    def __init__(self, code, payload):
        self.status_code, self._p, self.headers = code, payload, {}
        self.text = json.dumps(payload)
    def json(self): return self._p


replies = []
def _fake_post(url, headers=None, json=None, timeout=None):
    return replies.pop(0)


fills = []
def _fake_refresh(tickers, years, fresh):
    if not os.environ.get("MASSIVE_API_KEY"):
        raise price_store.MassiveKeyMissing("MASSIVE_API_KEY is not set.")
    fills.append(list(tickers))
    return {"complete": True, "failed": [], "no_data": []}


orig = (_requests.post, _time.sleep, price_store.refresh)
_requests.post, _time.sleep, price_store.refresh = _fake_post, (lambda s: None), _fake_refresh
try:
    with tempfile.TemporaryDirectory() as d:
        os.environ["ROCCA_PRICES_PATH"] = f"{d}/prices.csv"
        pm._synthetic_prices(TK).to_csv(os.environ["ROCCA_PRICES_PATH"])

        # 1. API key: required on every endpoint when the server sets one; docs stay open
        os.environ["ROCCA_ENGINE_API_KEY"] = "s3cret-key"
        for method, path in (("get", "/health"), ("get", "/prices"), ("post", "/recommendations"),
                             ("post", "/chat"), ("post", "/explanations"), ("post", "/prices/refresh")):
            r = getattr(client, method)(path, headers={"X-API-Key": "wrong"})
            assert r.status_code == 401 and r.json()["code"] == "unauthorized", (path, r.text)
        assert client.get("/health").status_code == 401
        r = client.get("/health", headers={"X-API-Key": "s3cret-key"})
        assert r.status_code == 200 and "s3cret" not in r.text
        assert client.get("/docs").status_code == 200 and client.get("/openapi.json").status_code == 200
        spec = client.get("/openapi.json").json()
        assert "APIKeyHeader" in spec["components"]["securitySchemes"] and "/chat" in spec["paths"]
        del os.environ["ROCCA_ENGINE_API_KEY"]

        # 2. health reports the AI tier
        assert client.get("/health").json()["ai_tier"] == "none"
        os.environ["GROQ_API_KEY"] = "test-key"
        assert client.get("/health").json()["ai_tier"] == "free"

        # 3. errors are always {"detail": str, "code": str}, without echoing the input
        r = client.post("/recommendations", json={"positions": POS, "preferences": {"risk_profle": "x"}})
        assert r.status_code == 422 and r.json()["code"] == "invalid_input"
        assert isinstance(r.json()["detail"], str) and "risk_profle" in r.json()["detail"]
        assert "NVDA" not in r.text, "the holdings are not echoed back"
        r = client.post("/recommendations", json={"positions": {"foo": 1}})
        assert r.status_code == 422 and "unrecognised" in r.json()["detail"], r.text
        r = client.post("/recommendations", json={"positions": POS, "preferences": {"targets": {"VOO": 60}}})
        assert r.status_code == 422 and r.json()["code"] == "invalid_input" and "fraction" in r.json()["detail"]
        r = client.get("/nope")
        assert r.status_code == 404 and r.json()["code"] == "not_found"

        # 4. unpriced tickers: listed in coverage, downloaded after the response
        amzn = {"symbol": {"symbol": {"symbol": "AMZN", "currency": {"code": "USD"}, "type": {"code": "cs"}}},
                "units": 3, "price": 180.0}
        r = client.post("/recommendations", json={"positions": POS + [amzn], "balances": BAL, "preferences": PREFS})
        assert r.status_code == 200 and r.json()["coverage"]["unpriced"] == ["AMZN"]
        assert r.json()["coverage"]["fetching"] == [] and not fills, "no Massive key: nothing to fetch"
        os.environ["MASSIVE_API_KEY"] = "test"
        r = client.post("/recommendations", json={"positions": POS + [amzn], "balances": BAL, "preferences": PREFS})
        assert r.json()["coverage"]["fetching"] == ["AMZN"], r.json()["coverage"]
        assert fills == [["AMZN"]], fills                   # TestClient runs background tasks
        assert not price_store._worker_active and not price_store._pending

        # 5. chat: computes the recommendation, the AI answers, charts come from the numbers
        replies[:] = [_Resp(200, {"choices": [{"message": {"content":
            "Your portfolio swings about **30%** a year; NVDA drives most of it.\nSHOW: risk, risk_sources"}}],
            "usage": {"prompt_tokens": 2051, "completion_tokens": 187}})]
        r = client.post("/chat", json={"messages": ASK, "positions": POS, "balances": BAL,
                                       "preferences": PREFS, "portfolio_label": "All accounts"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["answer"].startswith("Your portfolio swings") and body["show"] == ["risk", "risk_sources"]
        assert body["ai"]["tier"] == "free" and body["recommendation"]["status"] == "ok"
        assert (body["ai"]["input_tokens"], body["ai"]["output_tokens"]) == (2051, 187), body["ai"]
        assert body["recommendation"]["trades"] and not body["checks"]["forbidden_phrases"]

        # 6. chat: the AI's errors carry a code the app can explain
        replies[:] = [_Resp(429, {"error": {"message": "Requests per day reached. Please try again in 12m3s."}})]
        r = client.post("/chat", json={"messages": ASK, "positions": POS, "balances": BAL})
        assert r.status_code == 502 and r.json()["code"] == "ai_rate_limited", r.text
        assert r.json()["retry_after_seconds"] == 723.0
        replies[:] = [_Resp(500, {"error": "boom"}), _Resp(500, {"error": "boom"})]
        r = client.post("/chat", json={"messages": ASK, "positions": POS, "balances": BAL})
        assert r.status_code == 502 and r.json()["code"] == "ai_provider_error", r.text
        del os.environ["GROQ_API_KEY"]
        r = client.post("/chat", json={"messages": ASK, "positions": POS, "balances": BAL})
        assert r.status_code == 502 and r.json()["code"] == "ai_not_configured", r.text

        # 7. chat: input rules
        r = client.post("/chat", json={"messages": [{"role": "assistant", "content": "hi"}], "positions": POS})
        assert r.status_code == 422 and "role 'user'" in r.json()["detail"], r.text
        r = client.post("/chat", json={"messages": [{"role": "user", "content": "x" * 4001}], "positions": POS})
        assert r.status_code == 422
        r = client.post("/chat", json={"messages": ASK * 21, "positions": POS})
        assert r.status_code == 422

        # 8. no price file: prices_missing
        os.environ["ROCCA_PRICES_PATH"] = f"{d}/missing/prices.csv"
        r = client.post("/chat", json={"messages": ASK, "positions": POS})
        assert r.status_code == 409 and r.json()["code"] == "prices_missing"
        del os.environ["MASSIVE_API_KEY"]
        r = client.post("/prices/refresh", json={})
        assert r.status_code == 503 and r.json()["code"] == "massive_not_configured"
finally:
    _requests.post, _time.sleep, price_store.refresh = orig
    for k in AI_VARS + ("ROCCA_ENGINE_API_KEY", "MASSIVE_API_KEY", "ROCCA_PRICES_PATH"):
        os.environ.pop(k, None)
    os.environ.update(saved)

print("ALL HTTP CHAT/AUTH CHECKS PASSED")
