"""The HTTP API (api/): same results as calling the engine directly. No network, no keys needed."""
import json
import os
import tempfile

from fastapi.testclient import TestClient

from api.main import app
from engine import llm_client as lc
from engine import portfolio_model as pm
from engine.rocca_api import recommend_for_client

# Importing the app loads the developer's .env, which may set an API key: these checks run
# without one (auth is covered in test_http_chat).
os.environ.pop("ROCCA_ENGINE_API_KEY", None)
client = TestClient(app)
POS = json.load(open("samples/snaptrade_positions.json"))
BAL = json.load(open("samples/snaptrade_balances.json"))
PREFS = json.load(open("samples/preferences.json"))
NEWS = json.load(open("samples/massive_news_sample.json"))
TK = ["AAPL", "TSLA", "NVDA", "VOO", "BND", "VTI", "VXUS", "GLD", "MSFT"]
synth = pm._synthetic_prices(TK)
AI_VARS = ["ANTHROPIC_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "ROCCA_LLM_PROVIDER",
           "LLM_BASE_URL", "LLM_API_KEY"]

with tempfile.TemporaryDirectory() as d:
    path = f"{d}/prices.csv"
    synth.to_csv(path)
    os.environ["ROCCA_PRICES_PATH"] = path

    # 1. health: up, and never returns key values
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok", r.text
    assert r.json()["prices"]["exists"] and r.json()["prices"]["tickers"] == TK
    for k in AI_VARS + ["MASSIVE_API_KEY"]:
        if os.environ.get(k) and len(os.environ[k]) > 6:
            assert os.environ[k] not in r.text, f"{k} leaked"

    # 2. server price file, targets + news: identical to the direct call
    r = client.post("/recommendations", json={"positions": POS, "balances": BAL, "preferences": PREFS,
                                              "news": NEWS})
    assert r.status_code == 200, r.text
    direct = recommend_for_client(POS, BAL, PREFS, path, news=NEWS)
    assert r.json() == direct and direct["status"] == "ok" and direct["allocation_mode"] == "user_targets"
    print("targets:", [(t["action"], t["ticker"], round(t["amount_usd"])) for t in r.json()["trades"]])

    # 3. inline prices, no targets: identical to the direct call with the DataFrame
    inline = {t: {i.strftime("%Y-%m-%d"): float(v) for i, v in synth[t].items()} for t in synth.columns}
    r = client.post("/recommendations", json={"positions": POS, "balances": BAL,
                                              "preferences": {"risk_profile": "moderate"}, "prices": inline})
    assert r.status_code == 200, r.text
    assert r.json() == recommend_for_client(POS, BAL, {"risk_profile": "moderate"}, synth)
    assert r.json()["allocation_mode"] == "model"

    # 4. defaults: no preferences, no balances
    r = client.post("/recommendations", json={"positions": POS})
    assert r.status_code == 200 and r.json() == recommend_for_client(POS, None, None, path), r.text

    # 5. bad input: the engine's own message (422); unknown keys refused (422)
    r = client.post("/recommendations", json={"positions": POS, "balances": BAL,
                                              "preferences": {"targets": {"VOO": 60}}})
    assert r.status_code == 422 and "fraction" in r.json()["detail"], r.text
    r = client.post("/recommendations", json={"positions": POS, "preferences": {"risk_profle": "moderate"}})
    assert r.status_code == 422, r.text
    r = client.post("/recommendations", json={"positions": "samples/snaptrade_positions.json"})
    assert r.status_code == 422, "file paths must not be accepted"

    # 6. price file info
    r = client.get("/prices")
    assert r.status_code == 200 and r.json()["rows"] == len(synth) and r.json()["tickers"] == TK

    # 7. no price file -> 409; refresh without a Massive key -> 503
    os.environ["ROCCA_PRICES_PATH"] = f"{d}/missing/prices.csv"
    r = client.post("/recommendations", json={"positions": POS, "balances": BAL})
    assert r.status_code == 409 and "/prices/refresh" in r.json()["detail"], r.text
    saved = os.environ.pop("MASSIVE_API_KEY", None)
    r = client.post("/prices/refresh", json={})
    assert r.status_code == 503, r.text
    if saved:
        os.environ["MASSIVE_API_KEY"] = saved
    os.environ.pop("ROCCA_PRICES_PATH")

# 8. AI not configured -> 502 with a clear message (keys removed for this check only)
saved_ai = {k: os.environ.pop(k) for k in AI_VARS if k in os.environ}
assert not lc.llm_configured()
r = client.post("/explanations", json={"recommendation": direct})
assert r.status_code == 502 and "No AI configured" in r.json()["detail"], r.text
os.environ.update(saved_ai)

# 9. Swagger and the OpenAPI document
spec = client.get("/openapi.json").json()
assert {"/health", "/recommendations", "/explanations", "/prices", "/prices/refresh"} <= set(spec["paths"])
assert client.get("/docs").status_code == 200
assert client.get("/", follow_redirects=False).headers["location"] == "/docs"
print("\nALL HTTP API CHECKS PASSED")
