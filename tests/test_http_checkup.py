"""POST /checkup: same result as the engine called directly, no AI, the API key and bad input."""
import json
import os
import tempfile

from fastapi.testclient import TestClient

from api.main import app
from engine import llm_client as lc
from engine import portfolio_model as pm
from engine.checkup import checkup_from
from engine.rocca_api import recommend_for_client

# Importing the app loads the developer's .env, which may set an API key: set per check below.
os.environ.pop("ROCCA_ENGINE_API_KEY", None)
client = TestClient(app)
POS = json.load(open("samples/snaptrade_positions.json"))
BAL = json.load(open("samples/snaptrade_balances.json"))
PREFS = json.load(open("samples/preferences.json"))
TK = ["AAPL", "TSLA", "NVDA", "VOO", "BND", "VTI", "VXUS", "GLD"]
synth = pm._synthetic_prices(TK)

with tempfile.TemporaryDirectory() as d:
    path = f"{d}/prices.csv"
    synth.to_csv(path)
    os.environ["ROCCA_PRICES_PATH"] = path

    # 1. identical to the direct call, both modes, and the AI is never called
    calls = []
    real_explain, real_chat = lc.explain_recommendation, lc.chat_about_portfolio
    lc.explain_recommendation = lambda *a, **k: calls.append("explain")
    lc.chat_about_portfolio = lambda *a, **k: calls.append("chat")
    try:
        for prefs in (PREFS, {"risk_profile": "moderate"}):
            r = client.post("/checkup", json={"positions": POS, "balances": BAL, "preferences": prefs})
            assert r.status_code == 200, r.text
            assert r.json() == checkup_from(recommend_for_client(POS, BAL, prefs, path)), prefs
            body = r.json()
            assert body["level"] in ("worth_a_look", "needs_attention")
            assert body["next_move"]["trade_count"] == len(body["recommendation"]["trades"])
            print(prefs.get("risk_profile"), body["level"], [i["code"] for i in body["insights"]])
    finally:
        lc.explain_recommendation, lc.chat_about_portfolio = real_explain, real_chat
    assert calls == [], "the check-up must not call the AI"

    # 2. inline prices
    inline = {t: {i.strftime("%Y-%m-%d"): float(v) for i, v in synth[t].items()} for t in synth.columns}
    r = client.post("/checkup", json={"positions": POS, "balances": BAL, "prices": inline})
    assert r.status_code == 200 and r.json() == checkup_from(recommend_for_client(POS, BAL, None, synth)), r.text

    # 3. AI options are not accepted here; bad input is the engine's own message
    for extra in ({"explain": True}, {"client_name": "Alex"}, {"score_news_with_llm": True}):
        r = client.post("/checkup", json={"positions": POS, **extra})
        assert r.status_code == 422, (extra, r.text)
    r = client.post("/checkup", json={"positions": POS, "preferences": {"targets": {"VOO": 60}}})
    assert r.status_code == 422 and "fraction" in r.json()["detail"], r.text

    # 4. with a key set on the server, the header is required
    os.environ["ROCCA_ENGINE_API_KEY"] = "s3cret-key"
    try:
        r = client.post("/checkup", json={"positions": POS})
        assert r.status_code == 401 and r.json()["code"] == "unauthorized", r.text
        r = client.post("/checkup", json={"positions": POS}, headers={"X-API-Key": "wrong"})
        assert r.status_code == 401, r.text
        r = client.post("/checkup", json={"positions": POS}, headers={"X-API-Key": "s3cret-key"})
        assert r.status_code == 200, r.text
        assert "s3cret-key" not in r.text
    finally:
        del os.environ["ROCCA_ENGINE_API_KEY"]

    # 5. no price file -> 409
    os.environ["ROCCA_PRICES_PATH"] = f"{d}/missing/prices.csv"
    r = client.post("/checkup", json={"positions": POS, "balances": BAL})
    assert r.status_code == 409 and r.json()["code"] == "prices_missing", r.text
    os.environ.pop("ROCCA_PRICES_PATH")

# 6. in the OpenAPI document, with examples
spec = client.get("/openapi.json").json()
assert "/checkup" in spec["paths"]
assert spec["paths"]["/checkup"]["post"]["requestBody"]["content"]["application/json"]["examples"]
# 7. a ticker Massive has no prices for (e.g. a mutual fund) stops showing as "fetching"
from api import prices as price_store                                    # noqa: E402

saved_key, saved_refresh = os.environ.get("MASSIVE_API_KEY"), price_store.refresh
os.environ["MASSIVE_API_KEY"] = "test"
price_store.refresh = lambda batch, **_: {"complete": False, "failed": [], "no_data": ["FXAIX"]}
try:
    fetching, start = price_store.queue_fill(["FXAIX"])
    assert fetching == ["FXAIX"] and start
    price_store.drain()
    assert price_store.queue_fill(["FXAIX"]) == ([], False), "no-data tickers must not be re-fetched"
finally:
    price_store.refresh = saved_refresh
    price_store._no_data.discard("FXAIX")
    if saved_key is None:
        os.environ.pop("MASSIVE_API_KEY")
    else:
        os.environ["MASSIVE_API_KEY"] = saved_key
print("\nALL HTTP CHECKUP CHECKS PASSED")
