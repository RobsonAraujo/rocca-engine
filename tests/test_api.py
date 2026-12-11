"""The integration entry point: recommend_for_client()."""
import json
import os

from engine import portfolio_model as pm
from engine.rocca_api import recommend_for_client

TK = ["AAPL", "TSLA", "NVDA", "VOO", "BND", "VTI", "VXUS", "GLD", "MSFT"]
prices = pm._synthetic_prices(TK)

# 1. client with targets, vendor-sentiment news, no LLM
out = recommend_for_client("samples/snaptrade_positions.json", "samples/snaptrade_balances.json",
                           json.load(open("samples/preferences.json")), prices,
                           news="samples/massive_news_sample.json")
json.dumps(out)
assert out["status"] == "ok" and out["allocation_mode"] == "user_targets"
assert {t["ticker"] for t in out["trades"]} >= {"TSLA", "VOO"}
assert any("crypto" in w for w in out["warnings"]) and "client_explanation" not in out
print("targets:", [(t["action"], t["ticker"], round(t["amount_usd"])) for t in out["trades"]])

# 2. no targets: model chooses the mix for a moderate profile (about 11% volatility)
out = recommend_for_client("samples/snaptrade_positions.json", "samples/snaptrade_balances.json",
                           {"risk_profile": "moderate"}, prices)
assert out["allocation_mode"] == "model" and out["risk_calibration"]["mode"] == "target_vol"
assert out["after_trades"]["cash_weight"] <= 0.12
print("model mode: vol", out["after_trades"]["volatility_annual"], "cash", out["after_trades"]["cash_weight"])

# 3. prices as a CSV path, lower-case column names
p = "/tmp/_rocca_prices.csv"
prices.rename(columns=str.lower).to_csv(p)
out = recommend_for_client("samples/snaptrade_positions.json", "samples/snaptrade_balances.json", None, p)
assert out["status"] == "ok"

# 4. explain=True without a key fails clearly (with a key, see test_llm.py)
from engine import llm_client as lc
if not lc.llm_configured():
    try:
        recommend_for_client("samples/snaptrade_positions.json", "samples/snaptrade_balances.json",
                             None, prices, explain=True)
        raise AssertionError("should need a key")
    except RuntimeError as e:
        assert "ANTHROPIC_API_KEY" in str(e)
print("\nALL API CHECKS PASSED")
