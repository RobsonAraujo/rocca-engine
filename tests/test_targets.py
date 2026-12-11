"""SnapTrade input + client target allocations."""
import json, subprocess, sys, tempfile
import numpy as np
from engine import portfolio_model as pm
from engine import snaptrade_adapter as st

# ---- adapter ---------------------------------------------------------------
snap = st.from_snaptrade("samples/snaptrade_positions.json", "samples/snaptrade_balances.json")
print("holdings:", snap.holdings, "cash:", snap.cash)
print("adapter warnings:", snap.warnings)
assert snap.holdings == {"NVDA": 10.0, "TSLA": 25.0, "AAPL": 20.5}
assert snap.cash == 1500.0                              # 1200 cash + 300 money-market
assert snap.current_prices["NVDA"] == 201.15 and snap.cost_basis["AAPL"] == 80.0
assert any("crypto" in w for w in snap.warnings)
# older holdings response shape
old = {"account": {"name": "Robinhood Individual", "institution_name": "Robinhood"},
       "positions": json.load(open("samples/snaptrade_positions.json")),
       "balances": json.load(open("samples/snaptrade_balances.json")),
       "option_positions": [{"symbol": {}, "units": 1}]}
s2 = st.from_snaptrade(holdings_response=old)
assert s2.holdings == snap.holdings and s2.institution == "Robinhood"
assert any("option" in w for w in s2.warnings)

# ---- targets ---------------------------------------------------------------
TK = ["AAPL", "TSLA", "NVDA", "VOO", "SPY", "BND", "VTI"]
prices = pm._synthetic_prices(TK)
H, C = snap.holdings, snap.cash
T = {"S&P 500": 0.60, "NVDA": 0.20, "BND": 0.15}
W = lambda o: {a["ticker"]: a for a in o["assets"]}

# alias resolution: S&P 500 -> VOO (nothing held); -> SPY if the client already holds SPY
o = pm.recommend(H, C, prices, pm.ModelConfig(target_weights=T))
assert o["targets_resolved"]["names"]["S&P 500"] == "VOO"
assert abs(o["targets_resolved"]["cash_target"] - 0.05) < 1e-9
o2 = pm.recommend({**H, "SPY": 1}, C, prices, pm.ModelConfig(target_weights=T))
assert o2["targets_resolved"]["names"]["S&P 500"] == "SPY"
assert "VTI" not in W(o), "default candidates must not be added when the client set targets"

# strict mode: exactly the targets
o = pm.recommend(H, C, prices, pm.ModelConfig(target_weights=T, target_tolerance=0.0),
                 current_prices=snap.current_prices)
a = W(o)
print("strict:", {t: a[t]["weight_after_trades"] for t in a}, "cash", o["after_trades"]["cash_weight"])
for t, w in {"VOO": 0.60, "NVDA": 0.20, "BND": 0.15}.items():
    assert abs(a[t]["model_target_weight"] - w) < 1e-6
for t in ["TSLA", "AAPL"]:
    assert a[t]["action"] == "SELL" and a[t]["weight_after_trades"] < 1e-9
    assert "not_in_target_allocation" in a[t]["reason_codes"]

# anchor property: no signals + no turnover penalty -> optimum = targets even with tolerance
cfg0 = pm.ModelConfig(target_weights=T, target_tolerance=0.05, information_coefficient=0.0,
                      turnover_penalty=0.0, max_iter=200000, tol=1e-13)
a = W(pm.recommend(H, C, prices, cfg0))
err = max(abs(a[t]["model_target_weight"] - w) for t, w in {"VOO": .6, "NVDA": .2, "BND": .15}.items())
print("anchor error without signals:", round(err, 5))
assert err < 2e-3

# with signals: tilts stay inside +/- tolerance
o = pm.recommend(H, C, prices, pm.ModelConfig(target_weights=T, target_tolerance=0.05))
a = W(o)
for t, w in {"VOO": .6, "NVDA": .2, "BND": .15}.items():
    assert abs(a[t]["model_target_weight"] - w) <= 0.05 + 1e-9
    assert abs(a[t]["model_target_weight"] - w) < 0.035, "tilts should be modest, not pinned to the band edge"
print("tilts:", {t: (a[t]["user_target_weight"], a[t]["model_target_weight"], a[t]["reason_codes"]) for t in ["VOO", "NVDA", "BND"]})

# keep mode leaves untargeted holdings alone
o = pm.recommend(H, C, prices, pm.ModelConfig(target_weights=T, untargeted_holdings="keep"))
a = W(o)
assert a["TSLA"]["action"] == "HOLD" and a["AAPL"]["action"] == "HOLD"
assert any("are kept; targets are applied" in w for w in o["warnings"])
kept = a["TSLA"]["current_weight"] + a["AAPL"]["current_weight"]
assert abs(a["VOO"]["user_target_weight"] - 0.6 * (1 - kept)) < 1e-3

# client limit below target: limit wins, with warning
o = pm.recommend(H, C, prices, pm.ModelConfig(target_weights=T, user_limits={"NVDA": 0.10}))
assert W(o)["NVDA"]["model_target_weight"] <= 0.10 + 1e-9 and any("limit wins" in w for w in o["warnings"])

# bad targets
for bad in [{"NVDA": 0.7, "VOO": 0.5}, {"NVDA": 20}]:
    try:
        pm.recommend(H, C, prices, pm.ModelConfig(target_weights=bad)); raise AssertionError
    except ValueError as e:
        print("rejected:", e)

# ---- CLI end to end with SnapTrade files + preferences --------------------------
with tempfile.TemporaryDirectory() as d:
    prices.to_csv(f"{d}/p.csv")
    r = subprocess.run([sys.executable, "-m", "scripts.run_recommendation",
                        "--snaptrade-positions", "samples/snaptrade_positions.json",
                        "--snaptrade-balances", "samples/snaptrade_balances.json",
                        "--preferences", "samples/preferences.json", "--prices", f"{d}/p.csv",
                        "--news", "samples/massive_news_sample.json"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    print("CLI mode:", o["allocation_mode"], "| value:", o["portfolio_value_usd"],
          "| trades:", [(t["action"], t["ticker"], t["amount_usd"]) for t in o["trades"]])
    assert o["allocation_mode"] == "user_targets" and o["targets_resolved"]["names"]["S&P 500"] == "VOO"
    assert abs(o["portfolio_value_usd"] - (10*201.15 + 25*50.59 + 20.5*92.01 + 1500)) < 0.01
    assert any("crypto" in w for w in o["warnings"])
print("\nALL TARGET/SNAPTRADE CHECKS PASSED")
