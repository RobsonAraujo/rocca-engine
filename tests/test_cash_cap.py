"""Cash cap (max_cash) in model mode."""
import json
from engine import portfolio_model as pm

TK = ["AAPL", "TSLA", "NVDA", "VTI", "VXUS", "BND", "GLD"]
prices = pm._synthetic_prices(TK)
H = {"AAPL": 20, "TSLA": 25, "NVDA": 10}
base = dict(candidates=["VTI", "VXUS", "BND", "GLD"], prior_overrides={"BND": 0.01},
            max_weight_overrides={"VXUS": 0.5, "BND": 0.8})
W = lambda o: {a["ticker"]: a for a in o["assets"]}

for profile in ["conservative", "moderate", "aggressive"]:
    nocap = pm.recommend(H, 1500, prices, pm.ModelConfig(**base, risk_profile=profile, max_cash=None))
    cap = pm.recommend(H, 1500, prices, pm.ModelConfig(**base, risk_profile=profile))
    c0, c1 = nocap["after_trades"]["cash_weight"], cap["after_trades"]["cash_weight"]
    b0, b1 = W(nocap)["BND"]["weight_after_trades"], W(cap)["BND"]["weight_after_trades"]
    print(f"{profile:12s} cash {c0:.1%} -> {c1:.1%} | bonds {b0:.1%} -> {b1:.1%} | "
          f"vol {nocap['after_trades']['volatility_annual']:.1%} -> {cap['after_trades']['volatility_annual']:.1%}")
    assert c1 <= 0.10 + 0.02 + 1e-9, "cash within the cap (allowing the 2-point no-trade band)"
    assert W(cap)["CASH" if "CASH" in W(cap) else "BND"] is not None

# a lot of new cash gets invested
o = pm.recommend(H, 20000, prices, pm.ModelConfig(**base))
print("big deposit: cash after", o["after_trades"]["cash_weight"])
assert o["after_trades"]["cash_weight"] <= 0.12

# target mode is not capped: the client's cash target governs
o = pm.recommend(H, 1500, prices, pm.ModelConfig(target_weights={"S&P 500": 0.5, "NVDA": 0.2}))
assert abs(o["targets_resolved"]["cash_target"] - 0.30) < 1e-9
assert o["after_trades"]["cash_weight"] > 0.20

# infeasible: only single stocks capped at 25% -> cash must exceed the cap, with a warning
o = pm.recommend({"AAPL": 20, "TSLA": 25}, 1500, prices, pm.ModelConfig(candidates=[]))
print("only 2 capped stocks: cash", o["after_trades"]["cash_weight"], o["warnings"][-1][:60])
assert any("cash may exceed" in w for w in o["warnings"])

# validation
for bad in [dict(max_cash=10), dict(max_cash=0.01, min_cash=0.02)]:
    try:
        pm.recommend(H, 1500, prices, pm.ModelConfig(**base, **bad)); raise AssertionError
    except ValueError as e:
        print("rejected:", e)
json.dumps(o)
print("\nALL CASH-CAP CHECKS PASSED")
