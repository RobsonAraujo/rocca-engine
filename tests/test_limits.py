"""User-defined position limits."""
import json, subprocess, sys, tempfile
from engine import portfolio_model as pm

TK = ["AAPL", "TSLA", "NVDA", "VTI", "VXUS", "BND", "GLD"]
prices = pm._synthetic_prices(TK)
H, CASH = {"AAPL": 20, "TSLA": 25, "NVDA": 10}, 1500.0
base = dict(candidates=["VTI", "VXUS", "BND", "GLD"], prior_overrides={"BND": 0.01},
            max_weight_overrides={"VXUS": 0.5, "BND": 0.8})
W = lambda o: {a["ticker"]: a for a in o["assets"]}

# 1. no user input -> defaults, labelled as such
o = pm.recommend(H, CASH, prices, pm.ModelConfig(**base))
assert o["position_limits"]["NVDA"] == {"max_weight": 0.25, "source": "default_single_asset"}
assert o["position_limits"]["VTI"]["source"] == "default_broad_fund"

# 2. user global cap 10% -> every single stock <= 10%, reason code says it is the user's limit
o = pm.recommend(H, CASH, prices, pm.ModelConfig(**base, user_max_weight=0.10))
a = W(o)
print("global 10%:", {t: a[t]["model_target_weight"] for t in ["AAPL", "TSLA", "NVDA", "GLD"]})
assert all(a[t]["model_target_weight"] <= 0.10 + 1e-9 for t in ["AAPL", "TSLA", "NVDA", "GLD"])
assert "exceeds_user_limit" in a["NVDA"]["reason_codes"]
assert o["position_limits"]["VTI"]["max_weight"] == 1.0      # broad fund not hit by a per-company cap

# 3. per-ticker beats global; a user can also RAISE a cap above the default
o = pm.recommend(H, CASH, prices, pm.ModelConfig(**base, user_max_weight=0.10,
                                                  user_limits={"nvda": 0.40, "VTI": 0.20}))
lim = o["position_limits"]
assert lim["NVDA"] == {"max_weight": 0.40, "source": "user_ticker_limit"}
assert lim["AAPL"]["source"] == "user_global_limit" and lim["VTI"]["max_weight"] == 0.20
assert W(o)["VTI"]["model_target_weight"] <= 0.20 + 1e-9
print("per-ticker:", {t: (W(o)[t]["model_target_weight"], lim[t]["source"]) for t in ["NVDA", "AAPL", "VTI"]})

# 4. a 0 limit means "do not hold"
o = pm.recommend(H, CASH, prices, pm.ModelConfig(**base, user_limits={"TSLA": 0.0}))
assert W(o)["TSLA"]["model_target_weight"] < 1e-9 and W(o)["TSLA"]["action"] == "SELL"

# 5. bad input is rejected with a clear message
for bad in [dict(user_max_weight=20), dict(user_limits={"NVDA": -0.1})]:
    try:
        pm.recommend(H, CASH, prices, pm.ModelConfig(**base, **bad)); raise AssertionError
    except ValueError as e:
        print("rejected:", e)

# 6. lock beats limit, with a warning; unknown ticker warned
o = pm.recommend(H, CASH, prices, pm.ModelConfig(**base, locked=["NVDA"], user_limits={"NVDA": 0.1, "ZZZ": 0.1}))
assert W(o)["NVDA"]["action"] == "HOLD"
assert any("lock wins" in w for w in o["warnings"]) and any("ZZZ" in w for w in o["warnings"])

# 7. CLI reads limits from portfolio.json
with tempfile.TemporaryDirectory() as d:
    prices.to_csv(f"{d}/p.csv")
    json.dump({"holdings": H, "cash": CASH, "limits": {"max_weight": 0.15, "per_ticker": {"TSLA": 0.0}}},
              open(f"{d}/port.json", "w"))
    r = subprocess.run([sys.executable, "-m", "scripts.run_recommendation", "--portfolio", f"{d}/port.json",
                        "--prices", f"{d}/p.csv"], capture_output=True, text=True, check=True)
    o = json.loads(r.stdout)
    assert o["position_limits"]["AAPL"] == {"max_weight": 0.15, "source": "user_global_limit"}
    assert o["position_limits"]["TSLA"]["max_weight"] == 0.0
print("\nALL LIMIT CHECKS PASSED")
