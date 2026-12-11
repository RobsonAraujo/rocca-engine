"""Risk profiles defined by target volatility."""
import json
import numpy as np
from engine import portfolio_model as pm
from engine import news_signal as ns

TK = ["AAPL", "TSLA", "NVDA", "VTI", "VXUS", "BND", "GLD"]
prices = pm._synthetic_prices(TK, n_days=900, seed=4)
H = {"AAPL": 20, "TSLA": 25, "NVDA": 10}
base = dict(candidates=["VTI", "VXUS", "BND", "GLD"], prior_overrides={"BND": 0.01},
            max_weight_overrides={"VXUS": 0.5, "BND": 0.8})
SAFE = {"BND"}

def equity_share(o):
    w = {a["ticker"]: a["model_target_weight"] for a in o["assets"]}
    cash = 1 - sum(w.values())
    return 1 - cash - sum(w.get(t, 0) for t in SAFE)

# 1. each profile hits its target (on the calibration covariance) and profiles are ordered
eq = {}
for p, tv in pm.TARGET_VOLS.items():
    o = pm.recommend(H, 1500, prices, pm.ModelConfig(**base, risk_profile=p))
    rc = o["risk_calibration"]
    json.dumps(o)
    print(f"{p:12s} target {tv:.1%}  calibrated {rc['calibrated_vol']:.1%}  lambda {rc['lambda']:.2f}  "
          f"equity {equity_share(o):.0%}  cash {o['after_trades']['cash_weight']:.0%}")
    assert rc["mode"] == "target_vol" and abs(rc["calibrated_vol"] - tv) < 0.003
    eq[p] = equity_share(o)
assert eq["conservative"] < eq["moderate"] < eq["aggressive"]

# 2. explicit target overrides the profile
o = pm.recommend(H, 1500, prices, pm.ModelConfig(**base, target_volatility=0.08))
assert abs(o["risk_calibration"]["calibrated_vol"] - 0.08) < 0.003

# 3. legacy lambda mode and custom risk_aversion still work
o = pm.recommend(H, 1500, prices, pm.ModelConfig(**base, risk_definition="lambda"))
assert o["risk_calibration"] == {"mode": "lambda", "lambda": 2.5}
o = pm.recommend(H, 1500, prices, pm.ModelConfig(**base, risk_aversion=4.0))
assert o["risk_calibration"]["mode"] == "lambda"

# 4. client targets are not touched by the volatility target
o = pm.recommend(H, 1500, prices, pm.ModelConfig(target_weights={"S&P 500": 0.6, "BND": 0.3}))
assert o["risk_calibration"]["mode"] == "lambda" and o["allocation_mode"] == "user_targets"

# 5. unreachable target -> warning, most aggressive allowed mix
o = pm.recommend({"BND": 50}, 500, prices, pm.ModelConfig(candidates=[], target_volatility=0.20))
assert any("above what the allowed assets" in w for w in o["warnings"])

# 6. signals do not move the risk level: lambda identical with and without news
sig = ns.NewsSignal(as_of=prices.index[-1].to_pydatetime(), information_coefficient=0.015,
                    score={"NVDA": 0.5}, z={"NVDA": 1.0}, vol_multiplier={}, n_items={"NVDA": 1},
                    evidence={}, rejected=[])
l0 = pm.recommend(H, 1500, prices, pm.ModelConfig(**base))["risk_calibration"]["lambda"]
l1 = pm.recommend(H, 1500, prices, pm.ModelConfig(**base), news=sig)["risk_calibration"]["lambda"]
assert l0 == l1

# 7. after a volatility spike, target-vol cuts equity LESS than fixed lambda
spiky = prices.copy()
lr = np.log(spiky).diff()
k = 63
risky = ["AAPL", "TSLA", "NVDA", "VTI", "VXUS"]
lr.iloc[-k:, [spiky.columns.get_loc(c) for c in risky]] *= 2.0          # last 3 months twice as volatile
spiky = spiky.iloc[[0]].values * np.exp(lr.fillna(0).cumsum())
def eq_for(px, **kw):
    return equity_share(pm.recommend(H, 1500, px, pm.ModelConfig(**base, max_cash=None, **kw)))
lam_before, lam_after = eq_for(prices, risk_definition="lambda"), eq_for(spiky, risk_definition="lambda")
tv_before, tv_after = eq_for(prices), eq_for(spiky)
print(f"equity share after a volatility spike: lambda {lam_before:.0%} -> {lam_after:.0%} | "
      f"target-vol {tv_before:.0%} -> {tv_after:.0%}")
assert (tv_before - tv_after) < (lam_before - lam_after), "target-vol should de-risk less"
print("\nALL TARGET-VOL CHECKS PASSED")
