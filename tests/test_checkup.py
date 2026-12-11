"""The check-up read off a recommendation (engine/checkup.py): each rule, its thresholds, the
next move and the level. Synthetic results for the rules; the sample account end to end."""
import copy
import json

from engine import checkup as ck
from engine import portfolio_model as pm
from engine.checkup import checkup_from
from engine.rocca_api import recommend_for_client


def result(cur=None, after=None, trades=None, assets=None, limits=None):
    """A minimal recommend_for_client() result: on plan unless overridden."""
    base = {"volatility_annual": 0.11, "effective_number_of_positions": 5.0, "cash_weight": 0.05,
            "risk_contribution": {}}
    return {"status": "ok", "current": {**base, **(cur or {})}, "after_trades": {**base, **(after or {})},
            "trades": trades or [], "assets": assets or [], "position_limits": limits or {}}


def codes(c):
    return [i["code"] for i in c["insights"]]


def by_code(c, code):
    return next(i for i in c["insights"] if i["code"] == code)


SELL = {"ticker": "NVDA", "action": "SELL", "shares": 2.0, "amount_usd": 400.0, "price": 200.0}

# 1. on plan: no trades -> on_track, risk on plan, nothing to flag, no next move
c = checkup_from(result())
assert c["status"] == "ok" and c["level"] == "on_track", c
assert codes(c) == ["risk_on_plan", "on_plan"] and c["next_move"] is None
assert by_code(c, "risk_on_plan")["params"] == {"current_vol": 0.11, "plan_vol": 0.11}
assert c["recommendation"]["status"] == "ok"

# 2. risk vs plan, at and past the thresholds (plan 0.10)
for now, code, sev in [(0.126, "risk_above_plan", "attention"), (0.125, "risk_on_plan", "ok"),
                       (0.06, "risk_on_plan", "ok"), (0.059, "risk_below_plan", "info")]:
    c = checkup_from(result(cur={"volatility_annual": now}, after={"volatility_annual": 0.10}, trades=[SELL]))
    i = c["insights"]
    assert any(x["code"] == code and x["severity"] == sev for x in i), (now, i)
# no plan volatility (all cash after the trades): no risk insight rather than a division by zero
c = checkup_from(result(after={"volatility_annual": 0.0}, trades=[SELL]))
assert not any(x.startswith("risk_") for x in codes(c))

# 3. concentrated: the holding furthest above a size cap, with its risk share
assets = [{"ticker": "NVDA", "current_weight": 0.32, "reason_codes": ["exceeds_max_position_size"]},
          {"ticker": "AAPL", "current_weight": 0.27, "reason_codes": ["exceeds_max_position_size"]},
          {"ticker": "VTI", "current_weight": 0.60, "reason_codes": []}]
limits = {"NVDA": {"max_weight": 0.25, "source": "default_single_asset"},
          "AAPL": {"max_weight": 0.25, "source": "default_single_asset"},
          "VTI": {"max_weight": 1.0, "source": "default_broad_fund"}}
c = checkup_from(result(cur={"risk_contribution": {"NVDA": 0.45}}, trades=[SELL], assets=assets, limits=limits))
conc = by_code(c, "concentrated")
assert conc["severity"] == "attention"
assert conc["params"] == {"ticker": "NVDA", "weight": 0.32, "risk_share": 0.45, "cap": 0.25,
                          "cap_is_yours": False}, conc
# a broad fund over its cap is not a big bet; a user's own limit is labelled as theirs
lim2 = {**limits, "NVDA": {"max_weight": 0.30, "source": "user_ticker_limit"},
        "AAPL": {"max_weight": 0.30, "source": "default_single_asset"},
        "VTI": {"max_weight": 0.5, "source": "default_broad_fund"}}
c = checkup_from(result(trades=[SELL], assets=assets, limits=lim2))
assert by_code(c, "concentrated")["params"]["cap_is_yours"] is True
assert by_code(c, "concentrated")["params"]["ticker"] == "NVDA"
# a holding outside the client's targets ("limit" 0%) is judged by the default cap, not 0%
lim3 = {"AAPL": {"max_weight": 0.0, "source": "not_in_targets_sold"}}
c = checkup_from(result(trades=[SELL], assets=[{"ticker": "AAPL", "current_weight": 0.20}], limits=lim3))
assert "concentrated" not in codes(c), "20% is under the default 25% cap"
c = checkup_from(result(trades=[SELL], assets=[{"ticker": "AAPL", "current_weight": 0.30}], limits=lim3))
assert by_code(c, "concentrated")["params"]["cap"] == pm.ModelConfig.max_weight
# a target the client set (VOO 60%) within its band is fine
lim4 = {"VOO": {"max_weight": 0.65, "source": "user_target"}}
c = checkup_from(result(trades=[SELL], assets=[{"ticker": "VOO", "current_weight": 0.62}], limits=lim4))
assert "concentrated" not in codes(c)

# 4. high cash: more than 5 points above the plan's
c = checkup_from(result(cur={"cash_weight": 0.16}, after={"cash_weight": 0.10}, trades=[SELL]))
assert by_code(c, "high_cash") == {"code": "high_cash", "severity": "info",
                                   "params": {"cash_weight": 0.16, "plan_cash_weight": 0.10}}
c = checkup_from(result(cur={"cash_weight": 0.15}, after={"cash_weight": 0.10}, trades=[SELL]))
assert "high_cash" not in codes(c)

# 5. few holdings: under 3 and the plan spreads the money more; not when the plan is as narrow
c = checkup_from(result(cur={"effective_number_of_positions": 2.0},
                        after={"effective_number_of_positions": 4.5}, trades=[SELL]))
assert by_code(c, "few_holdings")["params"] == {"effective_n": 2.0, "plan_effective_n": 4.5}
c = checkup_from(result(cur={"effective_number_of_positions": 1.0},
                        after={"effective_number_of_positions": 1.2}, trades=[SELL]))
assert "few_holdings" not in codes(c), "one broad fund by the client's own targets"
c = checkup_from(result(cur={"effective_number_of_positions": 0.0},
                        after={"effective_number_of_positions": 4.0}, trades=[SELL]))
assert "few_holdings" not in codes(c), "all cash: nothing held to spread"

# 6. next move: the largest trade, its reasons, how many trades and how much moves in all
trades = [SELL, {"ticker": "VTI", "action": "BUY", "shares": 10.0, "amount_usd": 900.0, "price": 90.0},
          {"ticker": "BND", "action": "BUY", "shares": 3.0, "amount_usd": 210.5, "price": 70.0}]
assets = [{"ticker": "VTI", "current_weight": 0.0, "reason_codes": ["adds_diversification"]}]
c = checkup_from(result(trades=trades, assets=assets))
assert c["next_move"] == {"ticker": "VTI", "action": "BUY", "shares": 10.0, "amount_usd": 900.0,
                          "price": 90.0, "reason_codes": ["adds_diversification"],
                          "trade_count": 3, "moved_usd": 1510.5}, c["next_move"]

# 7. level and order: attention first; two attention insights -> needs attention
c = checkup_from(result(cur={"volatility_annual": 0.2, "cash_weight": 0.3, "risk_contribution": {"NVDA": 0.5}},
                        after={"volatility_annual": 0.1}, trades=[SELL],
                        assets=[{"ticker": "NVDA", "current_weight": 0.4}],
                        limits={"NVDA": {"max_weight": 0.25, "source": "default_single_asset"}}))
assert codes(c) == ["risk_above_plan", "concentrated", "high_cash"], codes(c)
assert c["level"] == "needs_attention"
c = checkup_from(result(cur={"volatility_annual": 0.2}, after={"volatility_annual": 0.1}, trades=[SELL]))
assert c["level"] == "worth_a_look"
c = checkup_from(result(trades=[SELL]))
assert c["level"] == "worth_a_look" and codes(c) == ["risk_on_plan"], "trades with nothing flagged"

# 8. not ok: no level, no insights, the recommendation as returned
bad = {"status": "insufficient_data", "warnings": ["x"], "coverage": {"unpriced": ["ZZZ"]}}
c = checkup_from(copy.deepcopy(bad))
assert c == {"status": "insufficient_data", "level": None, "insights": [], "next_move": None,
             "recommendation": bad}, c

# 9. the sample account, both modes: worth acting on, and NVDA is the big bet
POS = json.load(open("samples/snaptrade_positions.json"))
BAL = json.load(open("samples/snaptrade_balances.json"))
PREFS = json.load(open("samples/preferences.json"))
px = pm._synthetic_prices(["AAPL", "TSLA", "NVDA", "VOO", "BND", "VTI", "VXUS", "GLD"])
for prefs in (PREFS, {"risk_profile": "moderate"}):
    out = recommend_for_client(POS, BAL, prefs, px)
    c = checkup_from(out)
    assert c["recommendation"] is out and c["level"] in ("worth_a_look", "needs_attention"), c["level"]
    assert by_code(c, "concentrated")["params"]["ticker"] == "NVDA"
    assert c["next_move"]["amount_usd"] == max(t["amount_usd"] for t in out["trades"])
    json.dumps(c)                                        # plain JSON
    print(prefs.get("risk_profile"), c["level"], codes(c), c["next_move"]["ticker"])

assert ck.RISK_ABOVE_RATIO > 1 > ck.RISK_BELOW_RATIO
print("\nALL CHECKUP CHECKS PASSED")
