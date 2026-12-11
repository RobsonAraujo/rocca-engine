"""
checkup.py: a short check-up of one account, read off a recommendation.

    from engine.checkup import checkup_from

    out = recommend_for_client(positions, balances, preferences, prices)
    checkup_from(out)    # {"status", "level", "insights", "next_move", "recommendation"}

Every comparison is "now" against "after the proposed trades", which is the client's plan as
the engine resolved it (their targets, or the mix the model picked for their risk profile).
So when there is nothing to trade there is nothing to flag, and a plan the limits can't reach
is never held against the client.

Insights carry codes and numbers only: the app writes the words. Fractions throughout
(0.25 = 25%).
"""

from __future__ import annotations

from typing import Optional

from .portfolio_model import ModelConfig

RISK_ABOVE_RATIO = 1.25     # current volatility over the plan's: "swings more than your plan"
RISK_BELOW_RATIO = 0.60     # under: "takes less risk than your plan"
CASH_GAP = 0.05             # cash above the plan's by more than this
FEW_HOLDINGS = 3.0          # effective number of positions under this ...
FEW_HOLDINGS_GAIN = 0.5     # ... and the plan spreads the money by at least this much more

# Position limits that are a size cap. Broad funds are left out: a big share of one is not a big bet.
_SIZE_CAPS = {"default_single_asset", "user_ticker_limit", "user_global_limit",
              "user_target", "user_target_and_limit"}
# Holdings outside the client's targets have a 0% "limit"; judge their size by the default cap.
_OUTSIDE_TARGETS = {"not_in_targets_sold", "not_in_targets_kept"}

_SEVERITY_ORDER = {"attention": 0, "info": 1, "ok": 2}


def _insight(code: str, severity: str, **params) -> dict:
    return {"code": code, "severity": severity, "params": params}


def _risk(cur: dict, after: dict) -> Optional[dict]:
    now, plan = cur.get("volatility_annual"), after.get("volatility_annual")
    if not now or not plan or plan <= 0:
        return None
    params = {"current_vol": round(float(now), 4), "plan_vol": round(float(plan), 4)}
    ratio = now / plan
    if ratio > RISK_ABOVE_RATIO:
        return _insight("risk_above_plan", "attention", **params)
    if ratio < RISK_BELOW_RATIO:
        return _insight("risk_below_plan", "info", **params)
    return _insight("risk_on_plan", "ok", **params)


def _concentrated(out: dict, cur: dict) -> Optional[dict]:
    """The holding furthest above its size cap."""
    limits = out.get("position_limits") or {}
    risk = cur.get("risk_contribution") or {}
    best, best_excess = None, 1e-3
    for a in out.get("assets") or []:
        t, w = a.get("ticker"), a.get("current_weight") or 0.0
        lim = limits.get(t)
        if not lim or w <= 0:
            continue
        src = lim.get("source")
        if src in _SIZE_CAPS:
            cap = float(lim["max_weight"])
        elif src in _OUTSIDE_TARGETS:
            cap = ModelConfig.max_weight
        else:
            continue
        if w - cap > best_excess:
            best_excess = w - cap
            best = _insight("concentrated", "attention", ticker=t, weight=round(float(w), 4),
                            risk_share=round(float(risk.get(t, 0.0)), 4), cap=round(cap, 4),
                            cap_is_yours=bool(src and src.startswith("user_")))
    return best


def _high_cash(cur: dict, after: dict) -> Optional[dict]:
    now, plan = cur.get("cash_weight"), after.get("cash_weight")
    if now is None or plan is None or now - plan <= CASH_GAP:
        return None
    return _insight("high_cash", "info", cash_weight=round(float(now), 4),
                    plan_cash_weight=round(float(plan), 4))


def _few_holdings(cur: dict, after: dict) -> Optional[dict]:
    now, plan = cur.get("effective_number_of_positions"), after.get("effective_number_of_positions")
    if not now or plan is None or now >= FEW_HOLDINGS or plan - now < FEW_HOLDINGS_GAIN:
        return None
    return _insight("few_holdings", "info", effective_n=round(float(now), 2),
                    plan_effective_n=round(float(plan), 2))


def _next_move(out: dict) -> Optional[dict]:
    trades = out.get("trades") or []
    if not trades:
        return None
    top = max(trades, key=lambda t: t["amount_usd"])
    reasons = next((a.get("reason_codes") or [] for a in out.get("assets") or []
                    if a.get("ticker") == top["ticker"]), [])
    return {**top, "reason_codes": list(reasons), "trade_count": len(trades),
            "moved_usd": round(sum(t["amount_usd"] for t in trades), 2)}


def _level(insights: list[dict], has_trades: bool) -> str:
    if not has_trades:
        return "on_track"
    attention = sum(1 for i in insights if i["severity"] == "attention")
    return "needs_attention" if attention >= 2 else "worth_a_look"


def checkup_from(out: dict) -> dict:
    """Check-up of a `recommend_for_client()` result. `recommendation` is that result, as is."""
    if out.get("status") != "ok":
        return {"status": out.get("status", "error"), "level": None, "insights": [],
                "next_move": None, "recommendation": out}
    cur, after = out.get("current") or {}, out.get("after_trades") or {}
    has_trades = bool(out.get("trades"))
    found = [_risk(cur, after), _concentrated(out, cur), _few_holdings(cur, after),
             _high_cash(cur, after)]
    insights = [i for i in found if i is not None]
    if not has_trades:
        insights.append(_insight("on_plan", "ok"))
    insights.sort(key=lambda i: _SEVERITY_ORDER[i["severity"]])     # stable: keeps the order above
    return {"status": "ok", "level": _level(insights, has_trades), "insights": insights,
            "next_move": _next_move(out), "recommendation": out}
