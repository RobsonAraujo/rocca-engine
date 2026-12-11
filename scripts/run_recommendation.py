"""
run_recommendation.py
=====================

Command-line entry point for the LLM / your backend.

    python -m scripts.run_recommendation \
        --portfolio portfolio.json \
        --prices prices.csv \
        [--news scored_news.json] \
        [--risk-profile moderate] [--candidates VTI,VXUS,BND,GLD] \
        [--news-log news_log.jsonl] [--out recommendation.json]

Account (one of):
  --snaptrade-positions pos.json --snaptrade-balances bal.json   (current SnapTrade endpoints)
  --snaptrade-holdings holdings.json                            (older holdings endpoint)
  --portfolio portfolio.json                                    (simple format below)

preferences.json (optional):
  {"risk_profile": "moderate",
   "targets": {"S&P 500": 0.60, "NVDA": 0.20, "BND": 0.15},    # rest -> cash
   "target_tolerance": 0.05,         # model may tilt each target +/- 5 points; 0 = exact
   "untargeted_holdings": "sell",    # or "keep"
   "limits": {"max_weight": 0.25, "per_ticker": {"TSLA": 0.05}},
   "locked": ["AAPL"],
   "tax": {"short_term_rate": 0.24, "long_term_rate": 0.15, "tax_tradeoff": 0.03}}

Several accounts (tax-aware): --accounts accounts.json, a list with one entry per account:
  [{"account": <SnapTrade account object>, "positions": [...], "balances": [...]}, ...]

portfolio.json : {"holdings": {"AAPL": 20, "TSLA": 25}, "cash": 1500,
                  "limits": {"max_weight": 0.20, "per_ticker": {"TSLA": 0.05}}}   # limits optional
                 Limits are fractions of the account. Omit them to use the defaults
                 (25% per single stock; broad funds such as VTI uncapped).
prices.csv     : first column = date, one column per ticker, adjusted closes
--news         : your news JSON. Massive/Polygon files with "insights" work as-is
                 (provider sentiment, coarse). For LLM scoring, first run
                 `python -m engine.news_ingest prompt <file> --tickers ...`, have the LLM
                 score it, and pass the LLM's JSON array here instead.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from engine import news_ingest as ni
from engine import snaptrade_adapter as st
from engine import news_signal as ns
from engine import portfolio_model as pm


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--portfolio", help="simple account file (holdings, cash, limits, targets)")
    p.add_argument("--snaptrade-positions", help="SnapTrade GET /accounts/{id}/positions JSON")
    p.add_argument("--snaptrade-balances", help="SnapTrade GET /accounts/{id}/balances JSON")
    p.add_argument("--snaptrade-holdings", help="SnapTrade holdings response (older endpoint) or combined file")
    p.add_argument("--accounts", help="several accounts: JSON list of "
                                      '{"account": {...}, "positions": [...], "balances": [...]} '
                                      "(SnapTrade objects); enables tax-aware placement")
    p.add_argument("--preferences", help="client preferences JSON: risk_profile, targets, "
                                         "target_tolerance, untargeted_holdings, limits, locked")
    p.add_argument("--prices", required=True)
    p.add_argument("--news")
    p.add_argument("--field-map", help="JSON mapping for your news fields, if auto-detection fails")
    p.add_argument("--risk-profile", default=None, choices=list(pm.RISK_PROFILES))
    p.add_argument("--candidates", default="VTI,VXUS,BND,GLD")
    p.add_argument("--locked", default="")
    p.add_argument("--require-llm", action="store_true",
                   help="refuse to use the provider's sentiment labels; insist on LLM-scored news")
    p.add_argument("--news-log", help="append news scores here for later IC evaluation")
    p.add_argument("--out", help="write JSON here instead of stdout")
    p.add_argument("--llm-score", action="store_true",
                   help="score a raw news file with the LLM (needs ANTHROPIC_API_KEY)")
    p.add_argument("--explain", action="store_true",
                   help="also write the client-facing explanation (needs ANTHROPIC_API_KEY)")
    a = p.parse_args(argv)

    # ---- account: SnapTrade or simple file ------------------------------
    current_prices, account_warnings = None, []
    household_accounts = None
    if a.accounts:
        try:
            from engine import household as hh
        except ImportError:
            p.error("--accounts (several accounts, tax-aware) is not part of this package")
        household_accounts, account_warnings = hh.accounts_from_snaptrade(json.load(open(a.accounts)))
        port = {"holdings": {}, "cash": 0.0}
    elif a.snaptrade_positions or a.snaptrade_holdings:
        snap = st.from_snaptrade(positions=a.snaptrade_positions, balances=a.snaptrade_balances,
                                 holdings_response=a.snaptrade_holdings)
        port = {"holdings": snap.holdings, "cash": snap.cash}
        current_prices, account_warnings = snap.current_prices, snap.warnings
    elif a.portfolio:
        with open(a.portfolio) as f:
            port = json.load(f)
    else:
        p.error("give --snaptrade-positions/--snaptrade-holdings or --portfolio")

    # ---- preferences: file, then account file, then defaults -------------
    prefs = {}
    if a.preferences:
        with open(a.preferences) as f:
            prefs = json.load(f)
    lim = prefs.get("limits") or port.get("limits") or {}
    targets = prefs.get("targets") or port.get("targets") or {}
    prices = pd.read_csv(a.prices, index_col=0, parse_dates=True)
    cands = [t for t in a.candidates.split(",") if t]
    locked = prefs.get("locked") or [t for t in a.locked.split(",") if t]
    cfg = pm.ModelConfig(risk_profile=a.risk_profile or prefs.get("risk_profile", "moderate"),
                         candidates=cands,
                         user_max_weight=lim.get("max_weight"),
                         user_limits=lim.get("per_ticker", {}) or {},
                         target_weights=targets,
                         target_tolerance=float(prefs.get("target_tolerance", 0.05)),
                         untargeted_holdings=prefs.get("untargeted_holdings", "sell"),
                         locked=locked,
                         prior_overrides={"BND": 0.01} if "BND" in cands else {},
                         max_weight_overrides={k: v for k, v in {"VXUS": 0.5, "BND": 0.8}.items() if k in cands})

    sig = None
    if a.news:
        as_of = prices.index[-1] + pd.Timedelta(hours=21)        # after that day's close (UTC)
        held = (list({t for acc in household_accounts for t in acc.holdings}) if household_accounts
                else list(port["holdings"]))
        tickers = list(dict.fromkeys(held + cands + list(targets)))
        fm = json.loads(a.field_map) if a.field_map else None
        arts = ni.load_articles(a.news, fm)
        if a.llm_score and not ni.is_prescored(arts):
            from engine import llm_client as lc
            sig = ni.news_signal_from_file(a.news, tickers, as_of, score_fn=lc.make_score_fn(), field_map=fm)
        elif ni.is_prescored(arts) or (any(x.get("insights") for x in arts) and not a.require_llm):
            sig = ni.news_signal_from_file(a.news, tickers, as_of, field_map=fm)
        else:
            try:                                               # an LLM reply: array in schema format
                raw = json.load(open(a.news))
                raw = raw if isinstance(raw, list) else []
                if not raw or not all("direction" in r for r in raw):
                    raise ValueError
            except Exception:  # noqa: BLE001
                print("ERROR: news file is not scored. Run `python -m engine.news_ingest prompt "
                      f"{a.news} --tickers {','.join(tickers)}`, let the LLM score it, and pass "
                      "the resulting JSON array with --news.", file=sys.stderr)
                return 2
            items, rejected = ns.validate_items(raw, as_of)
            sig = ns.compute_news_signal(items, tickers, as_of, rejected=rejected)
        if a.news_log:
            ns.log_signal(sig, a.news_log)

    if household_accounts is not None:
        tx = prefs.get("tax") or {}
        tax = hh.TaxConfig(**{k: v for k, v in tx.items() if k in hh.TaxConfig.__dataclass_fields__})
        out = hh.plan_household(household_accounts, prices, cfg, tax=tax, news=sig)
    else:
        out = pm.recommend(port["holdings"], float(port.get("cash", 0)), prices, cfg, news=sig,
                           current_prices=current_prices)
    out["warnings"] = account_warnings + out.get("warnings", [])
    if a.explain:
        from engine import llm_client as lc
        out.pop("config", None)
        res = lc.explain_recommendation(out)
        out["client_explanation"] = res["text"]
        out["client_explanation_checks"] = res["checks"]
    out.pop("config", None)
    text = json.dumps(out, indent=2, default=str)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
