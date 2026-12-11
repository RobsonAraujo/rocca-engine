"""
rocca_api.py: the one function to call from the app back end.

    from engine.rocca_api import recommend_for_client

    result = recommend_for_client(
        positions=snaptrade_positions,      # SnapTrade GET /accounts/{id}/positions (list) or a file path
        balances=snaptrade_balances,        # SnapTrade GET /accounts/{id}/balances (list) or a file path
        preferences={"risk_profile": "moderate",
                     "targets": {"S&P 500": 0.60, "NVDA": 0.20, "BND": 0.15}},
        prices=prices_df,                   # daily dividend-adjusted closes, one column per ticker
        news=massive_news_json,             # optional: Massive /v2/reference/news response or a file path
        explain=True,                       # optional: LLM writes the client-facing proposal
    )
    result["trades"]               # proposed trades (nothing is executed)
    result["client_explanation"]   # plain-English text for the client (if explain=True)

The AI is chosen in .env (see llm_client.py): ANTHROPIC_API_KEY (paid), or a free tier with
GROQ_API_KEY or OPENROUTER_API_KEY, or ROCCA_LLM_PROVIDER=ollama (local). Without any, everything
works except `explain=True` and `score_news_with_llm=True`; news then falls back to the vendor's
own sentiment labels.
"""

from __future__ import annotations

import json
from typing import Optional, Union

import pandas as pd

from . import news_ingest as ni
from . import news_signal as ns
from . import portfolio_model as pm
from . import snaptrade_adapter as st

DEFAULT_CANDIDATES = ["VTI", "VXUS", "BND", "GLD"]     # used only when the client sets no targets


def _prices(prices: Union[pd.DataFrame, str]) -> pd.DataFrame:
    if isinstance(prices, str):
        prices = pd.read_csv(prices, index_col=0, parse_dates=True)
    out = prices.sort_index()
    out.columns = [str(c).upper() for c in out.columns]
    return out


def build_config(preferences: Optional[dict], candidates=None) -> pm.ModelConfig:
    """Client preferences dict -> ModelConfig. Keys (all optional):
    risk_profile ("conservative" | "moderate" | "aggressive"), targets {name: fraction},
    target_tolerance, untargeted_holdings ("sell" | "keep"),
    limits {"max_weight": f, "per_ticker": {ticker: f}}, locked [tickers]."""
    p = preferences or {}
    lim = p.get("limits") or {}
    cands = list(candidates if candidates is not None else DEFAULT_CANDIDATES)
    return pm.ModelConfig(
        risk_profile=p.get("risk_profile", "moderate"),
        candidates=cands,
        target_weights=p.get("targets") or {},
        target_tolerance=float(p.get("target_tolerance", 0.05)),
        untargeted_holdings=p.get("untargeted_holdings", "sell"),
        user_max_weight=lim.get("max_weight"),
        user_limits=lim.get("per_ticker") or {},
        locked=p.get("locked") or [],
        prior_overrides={"BND": 0.01} if "BND" in cands else {},
        max_weight_overrides={k: v for k, v in {"VXUS": 0.5, "BND": 0.8}.items() if k in cands},
    )


def recommend_for_client(positions, balances, preferences: Optional[dict],
                         prices: Union[pd.DataFrame, str], news=None, explain: bool = False,
                         score_news_with_llm: bool = False, candidates=None,
                         client_name: Optional[str] = None, explain_style: str = "standard") -> dict:
    """Proposed trades for one account. Returns a JSON-serialisable dict.
    See README.md for the input formats and the output fields."""
    snap = st.from_snaptrade(positions=positions, balances=balances)
    px = _prices(prices)
    cfg = build_config(preferences, candidates)

    sig = None
    if news is not None:
        as_of = px.index[-1] + pd.Timedelta(hours=21)        # after that day's close (UTC)
        tickers = list(dict.fromkeys(list(snap.holdings) + cfg.candidates + list(cfg.target_weights)))
        if score_news_with_llm:
            from . import llm_client as lc
            sig = ni.news_signal_from_file(news, tickers, as_of, score_fn=lc.make_score_fn())
        else:
            sig = ni.news_signal_from_file(news, tickers, as_of)   # pre-scored or vendor sentiment

    out = pm.recommend(snap.holdings, snap.cash, px, cfg, news=sig, current_prices=snap.current_prices)
    out.pop("config", None)
    out["warnings"] = snap.warnings + out.get("warnings", [])
    if explain:
        from . import llm_client as lc
        res = lc.explain_recommendation(out, client_name=client_name, style=explain_style)
        out["client_explanation"] = res["text"]
        out["client_explanation_checks"] = res["checks"]
        out["ai"] = res["ai"]
    return json.loads(json.dumps(out, default=str))           # guarantee plain JSON types
