"""Checks for news_signal.py and its integration with portfolio_model.recommend()."""
import json
import os
import tempfile

import numpy as np
import pandas as pd

from engine import portfolio_model as pm
from engine import news_signal as ns

AS_OF = "2026-11-27T21:00:00+00:00"
TICKERS = ["AAPL", "TSLA", "NVDA", "VTI", "VXUS", "BND", "GLD"]


def item(**kw):
    base = dict(ticker="NVDA", published_at="2026-11-26T13:00:00Z", source="Reuters",
                headline="h", event_type="earnings", direction=0.8, confidence=0.8,
                novelty=0.9, horizon="weeks", summary="s")
    base.update(kw)
    return base


raw = [
    # 5 articles about the same NVDA earnings beat on the same day -> one story
    *[item(headline=f"NVDA beats estimates #{k}", url=f"https://x/{k}", direction=0.7 + 0.05 * k) for k in range(5)],
    # TSLA: negative legal story with a ruling scheduled in 5 days
    item(ticker="TSLA", event_type="legal_regulatory", direction=-0.6, confidence=0.7,
         published_at="2026-11-25T15:00:00Z", scheduled_event_date="2026-12-02", headline="TSLA suit"),
    # AAPL: old, low-novelty opinion piece -> tiny weight
    item(ticker="AAPL", event_type="other", direction=0.9, confidence=0.6, novelty=0.2,
         published_at="2026-10-10T12:00:00Z", horizon="days", headline="AAPL opinion"),
    # rejected: published in the future (look-ahead)
    item(ticker="AAPL", published_at="2026-12-01T12:00:00Z", headline="future"),
    # rejected: out of range / bad enum / missing field / low confidence
    item(direction=1.7, headline="bad range"),
    item(event_type="rumour", headline="bad enum"),
    {k: v for k, v in item(headline="missing").items() if k != "novelty"},
    item(confidence=0.1, headline="low conf"),
    # ticker outside universe: accepted but ignored
    item(ticker="ZZZZ", headline="other company"),
]

items, rejected = ns.validate_items(raw, AS_OF)
print("accepted:", len(items), "rejected:", rejected)
assert len(rejected) == 5
assert any("look-ahead" in r for _, r in rejected)

sig = ns.compute_news_signal(items, TICKERS, AS_OF, rejected=rejected)
print("score:", sig.score)
print("vol_multiplier:", sig.vol_multiplier)
print("n_items:", sig.n_items)
assert sig.n_items["NVDA"] == 1, "duplicates of one story must collapse"
assert all(-1 < v < 1 for v in sig.score.values())
assert sig.score["NVDA"] > 0.2 and sig.score["TSLA"] < -0.1
assert abs(sig.score["AAPL"]) < 0.01, "old low-novelty item should barely matter"
assert sig.vol_multiplier["TSLA"] > 1.0 and sig.vol_multiplier["NVDA"] == 1.0   # only scheduled events bump
assert sig.vol_multiplier["VTI"] == 1.0
assert max(sig.vol_multiplier.values()) <= 1.5
json.dumps(sig.to_dict())

# shrinkage: more consistent evidence -> larger |S|, but bounded by mean direction
many = [ns.NewsItem("AAPL", pd.Timestamp("2026-11-27T12:00Z").to_pydatetime() - pd.Timedelta(days=k),
                    "Reuters", f"h{k}", EVENT_TYPE, 0.5, 1.0, 1.0, "months")
        for k, EVENT_TYPE in enumerate(ns.EVENT_TYPES)]
s_many = ns.compute_news_signal(many, ["AAPL"], AS_OF).score["AAPL"]
s_one = ns.compute_news_signal(many[:1], ["AAPL"], AS_OF).score["AAPL"]
print("one story S =", s_one, " ten stories S =", s_many)
assert 0 < s_one < s_many < 0.5

# ---- integration -------------------------------------------------------------
prices = pm._synthetic_prices(TICKERS)
cfg = pm.ModelConfig(risk_profile="moderate", candidates=["VTI", "VXUS", "BND", "GLD"],
                     prior_overrides={"BND": 0.01}, max_weight_overrides={"VXUS": 0.5, "BND": 0.8})
holdings, cash = {"AAPL": 20, "TSLA": 25, "NVDA": 10}, 1500.0
base = pm.recommend(holdings, cash, prices, cfg)
withn = pm.recommend(holdings, cash, prices, cfg, news=sig)
json.dumps(withn)
tw = lambda out: {a["ticker"]: a.get("model_target_weight") for a in out["assets"]}
print("target w, no news :", tw(base))
print("target w, w/ news :", tw(withn))
assert tw(withn)["TSLA"] <= tw(base)["TSLA"] + 1e-9, "negative news + event risk should not raise TSLA"
assert tw(withn)["NVDA"] >= tw(base)["NVDA"] - 1e-9, "positive news must not reduce NVDA"
tsla = next(a for a in withn["assets"] if a["ticker"] == "TSLA")
print("TSLA reasons:", tsla["reason_codes"], "news tilt:", tsla["of_which_news_tilt"])
assert "elevated_event_risk" in tsla["reason_codes"] and "negative_news_flow" in tsla["reason_codes"]
assert tsla["news_evidence"] and tsla["news_evidence"][0]["headline"] == "TSLA suit"
# the news tilt must stay small relative to the prior
assert all(abs(a["of_which_news_tilt"]) < 0.03 for a in withn["assets"] if "of_which_news_tilt" in a)

# ---- forward-test log + realised IC ------------------------------------------
rng = np.random.default_rng(1)
long_px = pm._synthetic_prices(TICKERS, n_days=600, seed=3)
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "log.jsonl")
    dates = long_px.index[300:540:10]
    for dt in dates:
        pos = long_px.index.get_loc(dt)
        fwd = long_px.iloc[pos + 21] / long_px.iloc[pos] - 1
        fwd = fwd - fwd["VTI"]
        noisy = 0.3 * (fwd.rank() - 4) / 2 + rng.normal(0, 1, len(fwd))   # weakly informative
        S = {t: float(np.tanh(noisy[t])) for t in TICKERS if t != "VTI"}
        s = ns.NewsSignal(as_of=dt.to_pydatetime(), information_coefficient=0.015, score=S, z={},
                          vol_multiplier={t: 1.0 for t in S}, n_items={t: 1 for t in S},
                          evidence={}, rejected=[])
        ns.log_signal(s, path)
    ev = ns.evaluate_log(path, long_px, horizon_days=21)
    print("evaluate_log:", ev)
    assert ev["n"] > 50 and "mean_cross_sectional_ic" in ev

print("\nALL CHECKS PASSED")
