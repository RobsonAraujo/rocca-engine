"""
news_signal.py
==============

Turns LLM-extracted news items into two inputs for portfolio_model.recommend():

  1. a bounded per-ticker DIRECTION score  ->  small alpha tilt
         alpha_news_i = IC_news * sigma_i * z_i
  2. a per-ticker VOLATILITY MULTIPLIER      ->  more risk around events
         Sigma' = D Sigma D,  D = diag(m_i),  1 <= m_i <= max_vol_multiplier

The LLM never chooses trades. It only fills in the structured fields of
NEWS_ITEM_SCHEMA for each article; everything downstream is deterministic,
capped, and logged so its real predictive value (IC) can be measured.

Pipeline
--------
    raw = llm_output (list of dicts, one per article)
    items, rejected = validate_items(raw, as_of)
    sig = compute_news_signal(items, tickers, as_of, NewsConfig())
    log_signal(sig, "news_log.jsonl")                 # forward-test record
    out = recommend(holdings, cash, prices, cfg, news=sig)
    ...weeks later...
    evaluate_log("news_log.jsonl", prices)           # realised IC

Aggregation (per ticker i)
--------------------------
Each surviving item k has direction d_k in [-1, 1] and evidence weight

    w_k = confidence_k * novelty_k * source_weight_k * 2^(-age_k / halflife(horizon_k))

Items about the same story (same ticker, event type and day) are collapsed
to the single strongest one, so 20 articles on one earnings beat count once.
The score is a shrunk weighted mean (prior: score 0 with pseudo-weight w0):

    S_i = sum_k w_k d_k / (w0 + sum_k w_k)          in (-1, 1)

Little evidence -> S near 0; lots of consistent evidence -> S near the
average direction. Then z_i = z_scale * S_i (default z_scale = 2, so maximum
conviction corresponds to a 2-standard-deviation signal).

Dependencies: numpy, pandas.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from typing import Iterable, Optional

import numpy as np
import pandas as pd

EVENT_TYPES = ["earnings", "guidance", "analyst_rating", "m_and_a", "legal_regulatory",
               "management", "product", "capital_return", "macro", "other"]
HORIZONS = ["days", "weeks", "months"]
VOL_EVENT_TYPES = {"earnings", "guidance", "m_and_a", "legal_regulatory"}

# ---------------------------------------------------------------------------
# 1. What the LLM must output
# ---------------------------------------------------------------------------
NEWS_ITEM_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "NewsItemAssessment",
    "type": "object",
    "required": ["ticker", "published_at", "source", "headline", "event_type",
                 "direction", "confidence", "novelty", "horizon"],
    "additionalProperties": False,
    "properties": {
        "ticker": {"type": "string", "description": "Exchange ticker the article is mainly about, upper case."},
        "published_at": {"type": "string", "format": "date-time",
                         "description": "Article publication time, ISO 8601 with timezone. Copy it from the article; never guess."},
        "source": {"type": "string", "description": "Publisher, e.g. 'Reuters'."},
        "url": {"type": "string"},
        "headline": {"type": "string"},
        "event_type": {"type": "string", "enum": EVENT_TYPES},
        "direction": {"type": "number", "minimum": -1, "maximum": 1,
                      "description": "Expected effect on the stock relative to the market: -1 clearly negative, 0 neutral/unclear, +1 clearly positive."},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1,
                       "description": "How sure you are about the direction, given only the article."},
        "novelty": {"type": "number", "minimum": 0, "maximum": 1,
                    "description": "1 = genuinely new information; 0 = rehash, opinion piece or recap of known facts."},
        "horizon": {"type": "string", "enum": HORIZONS,
                    "description": "Over what horizon the effect, if any, would play out."},
        "scheduled_event_date": {"type": ["string", "null"], "format": "date",
                                 "description": "If the article announces a FUTURE dated event for this company (earnings date, court ruling, FDA decision, shareholder vote), its date; else null."},
        "summary": {"type": "string", "maxLength": 300,
                    "description": "One or two neutral sentences stating the facts. No recommendations."},
    },
}

LLM_INSTRUCTIONS = """\
You are a financial news analyst. For EACH article provided, return one JSON object
that conforms exactly to the NewsItemAssessment schema. Return a JSON array of these
objects and nothing else.

Rules:
- Assess ONLY what the article says. Do not use knowledge of what happened after the
  article's publication time, and do not look up or infer later price moves.
- direction is relative to the overall market, not absolute.
- If the article is about several companies, emit one object per company that is
  materially affected; skip companies only mentioned in passing.
- Opinion pieces, price-move recaps ("shares rose 3% today") and repeated coverage of
  a known story get novelty <= 0.3.
- When unsure, use direction near 0 and low confidence. Do not exaggerate.
- Never output buy/sell advice; the summary states facts only.
- published_at must be copied from the article metadata. If it is missing, skip the article.
"""


# ---------------------------------------------------------------------------
# 2. Configuration and result containers
# ---------------------------------------------------------------------------
@dataclass
class NewsConfig:
    information_coefficient: float = 0.015         # trust in the news signal; lower than momentum
    z_scale: float = 2.0                           # S in (-1,1) -> z in (-2,2)
    prior_weight: float = 1.0                      # w0: shrinkage of S toward 0
    halflife_days: dict = field(default_factory=lambda: {"days": 2.0, "weeks": 7.0, "months": 30.0})
    max_age_days: float = 60.0
    min_confidence: float = 0.2
    source_weights: dict = field(default_factory=dict)   # e.g. {"Reuters": 1.0, "random blog": 0.3}
    default_source_weight: float = 0.7
    # volatility side
    event_window_days: int = 7                     # scheduled event within this window -> bump
    scheduled_event_vol_bump: float = 0.25
    recent_news_window_days: float = 3.0
    # Off by default: with a small IC, ANY volatility bump outweighs the news tilt,
    # so good news would trigger selling. Turn on only if you want headline risk
    # to dominate (e.g. 0.1-0.25, scaled by max |direction| * confidence).
    recent_news_vol_bump: float = 0.0
    max_vol_multiplier: float = 1.5


@dataclass
class NewsItem:
    ticker: str
    published_at: datetime
    source: str
    headline: str
    event_type: str
    direction: float
    confidence: float
    novelty: float
    horizon: str
    url: Optional[str] = None
    scheduled_event_date: Optional[date] = None
    summary: str = ""


@dataclass
class NewsSignal:
    as_of: datetime
    information_coefficient: float
    score: dict            # ticker -> S in (-1, 1)
    z: dict                # ticker -> z_scale * S
    vol_multiplier: dict   # ticker -> m >= 1
    n_items: dict          # ticker -> number of distinct stories used
    evidence: dict         # ticker -> list of top items (for the LLM's explanation)
    rejected: list         # (index, reason) of items that failed validation
    notes: list = field(default_factory=list)   # provenance / caveats, surfaced as warnings

    def to_dict(self) -> dict:
        d = asdict(self)
        d["as_of"] = self.as_of.isoformat()
        return d


# ---------------------------------------------------------------------------
# 3. Validation (with look-ahead guard)
# ---------------------------------------------------------------------------
def _parse_dt(s) -> datetime:
    if isinstance(s, datetime):
        dt = s
    else:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _as_of_dt(as_of) -> datetime:
    if isinstance(as_of, datetime):
        return as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
    ts = pd.Timestamp(as_of)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.to_pydatetime()


def validate_items(raw: Iterable[dict], as_of, cfg: Optional[NewsConfig] = None):
    """Validate LLM output. Returns (items, rejected) where rejected is a list of
    (index, reason). Items published AFTER as_of are rejected: this is the guard
    against look-ahead bias when the pipeline is replayed on historical data."""
    cfg = cfg or NewsConfig()
    now = _as_of_dt(as_of)
    items, rejected = [], []
    for k, r in enumerate(raw):
        try:
            missing = [f for f in NEWS_ITEM_SCHEMA["required"] if f not in r]
            if missing:
                raise ValueError(f"missing fields {missing}")
            ev, hz = r["event_type"], r["horizon"]
            if ev not in EVENT_TYPES:
                raise ValueError(f"bad event_type {ev!r}")
            if hz not in HORIZONS:
                raise ValueError(f"bad horizon {hz!r}")
            d, c, n = float(r["direction"]), float(r["confidence"]), float(r["novelty"])
            for name, v, lo in (("direction", d, -1.0), ("confidence", c, 0.0), ("novelty", n, 0.0)):
                if not (lo <= v <= 1.0) or not math.isfinite(v):
                    raise ValueError(f"{name}={v} out of range")
            pub = _parse_dt(r["published_at"])
            if pub > now:
                raise ValueError("published after as_of (look-ahead)")
            if (now - pub).total_seconds() / 86400 > cfg.max_age_days:
                raise ValueError("too old")
            if c < cfg.min_confidence:
                raise ValueError("confidence below threshold")
            sed = r.get("scheduled_event_date")
            sed = date.fromisoformat(sed) if sed else None
            items.append(NewsItem(
                ticker=str(r["ticker"]).upper().strip(), published_at=pub, source=str(r["source"]),
                headline=str(r["headline"]), event_type=ev, direction=d, confidence=c, novelty=n,
                horizon=hz, url=r.get("url"), scheduled_event_date=sed,
                summary=str(r.get("summary", ""))[:300]))
        except Exception as e:  # noqa: BLE001 - any malformed item is rejected, not fatal
            rejected.append((k, str(e)))
    return items, rejected


# ---------------------------------------------------------------------------
# 4. Aggregation
# ---------------------------------------------------------------------------
def _weight(it: NewsItem, now: datetime, cfg: NewsConfig) -> float:
    age = max((now - it.published_at).total_seconds() / 86400, 0.0)
    decay = 0.5 ** (age / cfg.halflife_days[it.horizon])
    sw = cfg.source_weights.get(it.source, cfg.default_source_weight)
    return it.confidence * it.novelty * sw * decay


def _dedupe(items: list[NewsItem], now: datetime, cfg: NewsConfig) -> list[NewsItem]:
    """One story = (ticker, event_type, publication date). Keep the strongest item."""
    best: dict = {}
    for it in items:
        key = (it.ticker, it.event_type, it.published_at.date())
        if key not in best or _weight(it, now, cfg) > _weight(best[key], now, cfg):
            best[key] = it
    # the same article must not count twice for the SAME ticker (one article may
    # legitimately cover several tickers)
    seen, out = set(), []
    for it in best.values():
        key = (it.ticker, it.url)
        if it.url and key in seen:
            continue
        if it.url:
            seen.add(key)
        out.append(it)
    return out


def compute_news_signal(items: list[NewsItem], tickers: Iterable[str], as_of,
                        cfg: Optional[NewsConfig] = None, rejected: Optional[list] = None) -> NewsSignal:
    cfg = cfg or NewsConfig()
    now = _as_of_dt(as_of)
    tickers = [t.upper() for t in tickers]
    stories = [it for it in _dedupe(items, now, cfg) if it.ticker in tickers]

    score, z, volm, n_items, evidence = {}, {}, {}, {}, {}
    for t in tickers:
        mine = [it for it in stories if it.ticker == t]
        w = np.array([_weight(it, now, cfg) for it in mine])
        d = np.array([it.direction for it in mine])
        S = float((w * d).sum() / (cfg.prior_weight + w.sum())) if len(mine) else 0.0
        score[t] = round(S, 4)
        z[t] = round(cfg.z_scale * S, 4)
        n_items[t] = len(mine)

        # volatility multiplier
        m = 1.0
        upcoming = [it for it in mine if it.scheduled_event_date and it.event_type in VOL_EVENT_TYPES
                    and 0 <= (it.scheduled_event_date - now.date()).days <= cfg.event_window_days]
        if upcoming:
            m += cfg.scheduled_event_vol_bump
        recent = [it for it in mine
                  if (now - it.published_at).total_seconds() / 86400 <= cfg.recent_news_window_days]
        if recent and cfg.recent_news_vol_bump > 0:
            m += cfg.recent_news_vol_bump * max(abs(it.direction) * it.confidence for it in recent)
        volm[t] = round(min(m, cfg.max_vol_multiplier), 4)

        order = np.argsort(-np.abs(w * d)) if len(mine) else []
        evidence[t] = [{
            "published_at": mine[j].published_at.isoformat(), "source": mine[j].source,
            "headline": mine[j].headline, "event_type": mine[j].event_type,
            "direction": mine[j].direction, "confidence": mine[j].confidence,
            "weight": round(float(w[j]), 4), "summary": mine[j].summary, "url": mine[j].url,
            "scheduled_event_date": mine[j].scheduled_event_date.isoformat() if mine[j].scheduled_event_date else None,
        } for j in list(order)[:3]]

    return NewsSignal(as_of=now, information_coefficient=cfg.information_coefficient,
                      score=score, z=z, vol_multiplier=volm, n_items=n_items,
                      evidence=evidence, rejected=list(rejected or []))


# ---------------------------------------------------------------------------
# 5. Forward-test log and realised IC
# ---------------------------------------------------------------------------
def log_signal(sig: NewsSignal, path: str) -> None:
    """Append one line per ticker. Keep this file forever: it is the only clean
    way to measure whether the LLM's news reading has any predictive value."""
    with open(path, "a") as f:
        for t in sig.score:
            f.write(json.dumps({"as_of": sig.as_of.isoformat(), "ticker": t, "score": sig.score[t],
                                "n_items": sig.n_items[t], "vol_multiplier": sig.vol_multiplier[t]}) + "\n")


def evaluate_log(path: str, prices: pd.DataFrame, horizon_days: int = 21,
                 market_proxy: Optional[str] = "VTI") -> dict:
    """Realised information coefficient of logged scores.

    For each logged (date, ticker) with a non-zero score, compute the forward
    `horizon_days` return (minus the market proxy's, if available). Reports
    the pooled rank correlation and the mean per-date cross-sectional rank IC
    (dates with >= 3 scored tickers), with a t-statistic.
    """
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows:
        return {"n": 0}
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["as_of"], utc=True).dt.tz_convert(None).dt.normalize()
    df = df[df["score"] != 0]
    px = prices.sort_index()
    idx = px.index

    def fwd(t, d0):
        if t not in px.columns:
            return np.nan
        pos = idx.searchsorted(d0, side="right") - 1      # last close at or before as_of
        if pos < 0 or pos + horizon_days >= len(idx):
            return np.nan                                  # not enough future data yet
        r = px[t].iloc[pos + horizon_days] / px[t].iloc[pos] - 1
        if market_proxy and market_proxy in px.columns and t != market_proxy:
            r -= px[market_proxy].iloc[pos + horizon_days] / px[market_proxy].iloc[pos] - 1
        return r

    df["fwd"] = [fwd(t, d) for t, d in zip(df["ticker"], df["date"])]
    df = df.dropna(subset=["fwd"])
    if len(df) < 3:
        return {"n": int(len(df)), "note": "not enough matured observations yet"}
    pooled = float(df["score"].rank().corr(df["fwd"].rank()))
    per_date = [g["score"].rank().corr(g["fwd"].rank()) for _, g in df.groupby("date") if len(g) >= 3]
    per_date = [x for x in per_date if np.isfinite(x)]
    out = {"n": int(len(df)), "horizon_days": horizon_days, "pooled_rank_ic": round(pooled, 4)}
    if len(per_date) >= 2:
        m, s = float(np.mean(per_date)), float(np.std(per_date, ddof=1))
        out.update({"mean_cross_sectional_ic": round(m, 4), "n_dates": len(per_date),
                    "t_stat": round(m / (s / math.sqrt(len(per_date))), 2) if s > 0 else None})
    out["hint"] = ("Set NewsConfig.information_coefficient to roughly the measured IC "
                   "(or 0 if it is not reliably positive) once n_dates is in the dozens.")
    return out


if __name__ == "__main__":
    print(json.dumps(NEWS_ITEM_SCHEMA, indent=2))
