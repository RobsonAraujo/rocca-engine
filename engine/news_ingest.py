"""
news_ingest.py
==============

Bridges YOUR news JSON file to the model.

Your file contains raw articles. The model needs each article scored
(direction, confidence, novelty, ...). The LLM does the scoring; this module
does everything around it.

Python use
----------
    from engine.news_ingest import news_signal_from_file
    sig = news_signal_from_file("news.json", tickers, as_of, score_fn=my_llm_call)
    out = recommend(holdings, cash, prices, cfg, news=sig)

where my_llm_call(prompt: str) -> str sends the prompt to your LLM API and
returns its text reply (a JSON array).

Agent / CLI use (the LLM runs the scripts itself)
-------------------------------------------------
    1) python -m engine.news_ingest prompt news.json --tickers AAPL,TSLA,NVDA > to_score.txt
    2) LLM reads to_score.txt and writes its JSON array to scored.json
    3) python -m scripts.run_recommendation ... --news scored.json

If your file ALREADY contains direction/confidence/novelty fields, no LLM step
is needed: news_signal_from_file() uses them directly.

Field names are auto-detected (title/headline, publishedAt/published_at/date,
source/publisher, tickers/symbols, summary/description/content, url/link).
If yours differ, pass field_map={"headline": "my_title_field", ...}.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Callable, Optional

from . import news_signal as ns

CANDIDATE_FIELDS = {
    "headline": ["headline", "title", "name"],
    "published_at": ["published_utc", "published_at", "publishedAt", "published", "datetime", "date",
                     "time", "timestamp", "pubDate", "created_at"],
    "source": ["source", "publisher", "source_name", "provider", "site"],
    "url": ["url", "link", "article_url"],
    "tickers": ["tickers", "ticker", "symbols", "symbol", "stocks", "related", "entities"],
    "text": ["summary", "description", "content", "body", "text", "snippet"],
}
LIST_KEYS = ["articles", "items", "news", "data", "results", "feed"]
MAX_TEXT_CHARS = 2000            # per article sent to the LLM


# ---------------------------------------------------------------------------
# Loading and normalising your file
# ---------------------------------------------------------------------------
def _first(d: dict, names: list[str]):
    for n in names:
        if n in d and d[n] not in (None, "", []):
            return d[n]
    return None


def _as_tickers(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [t for t in re.split(r"[,\s;]+", v.upper()) if t]
    if isinstance(v, dict):                       # {"AAPL": ..., ...} or {"symbol": "AAPL"}
        inner = _first(v, ["symbol", "ticker"])
        return _as_tickers(inner) if inner else [k.upper() for k in v]
    out = []
    for x in v:
        out += _as_tickers(x)
    return out


def _as_source(v) -> str:
    if isinstance(v, dict):
        return str(_first(v, ["name", "title", "id"]) or "unknown")
    return str(v) if v else "unknown"


def _as_timestamp(v) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, (int, float)):               # unix seconds or milliseconds
        from datetime import datetime, timezone
        sec = v / 1000 if v > 1e11 else v
        return datetime.fromtimestamp(sec, tz=timezone.utc).isoformat()
    return str(v)


def load_articles(source, field_map: Optional[dict] = None) -> list[dict]:
    """Read your news JSON (path, JSON string, list or dict) and return a list of
    normalised articles: {id, headline, published_at, source, url, tickers, text,
    plus any pre-existing score fields}."""
    if isinstance(source, str):
        try:
            with open(source) as f:
                data = json.load(f)
        except (FileNotFoundError, OSError):
            data = json.loads(source)
    else:
        data = source
    def _unwrap(obj):
        if isinstance(obj, dict):
            key = next((k for k in LIST_KEYS if isinstance(obj.get(k), list)), None)
            return obj[key] if key else [obj]
        return obj
    data = _unwrap(data)
    # several API pages saved as a list of responses -> flatten
    if isinstance(data, list) and data and all(isinstance(x, dict) and any(isinstance(x.get(k), list) for k in LIST_KEYS) for x in data):
        data = [a for page in data for a in _unwrap(page)]

    fmap = {k: [v] for k, v in (field_map or {}).items()}
    names = {k: fmap.get(k, []) + CANDIDATE_FIELDS[k] for k in CANDIDATE_FIELDS}

    articles = []
    for i, a in enumerate(data):
        if not isinstance(a, dict):
            continue
        art = {
            "id": i,
            "headline": str(_first(a, names["headline"]) or "").strip(),
            "published_at": _as_timestamp(_first(a, names["published_at"])),
            "source": _as_source(_first(a, names["source"])),
            "url": _first(a, names["url"]),
            "tickers": sorted(set(_as_tickers(_first(a, names["tickers"])))),
            "text": str(_first(a, names["text"]) or "")[:MAX_TEXT_CHARS],
        }
        for f in ("direction", "confidence", "novelty", "event_type", "horizon", "scheduled_event_date", "ticker"):
            if f in a:
                art[f] = a[f]
        if isinstance(a.get("keywords"), list):
            art["keywords"] = [str(k) for k in a["keywords"]]
        if isinstance(a.get("insights"), list):          # Massive/Polygon per-ticker sentiment
            art["insights"] = [{"ticker": str(x.get("ticker", "")).upper(),
                                "sentiment": str(x.get("sentiment", "")).lower(),
                                "reasoning": x.get("sentiment_reasoning", "")}
                               for x in a["insights"] if isinstance(x, dict)]
        articles.append(art)
    return articles


def is_prescored(articles: list[dict]) -> bool:
    return bool(articles) and all(
        all(f in a for f in ("direction", "confidence", "novelty", "event_type", "horizon")) for a in articles)


# ---------------------------------------------------------------------------
# LLM scoring
# ---------------------------------------------------------------------------
def build_scoring_prompt(articles: list[dict], tickers: Optional[list[str]] = None) -> str:
    """Prompt for the LLM: instructions + schema + the articles. If tickers is
    given, the LLM is told to emit objects only for those companies."""
    payload = []
    for a in articles:
        if not a.get("published_at"):
            continue
        p = {k: a[k] for k in ("id", "headline", "published_at", "source", "url", "tickers", "text")}
        if a.get("keywords"):
            p["keywords"] = a["keywords"]
        if a.get("insights"):
            p["provider_sentiment_hint"] = a["insights"]
        payload.append(p)
    focus = (f"\nOnly emit objects for these tickers: {', '.join(tickers)}. "
             "Skip articles that are not materially about any of them.\n") if tickers else ""
    hint = ("\nSome articles include provider_sentiment_hint from the data vendor. Treat it as a "
            "hint that may be wrong or shallow; form your own judgement from the text.\n")
    return (ns.LLM_INSTRUCTIONS + focus + hint +
            "\nEach object must match this JSON schema:\n" + json.dumps(ns.NEWS_ITEM_SCHEMA, indent=1) +
            "\n\nArticles:\n" + json.dumps(payload, indent=1, default=str) +
            "\n\nReturn ONLY the JSON array.")


def parse_llm_reply(text: str) -> list[dict]:
    """Extract the JSON array from the LLM's reply (tolerates code fences / chatter)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    start, end = t.find("["), t.rfind("]")
    if start < 0 or end < start:
        raise ValueError("no JSON array found in LLM reply")
    out = json.loads(t[start:end + 1])
    if not isinstance(out, list):
        raise ValueError("LLM reply is not a JSON array")
    return out


def _prescored_to_items(articles: list[dict]) -> list[dict]:
    rows = []
    for a in articles:
        tickers = [a["ticker"].upper()] if a.get("ticker") else a["tickers"]
        for t in tickers:
            rows.append({"ticker": t, "published_at": a["published_at"], "source": a["source"],
                         "url": a.get("url"), "headline": a["headline"], "event_type": a["event_type"],
                         "direction": a["direction"], "confidence": a["confidence"], "novelty": a["novelty"],
                         "horizon": a["horizon"], "scheduled_event_date": a.get("scheduled_event_date"),
                         "summary": a.get("text", "")[:300]})
    return rows


# ---------------------------------------------------------------------------
# No-LLM fallback: the provider's own per-ticker sentiment (e.g. Massive "insights")
# ---------------------------------------------------------------------------
SENTIMENT_DIRECTION = {"positive": 0.5, "bullish": 0.5, "neutral": 0.0, "mixed": 0.0,
                       "negative": -0.5, "bearish": -0.5}
EVENT_KEYWORDS = [  # first match wins; matched against keywords + headline, lower case
    ("guidance", ["guidance", "outlook", "forecast"]),
    ("earnings", ["earnings", "revenue", "eps", "quarter", "results", "profit"]),
    ("analyst_rating", ["upgrade", "downgrade", "analyst", "price target", "rating"]),
    ("m_and_a", ["merger", "acquisition", "acquire", "takeover", "buyout", "deal"]),
    ("legal_regulatory", ["lawsuit", "court", "regulator", "sec ", "fda", "antitrust", "probe", "investigation", "ruling"]),
    ("management", ["ceo", "cfo", "executive", "resign", "appoint"]),
    ("capital_return", ["dividend", "buyback", "repurchase"]),
    ("product", ["launch", "product", "unveil", "release"]),
    ("macro", ["fed", "inflation", "tariff", "rates", "economy"]),
]
PROVIDER_CONFIDENCE = 0.5      # vendor sentiment is coarse: 3 levels, no magnitude
PROVIDER_NOVELTY = 0.7


def _guess_event_type(a: dict) -> str:
    hay = " " + " ".join(a.get("keywords", []) + [a.get("headline", "")]).lower() + " "
    for ev, words in EVENT_KEYWORDS:
        if any(w in hay for w in words):
            return ev
    return "other"


def items_from_provider_sentiment(articles: list[dict]) -> list[dict]:
    """Convert vendor per-ticker sentiment into schema items, without an LLM.
    positive/negative -> direction +/-0.5, confidence 0.5. Coarser than LLM scoring."""
    rows = []
    for a in articles:
        if not a.get("published_at"):
            continue
        ev = _guess_event_type(a)
        for ins in a.get("insights", []):
            d = SENTIMENT_DIRECTION.get(ins["sentiment"])
            if d is None or not ins["ticker"]:
                continue
            rows.append({"ticker": ins["ticker"], "published_at": a["published_at"], "source": a["source"],
                         "url": a.get("url"), "headline": a["headline"], "event_type": ev,
                         "direction": d, "confidence": PROVIDER_CONFIDENCE, "novelty": PROVIDER_NOVELTY,
                         "horizon": "weeks", "scheduled_event_date": None,
                         "summary": (ins.get("reasoning") or a.get("text", ""))[:300]})
    return rows


def news_signal_from_file(source, tickers: list[str], as_of,
                          score_fn: Optional[Callable[[str], str]] = None,
                          cfg: Optional[ns.NewsConfig] = None,
                          field_map: Optional[dict] = None,
                          batch_size: int = 20) -> ns.NewsSignal:
    """One call from your news file to a NewsSignal for recommend(news=...).

    source   : path to your news JSON (or the parsed object), OR an already-scored file
    score_fn : callable(prompt) -> LLM reply text. Required unless the file is pre-scored.
    """
    cfg = cfg or ns.NewsConfig()
    articles = load_articles(source, field_map)
    universe = {t.upper() for t in tickers}

    notes = []
    if is_prescored(articles):
        raw = _prescored_to_items(articles)
    elif score_fn is None and any(a.get("insights") for a in articles):
        raw = items_from_provider_sentiment(articles)
        notes.append("News scored from the data provider's sentiment labels (no LLM): coarse, "
                     "3-level sentiment, scheduled event dates not detected.")
    else:
        if score_fn is None:
            raise ValueError("Articles are not scored. Pass score_fn (your LLM call), or run "
                             "`python -m engine.news_ingest prompt` and feed the LLM's JSON back in.")
        # only send articles that mention a ticker we care about, or have no ticker tags
        relevant = [a for a in articles if not a["tickers"] or universe & set(a["tickers"])]
        raw = []
        for k in range(0, len(relevant), batch_size):
            reply = score_fn(build_scoring_prompt(relevant[k:k + batch_size], sorted(universe)))
            raw += parse_llm_reply(reply)

    items, rejected = ns.validate_items(raw, as_of, cfg)
    sig = ns.compute_news_signal(items, tickers, as_of, cfg, rejected=rejected)
    sig.notes.extend(notes)
    return sig


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _main(argv=None):
    p = argparse.ArgumentParser(description="Prepare your news JSON for the LLM scoring step.")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prompt", help="print the scoring prompt for the LLM")
    a.add_argument("news_file")
    a.add_argument("--tickers", help="comma-separated tickers to focus on")
    a.add_argument("--field-map", help='JSON, e.g. \'{"headline": "title_text"}\'')
    b = sub.add_parser("inspect", help="show how your file was parsed")
    b.add_argument("news_file")
    b.add_argument("--field-map")
    args = p.parse_args(argv)
    fm = json.loads(args.field_map) if args.field_map else None
    arts = load_articles(args.news_file, fm)
    if args.cmd == "inspect":
        print(json.dumps({"n_articles": len(arts), "prescored": is_prescored(arts),
                          "missing_timestamp": sum(1 for x in arts if not x["published_at"]),
                          "no_tickers": sum(1 for x in arts if not x["tickers"]),
                          "first_two": arts[:2]}, indent=2, default=str))
    else:
        tk = [t.strip().upper() for t in args.tickers.split(",")] if args.tickers else None
        if tk:
            arts = [x for x in arts if not x["tickers"] or set(tk) & set(x["tickers"])]
        sys.stdout.write(build_scoring_prompt(arts, tk))


if __name__ == "__main__":
    _main()
