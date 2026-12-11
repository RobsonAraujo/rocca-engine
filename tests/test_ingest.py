"""End-to-end check: raw news JSON in common formats -> LLM (mocked) -> recommendation."""
import json
import os
import subprocess
import sys
import tempfile

from engine import portfolio_model as pm
from engine import news_ingest as ni

TICKERS = ["AAPL", "TSLA", "NVDA", "VTI", "VXUS", "BND", "GLD"]
AS_OF = "2026-11-27T21:00:00+00:00"

# Format A: NewsAPI-like
fmt_a = {"status": "ok", "articles": [
    {"source": {"id": None, "name": "Reuters"}, "title": "Nvidia beats estimates, raises outlook",
     "description": "Revenue up 60%...", "url": "https://r/1", "publishedAt": "2026-11-26T13:00:00Z",
     "symbols": ["NVDA"]},
    {"source": {"name": "Bloomberg"}, "title": "Tesla faces ruling on Dec 2 in safety suit",
     "description": "A federal judge...", "url": "https://b/2", "publishedAt": "2026-11-25T15:00:00Z",
     "symbols": ["TSLA"]},
    {"source": {"name": "Blog"}, "title": "Unrelated: Ford news", "url": "https://c/3",
     "publishedAt": "2026-11-25T15:00:00Z", "symbols": ["F"]},
]}
# Format B: Polygon/Benzinga-like, unix ms timestamps, comma tickers, different names
fmt_b = [
    {"headline": "Nvidia beats estimates, raises outlook", "created_at": 1795698000000,
     "publisher": "Benzinga", "link": "https://z/1", "stocks": "NVDA, AMD", "body": "..."},
]

def fake_llm(prompt: str) -> str:
    """Stand-in for the real LLM: returns a fenced JSON array in schema format."""
    arts = json.loads(prompt[prompt.index("Articles:\n") + 10: prompt.rindex("\n\nReturn ONLY")])
    out = []
    for a in arts:
        if "NVDA" in a["tickers"]:
            out.append(dict(ticker="NVDA", published_at=a["published_at"], source=a["source"], url=a["url"],
                            headline=a["headline"], event_type="earnings", direction=0.7, confidence=0.8,
                            novelty=0.9, horizon="weeks", scheduled_event_date=None, summary="Beat."))
        if "TSLA" in a["tickers"]:
            out.append(dict(ticker="TSLA", published_at=a["published_at"], source=a["source"], url=a["url"],
                            headline=a["headline"], event_type="legal_regulatory", direction=-0.5,
                            confidence=0.7, novelty=0.9, horizon="weeks",
                            scheduled_event_date="2026-12-02", summary="Ruling due."))
    return "Here you go:\n```json\n" + json.dumps(out) + "\n```"

# --- parsing ---
A = ni.load_articles(fmt_a)
B = ni.load_articles(fmt_b)
print("A:", [(x["source"], x["tickers"], x["published_at"]) for x in A])
print("B:", [(x["source"], x["tickers"], x["published_at"]) for x in B])
assert A[0]["source"] == "Reuters" and A[0]["tickers"] == ["NVDA"]
assert B[0]["tickers"] == ["AMD", "NVDA"] and B[0]["published_at"].startswith("2026-11-26")
assert not ni.is_prescored(A)

# --- prompt filters out irrelevant articles ---
prompt = ni.build_scoring_prompt([a for a in A if set(a["tickers"]) & set(TICKERS)], TICKERS)
assert "Ford" not in prompt and "Nvidia" in prompt

# --- one-call python path ---
sig = ni.news_signal_from_file(fmt_a, TICKERS, AS_OF, score_fn=fake_llm)
print("score:", sig.score, "\nvol:", sig.vol_multiplier)
assert sig.score["NVDA"] > 0 and sig.score["TSLA"] < 0 and sig.vol_multiplier["TSLA"] > 1

# --- missing score_fn gives a clear error ---
try:
    ni.news_signal_from_file(fmt_a, TICKERS, AS_OF)
    raise AssertionError("should have raised")
except ValueError as e:
    print("expected error:", str(e)[:60], "...")

# --- pre-scored file needs no LLM ---
pre = [dict(title="X", publishedAt="2026-11-26T13:00:00Z", source="Reuters", symbols=["NVDA"],
            direction=0.5, confidence=0.8, novelty=1, event_type="product", horizon="months")]
sig2 = ni.news_signal_from_file(pre, TICKERS, AS_OF)
assert sig2.score["NVDA"] > 0

# --- CLI end to end ---
with tempfile.TemporaryDirectory() as d:
    prices = pm._synthetic_prices(TICKERS)
    prices.to_csv(f"{d}/prices.csv")
    json.dump({"holdings": {"AAPL": 20, "TSLA": 25, "NVDA": 10}, "cash": 1500}, open(f"{d}/port.json", "w"))
    json.dump(fmt_a, open(f"{d}/raw_news.json", "w"))
    py = sys.executable
    # raw file -> clear refusal
    r = subprocess.run([py, "-m", "scripts.run_recommendation", "--portfolio", f"{d}/port.json", "--prices",
                        f"{d}/prices.csv", "--news", f"{d}/raw_news.json"], capture_output=True, text=True)
    assert r.returncode == 2 and "engine.news_ingest prompt" in r.stderr
    # step 1: prompt
    r = subprocess.run([py, "-m", "engine.news_ingest", "prompt", f"{d}/raw_news.json", "--tickers", ",".join(TICKERS)],
                       capture_output=True, text=True, check=True)
    # step 2: "LLM" scores it
    scored = ni.parse_llm_reply(fake_llm(r.stdout))
    json.dump(scored, open(f"{d}/scored.json", "w"))
    # step 3: recommendation with news
    r = subprocess.run([py, "-m", "scripts.run_recommendation", "--portfolio", f"{d}/port.json", "--prices",
                        f"{d}/prices.csv", "--news", f"{d}/scored.json", "--news-log", f"{d}/log.jsonl"],
                       capture_output=True, text=True, check=True)
    out = json.loads(r.stdout)
    tsla = next(x for x in out["assets"] if x["ticker"] == "TSLA")
    print("CLI TSLA reasons:", tsla["reason_codes"], "| evidence:", tsla["news_evidence"][0]["headline"])
    assert "elevated_event_risk" in tsla["reason_codes"]
    assert sum(1 for _ in open(f"{d}/log.jsonl")) == len(TICKERS)
    # inspect command works
    subprocess.run([py, "-m", "engine.news_ingest", "inspect", f"{d}/raw_news.json"], check=True, capture_output=True)

print("\nALL INGEST CHECKS PASSED")
