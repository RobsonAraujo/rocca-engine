"""Checks with the user's Massive (Polygon) news format."""
import json, subprocess, sys, tempfile, copy
from engine import news_ingest as ni, portfolio_model as pm

S = json.load(open("samples/massive_news_sample.json"))
TK = ["AAPL", "TSLA", "NVDA", "MSFT", "VTI", "VXUS", "BND", "GLD"]
AS_OF = "2026-11-27T21:00:00+00:00"

arts = ni.load_articles(S)
a = arts[0]
print(json.dumps({k: a[k] for k in ("headline", "published_at", "source", "url", "tickers", "keywords")}, indent=1))
assert a["published_at"] == "2026-11-19T20:42:00Z" and a["source"] == "Investing.com"
assert a["tickers"] == ["MSFT", "NVDA"] and a["url"].startswith("https://www.investing.com")
assert a["insights"][0] == {"ticker": "NVDA", "sentiment": "positive",
                            "reasoning": "Revenue beat estimates and guidance was raised."}

# no LLM: provider sentiment fallback
sig = ni.news_signal_from_file(S, TK, AS_OF)
print("fallback score:", {k: v for k, v in sig.score.items() if v}, "| n:", sig.n_items["NVDA"], sig.n_items["MSFT"])
print("event type:", sig.evidence["NVDA"][0]["event_type"], "| notes:", sig.notes[0][:50], "...")
assert sig.score["NVDA"] > 0 and sig.score["MSFT"] == 0 and sig.n_items["MSFT"] == 1
assert sig.evidence["NVDA"][0]["event_type"] == "earnings"   # from keywords

# several saved API pages in one file -> flattened; same article twice -> counted once
page2 = copy.deepcopy(S); page2["results"][0]["id"] = "x2"
arts2 = ni.load_articles([S, page2])
assert len(arts2) == 2
sig2 = ni.news_signal_from_file([S, page2], TK, AS_OF)
assert sig2.n_items["NVDA"] == 1 and abs(sig2.score["NVDA"] - sig.score["NVDA"]) < 1e-9

# LLM prompt carries the vendor sentiment as a hint
prompt = ni.build_scoring_prompt(arts, TK)
assert "provider_sentiment_hint" in prompt and "may be wrong" in prompt

# CLI: works on the raw Massive file (fallback), and --require-llm refuses it
with tempfile.TemporaryDirectory() as d:
    pm._synthetic_prices(TK).to_csv(f"{d}/prices.csv")
    json.dump({"holdings": {"AAPL": 20, "TSLA": 25, "NVDA": 10}, "cash": 1500}, open(f"{d}/p.json", "w"))
    base = [sys.executable, "-m", "scripts.run_recommendation", "--portfolio", f"{d}/p.json", "--prices", f"{d}/prices.csv",
            "--news", "samples/massive_news_sample.json", "--candidates", "VTI,VXUS,BND,GLD"]
    r = subprocess.run(base, capture_output=True, text=True, check=True)
    out = json.loads(r.stdout)
    nv = next(x for x in out["assets"] if x["ticker"] == "NVDA")
    print("CLI NVDA news tilt:", nv["of_which_news_tilt"], "| evidence:", nv["news_evidence"][0]["headline"])
    print("CLI warnings:", out["warnings"])
    assert nv["news_evidence"] and any("provider" in w for w in out["warnings"])
    r = subprocess.run(base + ["--require-llm"], capture_output=True, text=True)
    assert r.returncode == 2
print("\nALL MASSIVE-FORMAT CHECKS PASSED")
