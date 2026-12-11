"""
quickstart.py: see the whole engine work in under a minute.

    python quickstart.py            # uses keys from .env if present
    python quickstart.py --no-ai    # skip the AI explanation even if a key is set

What it does
1. Loads keys from .env (never prints them).
2. Gets prices: data/prices.csv if it exists; otherwise downloads them from Massive if
   MASSIVE_API_KEY is set; otherwise uses clearly labelled DEMO prices (synthetic).
3. Runs recommend_for_client() on the sample SnapTrade account, preferences and news in samples/.
4. Prints the proposed trades, risk before/after and warnings; with an AI configured, also
   the AI-written client explanation and its automatic checks.
5. Saves everything to quickstart_output.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

SAMPLE_TICKERS = ["AAPL", "NVDA", "TSLA", "VOO", "VTI", "VXUS", "BND", "GLD"]


def load_dotenv(path: str = ".env") -> list[str]:
    """Minimal .env loader: KEY=VALUE lines; existing environment variables win. Returns key NAMES."""
    loaded = []
    if not os.path.exists(path):
        return loaded
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v and k not in os.environ:
            os.environ[k] = v
            loaded.append(k)
    return loaded


def get_prices():
    import pandas as pd
    if os.path.exists("data/prices.csv"):
        px = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
        missing = [t for t in SAMPLE_TICKERS if t not in [c.upper() for c in px.columns]]
        if not missing:
            return px, "data/prices.csv"
        print(f"  data/prices.csv lacks {missing}; trying other sources")
    if os.environ.get("MASSIVE_API_KEY"):
        print("  downloading 3 years of prices from Massive ...")
        import market_data as md
        start = (pd.Timestamp.today() - pd.Timedelta(days=3 * 365)).strftime("%Y-%m-%d")
        try:
            rc = md.main(["--tickers", ",".join(SAMPLE_TICKERS), "--start", start, "--out", "data/prices.csv",
                          "--cache", "data/cache"])
        except Exception as e:
            rc = 1
            print(f"  Massive download error: {type(e).__name__}: {str(e)[:200]}")
        px = None
        if rc == 0 and os.path.exists("data/prices.csv"):
            px = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
        missing = SAMPLE_TICKERS if px is None else [t for t in SAMPLE_TICKERS if t not in px.columns]
        if not missing:
            return px, "Massive (saved to data/prices.csv)"
        print(f"  Massive returned no data for {missing}.")
        print("  Usual causes: wrong key, a plan without daily stock data, or no internet access.")
        print("  See SETUP.md, section 'If something goes wrong'.")
        import shutil
        for f in ("data/prices.csv", "data/prices_quality.json"):
            if os.path.exists(f):
                os.remove(f)                             # don't leave a broken prices file behind
        shutil.rmtree("data/cache", ignore_errors=True)
        print("  Falling back to DEMO prices.")
    import portfolio_model as pm
    return pm._synthetic_prices(SAMPLE_TICKERS, n_days=600), "DEMO (synthetic, NOT real market data)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the engine once on the sample account.")
    ap.add_argument("--no-ai", action="store_true", help="skip the AI explanation")
    a = ap.parse_args(argv)
    os.makedirs("data", exist_ok=True)

    print("1. Keys")
    names = load_dotenv()
    import llm_client as lc
    print(f"  MASSIVE_API_KEY: {'set' if os.environ.get('MASSIVE_API_KEY') else 'not set'}"
          + (" (from .env)" if "MASSIVE_API_KEY" in names else ""))
    print(f"  AI for the explanation: {lc.describe_provider()}")

    print("2. Prices")
    try:
        prices, source = get_prices()
    except ImportError as e:
        print(f"  missing package ({e}); run: pip install -r requirements.txt")
        return 1
    print(f"  source: {source}; {prices.shape[0]} days, last {prices.index[-1].date()}")

    print("3. Recommendation for the sample account (samples/)")
    from rocca_api import recommend_for_client
    use_ai = lc.llm_configured() and not a.no_ai
    prefs = json.load(open("samples/preferences.json"))
    t0 = time.time()
    out = recommend_for_client("samples/snaptrade_positions.json", "samples/snaptrade_balances.json",
                               prefs, prices, news="samples/massive_news_sample.json")
    print(f"  done in {time.time() - t0:.1f}s; mode: {out['allocation_mode']}; "
          f"account value ${out['portfolio_value_usd']:,.0f}")
    print(f"  client targets: {prefs.get('targets')}")

    print("\n  Proposed trades (nothing is executed):")
    reasons = {x["ticker"]: x.get("reason_codes", []) for x in out["assets"]}
    for t in out["trades"]:
        print(f"    {t['action']:4s} {t['ticker']:5s} ${t['amount_usd']:>9,.0f}   {', '.join(reasons.get(t['ticker'], []))}")
    c, f = out["current"], out["after_trades"]
    print(f"\n  Risk: volatility {c['volatility_annual']:.1%} -> {f['volatility_annual']:.1%} | "
          f"effective positions {c['effective_number_of_positions']} -> {f['effective_number_of_positions']} | "
          f"cash {c['cash_weight']:.0%} -> {f['cash_weight']:.0%}")
    if out["warnings"]:
        print("  Warnings:")
        for w in out["warnings"]:
            print(f"    - {w}")

    if use_ai:
        print("\n4. AI explanation for the client")
        try:
            res = lc.explain_recommendation(out, client_name="Alex")
            out["client_explanation"], out["client_explanation_checks"] = res["text"], res["checks"]
            print("\n" + res["text"] + "\n")
            ck = res["checks"]
            ok = not ck["missing_traded_tickers"] and not ck["forbidden_phrases"] and ck["has_disclaimer"]
            print(f"  Automatic checks: {'PASS' if ok else 'REVIEW'} {json.dumps(ck)}")
        except Exception as e:                              # explain the usual causes plainly
            msg = str(e)
            print(f"  AI call failed: {type(e).__name__}: {msg[:300]}")
            if "401" in msg or "403" in msg or "authentication" in msg.lower() or "invalid" in msg.lower():
                print("  -> the AI key looks wrong or revoked: copy it again into .env.")
            elif "429" in msg or "rate" in msg.lower():
                print("  -> free-tier rate limit reached: wait a minute (or a day) and run again.")
            elif "404" in msg or "model" in msg.lower():
                print("  -> that model name is not available: set LLM_MODEL in .env to one your provider lists.")
            elif "cannot reach" in msg:
                print("  -> no connection to the AI service (for ollama: is the Ollama app running?).")
    else:
        print("\n4. AI explanation: skipped (add a free GROQ_API_KEY or OPENROUTER_API_KEY to .env "
              "to see it; see SETUP.md)")

    with open("quickstart_output.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nSaved the full output to quickstart_output.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
