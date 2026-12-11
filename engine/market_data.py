"""
market_data.py
==============

Download REAL daily prices from Massive (formerly Polygon) and build the
dividend-adjusted (total-return) price file the model needs.

    export MASSIVE_API_KEY=...            # never hard-code or commit the key
    python -m engine.market_data --tickers AAPL,MSFT,NVDA,VOO,BND --start 2005-01-01 --out prices.csv
    python -m engine.market_data --universe default --start 2005-01-01 --out prices.csv

Why the dividend step matters
-----------------------------
Massive's daily bars are adjusted for SPLITS only. A total-return series needs
dividends too, otherwise a bond fund paying ~4%/year looks like it earns ~0.
On each ex-dividend date t with cash dividend D_t, every price BEFORE t is
multiplied by f_t = 1 - D_t / P_{t-1} (the standard back-adjustment used by
most data vendors; the latest price is unchanged). The adjusted return on the
ex-date is then

    A_t / A_{t-1} = P_t / (P_{t-1} - D_t)  ~  (P_t + D_t) / P_{t-1},

i.e. the dividend is counted as if reinvested.

Endpoints used
--------------
  GET /v2/aggs/ticker/{T}/range/1/day/{from}/{to}?adjusted=true&sort=asc&limit=50000
  GET /v3/reference/dividends?ticker={T}&limit=1000           (paged via next_url)
Auth: "Authorization: Bearer <key>" header.

The file also writes a data-quality report (gaps, suspicious jumps, coverage).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional

import numpy as np
import pandas as pd

BASE = "https://api.massive.com"

# A starting universe: broad ETFs plus large, liquid US stocks across sectors.
# NOTE: choosing TODAY's large caps for a backtest that starts in 2005 creates
# survivorship bias (these firms are large now because they did well). Treat
# backtest returns as optimistic; risk-model comparisons are much less affected.
DEFAULT_UNIVERSE = [
    "SPY", "VTI", "VXUS", "BND", "GLD", "QQQ", "IWM", "TLT",
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "V", "JNJ",
    "PG", "XOM", "UNH", "HD", "KO", "PEP", "WMT", "DIS", "INTC", "CSCO", "BA", "CAT",
]


def _session(api_key: str):
    import requests
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {api_key}"
    return s


def _get_all(session, url: str, params: Optional[dict] = None, max_pages: int = 50) -> list:
    out, n = [], 0
    while url and n < max_pages:
        for attempt in range(5):
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 429:                      # rate limited: back off
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            break
        else:
            raise RuntimeError(f"rate limited too many times: {url}")
        j = r.json()
        out += j.get("results") or []
        url, params, n = j.get("next_url"), None, n + 1   # next_url already carries the query
    return out


def fetch_bars(session, ticker: str, start: str, end: str) -> pd.Series:
    rows = _get_all(session, f"{BASE}/v2/aggs/ticker/{ticker}/range/1/day/{start}/{end}",
                    {"adjusted": "true", "sort": "asc", "limit": 50000})
    if not rows:
        return pd.Series(dtype=float, name=ticker)
    idx = (pd.to_datetime([r["t"] for r in rows], unit="ms", utc=True)
           .tz_convert("America/New_York").normalize().tz_localize(None))
    return pd.Series([float(r["c"]) for r in rows], index=idx, name=ticker)


def fetch_dividends(session, ticker: str) -> pd.Series:
    rows = _get_all(session, f"{BASE}/v3/reference/dividends", {"ticker": ticker, "limit": 1000})
    d = {}
    for r in rows:
        ex = r.get("ex_dividend_date")
        amt = r.get("cash_amount")
        if ex and amt is not None and (r.get("currency") in (None, "USD")):
            d[pd.Timestamp(ex)] = d.get(pd.Timestamp(ex), 0.0) + float(amt)
    return pd.Series(d, dtype=float).sort_index()


def total_return_prices(close: pd.Series, divs: pd.Series) -> pd.Series:
    """Back-adjust split-adjusted closes for cash dividends (see module docstring).
    Assumes dividend amounts are on the same split basis as the closes."""
    close = close.dropna()
    if divs.empty or close.empty:
        return close
    factor = pd.Series(1.0, index=close.index)
    for ex, amt in divs.items():
        if ex not in close.index:
            pos = close.index.searchsorted(ex)
            if pos >= len(close.index):
                continue
            ex = close.index[pos]
        pos = close.index.get_loc(ex)
        if pos == 0:
            continue
        prev = close.iloc[pos - 1]
        f = 1.0 - amt / prev                          # standard back-adjustment multiplier
        if 0.5 < f < 1.0:
            factor.iloc[:pos] *= f
    return close * factor


def quality_report(px: pd.DataFrame) -> dict:
    rets = np.log(px).diff()
    rep = {}
    for t in px.columns:
        s = px[t].dropna()
        r = rets[t].dropna()
        big = r[r.abs() > 0.4]
        rep[t] = {"first": str(s.index[0].date()) if len(s) else None,
                  "last": str(s.index[-1].date()) if len(s) else None,
                  "days": int(len(s)),
                  "missing_inside_range": int(px[t].loc[s.index[0]:s.index[-1]].isna().sum()) if len(s) else 0,
                  "daily_moves_over_40pct": [str(d.date()) for d in big.index][:10],
                  "nonpositive_prices": int((s <= 0).sum())}
    return rep


def _write_csv_atomically(df: pd.DataFrame, path: str) -> None:
    """Readers (the API) see the old file or the new one, never half of it."""
    tmp = f"{path}.{os.getpid()}.tmp"
    df.to_csv(tmp)
    os.replace(tmp, path)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", help="comma-separated tickers")
    p.add_argument("--universe", choices=["default", "sp500-pit"],
                   help="default: 30 tickers (survivorship-biased); sp500-pit: every stock in the "
                        "S&P 500 at any time since --start, plus the default ETFs")
    p.add_argument("--membership", default="data/sp500_membership.csv",
                   help="cached membership file (built automatically if missing)")
    p.add_argument("--cache", default="data/cache", help="per-ticker cache, so long downloads can resume")
    p.add_argument("--start", default="2005-01-01")
    p.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    p.add_argument("--out", default="prices.csv")
    p.add_argument("--no-dividends", action="store_true", help="split-adjusted only (not recommended)")
    a = p.parse_args(argv)

    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        print("Set MASSIVE_API_KEY in the environment first.", file=sys.stderr)
        return 2
    aliases = {}
    if a.universe == "sp500-pit":
        from . import universe as uv
        if not os.path.exists(a.membership):
            os.makedirs(os.path.dirname(a.membership) or ".", exist_ok=True)
            uv.Membership.load().save(a.membership)
        mem = uv.Membership.load(a.membership)
        funds = [t for t in DEFAULT_UNIVERSE if t in ("SPY", "VTI", "VXUS", "BND", "GLD", "QQQ", "IWM", "TLT")]
        tickers = sorted(set(mem.tickers_since(a.start, a.end)) | set(funds))
        aliases = uv.BANKRUPTCY_ALIASES
        print(f"{len(tickers)} tickers (index members since {a.start} + ETFs)", file=sys.stderr)
    elif a.universe == "default":
        tickers = DEFAULT_UNIVERSE
    else:
        tickers = [t.strip().upper() for t in (a.tickers or "").split(",") if t.strip()]
    if not tickers:
        p.error("give --tickers or --universe default")

    s = _session(key)
    os.makedirs(a.cache, exist_ok=True)
    cols, failed, empty = {}, [], []

    def get(sym):
        c = fetch_bars(s, sym, a.start, a.end)
        if not a.no_dividends and len(c):
            c = total_return_prices(c, fetch_dividends(s, sym))
        return c

    for k, t in enumerate(tickers):
        path = os.path.join(a.cache, f"{t}.csv")
        if os.path.exists(path):                            # resume
            c = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            try:
                c = get(t)
                if t in aliases:                            # bankrupt: years in the index under old symbol
                    old = get(aliases[t])
                    if len(old):
                        c = old.combine_first(c) if len(c) else old
                _write_csv_atomically(pd.DataFrame({t: c}), path)
            except Exception as e:                          # keep going; report at the end
                print(f"{t}: FAILED ({e})", file=sys.stderr)
                failed.append(t)
                continue
        c.name = t
        if len(c):
            cols[t] = c
        else:
            empty.append(t)
        if k % 50 == 0:
            print(f"  {k}/{len(tickers)} ...", file=sys.stderr)
    if failed or empty:
        print(f"no data for {len(empty)} tickers, failed {len(failed)}; see {os.path.splitext(a.out)[0]}_missing.json", file=sys.stderr)
        with open(os.path.splitext(a.out)[0] + "_missing.json", "w") as f:
            json.dump({"failed": failed, "no_data": empty}, f, indent=1)
    px = pd.DataFrame(cols).sort_index()
    px.index.name = "date"
    _write_csv_atomically(px, a.out)
    rep = quality_report(px)
    with open(os.path.splitext(a.out)[0] + "_quality.json", "w") as f:
        json.dump(rep, f, indent=1)
    print(f"wrote {a.out} ({px.shape[0]} days x {px.shape[1]} tickers) and the quality report",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
