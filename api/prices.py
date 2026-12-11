"""
prices.py: the server-side price file the API uses when a request sends no prices.

    path      ROCCA_PRICES_PATH, default data/prices.csv (git-ignored)
    cache     data/cache next to it: one CSV per ticker, so downloads can resume
    refresh   engine.market_data.main(), the same downloader as the command line
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
from pathlib import Path

import pandas as pd

from engine import market_data as md
from engine.rocca_api import DEFAULT_CANDIDATES

ROOT = Path(__file__).resolve().parents[1]
_refresh_lock = threading.Lock()           # one download at a time writes the file
log = logging.getLogger("rocca.prices")

# Tickers waiting to be downloaded in the background, and whether a worker is draining them.
_pending: set[str] = set()
_pending_lock = threading.Lock()
_worker_active = False
# Tickers Massive has no prices for (e.g. mutual funds): not "fetching" again until a restart.
_no_data: set[str] = set()
_TICKER = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


class PricesUnavailable(Exception):
    """No price file yet."""


class MassiveKeyMissing(Exception):
    """MASSIVE_API_KEY is not set."""


def prices_path() -> Path:
    return Path(os.environ.get("ROCCA_PRICES_PATH") or ROOT / "data" / "prices.csv")


def _cache_dir() -> Path:
    return prices_path().parent / "cache"


def _missing_report_path() -> Path:
    p = prices_path()
    return p.with_name(p.stem + "_missing.json")           # written by market_data.main()


def _shown(p: Path) -> str:
    """Path relative to the repo when it is inside it."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def require_path() -> str:
    """Path of the price file, for recommend_for_client(prices=...)."""
    p = prices_path()
    if not p.exists():
        raise PricesUnavailable(
            f"No price file at {_shown(p)}. Call POST /prices/refresh to download prices from "
            "Massive, or send `prices` in the request.")
    return str(p)


def info() -> dict:
    p = prices_path()
    if not p.exists():
        return {"path": _shown(p), "exists": False, "tickers": [], "rows": 0,
                "first_date": None, "last_date": None}
    px = pd.read_csv(p, index_col=0, parse_dates=True)
    return {"path": _shown(p), "exists": True, "tickers": [str(c).upper() for c in px.columns],
            "rows": int(len(px)),
            "first_date": px.index[0].strftime("%Y-%m-%d") if len(px) else None,
            "last_date": px.index[-1].strftime("%Y-%m-%d") if len(px) else None}


def refresh(tickers: list[str], years: float, fresh: bool) -> dict:
    """Downloads (or resumes) prices for the tickers already in the file, the requested ones and
    the default candidates. Tickers already in the cache are not downloaded again."""
    if not os.environ.get("MASSIVE_API_KEY"):
        raise MassiveKeyMissing("MASSIVE_API_KEY is not set. Add it to .env and restart the API.")
    with _refresh_lock:
        p = prices_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        existing = list(pd.read_csv(p, index_col=0, nrows=0).columns) if p.exists() else []
        wanted = list(dict.fromkeys(t.strip().upper() for t in existing + list(tickers) + DEFAULT_CANDIDATES
                                    if t.strip()))
        if fresh:
            shutil.rmtree(_cache_dir(), ignore_errors=True)
        report_path = _missing_report_path()
        report_path.unlink(missing_ok=True)                 # so the report describes this run only
        start = (pd.Timestamp.today() - pd.Timedelta(days=int(years * 365))).strftime("%Y-%m-%d")
        rc = md.main(["--tickers", ",".join(wanted), "--start", start, "--out", str(p),
                      "--cache", str(_cache_dir())])
        if rc == 2:
            raise MassiveKeyMissing("MASSIVE_API_KEY is not set. Add it to .env and restart the API.")
        report = json.load(open(report_path)) if report_path.exists() else {}
    failed, no_data = report.get("failed", []), report.get("no_data", [])
    return {**info(), "requested": wanted, "failed": failed, "no_data": no_data,
            "complete": not failed and not no_data}


def queue_fill(tickers: list[str]) -> tuple[list[str], bool]:
    """Queues tickers that have no prices yet. Returns (tickers queued or already being fetched,
    whether the caller must start drain() in the background). Needs MASSIVE_API_KEY."""
    global _worker_active
    if not os.environ.get("MASSIVE_API_KEY"):
        return [], False
    wanted = [t for t in dict.fromkeys(t.strip().upper() for t in tickers) if _TICKER.match(t)]
    with _pending_lock:
        wanted = [t for t in wanted if t not in _no_data]
        if not wanted:
            return [], False
        _pending.update(wanted)
        start = not _worker_active
        _worker_active = True
    return wanted, start


def drain() -> None:
    """Downloads queued tickers until the queue is empty. Runs after the response is sent; on
    the free Massive plan this takes minutes. Failures are logged and retried on a later request."""
    global _worker_active
    while True:
        with _pending_lock:
            batch = sorted(_pending)
            _pending.clear()
            if not batch:
                _worker_active = False
                return
        try:
            res = refresh(batch, years=3, fresh=False)
            with _pending_lock:
                _no_data.update(res["no_data"])
            if not res["complete"]:
                log.warning("Background price fill incomplete: failed=%s no_data=%s",
                            res["failed"], res["no_data"])
        except Exception as e:                      # keep the worker alive for later requests
            log.warning("Background price fill failed: %s", type(e).__name__)
