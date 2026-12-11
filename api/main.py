"""
main.py: the FastAPI app. Each endpoint calls a function that already exists in engine/.

    python -m api                       # http://127.0.0.1:8000/docs
    uvicorn api.main:app --reload       # same, from the repo root
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Optional

from engine.env import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(str(ROOT / ".env"))       # before the engine modules read their settings

import pandas as pd                                          # noqa: E402
from fastapi import Body, FastAPI, HTTPException             # noqa: E402
from fastapi.responses import RedirectResponse               # noqa: E402

from api import prices as price_store                        # noqa: E402
from api import schemas as s                                 # noqa: E402
from engine import llm_client as lc                          # noqa: E402
from engine.rocca_api import recommend_for_client            # noqa: E402

DESCRIPTION = """
Turns a client's brokerage account (SnapTrade), their preferences and optional news (Massive)
into **proposed** trades, plus an optional plain-English explanation written by an AI.
**It never places trades**: the app shows the proposal and the client approves.

**All percentages are fractions** (0.15 = 15%).

Typical flow:
1. `GET /health`: check the AI and the price file.
2. `POST /prices/refresh` if the price file is missing or lacks the client's tickers.
3. `POST /recommendations` with the SnapTrade positions and balances and the client's preferences.
4. Show `client_explanation` only when `client_explanation_checks` pass
   (`POST /explanations` writes the text again without recomputing).

Not investment, tax or legal advice. Proposals must be reviewed and approved by the client.
"""

app = FastAPI(
    title="Rocca engine API",
    version="1.0.0",
    description=DESCRIPTION,
    openapi_tags=[
        {"name": "recommendations", "description": "Proposed trades for one account."},
        {"name": "ai", "description": "AI-written text for the client."},
        {"name": "prices", "description": "The server's daily price file (from Massive)."},
        {"name": "system", "description": "Status and configuration."},
    ],
)

_ERR_422 = {"model": s.ErrorOut, "description": "Invalid input; the message says what to fix."}
_ERR_502 = {"model": s.ErrorOut, "description": "AI not configured, or the AI provider returned an error."}


def _engine_call(fn, *args, **kwargs):
    """Engine errors -> HTTP: ValueError is bad input (422); RuntimeError comes from the AI (502)."""
    try:
        return fn(*args, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


def _inline_prices(prices: dict) -> pd.DataFrame:
    df = pd.DataFrame(prices)
    df.index = pd.to_datetime(df.index)
    return df


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", response_model=s.HealthOut, tags=["system"],
         summary="Status, AI in use and price file")
def health():
    """Never returns key values: only whether they are set."""
    return {"status": "ok", "ai": lc.describe_provider(),
            "massive_key_set": bool(os.environ.get("MASSIVE_API_KEY")),
            "prices": price_store.info()}


@app.post("/recommendations", tags=["recommendations"], response_model=None,
          summary="Proposed trades for one account",
          responses={200: {"model": s.RecommendationOut,
                           "description": "The engine's output, as produced (main fields listed)."},
                     409: {"model": s.ErrorOut, "description": "No price file on the server."},
                     422: _ERR_422, 502: _ERR_502})
def recommendations(
    req: Annotated[s.RecommendationRequest, Body(openapi_examples=s.RECOMMENDATION_EXAMPLES)],
) -> dict:
    """Calls `engine.rocca_api.recommend_for_client()`. Runs in about a second; with
    `explain` or `score_news_with_llm`, add the AI's response time (on free AI tiers, up to a
    minute more when the rate limit asks to wait)."""
    if req.prices:
        prices = _engine_call(_inline_prices, req.prices)
    else:
        try:
            prices = price_store.require_path()
        except price_store.PricesUnavailable as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
    prefs = req.preferences.model_dump(exclude_unset=True) if req.preferences is not None else None
    return _engine_call(recommend_for_client, req.positions, req.balances, prefs, prices,
                        news=req.news, explain=req.explain,
                        score_news_with_llm=req.score_news_with_llm,
                        candidates=req.candidates, client_name=req.client_name)


@app.post("/explanations", response_model=s.ExplanationOut, tags=["ai"],
          summary="AI-written text for an existing recommendation",
          responses={422: _ERR_422, 502: _ERR_502})
def explanations(req: Annotated[s.ExplanationRequest, Body(openapi_examples=s.EXPLANATION_EXAMPLES)]):
    """Calls `engine.llm_client.explain_recommendation()`. Use it to write the text again
    (e.g. when a check fails) without recomputing. Sends the recommendation to the AI provider.
    On free AI tiers (Groq: about one explanation per minute) it may wait up to a minute."""
    return _engine_call(lc.explain_recommendation, req.recommendation, client_name=req.client_name)


@app.get("/prices", response_model=s.PricesInfo, tags=["prices"], summary="What the price file holds")
def prices_info():
    return price_store.info()


@app.post("/prices/refresh", response_model=s.RefreshOut, tags=["prices"],
          summary="Download or resume prices from Massive",
          responses={503: {"model": s.ErrorOut, "description": "MASSIVE_API_KEY is not set."}})
def prices_refresh(
    req: Annotated[Optional[s.RefreshRequest], Body(openapi_examples=s.REFRESH_EXAMPLES)] = None,
):
    """Calls `engine.market_data.main()` (dividend-adjusted daily closes). Slow on the free
    plan (rate limit: about 2 requests per ticker). Tickers already downloaded are cached, so
    if some fail, call again to finish. With `fresh`, everything is downloaded again."""
    req = req or s.RefreshRequest()
    try:
        return price_store.refresh(req.tickers, req.years, req.fresh)
    except price_store.MassiveKeyMissing as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
