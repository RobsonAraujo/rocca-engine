"""
main.py: the FastAPI app. Each endpoint calls a function that already exists in engine/.

    python -m api                       # http://127.0.0.1:8000/docs
    uvicorn api.main:app --reload       # same, from the repo root

With ROCCA_ENGINE_API_KEY set, every endpoint needs the header `X-API-Key: <that key>`.
"""

from __future__ import annotations

import hmac
import logging
import os
import traceback
from pathlib import Path
from typing import Annotated, Optional

from engine.env import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(str(ROOT / ".env"))       # before the engine modules read their settings

import pandas as pd                                                      # noqa: E402
from fastapi import (APIRouter, BackgroundTasks, Body, Depends, FastAPI,  # noqa: E402
                     Request, Security)
from fastapi.exceptions import RequestValidationError                   # noqa: E402
from fastapi.responses import JSONResponse, RedirectResponse            # noqa: E402
from fastapi.security import APIKeyHeader                               # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402

from api import prices as price_store                                    # noqa: E402
from api import schemas as s                                             # noqa: E402
from engine import llm_client as lc                                      # noqa: E402
from engine.checkup import checkup_from                                  # noqa: E402
from engine.rocca_api import recommend_for_client                        # noqa: E402

log = logging.getLogger("rocca.api")

DESCRIPTION = """
Turns a client's brokerage account (SnapTrade), their preferences and optional news (Massive)
into **proposed** trades, plus an optional plain-English explanation written by an AI, and
answers the client's questions about their portfolio (`POST /chat`).
**It never places trades**: the app shows the proposal and the client approves.

**All percentages are fractions** (0.15 = 15%).

**Auth:** when the server sets `ROCCA_ENGINE_API_KEY`, send it in the `X-API-Key` header
(use "Authorize" above).

**Errors** are always `{"detail": "...", "code": "..."}`; map `code` to what the client sees.

Typical flow:
1. `GET /health`: check the AI (and its tier: free tiers can take up to a minute) and the prices.
2. `POST /recommendations` with the SnapTrade positions and balances and the client's preferences.
   Tickers without prices are listed in `coverage`; their download starts in the background.
3. Show `client_explanation` only when `client_explanation_checks` pass
   (`POST /explanations` writes the text again without recomputing).
4. `POST /chat` for the client's questions; it computes the recommendation itself.

`POST /checkup` takes the same account input and returns a short check-up (a level, insights
as codes and numbers, the next move) with the full recommendation. It never calls the AI.

Not investment, tax or legal advice. Proposals must be reviewed and approved by the client.
"""


# ---------------------------------------------------------------------------
# Errors: always {"detail": str, "code": str}
# ---------------------------------------------------------------------------
class ApiError(Exception):
    def __init__(self, status: int, code: str, detail: str, **extra):
        self.status, self.code, self.detail, self.extra = status, code, detail, extra


def _error(status: int, code: str, detail: str, **extra) -> JSONResponse:
    body = {"detail": detail, "code": code, **{k: v for k, v in extra.items() if v is not None}}
    return JSONResponse(body, status_code=status)


def _engine_call(fn, *args, **kwargs):
    """Engine errors -> HTTP. ValueError is bad input (422); the AI's errors are 502."""
    try:
        return fn(*args, **kwargs)
    except lc.AINotConfigured as e:
        raise ApiError(502, "ai_not_configured", str(e)) from e
    except lc.AIRateLimited as e:
        raise ApiError(502, "ai_rate_limited", str(e), retry_after_seconds=e.retry_after_seconds) from e
    except ValueError as e:
        raise ApiError(422, "invalid_input", str(e)) from e
    except RuntimeError as e:
        raise ApiError(502, "ai_provider_error", str(e)) from e


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
_api_key = APIKeyHeader(name="X-API-Key", auto_error=False,
                        description="The server's ROCCA_ENGINE_API_KEY. Not needed when it is not set.")


def require_api_key(key: Annotated[Optional[str], Security(_api_key)] = None) -> None:
    expected = os.environ.get("ROCCA_ENGINE_API_KEY")
    if not expected:                    # local development: no key configured
        return
    if not key or not hmac.compare_digest(key.encode(), expected.encode()):
        raise ApiError(401, "unauthorized", "Missing or wrong X-API-Key header.")


app = FastAPI(
    title="Rocca engine API",
    version="1.1.0",
    description=DESCRIPTION,
    openapi_tags=[
        {"name": "recommendations", "description": "Proposed trades for one account."},
        {"name": "ai", "description": "AI-written text and answers for the client."},
        {"name": "prices", "description": "The server's daily price file (from Massive)."},
        {"name": "system", "description": "Status and configuration."},
    ],
)
api = APIRouter(dependencies=[Depends(require_api_key)])


@app.exception_handler(ApiError)
def _api_error(_: Request, e: ApiError):
    return _error(e.status, e.code, e.detail, **e.extra)


@app.exception_handler(RequestValidationError)
def _invalid_request(_: Request, e: RequestValidationError):
    """The default 422 echoes the input back (here: the client's holdings). Field and message only."""
    parts = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err.get("loc", ())[1:]) or "body"
        parts.append(f"{loc}: {err.get('msg')}")
    return _error(422, "invalid_input", "; ".join(parts) or "Invalid request.")


@app.exception_handler(StarletteHTTPException)
def _http_error(_: Request, e: StarletteHTTPException):
    return _error(e.status_code, "not_found" if e.status_code == 404 else "invalid_input", str(e.detail))


@app.exception_handler(Exception)
def _unexpected(request: Request, e: Exception):
    # Never log the body: it holds the client's account. The frames are enough to debug.
    log.error("Unhandled %s on %s\n%s", type(e).__name__, request.url.path,
              "".join(traceback.format_tb(e.__traceback__)))
    return _error(500, "internal", "Internal error.")


_ERR_422 = {"model": s.ErrorOut, "description": "Invalid input; `detail` says what to fix."}
_ERR_502 = {"model": s.ErrorOut, "description": "AI not configured, rate limited (free tiers: see "
                                                "`retry_after_seconds`) or the provider failed."}
_ERR_401 = {"model": s.ErrorOut, "description": "Missing or wrong X-API-Key."}
_ERR_409 = {"model": s.ErrorOut, "description": "No price file on the server."}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _inline_prices(prices: dict) -> pd.DataFrame:
    df = pd.DataFrame(prices)
    df.index = pd.to_datetime(df.index)
    return df


def _prices_for(inline: Optional[dict]):
    if inline:
        return _engine_call(_inline_prices, inline)
    try:
        return price_store.require_path()
    except price_store.PricesUnavailable as e:
        raise ApiError(409, "prices_missing", str(e)) from e


def _start_price_fill(out: dict, background: BackgroundTasks, inline_prices: bool) -> None:
    """Starts downloading prices for unpriced tickers (after the response) and lists them in
    coverage.fetching, so the app can say "ask again in a few minutes"."""
    cov = out.get("coverage")
    if inline_prices or not cov or not cov.get("unpriced"):
        return
    fetching, start = price_store.queue_fill(cov["unpriced"])
    cov["fetching"] = fetching
    if start:
        background.add_task(price_store.drain)


def _prefs(p: Optional[s.Preferences]) -> Optional[dict]:
    return p.model_dump(exclude_unset=True) if p is not None else None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@api.get("/health", response_model=s.HealthOut, tags=["system"],
         summary="Status, AI in use and price file", responses={401: _ERR_401})
def health():
    """Never returns key values: only whether they are set."""
    return {"status": "ok", "ai": lc.describe_provider(), "ai_tier": lc.ai_tier(),
            "massive_key_set": bool(os.environ.get("MASSIVE_API_KEY")),
            "prices": price_store.info()}


@api.post("/recommendations", tags=["recommendations"], response_model=None,
          summary="Proposed trades for one account",
          responses={200: {"model": s.RecommendationOut,
                           "description": "The engine's output, as produced (main fields listed)."},
                     401: _ERR_401, 409: _ERR_409, 422: _ERR_422, 502: _ERR_502})
def recommendations(
    req: Annotated[s.RecommendationRequest, Body(openapi_examples=s.RECOMMENDATION_EXAMPLES)],
    background: BackgroundTasks,
) -> dict:
    """Calls `engine.rocca_api.recommend_for_client()`. Runs in about a second; with
    `explain` or `score_news_with_llm`, add the AI's response time (on free AI tiers, up to a
    minute more when the rate limit asks to wait)."""
    prices = _prices_for(req.prices)
    out = _engine_call(recommend_for_client, req.positions, req.balances, _prefs(req.preferences), prices,
                       news=req.news, explain=req.explain,
                       score_news_with_llm=req.score_news_with_llm,
                       candidates=req.candidates, client_name=req.client_name,
                       explain_style=req.explain_style)
    _start_price_fill(out, background, inline_prices=bool(req.prices))
    return out


@api.post("/checkup", response_model=s.CheckupOut, tags=["recommendations"],
          summary="Check-up of one account: level, insights and the next move",
          responses={401: _ERR_401, 409: _ERR_409, 422: _ERR_422})
def checkup(req: Annotated[s.CheckupRequest, Body(openapi_examples=s.CHECKUP_EXAMPLES)],
            background: BackgroundTasks):
    """Computes the recommendation (as POST /recommendations, without the AI), then reads a
    check-up off it with `engine.checkup.checkup_from()`: insights compare the account now with
    the account after the proposed trades. Codes and numbers only: the app writes the text.
    Nothing is sent to an AI provider."""
    prices = _prices_for(req.prices)
    out = _engine_call(recommend_for_client, req.positions, req.balances, _prefs(req.preferences), prices,
                       news=req.news, candidates=req.candidates)
    _start_price_fill(out, background, inline_prices=bool(req.prices))
    return checkup_from(out)


@api.post("/explanations", response_model=s.ExplanationOut, tags=["ai"],
          summary="AI-written text for an existing recommendation",
          responses={401: _ERR_401, 422: _ERR_422, 502: _ERR_502})
def explanations(req: Annotated[s.ExplanationRequest, Body(openapi_examples=s.EXPLANATION_EXAMPLES)]):
    """Calls `engine.llm_client.explain_recommendation()`. Use it to write the text again
    (e.g. when a check fails) without recomputing. Sends the recommendation to the AI provider.
    On free AI tiers (Groq: about one explanation per minute) it may wait up to a minute."""
    return _engine_call(lc.explain_recommendation, req.recommendation, client_name=req.client_name,
                        style=req.style)


@api.post("/chat", response_model=s.ChatOut, tags=["ai"],
          summary="Answer the client's question about their portfolio",
          responses={401: _ERR_401, 409: _ERR_409, 422: _ERR_422, 502: _ERR_502})
def chat(req: Annotated[s.ChatRequest, Body(openapi_examples=s.CHAT_EXAMPLES)], background: BackgroundTasks):
    """Computes the recommendation for the account sent (as POST /recommendations, without
    explain), then the AI answers the last question from it. `show` names the charts to draw
    beside the answer, from `recommendation`: the numbers in charts never come from the AI.
    Sends the holdings to the AI provider; the client's name is never sent. On free AI tiers an
    answer can wait up to a minute (see `ai.waited_seconds`)."""
    prices = _prices_for(req.prices)
    out = _engine_call(recommend_for_client, req.positions, req.balances, _prefs(req.preferences), prices,
                       news=req.news, candidates=req.candidates)
    _start_price_fill(out, background, inline_prices=bool(req.prices))
    res = _engine_call(lc.chat_about_portfolio, out, [m.model_dump() for m in req.messages],
                       style=req.style, portfolio_label=req.portfolio_label)
    return {**res, "recommendation": out}


@api.get("/prices", response_model=s.PricesInfo, tags=["prices"], summary="What the price file holds",
         responses={401: _ERR_401})
def prices_info():
    return price_store.info()


@api.post("/prices/refresh", response_model=s.RefreshOut, tags=["prices"],
          summary="Download or resume prices from Massive",
          responses={401: _ERR_401, 503: {"model": s.ErrorOut, "description": "MASSIVE_API_KEY is not set."}})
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
        raise ApiError(503, "massive_not_configured", str(e)) from e


app.include_router(api)
