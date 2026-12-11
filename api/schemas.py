"""
schemas.py: request and response models of the HTTP API, and the Swagger examples.

All percentages are FRACTIONS (0.15 = 15%), as in the engine. Fraction checks are left to the
engine, so the API returns the engine's own error messages (HTTP 422).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def _sample(name: str):
    with open(SAMPLES / name) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------
class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_weight: Optional[float] = Field(
        None, description="Cap for any single holding, as a fraction of the account (0.25 = 25%).")
    per_ticker: dict[str, float] = Field(
        default_factory=dict, description='Caps for specific tickers, e.g. {"TSLA": 0.05}.')


class Preferences(BaseModel):
    """Client preferences from the app. Every key is optional; only the keys sent are passed on."""
    model_config = ConfigDict(extra="forbid")
    risk_profile: Literal["conservative", "moderate", "aggressive"] = Field(
        "moderate", description="Target volatility 6.5% / 11% / 16%. Drives the mix when there are no targets.")
    targets: dict[str, float] = Field(
        default_factory=dict,
        description='Target allocation as fractions, by ticker or index name, e.g. '
                    '{"S&P 500": 0.60, "NVDA": 0.20, "BND": 0.15}. Names such as "S&P 500", '
                    '"Nasdaq 100", "Total market", "International", "Bonds" and "Gold" map to ETFs. '
                    'The rest stays in cash.')
    target_tolerance: float = Field(
        0.05, description="Signals may tilt each target by up to this much (0.05 = 5 points); 0 = exact.")
    untargeted_holdings: Literal["sell", "keep"] = Field(
        "sell", description="What to do with holdings that are not in the targets.")
    limits: Optional[Limits] = None
    locked: list[str] = Field(default_factory=list, description="Tickers never to trade.")


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    positions: Union[list[dict[str, Any]], dict[str, Any]] = Field(
        ..., description="SnapTrade `GET /accounts/{accountId}/positions` response (a list), as returned. "
                         "Also accepted: the older SnapTrade holdings response, or "
                         '{"positions": [...], "balances": [...]}.')
    balances: Optional[list[dict[str, Any]]] = Field(
        None, description="SnapTrade `GET /accounts/{accountId}/balances` response (a list), as returned.")
    preferences: Optional[Preferences] = Field(
        None, description="Client preferences. Omit for the defaults (moderate, model picks the mix).")
    news: Optional[Union[dict[str, Any], list[dict[str, Any]]]] = Field(
        None, description="Optional. Massive `GET /v2/reference/news` response as returned, "
                          "or a list of pre-scored items (samples/news_item.schema.json).")
    prices: Optional[dict[str, dict[str, Optional[float]]]] = Field(
        None, description="Optional daily dividend-adjusted closes, {ticker: {\"YYYY-MM-DD\": close}}. "
                          "Omit to use the server's price file (see GET /prices).")
    explain: bool = Field(
        False, description="Also write the client-facing text with the configured AI. Sends the "
                           "holdings to the AI provider.")
    score_news_with_llm: bool = Field(
        False, description="Score each news article with the AI instead of the vendor's sentiment labels.")
    client_name: Optional[str] = Field(None, description="Used in the AI text (explain=true).")
    candidates: Optional[list[str]] = Field(
        None, description="Assets the model may buy when the client sets no targets. "
                          "Default: VTI, VXUS, BND, GLD.")


class ExplanationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recommendation: dict[str, Any] = Field(
        ..., description="The JSON returned by POST /recommendations, as returned.")
    client_name: Optional[str] = None


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tickers: list[str] = Field(
        default_factory=list,
        description="Tickers to add. The tickers already in the file and VTI, VXUS, BND, GLD are always included.")
    years: float = Field(3, gt=0, le=25, description="Years of history for tickers not in the cache yet.")
    fresh: bool = Field(False, description="Clear the cache and download everything again (latest prices).")


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------
class Trade(BaseModel):
    ticker: str
    action: Literal["BUY", "SELL"]
    shares: float
    amount_usd: float
    price: float


class RiskSnapshot(BaseModel):
    model_config = ConfigDict(extra="allow")
    volatility_annual: float = Field(..., description="Annualised volatility, as a fraction.")
    effective_number_of_positions: float
    cash_weight: float
    expected_excess_return_annual: Optional[float] = Field(None, description="Uncertain model estimate.")
    sharpe_estimate: Optional[float] = None
    risk_contribution: dict[str, float] = Field(default_factory=dict, description="Share of risk per ticker.")


class ExplanationChecks(BaseModel):
    missing_traded_tickers: list[str] = Field(..., description="Must be empty before showing the text.")
    unknown_tickers_mentioned: list[str]
    forbidden_phrases: list[str] = Field(..., description="Must be empty before showing the text.")
    has_disclaimer: bool = Field(..., description="Must be true before showing the text.")
    word_count: int


class RecommendationOut(BaseModel):
    """Main fields. The engine's output is returned exactly as produced, including fields not listed."""
    model_config = ConfigDict(extra="allow")
    status: str = Field(..., description='"ok", or a reason no recommendation was possible, e.g. "insufficient_data".')
    allocation_mode: Optional[Literal["user_targets", "model"]] = None
    as_of: Optional[str] = Field(None, description="Date of the last price used.")
    portfolio_value_usd: Optional[float] = None
    trades: list[Trade] = Field(default_factory=list, description="Proposals only: nothing is executed.")
    assets: list[dict[str, Any]] = Field(
        default_factory=list, description="Per ticker: current/target weights, reason_codes, news used.")
    current: Optional[RiskSnapshot] = None
    after_trades: Optional[RiskSnapshot] = None
    warnings: list[str] = Field(default_factory=list)
    model_notes: list[str] = Field(default_factory=list)
    client_explanation: Optional[str] = Field(None, description="Only with explain=true.")
    client_explanation_checks: Optional[ExplanationChecks] = Field(
        None, description="Show client_explanation only when these checks pass.")


class ExplanationOut(BaseModel):
    text: str
    checks: ExplanationChecks


class PricesInfo(BaseModel):
    path: str
    exists: bool
    tickers: list[str]
    rows: int
    first_date: Optional[str]
    last_date: Optional[str]


class RefreshOut(PricesInfo):
    requested: list[str]
    failed: list[str] = Field(..., description="Usually the free plan's rate limit: call again to resume.")
    no_data: list[str]
    complete: bool


class HealthOut(BaseModel):
    status: Literal["ok"]
    ai: str = Field(..., description='AI provider and models used for explain/scoring, or "none".')
    massive_key_set: bool
    prices: PricesInfo


class ErrorOut(BaseModel):
    detail: str


# ---------------------------------------------------------------------------
# Swagger examples (pre-filled in "Try it out"), from samples/
# ---------------------------------------------------------------------------
_POS, _BAL = _sample("snaptrade_positions.json"), _sample("snaptrade_balances.json")

RECOMMENDATION_EXAMPLES = {
    "targets_and_news": {
        "summary": "Sample account, client targets, news",
        "description": "The account in samples/: targets S&P 500 60%, NVDA 20%, BND 15%; Massive news.",
        "value": {"positions": _POS, "balances": _BAL, "preferences": _sample("preferences.json"),
                  "news": _sample("massive_news_sample.json")},
    },
    "model_picks_mix": {
        "summary": "No targets: the model picks the mix",
        "description": "Only a risk profile. The model chooses among VTI, VXUS, BND, GLD and the holdings.",
        "value": {"positions": _POS, "balances": _BAL, "preferences": {"risk_profile": "moderate"}},
    },
    "with_ai_text": {
        "summary": "With the AI-written text for the client",
        "description": "Needs an AI key in .env. Sends the holdings to the AI provider: test data only on free tiers.",
        "value": {"positions": _POS, "balances": _BAL, "preferences": _sample("preferences.json"),
                  "explain": True, "client_name": "Alex"},
    },
}

EXPLANATION_EXAMPLES = {
    "short": {
        "summary": "A short recommendation",
        "description": "Normally you paste the whole JSON returned by POST /recommendations.",
        "value": {
            "client_name": "Alex",
            "recommendation": {
                "status": "ok", "allocation_mode": "user_targets", "portfolio_value_usd": 6662.45,
                "trades": [
                    {"ticker": "VOO", "action": "BUY", "shares": 5.78, "amount_usd": 3852.89, "price": 666.08},
                    {"ticker": "AAPL", "action": "SELL", "shares": 20.5, "amount_usd": 1886.21, "price": 92.01},
                ],
                "assets": [
                    {"ticker": "VOO", "reason_codes": ["rebalance_to_target"]},
                    {"ticker": "AAPL", "reason_codes": ["exceeds_max_position_size", "not_in_target_allocation"]},
                ],
                "current": {"volatility_annual": 0.30, "effective_number_of_positions": 2.9, "cash_weight": 0.23},
                "after_trades": {"volatility_annual": 0.216, "effective_number_of_positions": 2.19, "cash_weight": 0.06},
                "warnings": ["Targets add up to 95.0%; the remaining 5.0% is kept in cash."],
            },
        },
    },
}

REFRESH_EXAMPLES = {
    "resume": {"summary": "Resume / complete the current file", "value": {}},
    "add_tickers": {"summary": "Add tickers", "value": {"tickers": ["MSFT", "QQQ"]}},
    "fresh": {"summary": "Download everything again (latest prices)", "value": {"fresh": True}},
}
