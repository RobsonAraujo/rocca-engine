"""
schemas.py: request and response models of the HTTP API, and the Swagger examples.

All percentages are FRACTIONS (0.15 = 15%), as in the engine. Fraction checks are left to the
engine, so the API returns the engine's own error messages (HTTP 422).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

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
        ..., description="SnapTrade `GET /accounts/{accountId}/positions/all` response "
                         '({"results": [...]}) or its `results` list, as returned. Also accepted: the '
                         "`GET /accounts/{accountId}/positions` list, the older holdings response, or "
                         '{"positions": [...], "balances": [...]}. Positions of several accounts can be '
                         "concatenated into one list to analyse them together.")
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
    explain_style: Literal["standard", "simple"] = Field(
        "standard", description="`simple`: no jargon, shorter (explain=true).")
    candidates: Optional[list[str]] = Field(
        None, description="Assets the model may buy when the client sets no targets. "
                          "Default: VTI, VXUS, BND, GLD.")


class CheckupRequest(BaseModel):
    """Same account input as POST /recommendations, without the AI options: no AI is called."""
    model_config = ConfigDict(extra="forbid")
    positions: Union[list[dict[str, Any]], dict[str, Any]] = Field(
        ..., description="As in POST /recommendations.")
    balances: Optional[list[dict[str, Any]]] = Field(None, description="As in POST /recommendations.")
    preferences: Optional[Preferences] = Field(None, description="As in POST /recommendations.")
    news: Optional[Union[dict[str, Any], list[dict[str, Any]]]] = Field(
        None, description="As in POST /recommendations.")
    prices: Optional[dict[str, dict[str, Optional[float]]]] = Field(
        None, description="As in POST /recommendations.")
    candidates: Optional[list[str]] = Field(None, description="As in POST /recommendations.")


class ExplanationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recommendation: dict[str, Any] = Field(
        ..., description="The JSON returned by POST /recommendations, as returned.")
    client_name: Optional[str] = None
    style: Literal["standard", "simple"] = Field("standard", description="`simple`: no jargon, shorter.")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    """A question about the portfolio. The engine computes the recommendation for the account
    sent, then the AI answers from it. Nothing is stored: send the conversation each time."""
    model_config = ConfigDict(extra="forbid")
    messages: list[ChatMessage] = Field(
        ..., min_length=1, max_length=20,
        description="The conversation so far, oldest first; the last one is the client's question.")
    positions: Union[list[dict[str, Any]], dict[str, Any]] = Field(
        ..., description="As in POST /recommendations.")
    balances: Optional[list[dict[str, Any]]] = None
    preferences: Optional[Preferences] = None
    news: Optional[Union[dict[str, Any], list[dict[str, Any]]]] = None
    prices: Optional[dict[str, dict[str, Optional[float]]]] = None
    candidates: Optional[list[str]] = None
    style: Literal["standard", "simple"] = Field("standard", description="`simple`: no jargon, shorter.")
    portfolio_label: Optional[str] = Field(
        None, max_length=120, description='What the data covers, e.g. "All accounts" or "Robinhood ****8443".')

    @field_validator("messages")
    @classmethod
    def _ends_with_question(cls, v: list[ChatMessage]) -> list[ChatMessage]:
        if v[-1].role != "user":
            raise ValueError("the last message must be the client's question (role 'user')")
        return v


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


class Coverage(BaseModel):
    unpriced: list[str] = Field(default_factory=list,
                                description="Tickers with no price data: left out of the analysis.")
    frozen: list[str] = Field(default_factory=list,
                              description="Tickers with too little history: held as they are.")
    fetching: list[str] = Field(default_factory=list,
                                description="Unpriced tickers whose prices are being downloaded now; "
                                            "ask again in a few minutes to include them.")


class AIMeta(BaseModel):
    provider: str
    model: str
    tier: Literal["free", "paid", "local"] = Field(
        ..., description="Free tiers are rate limited: an answer can wait up to a minute.")
    waited_seconds: float = Field(..., description="Time spent waiting for the provider's rate limit.")
    elapsed_seconds: float
    input_tokens: Optional[int] = Field(
        None, description="Tokens sent to the model for this answer, as the provider reported them. "
                          "Null when the provider doesn't report usage.")
    output_tokens: Optional[int] = Field(
        None, description="Tokens the model wrote for this answer. Null when not reported.")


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
    coverage: Optional[Coverage] = None
    client_explanation: Optional[str] = Field(None, description="Only with explain=true.")
    client_explanation_checks: Optional[ExplanationChecks] = Field(
        None, description="Show client_explanation only when these checks pass.")
    ai: Optional[AIMeta] = Field(None, description="Only with explain=true.")


class CheckupInsight(BaseModel):
    code: Literal["risk_above_plan", "risk_below_plan", "risk_on_plan", "concentrated",
                  "few_holdings", "high_cash", "on_plan"] = Field(
        ..., description="Map it to the text the client sees. New codes may be added: ignore unknown ones.")
    severity: Literal["attention", "info", "ok"]
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Numbers for the text (fractions). risk_*: current_vol, plan_vol. "
                    "concentrated: ticker, weight, risk_share, cap, cap_is_yours. "
                    "few_holdings: effective_n, plan_effective_n. high_cash: cash_weight, plan_cash_weight.")


class NextMove(Trade):
    reason_codes: list[str] = Field(default_factory=list, description="The asset's reason codes.")
    trade_count: int = Field(..., description="How many trades the recommendation proposes in all.")
    moved_usd: float = Field(..., description="Sum of every proposed trade's amount.")


class CheckupOut(BaseModel):
    status: str = Field(..., description='"ok", or why no check-up was possible (as in POST /recommendations).')
    level: Optional[Literal["on_track", "worth_a_look", "needs_attention"]] = Field(
        None, description="Null when status is not ok.")
    insights: list[CheckupInsight] = Field(
        default_factory=list, description="Most important first. Compared with the plan: the portfolio "
                                          "after the proposed trades.")
    next_move: Optional[NextMove] = Field(None, description="The largest proposed trade. Null when none.")
    recommendation: dict[str, Any] = Field(..., description="As returned by POST /recommendations.")


class ExplanationOut(BaseModel):
    text: str
    checks: ExplanationChecks
    ai: AIMeta


class ChatChecks(BaseModel):
    forbidden_phrases: list[str] = Field(..., description="Must be empty before showing the answer.")
    unknown_tickers_mentioned: list[str]
    word_count: int


class ChatOut(BaseModel):
    answer: str = Field(..., description="Plain text with short paragraphs, '- ' bullets and **bold**.")
    show: list[Literal["risk", "risk_sources", "trades", "mix"]] = Field(
        ..., description="Charts to draw beside the answer, from `recommendation`.")
    checks: ChatChecks
    ai: AIMeta
    recommendation: dict[str, Any] = Field(..., description="As returned by POST /recommendations.")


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
    ai_tier: Literal["free", "paid", "local", "none"] = Field(
        ..., description="Free tiers are rate limited: an AI answer can take up to a minute.")
    massive_key_set: bool
    prices: PricesInfo


class ErrorOut(BaseModel):
    detail: str = Field(..., description="What went wrong, for logs and developers.")
    code: Literal["unauthorized", "invalid_input", "prices_missing", "massive_not_configured",
                  "ai_not_configured", "ai_rate_limited", "ai_provider_error", "not_found",
                  "internal"] = Field(
        ..., description="Stable, machine-readable: map it to the message the client sees.")
    retry_after_seconds: Optional[float] = Field(
        None, description="With ai_rate_limited, when the provider says how long to wait.")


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

CHECKUP_EXAMPLES = {
    "model_picks_mix": {
        "summary": "Sample account, moderate profile",
        "description": "The account in samples/, no targets: compared with the mix the model picks.",
        "value": {"positions": _POS, "balances": _BAL, "preferences": {"risk_profile": "moderate"}},
    },
    "targets": {
        "summary": "Sample account, client targets",
        "description": "Targets S&P 500 60%, NVDA 20%, BND 15%: compared with them.",
        "value": {"positions": _POS, "balances": _BAL, "preferences": _sample("preferences.json")},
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

CHAT_EXAMPLES = {
    "risk_question": {
        "summary": "How risky is my portfolio?",
        "description": "Needs an AI key in .env. Sends the holdings to the AI provider: test data only on free tiers.",
        "value": {"messages": [{"role": "user", "content": "How risky is my portfolio?"}],
                  "positions": _POS, "balances": _BAL, "preferences": _sample("preferences.json"),
                  "portfolio_label": "All accounts"},
    },
}

REFRESH_EXAMPLES = {
    "resume": {"summary": "Resume / complete the current file", "value": {}},
    "add_tickers": {"summary": "Add tickers", "value": {"tickers": ["MSFT", "QQQ"]}},
    "fresh": {"summary": "Download everything again (latest prices)", "value": {"fresh": True}},
}
