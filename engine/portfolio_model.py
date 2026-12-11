"""
portfolio_model.py
==================

A first, deliberately conservative portfolio-recommendation model.

Philosophy
----------
Return prediction is extremely noisy (a good model has an information
coefficient of ~0.02-0.05), so this model does NOT try to "call" stocks.
Instead it:

  1. Estimates RISK well (EWMA covariance, shrunk toward the diagonal).
     Risk is far more predictable than returns.
  2. Builds a neutral PRIOR for expected returns from a reference portfolio
     (reverse optimisation, as in Black-Litterman): pi = delta * Sigma * w_ref.
  3. Adds a small, honest ALPHA TILT from one well-documented signal,
     12-1 month momentum, scaled with Grinold's rule:
         alpha_i = IC * sigma_i * z_i
  4. Solves a mean-variance problem with a turnover penalty and practical
     constraints (long-only, max position size, minimum cash, locked
     positions), using projected gradient ascent onto a capped simplex.
  5. Turns target weights into concrete trades, suppressing small trades
     (no-trade band, minimum trade size) so the client is not churned.

The output is a plain dict (JSON-serialisable) intended to be read by an
LLM that writes the client-facing explanation.

Inputs
------
holdings : dict[str, float]      ticker -> number of shares currently held
cash     : float                 uninvested cash in the account (USD)
prices   : pd.DataFrame          daily ADJUSTED close prices, DatetimeIndex,
                                 one column per ticker. Must contain every
                                 held ticker and every candidate ticker,
                                 ideally >= 1 year + 1 month of history.
config   : ModelConfig

Not handled (on purpose, for a v1): taxes / tax lots, options, crypto,
short selling, margin, dividends forecasting, intraday execution.

Dependencies: numpy, pandas.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

TRADING_DAYS = 252
RISK_PROFILES = {"conservative": 5.0, "moderate": 2.5, "aggressive": 1.5}       # lambda (legacy)
TARGET_VOLS = {"conservative": 0.065, "moderate": 0.11, "aggressive": 0.16}    # ~30/70, 60/40, 90/10
CASH = "CASH"


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class ModelConfig:
    # Client preferences
    risk_profile: str = "moderate"              # conservative | moderate | aggressive
    risk_aversion: Optional[float] = None       # overrides risk_profile if set (implies "lambda")

    # How a risk profile becomes a portfolio when the MODEL chooses the mix:
    #   "target_vol" (default): find the lambda whose portfolio has the profile's target
    #       volatility (TARGET_VOLS), calibrated with the neutral prior only, so signals tilt
    #       the mix at a fixed risk level. Risk is measured on a blend of the current and a
    #       long-run covariance, which damps de-risking right after a volatility spike.
    #   "lambda": fixed risk aversion from RISK_PROFILES (v1 behaviour).
    # With client target allocations the targets govern and lambda only scales tilts.
    risk_definition: str = "target_vol"
    target_volatility: Optional[float] = None    # overrides TARGET_VOLS[risk_profile]
    target_vol_longrun_weight: float = 0.5       # weight of the long-run covariance in calibration
    target_vol_longrun_days: int = 1260          # long-run window (5 years, or all available)
    candidates: list[str] = field(default_factory=list)   # assets the model MAY buy
    locked: list[str] = field(default_factory=list)       # never trade these

    # Prior for expected excess returns (in order of precedence):
    #   reference_weights given -> reverse optimisation  pi = delta * Sigma * w_ref
    #   market_proxy available  -> CAPM                  pi_i = beta_i * equity_risk_premium
    #   otherwise               -> reverse optimisation with equal weights
    reference_weights: Optional[dict[str, float]] = None
    market_risk_aversion: float = 2.5
    market_proxy: str = "VTI"
    equity_risk_premium: float = 0.05
    prior_overrides: dict[str, float] = field(default_factory=dict)  # e.g. {"BND": 0.01}

    # Risk model
    cov_method: str = "hybrid"                  # "hybrid": EWMA volatilities + long-window correlations
                                                #   shrunk toward the AVERAGE correlation (lower turnover,
                                                #   does not understate portfolio risk);
                                                # "ewma": v1 (EWMA covariance shrunk toward diagonal)
    corr_window_days: int = 756                 # correlation window for "hybrid" (3 years)
    corr_shrinkage: float = 0.3                 # toward the constant-correlation matrix
    cov_halflife_days: int = 60
    cov_shrinkage: float = 0.3                  # 0 = raw EWMA, 1 = diagonal only
    min_history_days: int = 126                 # below this, asset is frozen

    # Alpha signal (momentum 12-1)
    momentum_lookback_days: int = 252
    momentum_skip_days: int = 21
    information_coefficient: float = 0.0        # momentum tilt strength. 0 since the real-data run
                                                # (2006-2026: single-stock IC 0.002, t = 0.12)

    # Expected-return model: "momentum" (single signal, assumed IC, the v1 default) or
    # "signals" (signals.py: several price signals, weights learned walk-forward and shrunk).
    return_model: str = "momentum"
    signal_config: Optional[object] = None      # signals.SignalConfig; None = defaults

    # Constraints / costs
    # Position limits. Precedence, highest first:
    #   1. user_limits[ticker]      - the client's own cap for that ticker
    #   2. user_max_weight          - the client's own cap for every single asset
    #                                 (replaces the 25% default; broad funds keep their caps)
    #   3. max_weight_overrides / market proxy (broad funds; proxy defaults to 100%)
    #   4. max_weight               - common-sense default for a single asset (25%)
    # Locked positions are never traded, whatever the limits say.
    max_weight: float = 0.25
    max_weight_overrides: dict[str, float] = field(default_factory=dict)
    user_max_weight: Optional[float] = None
    user_limits: dict[str, float] = field(default_factory=dict)

    # Client's target allocation, e.g. {"S&P 500": 0.5, "NVDA": 0.2}. When given:
    #   - the targets are the anchor: with no signals the model returns exactly them
    #     (prior = reverse optimisation of the targets with the client's own lambda);
    #   - momentum/news may tilt each weight by at most +/- target_tolerance;
    #   - the remainder (1 - sum of targets) is the cash target;
    #   - holdings not in the targets are sold ("sell") or left alone ("keep");
    #   - default candidates (VTI, ...) are not added; the client chose the assets.
    # target_tolerance = 0 means "rebalance exactly to my targets".
    target_weights: dict[str, float] = field(default_factory=dict)
    target_tolerance: float = 0.05
    untargeted_holdings: str = "sell"
    target_anchor_strength: float = 1.0          # tau: ridge pull toward targets (see solver)
    min_cash: float = 0.02                      # fraction of portfolio kept in cash
    max_cash: Optional[float] = 0.10            # cap on cash when the MODEL chooses the mix, so the
                                                # safe part goes to bonds rather than idle cash.
                                                # None = no cap. Ignored when the client sets targets
                                                # (their cash target governs).
    turnover_penalty: float = 0.05              # kappa in (kappa/2)*||w - w0||^2 (stability, not costs)
    no_trade_band: float = 0.02                 # ignore weight changes below this
    min_trade_usd: float = 25.0
    allow_fractional: bool = True               # Robinhood supports fractional shares

    # Solver
    max_iter: int = 5000
    tol: float = 1e-10

    def lam(self) -> float:
        if self.risk_aversion is not None:
            return float(self.risk_aversion)
        if self.risk_profile not in RISK_PROFILES:
            raise ValueError(f"unknown risk_profile {self.risk_profile!r}")
        return RISK_PROFILES[self.risk_profile]


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def ewma_covariance(returns: np.ndarray, halflife: float, demean: bool = False) -> np.ndarray:
    """Recursive exponentially weighted covariance (constant-step SA update).

    Default (demean=False, the RiskMetrics convention):
        C_t = C_{t-1} + a * (r_t r_t^T - C_{t-1})
    This is linear SA with ADDITIVE noise, so even with volatility clustering
    (noise with memory) its stationary mean equals E[r r^T]: no step-size bias.

    demean=True also tracks the mean, m_t = m_{t-1} + a (r_t - m_{t-1}), and uses
    d_t = r_t - m_{t-1}:  C_t = (1 - a)(C_{t-1} + a d_t d_t^T). That couples the two
    recursions and introduces a bias of about -a/2 (relative). Daily mean returns
    are tiny next to daily volatility, so demeaning buys nothing.
    """
    a = 1.0 - 0.5 ** (1.0 / halflife)
    n0 = min(20, len(returns))
    head = returns[:n0]
    if n0 > 1:
        C = (np.atleast_2d(np.cov(head.T, ddof=1)) if demean
             else head.T @ head / n0)
    else:
        C = np.eye(returns.shape[1]) * 1e-4
    m = head.mean(axis=0)
    for x in returns[n0:]:
        if demean:
            d = x - m
            m = m + a * d
            C = (1.0 - a) * (C + a * np.outer(d, d))
        else:
            C = C + a * (np.outer(x, x) - C)
    return C


def shrink_to_diagonal(C: np.ndarray, s: float) -> np.ndarray:
    return (1.0 - s) * C + s * np.diag(np.diag(C))


def shrink_to_constant_correlation(C: np.ndarray, s: float) -> np.ndarray:
    """Shrink correlations toward their cross-sectional AVERAGE (Ledoit-Wolf 2004 'constant
    correlation' target), keeping each volatility. Unlike shrinking toward zero, this does not
    make diversification look better than it is on average."""
    sd = np.sqrt(np.clip(np.diag(C), 1e-18, None))
    R = C / np.outer(sd, sd)
    n = len(sd)
    if n < 2:
        return C
    rbar = (R.sum() - n) / (n * (n - 1))
    T = np.full((n, n), rbar); np.fill_diagonal(T, 1.0)
    Rs = (1 - s) * R + s * T
    return Rs * np.outer(sd, sd)


def hybrid_covariance(returns: np.ndarray, halflife: float, corr_window: int, shrink: float) -> np.ndarray:
    """Daily covariance: EWMA volatilities (react to regime changes) x sample correlations over
    a long window (stable), shrunk toward the average correlation."""
    E = ewma_covariance(returns, halflife)
    vol = np.sqrt(np.clip(np.diag(E), 1e-18, None))
    x = returns[-corr_window:]
    C = np.atleast_2d(np.cov(x.T, ddof=1))
    C = shrink_to_constant_correlation(C, shrink)
    sd = np.sqrt(np.clip(np.diag(C), 1e-18, None))
    R = C / np.outer(sd, sd)
    return R * np.outer(vol, vol)


def momentum_zscores(prices: pd.DataFrame, lookback: int, skip: int) -> pd.Series:
    """Cross-sectional z-score of 12-1 momentum, winsorised at +/-3.
    Assets without enough history get z = 0 (no opinion)."""
    z = pd.Series(0.0, index=prices.columns)
    raw = {}
    for t in prices.columns:
        p = prices[t].dropna()
        if len(p) > lookback:
            raw[t] = p.iloc[-1 - skip] / p.iloc[-1 - lookback] - 1.0
    if len(raw) < 3:                       # cross-section too small to rank
        return z
    r = pd.Series(raw)
    sd = r.std(ddof=1)
    if sd <= 0 or not np.isfinite(sd):
        return z
    z.loc[r.index] = ((r - r.mean()) / sd).clip(-3, 3)
    return z


def project_capped_simplex(v: np.ndarray, lo: np.ndarray, hi: np.ndarray, total: float) -> np.ndarray:
    """Euclidean projection onto {w : lo <= w <= hi, sum(w) = total} via bisection on tau."""
    if total < lo.sum() - 1e-12 or total > hi.sum() + 1e-12:
        raise ValueError("infeasible bounds for projection")
    a, b = np.min(v - hi), np.max(v - lo)
    for _ in range(80):
        tau = 0.5 * (a + b)
        if np.clip(v - tau, lo, hi).sum() > total:
            a = tau
        else:
            b = tau
    return np.clip(v - 0.5 * (a + b), lo, hi)


def solve_mean_variance(mu, Sigma, w0, lo, hi, total, lam, kappa, max_iter, tol,
                        anchor=None, tau=0.0, start=None):
    """maximise  mu'w - (lam/2) w'Sigma w - (kappa/2)||w - w0||^2 - (tau/2)||w - anchor||^2
       s.t.      lo <= w <= hi, sum(w) = total
    by projected gradient ascent with step 1/L. The anchor term (client targets)
    makes tilts (lam*Sigma + tau*I)^{-1} alpha: ridge-regularised, so highly
    correlated assets cannot be swapped wholesale on a tiny signal difference."""
    if anchor is None:
        anchor, tau = w0, 0.0
    L = lam * max(float(np.linalg.eigvalsh(Sigma).max()), 1e-12) + kappa + tau
    w = project_capped_simplex((w0 if start is None else start).copy(), lo, hi, total)
    it = 0
    for it in range(1, max_iter + 1):
        g = mu - lam * Sigma @ w - kappa * (w - w0) - tau * (w - anchor)
        w_new = project_capped_simplex(w + g / L, lo, hi, total)
        if np.linalg.norm(w_new - w) < tol:
            w = w_new
            break
        w = w_new
    return w, it


def calibrate_lambda(mu_prior, Sigma_opt, Sigma_cal, w0, lo, hi, total, target_vol, kappa,
                     warnings, lam_min=0.05, lam_max=200.0, iters=30):
    """Find lambda such that the portfolio chosen with the NEUTRAL prior has volatility
    target_vol, measured with Sigma_cal. Portfolio volatility is non-increasing in lambda
    (more risk aversion never adds risk), so bisection on log(lambda) applies."""
    last = {"w": None}
    def vol(lam):
        w, _ = solve_mean_variance(mu_prior, Sigma_opt, w0, lo, hi, total, lam, kappa, 2000, 1e-9,
                                   start=last["w"])          # warm start from the previous solve
        last["w"] = w
        return float(np.sqrt(max(w @ Sigma_cal @ w, 0.0)))
    v_aggr, v_cons = vol(lam_min), vol(lam_max)
    info = {"mode": "target_vol", "target_vol": target_vol,
            "achievable_range": [round(v_cons, 4), round(v_aggr, 4)]}
    if target_vol >= v_aggr:
        warnings.append(f"Target volatility {target_vol:.1%} is above what the allowed assets and limits "
                        f"can reach ({v_aggr:.1%}); using the most growth-oriented allowed mix.")
        info.update(lambda_=lam_min, calibrated_vol=round(v_aggr, 4))
        return lam_min, _rename(info)
    if target_vol <= v_cons:
        warnings.append(f"Target volatility {target_vol:.1%} is below what the limits allow "
                        f"({v_cons:.1%}); using the most defensive allowed mix.")
        info.update(lambda_=lam_max, calibrated_vol=round(v_cons, 4))
        return lam_max, _rename(info)
    # Illinois (regula falsi) on g(x) = log vol(e^x) - log target: g is close to linear in x
    # because vol ~ c / lambda when constraints are slack, so this converges in a few solves.
    a, b = np.log(lam_min), np.log(lam_max)
    ga, gb = np.log(v_aggr / target_vol), np.log(v_cons / target_vol)     # ga > 0 > gb
    side, lam, v = 0, None, None
    for _ in range(iters):
        x = (a * gb - b * ga) / (gb - ga)
        v = vol(np.exp(x)); g = np.log(v / target_vol)
        lam = float(np.exp(x))
        if abs(v - target_vol) < 2e-4:
            break
        if g > 0:
            a, ga = x, g
            if side == +1:
                gb *= 0.5
            side = +1
        else:
            b, gb = x, g
            if side == -1:
                ga *= 0.5
            side = -1
    info.update(lambda_=round(lam, 4), calibrated_vol=round(v, 4))
    return lam, _rename(info)


def _rename(d):
    d["lambda"] = d.pop("lambda_")
    return d


def portfolio_stats(w: np.ndarray, mu: np.ndarray, Sigma: np.ndarray, names: list[str]) -> dict:
    var = float(w @ Sigma @ w)
    vol = math.sqrt(max(var, 0.0))
    exp_ex = float(mu @ w)
    risky = np.array([n != CASH for n in names])
    wr = w[risky]
    eff_n = float(1.0 / np.sum((wr / wr.sum()) ** 2)) if wr.sum() > 0 else 0.0
    rc = (w * (Sigma @ w)) / var if var > 0 else np.zeros_like(w)
    return {
        "expected_excess_return_annual": round(exp_ex, 4),
        "volatility_annual": round(vol, 4),
        "sharpe_estimate": round(exp_ex / vol, 3) if vol > 0 else None,
        "effective_number_of_positions": round(eff_n, 2),
        "cash_weight": round(float(w[~risky].sum()), 4),
        "risk_contribution": {n: round(float(x), 4) for n, x in zip(names, rc) if n != CASH},
    }


TARGET_ALIASES = {   # normalised name -> funds that track it (first one already held wins)
    "SP500": ["VOO", "SPY", "IVV", "SPLG"], "SNP500": ["VOO", "SPY", "IVV", "SPLG"],
    "SANDP500": ["VOO", "SPY", "IVV", "SPLG"], "SPX": ["VOO", "SPY", "IVV", "SPLG"],
    "NASDAQ100": ["QQQ", "QQQM"], "NASDAQ": ["QQQ", "QQQM"], "NDX": ["QQQ", "QQQM"],
    "TOTALMARKET": ["VTI", "ITOT"], "TOTALUSMARKET": ["VTI", "ITOT"], "USTOTALMARKET": ["VTI", "ITOT"],
    "INTERNATIONAL": ["VXUS", "IXUS"], "BONDS": ["BND", "AGG"], "TOTALBOND": ["BND", "AGG"],
    "GOLD": ["GLD", "IAU"],
}


def resolve_targets(targets: dict, held: list[str], warnings: list[str]) -> tuple[dict, float, dict]:
    """Map user target names to tickers, validate, and return
    (ticker -> weight, cash target, {original name: ticker})."""
    out, mapping, cash_t = {}, {}, None
    for name, w in targets.items():
        w = float(w)
        if not (0.0 <= w <= 1.0):
            raise ValueError(f"target for {name!r} must be a fraction between 0 and 1 "
                             f"(e.g. 0.2 for 20%), got {w}")
        key = "".join(ch for ch in str(name).upper() if ch.isalnum())
        if key == "CASH":
            cash_t = (cash_t or 0.0) + w
            mapping[name] = CASH
            continue
        if key in TARGET_ALIASES:
            opts = TARGET_ALIASES[key]
            t = next((o for o in opts if o in held), opts[0])
        else:
            t = str(name).upper().strip()
        mapping[name] = t
        out[t] = out.get(t, 0.0) + w
    total = sum(out.values()) + (cash_t or 0.0)
    if total > 1.0 + 1e-6:
        raise ValueError(f"targets add up to {total:.1%}, more than 100%")
    remainder = 1.0 - total
    if remainder > 1e-6:
        warnings.append(f"Targets add up to {total:.1%}; the remaining {remainder:.1%} is kept in cash.")
    cash_target = (cash_t or 0.0) + max(remainder, 0.0)
    return out, cash_target, mapping


def resolve_position_limits(tickers: list[str], cfg: ModelConfig, warnings: list[str]) -> dict:
    """Max weight per ticker and where it came from (reported to the LLM)."""
    def check(name, v):
        v = float(v)
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"{name} must be a fraction between 0 and 1 (e.g. 0.2 for 20%), got {v}")
        return v

    if cfg.user_max_weight is not None:
        check("user_max_weight", cfg.user_max_weight)
    user = {k.upper(): check(f"user_limits[{k}]", v) for k, v in cfg.user_limits.items()}
    unknown = sorted(set(user) - set(tickers))
    if unknown:
        warnings.append(f"Limits given for {unknown}, which are not in this analysis; ignored.")

    broad = {cfg.market_proxy: 1.0, **cfg.max_weight_overrides}
    out = {}
    for t in tickers:
        if t in user:
            out[t] = {"max_weight": user[t], "source": "user_ticker_limit"}
        elif t in broad:
            out[t] = {"max_weight": float(broad[t]), "source": "default_broad_fund"}
        elif cfg.user_max_weight is not None:
            out[t] = {"max_weight": float(cfg.user_max_weight), "source": "user_global_limit"}
        else:
            out[t] = {"max_weight": float(cfg.max_weight), "source": "default_single_asset"}
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, np.generic):
        return o.item()
    return o


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def recommend(holdings: dict[str, float], cash: float, prices: pd.DataFrame,
              config: Optional[ModelConfig] = None, news=None,
              current_prices: Optional[dict] = None) -> dict:
    """news: optional news_signal.NewsSignal (LLM-derived scores + volatility multipliers).
    current_prices: optional broker quotes (e.g. from SnapTrade) used to value the account;
    price history is still used for risk and momentum."""
    cfg = config or ModelConfig()
    warnings: list[str] = []
    prices = prices.sort_index()
    holdings = {str(k).upper(): float(v) for k, v in holdings.items() if float(v) != 0}

    # ---- 0. Client targets ---------------------------------------------------
    targets, cash_target, target_map = {}, None, {}
    if cfg.target_weights:
        if cfg.untargeted_holdings not in ("sell", "keep"):
            raise ValueError("untargeted_holdings must be 'sell' or 'keep'")
        if not (0.0 <= cfg.target_tolerance <= 1.0):
            raise ValueError("target_tolerance must be a fraction between 0 and 1")
        targets, cash_target, target_map = resolve_targets(cfg.target_weights, list(holdings), warnings)

    # ---- 1. Universe and valuation ---------------------------------------
    if targets:
        universe = list(dict.fromkeys(list(holdings) + list(targets)))
    else:
        universe = list(dict.fromkeys([t for t in holdings] + list(cfg.candidates)))
    last = prices.ffill().iloc[-1] if len(prices) else pd.Series(dtype=float)
    unpriced = [t for t in universe if t not in prices.columns or not np.isfinite(last.get(t, np.nan))]
    if unpriced:
        warnings.append(f"No price data for {unpriced}; excluded from analysis and left untouched.")
    universe = [t for t in universe if t not in unpriced]

    px = {t: float((current_prices or {}).get(t) or last[t]) for t in universe}
    values = {t: holdings.get(t, 0.0) * px[t] for t in universe}
    V = sum(values.values()) + cash
    if V <= 0:
        raise ValueError("portfolio value must be positive")

    # ---- 2. Which assets can be modelled -----------------------------------
    hist_len = {t: int(prices[t].notna().sum()) for t in universe}
    modeled = [t for t in universe if hist_len[t] >= cfg.min_history_days + 1]
    frozen = [t for t in universe if t not in modeled]
    for t in frozen:
        warnings.append(f"{t}: only {hist_len[t]} days of history; position frozen (not modelled).")
    frozen_w = sum(values[t] for t in frozen) / V
    total = 1.0 - frozen_w                       # weight available to modelled assets + cash

    for t in targets:
        if t not in modeled:
            warnings.append(f"Target {t} cannot be traded by the model (no or too little price "
                            "history); its share is kept in cash.")
    # Which tickers the model could not use, for the app to show (and the API to fetch).
    # `fetching` is filled by the API when it starts downloading the unpriced ones.
    coverage = {"unpriced": list(unpriced), "frozen": list(frozen), "fetching": []}
    if not modeled:
        warnings.append("No asset has enough history; no recommendation possible.")
        return {"status": "insufficient_data", "warnings": warnings, "coverage": coverage}

    # ---- 3. Risk model ------------------------------------------------------
    P = prices[modeled].dropna()
    rets = np.log(P).diff().dropna().values
    if len(rets) < cfg.min_history_days:
        warnings.append("Overlapping history across assets is short; risk estimates are less reliable.")
    if cfg.cov_method == "hybrid":
        S = hybrid_covariance(rets, cfg.cov_halflife_days, cfg.corr_window_days, cfg.corr_shrinkage) * TRADING_DAYS
    elif cfg.cov_method == "ewma":
        S = shrink_to_diagonal(ewma_covariance(rets, cfg.cov_halflife_days), cfg.cov_shrinkage) * TRADING_DAYS
    else:
        raise ValueError("cov_method must be 'hybrid' or 'ewma'")
    lr_win = rets[-cfg.target_vol_longrun_days:]
    S_long = shrink_to_constant_correlation(np.atleast_2d(np.cov(lr_win.T, ddof=1)),
                                            cfg.corr_shrinkage) * TRADING_DAYS
    sigma = np.sqrt(np.diag(S))

    # ---- 4. Expected returns: prior + small momentum tilt -------------------
    if targets:
        # Reverse optimisation with the CLIENT's lambda: without signals, the optimum
        # of mu'w - (lam/2) w'Sigma w is exactly the target allocation.
        wt = np.array([targets.get(t, 0.0) for t in modeled], dtype=float)
        pi = cfg.lam() * S @ wt
        prior_kind = "reverse_optimisation(user_targets)"
    elif cfg.reference_weights:
        wref = np.array([cfg.reference_weights.get(t, 0.0) for t in modeled], dtype=float)
        if wref.sum() <= 0:
            warnings.append("reference_weights do not cover modelled assets; using equal weights.")
            wref = np.ones(len(modeled))
        pi = cfg.market_risk_aversion * S @ (wref / wref.sum())
        prior_kind = "reverse_optimisation(reference_weights)"
    elif cfg.market_proxy in modeled:
        k = modeled.index(cfg.market_proxy)
        beta = S[:, k] / S[k, k]
        pi = beta * cfg.equity_risk_premium
        prior_kind = f"capm(market_proxy={cfg.market_proxy}, erp={cfg.equity_risk_premium})"
    else:
        warnings.append(f"Market proxy {cfg.market_proxy} not available; prior uses equal weights, "
                        "which over-rewards volatile single stocks. Add the proxy to candidates.")
        wref = np.ones(len(modeled)) / len(modeled)
        pi = cfg.market_risk_aversion * S @ wref
        prior_kind = "reverse_optimisation(equal_weight)"
    for t, v in (cfg.prior_overrides.items() if not targets else []):
        if t in modeled:
            pi[modeled.index(t)] = v

    z = momentum_zscores(prices[modeled], cfg.momentum_lookback_days, cfg.momentum_skip_days).values
    alpha = cfg.information_coefficient * sigma * z
    signal_info, sig_breakdown = None, {}
    if cfg.return_model == "signals":
        from . import signals as sg
        scfg = cfg.signal_config or sg.SignalConfig(market_proxy=cfg.market_proxy)
        fc = sg.forecast(prices[modeled], scfg)
        alpha = np.array([fc["alpha"].get(t, 0.0) for t in modeled])
        sig_breakdown = fc.get("breakdown", {})
        signal_info = {k: fc.get(k) for k in ("method", "lambda", "t_stat", "months", "note")}
        if fc.get("note"):
            warnings.append(f"Signal model: {fc['note']}; no return tilt applied.")
    elif cfg.return_model != "momentum":
        raise ValueError("return_model must be 'momentum' or 'signals'")
    # ---- 4b. News: small alpha tilt + volatility multipliers --------------
    z_news = np.zeros(len(modeled)); vol_mult = np.ones(len(modeled))
    alpha_news = np.zeros(len(modeled))
    if news is not None:
        z_news = np.array([news.z.get(t, 0.0) for t in modeled], dtype=float)
        vol_mult = np.array([news.vol_multiplier.get(t, 1.0) for t in modeled], dtype=float)
        alpha_news = news.information_coefficient * sigma * z_news
        if news.rejected:
            warnings.append(f"{len(news.rejected)} news item(s) rejected during validation.")
        warnings.extend(getattr(news, "notes", []))
    mu_r = pi + alpha + alpha_news
    # Event risk is company-specific: raise only the IDIOSYNCRATIC variance of the affected
    # stock (S = beta beta' var_M + residual). Market-driven variance and all covariances are
    # unchanged. Without a market proxy, fall back to scaling the whole volatility.
    if np.any(vol_mult != 1.0):
        proxy = next((p for p in (cfg.market_proxy, "VOO", "SPY", "IVV", "VTI") if p in modeled), None)
        if proxy is not None:
            k = modeled.index(proxy)
            beta_all = S[:, k] / S[k, k]
            idio_var = np.clip(np.diag(S) - beta_all ** 2 * S[k, k], 0.0, None)
            S_risk = S + np.diag((vol_mult ** 2 - 1.0) * idio_var)
        else:
            S_risk = S * np.outer(vol_mult, vol_mult)
    else:
        S_risk = S

    # ---- 5. Add cash as a zero-risk, zero-excess-return asset ---------------
    names = modeled + [CASH]
    n = len(names)
    Sigma = np.zeros((n, n)); Sigma[:-1, :-1] = S_risk
    mu = np.append(mu_r, 0.0)
    w0 = np.array([values[t] / V for t in modeled] + [cash / V])

    limits = resolve_position_limits(modeled, cfg, warnings)
    lo = np.zeros(n); hi = np.ones(n)
    for i, t in enumerate(modeled):
        hi[i] = limits[t]["max_weight"]
    if cfg.max_cash is not None and not (0.0 <= cfg.max_cash <= 1.0):
        raise ValueError("max_cash must be a fraction between 0 and 1 (e.g. 0.1 for 10%)")
    if cfg.max_cash is not None and cfg.max_cash < cfg.min_cash:
        raise ValueError("max_cash must be at least min_cash")
    lo[-1] = cfg.min_cash
    hi[-1] = 1.0 if (cfg.max_cash is None or targets) else cfg.max_cash
    anchor_vec = None
    if targets:
        tol = cfg.target_tolerance
        user_caps = {k.upper(): float(v) for k, v in cfg.user_limits.items()}
        if cfg.untargeted_holdings == "keep":
            kept = sum(w0[i] for i, t in enumerate(modeled) if t not in targets)
            if kept > 1e-9:
                f = max(total - kept, 0.0)        # targets apply to the part not kept
                targets = {t: w * f for t, w in targets.items()}
                cash_target = cash_target * f
                warnings.append(f"Holdings outside the targets ({kept:.1%} of the account) are kept; "
                                f"targets are applied to the remaining {f:.1%}.")
        for i, t in enumerate(modeled):
            if t in targets:
                lo[i], hi[i] = max(0.0, targets[t] - tol), min(1.0, targets[t] + tol)
                src = "user_target"
                if t in user_caps and user_caps[t] < hi[i]:
                    hi[i] = user_caps[t]; lo[i] = min(lo[i], hi[i]); src = "user_target_and_limit"
                    if user_caps[t] < targets[t]:
                        warnings.append(f"{t}: target {targets[t]:.0%} is above the client's own "
                                        f"{user_caps[t]:.0%} limit; the limit wins.")
            elif cfg.untargeted_holdings == "keep":
                lo[i] = hi[i] = w0[i]; src = "not_in_targets_kept"
            else:
                lo[i] = hi[i] = 0.0; src = "not_in_targets_sold"
            limits[t] = {"min_weight": round(float(lo[i]), 4), "max_weight": round(float(hi[i]), 4),
                         "target_weight": round(float(targets.get(t, 0.0)), 4), "source": src}
        lo[-1] = max(0.0, cash_target - tol)
        hi[-1] = min(1.0, cash_target + tol)
        anchor_vec = np.array([targets.get(t, 0.0) if t in targets else
                               (w0[i] if cfg.untargeted_holdings == "keep" else 0.0)
                               for i, t in enumerate(modeled)] + [cash_target])
        if hi.sum() < total:                     # e.g. frozen targeted assets
            hi[-1] = 1.0
            warnings.append("Targets cannot all be met (some assets lack price history); "
                            "the difference is kept in cash.")
    for i, t in enumerate(modeled):
        if t in cfg.locked:
            if w0[i] > hi[i] + 1e-9:
                warnings.append(f"{t} is locked at {w0[i]:.1%}, above its {hi[i]:.0%} limit; "
                                "the lock wins and the position is left unchanged.")
            lo[i] = hi[i] = w0[i]
    if lo.sum() > total:                         # e.g. locked positions + min cash too large
        lo[-1] = max(0.0, total - lo[:-1].sum())
        warnings.append("Minimum cash target cannot be met given locked/frozen positions; relaxed.")
    if hi.sum() < total:                         # caps/locks leave nowhere to invest the rest
        hi[-1] = min(1.0, total - hi[:-1].sum())
        warnings.append(f"Position limits leave too few places to invest; cash may exceed the "
                        f"{cfg.max_cash:.0%} cap (up to {hi[-1]:.0%})." if cfg.max_cash is not None else
                        "Position limits leave too few places to invest; the rest stays in cash.")

    # ---- 6. Optimise --------------------------------------------------------
    # ---- 5b. Risk level: target volatility -> lambda ---------------------------
    lam_eff, risk_cal = cfg.lam(), {"mode": "lambda", "lambda": cfg.lam()}
    use_tv = (cfg.risk_definition == "target_vol" and cfg.risk_aversion is None and not targets)
    if cfg.risk_definition not in ("target_vol", "lambda"):
        raise ValueError("risk_definition must be 'target_vol' or 'lambda'")
    if use_tv:
        tv = cfg.target_volatility if cfg.target_volatility is not None else TARGET_VOLS.get(cfg.risk_profile)
        if tv is None:
            raise ValueError(f"unknown risk_profile {cfg.risk_profile!r}")
        if not (0.0 < tv < 1.0):
            raise ValueError("target_volatility must be a fraction, e.g. 0.11 for 11%")
        wl = cfg.target_vol_longrun_weight
        S_cal = (1 - wl) * S_risk + wl * S_long
        Sig_cal = np.zeros((n, n)); Sig_cal[:-1, :-1] = S_cal
        lam_eff, risk_cal = calibrate_lambda(np.append(pi, 0.0), Sigma, Sig_cal, w0, lo, hi, total,
                                             tv, cfg.turnover_penalty, warnings)

    w_star, iters = solve_mean_variance(mu, Sigma, w0, lo, hi, total,
                                        lam_eff, cfg.turnover_penalty, cfg.max_iter, cfg.tol,
                                        anchor=anchor_vec,
                                        tau=cfg.target_anchor_strength if anchor_vec is not None else 0.0)

    # ---- 7. Weights -> trades (no-trade band, min size, cash feasibility) ---
    trades_usd = {}
    for i, t in enumerate(modeled):
        dw = w_star[i] - w0[i]
        trade = dw * V
        outside_bounds = w0[i] > hi[i] + 1e-9 or w0[i] < lo[i] - 1e-9   # must trade (limit/target)
        if (t in cfg.locked or abs(trade) < cfg.min_trade_usd
                or (abs(dw) < cfg.no_trade_band and not outside_bounds)):
            trade = 0.0
        if trade < 0:                            # cannot sell more than held
            trade = max(trade, -values[t])
        trades_usd[t] = trade

    sells = -sum(x for x in trades_usd.values() if x < 0)
    buys = sum(x for x in trades_usd.values() if x > 0)
    available = cash + sells - lo[-1] * V         # cash floor (min_cash, or target cash - tolerance)
    if buys > 0 and available < buys:
        f = max(available, 0.0) / buys
        for t in trades_usd:
            if trades_usd[t] > 0:
                trades_usd[t] *= f
        warnings.append(f"Buys scaled to {f:.0%} to respect the minimum cash buffer.")

    trade_list = []
    for t, usd in trades_usd.items():
        if usd == 0:
            continue
        sh = usd / px[t]
        if not cfg.allow_fractional:
            sh = float(int(sh))                  # truncate toward zero
            usd = sh * px[t]
            if sh == 0:
                continue
        trade_list.append({"ticker": t, "action": "BUY" if usd > 0 else "SELL",
                           "shares": round(float(abs(sh)), 6), "amount_usd": round(float(abs(usd)), 2),
                           "price": round(float(px[t]), 4)})
    trade_list.sort(key=lambda d: -d["amount_usd"])

    # realised weights after the trades actually proposed
    new_vals = {t: values[t] + (next((d["amount_usd"] * (1 if d["action"] == "BUY" else -1)
                                      for d in trade_list if d["ticker"] == t), 0.0)) for t in modeled}
    new_cash = cash - sum(d["amount_usd"] * (1 if d["action"] == "BUY" else -1) for d in trade_list)
    w_new = np.array([new_vals[t] / V for t in modeled] + [new_cash / V])

    # ---- 8. Diagnostics and reason codes for the LLM -------------------------
    cur = portfolio_stats(w0, mu, Sigma, names)
    tgt = portfolio_stats(w_new, mu, Sigma, names)
    traded = {d["ticker"]: d["action"] for d in trade_list}

    assets = []
    for i, t in enumerate(modeled):
        action = traded.get(t, "HOLD")
        reasons = []
        if t in cfg.locked:
            reasons.append("locked_by_user")
        if w0[i] > limits[t]["max_weight"] + 1e-9 and action == "SELL":
            src = limits[t]["source"]
            if src == "user_target":
                pass                                     # covered by rebalance_to_target
            elif src in ("user_ticker_limit", "user_global_limit", "user_target_and_limit"):
                reasons.append("exceeds_user_limit")
            else:
                reasons.append("exceeds_max_position_size")
        rc_cur = cur["risk_contribution"].get(t, 0.0)
        risky_w0 = w0[:-1].sum()
        if action == "SELL" and risky_w0 > 0 and rc_cur > 1.5 * w0[i] / risky_w0:
            reasons.append("high_risk_contribution")
        if z[i] >= 1:
            reasons.append("strong_recent_trend")
        elif z[i] <= -1:
            reasons.append("weak_recent_trend")
        if z_news[i] >= 0.25:
            reasons.append("positive_news_flow")
        elif z_news[i] <= -0.25:
            reasons.append("negative_news_flow")
        if vol_mult[i] > 1.0:
            reasons.append("elevated_event_risk")
        if action == "BUY" and holdings.get(t, 0) == 0:
            reasons.append("adds_diversification" if not targets else "rebalance_to_target")
        if targets:
            tg = targets.get(t)
            if tg is None and action == "SELL":
                reasons.append("not_in_target_allocation")
            elif tg is not None:
                if action != "HOLD" and abs(w0[i] - tg) > cfg.no_trade_band and "rebalance_to_target" not in reasons:
                    reasons.append("rebalance_to_target")
                if abs(w_star[i] - tg) > 0.005:
                    reasons.append("model_tilt_within_tolerance")
        if action == "HOLD" and abs(w_star[i] - w0[i]) > 1e-4 and t not in cfg.locked:
            reasons.append("change_below_trade_threshold")
        assets.append({
            "ticker": t, "action": action,
            "current_weight": round(float(w0[i]), 4),
            "model_target_weight": round(float(w_star[i]), 4),
            "user_target_weight": (round(float(targets[t]), 4) if t in targets else None),
            "weight_after_trades": round(float(w_new[i]), 4),
            "volatility_annual": round(float(sigma[i]), 4),
            "momentum_zscore": round(float(z[i]), 2),
            "expected_excess_return_annual": round(float(mu_r[i]), 4),
            "of_which_momentum_tilt": round(float(alpha[i] if cfg.return_model == "momentum"
                                                  else sig_breakdown.get(t, {}).get("mom_12_1", 0.0)), 4),
            "of_which_signal_tilt": round(float(alpha[i]), 4),
            "signal_breakdown": sig_breakdown.get(t),
            "of_which_news_tilt": round(float(alpha_news[i]), 4),
            "news_zscore": round(float(z_news[i]), 2),
            "news_vol_multiplier": round(float(vol_mult[i]), 3),
            "news_evidence": (news.evidence.get(t, []) if news is not None else []),
            "reason_codes": reasons,
        })
    for t in frozen:
        assets.append({"ticker": t, "action": "HOLD", "current_weight": round(values[t] / V, 4),
                       "reason_codes": ["insufficient_price_history"]})

    return {
        "status": "ok",
        "as_of": str(prices.index[-1].date()) if hasattr(prices.index[-1], "date") else str(prices.index[-1]),
        "portfolio_value_usd": round(V, 2),
        "risk_profile": cfg.risk_profile if cfg.risk_aversion is None else f"custom(lambda={cfg.risk_aversion})",
        "risk_calibration": risk_cal,
        "current": cur,
        "after_trades": tgt,
        "trades": trade_list,
        "position_limits": limits,
        "turnover_fraction": round(sum(d["amount_usd"] for d in trade_list) / V, 4),
        "assets": assets,
        "coverage": coverage,
        "warnings": warnings,
        "solver_iterations": iters,
        "prior": prior_kind,
        "allocation_mode": "user_targets" if targets else "model",
        "return_model": cfg.return_model,
        "signal_model": signal_info,
        "targets_resolved": ({"targets": {k: round(v, 4) for k, v in targets.items()},
                              "cash_target": round(float(cash_target), 4),
                              "names": target_map, "tolerance": cfg.target_tolerance,
                              "untargeted_holdings": cfg.untargeted_holdings} if targets else None),
        "model_notes": [
            "Expected returns are model estimates with low confidence; the momentum tilt "
            f"assumes an information coefficient of {cfg.information_coefficient}.",
            "Most of the recommendation is driven by risk (diversification, position size), "
            "not by return forecasts.",
            "Under the CAPM prior only market exposure (beta) earns a premium; single-stock "
            "risk is treated as uncompensated, which pushes toward diversification.",
            "Taxes, tax lots and wash-sale rules are NOT considered.",
            "Volatility figures are annualised estimates from recent daily data.",
            *(["News is used as a small tilt (IC "
               f"{news.information_coefficient}) and to raise risk estimates around events; "
               "most news is priced in quickly, so it rarely drives a trade on its own."]
              if news is not None else []),
        ],
        "config": _jsonable(asdict(cfg)),
    }


# --------------------------------------------------------------------------
# Demo with synthetic data
# --------------------------------------------------------------------------
def _synthetic_prices(tickers, n_days=400, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    spec = {  # (annual drift, market beta, idio vol)
        "AAPL": (0.10, 1.1, 0.20), "TSLA": (0.05, 1.8, 0.45), "NVDA": (0.25, 1.6, 0.35),
        "VTI": (0.07, 1.0, 0.02), "VXUS": (0.05, 0.85, 0.08), "BND": (0.03, 0.05, 0.05),
        "GLD": (0.04, 0.1, 0.14), "VOO": (0.07, 1.0, 0.02), "SPY": (0.07, 1.0, 0.02),
        "QQQ": (0.09, 1.15, 0.08),
    }
    mkt = rng.normal(0, 0.16 / math.sqrt(TRADING_DAYS), n_days)
    cols = {}
    for t in tickers:
        mu_, b, iv = spec.get(t, (0.06, 1.0, 0.25))
        r = mu_ / TRADING_DAYS + b * mkt + rng.normal(0, iv / math.sqrt(TRADING_DAYS), n_days)
        cols[t] = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range(end="2026-11-27", periods=n_days)
    return pd.DataFrame(cols, index=idx)


if __name__ == "__main__":
    tickers = ["AAPL", "TSLA", "NVDA", "VTI", "VXUS", "BND", "GLD"]
    prices = _synthetic_prices(tickers)
    holdings = {"AAPL": 20, "TSLA": 25, "NVDA": 10}   # a typical concentrated retail account
    cash = 1500.0
    cfg = ModelConfig(risk_profile="moderate", candidates=["VTI", "VXUS", "BND", "GLD"],
                      prior_overrides={"BND": 0.01},
                      max_weight_overrides={"VXUS": 0.5, "BND": 0.8})
    out = recommend(holdings, cash, prices, cfg)
    out.pop("config")
    print(json.dumps(out, indent=2))
