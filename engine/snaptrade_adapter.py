"""
snaptrade_adapter.py
====================

Turns SnapTrade account data (e.g. a linked Robinhood account) into the
inputs of portfolio_model.recommend():

    holdings        {ticker: units}
    cash            float (account currency, normally USD)
    current_prices  {ticker: broker price}   -> used to value the account
    cost_basis      {ticker: average purchase price}   (reported; not yet used)

Accepted inputs (any one of these):
  * positions + balances               - the current SnapTrade endpoints
        GET /accounts/{accountId}/positions/all -> {results: [ {instrument: {symbol, kind, currency},
                                                    units, price, currency}, ... ], data_freshness}
                                           (the results list alone is accepted too; units and price
                                           may be decimal strings, as SnapTrade sends them)
        GET /accounts/{accountId}/positions     -> [ {symbol: {...}, units, price, ...}, ... ]
        GET /accounts/{accountId}/balances      -> [ {currency: {code}, cash, buying_power}, ... ]
  * the older holdings response       - {account, balances, positions, option_positions, ...}
        (deprecated by SnapTrade; still accepted)
  * a single file {"positions": [...], "balances": [...]} that you assemble yourself

Each argument may be a path to a JSON file, a JSON string, or the parsed object.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Optional

SKIP_TYPES = {"crypto"}          # SnapTrade security type codes the model does not handle
# positions/all `instrument.kind` values the model does not handle. Cash is skipped without a
# warning: SnapTrade reports it again in the balances.
SKIP_KINDS = {"crypto", "option", "future", "futures", "bond"}
CASH_KINDS = {"cash"}


@dataclass
class AccountSnapshot:
    holdings: dict
    cash: float
    current_prices: dict
    cost_basis: dict = field(default_factory=dict)
    currency: str = "USD"
    account_name: Optional[str] = None
    institution: Optional[str] = None
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _load(x):
    if x is None:
        return None
    if isinstance(x, (dict, list)):
        return x
    try:
        with open(x) as f:
            return json.load(f)
    except (FileNotFoundError, OSError):
        return json.loads(x)


def _ticker(pos: dict) -> Optional[str]:
    """SnapTrade nests the ticker as position.symbol.symbol.symbol."""
    sym = pos.get("symbol")
    if isinstance(sym, str):
        return sym.upper()
    if isinstance(sym, dict):
        inner = sym.get("symbol")
        if isinstance(inner, str):
            return inner.upper()
        if isinstance(inner, dict):
            t = inner.get("symbol") or inner.get("raw_symbol")
            return str(t).upper() if t else None
    return None


def _from_instrument(pos: dict) -> dict:
    """A positions/all item -> the fields the loop below reads, in the older layout."""
    inst = pos["instrument"]
    cur = pos.get("currency") or inst.get("currency")
    code = cur.get("code") if isinstance(cur, dict) else cur
    return {"symbol": inst.get("symbol"), "units": pos.get("units"), "price": pos.get("price"),
            "currency": {"code": code} if code else None,
            "kind": str(inst.get("kind") or "").lower() or None,
            "cash_equivalent": pos.get("cash_equivalent"),
            "average_purchase_price": pos.get("average_purchase_price")}


def _is_instrument_item(pos) -> bool:
    return isinstance(pos, dict) and isinstance(pos.get("instrument"), dict)


def _type_code(pos: dict) -> Optional[str]:
    if pos.get("kind"):
        return pos["kind"]
    try:
        return str(pos["symbol"]["symbol"]["type"]["code"]).lower()
    except (KeyError, TypeError):
        return None


def _currency(pos: dict) -> Optional[str]:
    for path in (("currency", "code"), ("symbol", "symbol", "currency", "code")):
        cur = pos
        try:
            for p in path:
                cur = cur[p]
            return str(cur).upper()
        except (KeyError, TypeError):
            continue
    return None


def from_snaptrade(positions=None, balances=None, holdings_response=None,
                   base_currency: str = "USD") -> AccountSnapshot:
    warnings: list[str] = []
    hr = _load(holdings_response)
    pos_list = _load(positions)
    bal_list = _load(balances)
    account = {}

    if isinstance(pos_list, dict) and isinstance(pos_list.get("results"), list):
        pos_list = pos_list["results"]                   # positions/all response
    if isinstance(pos_list, dict):                       # combined file or holdings response
        if not {"positions", "balances", "account", "option_positions"} & set(pos_list):
            raise ValueError("positions: unrecognised format. Send the SnapTrade positions/all "
                             "response ({\"results\": [...]}), the positions list, or "
                             "{\"positions\": [...], \"balances\": [...]}.")
        hr, pos_list = pos_list, None
    if hr is not None:
        account = hr.get("account") or {}
        pos_list = pos_list if pos_list is not None else hr.get("positions")
        bal_list = bal_list if bal_list is not None else hr.get("balances")
        if hr.get("option_positions"):
            warnings.append(f"{len(hr['option_positions'])} option position(s) ignored; "
                            "the model handles stocks and funds only.")
    pos_list = pos_list or []
    bal_list = bal_list or []

    if not isinstance(pos_list, list) or not all(isinstance(p, dict) for p in pos_list):
        raise ValueError("positions: expected a list of SnapTrade positions.")
    pos_list = [_from_instrument(p) if _is_instrument_item(p) else p for p in pos_list]
    securities = [p for p in pos_list if _type_code(p) not in CASH_KINDS]
    if securities and not any(_ticker(p) for p in securities):
        # Without this the account would silently look like cash only.
        raise ValueError("positions: no position has a ticker. Send SnapTrade's positions/all "
                         "response or the positions list, as returned.")

    holdings, prices, basis = {}, {}, {}
    cash = 0.0
    for p in pos_list:
        code = _type_code(p)
        if code in CASH_KINDS:
            continue
        t = _ticker(p)
        units = p.get("units")
        if units is None:
            units = p.get("fractional_units")
        if not t or units is None:
            warnings.append(f"Skipped a position without ticker or units: {str(p)[:80]}")
            continue
        units = float(units)
        price = p.get("price")
        cur = _currency(p)
        if cur and cur != base_currency:
            warnings.append(f"{t}: priced in {cur}, not {base_currency}; ignored (no FX conversion yet).")
            continue
        if code in SKIP_TYPES or code in SKIP_KINDS:
            warnings.append(f"{t}: security type '{code}' is not handled by the model; ignored.")
            continue
        if p.get("cash_equivalent"):
            # money-market funds and similar: count as cash
            if price is not None:
                cash += units * float(price)
            warnings.append(f"{t}: cash-equivalent position counted as cash.")
            continue
        if units == 0:
            continue
        if units < 0:
            warnings.append(f"{t}: short position ({units} units) ignored; the model is long-only.")
            continue
        holdings[t] = holdings.get(t, 0.0) + units
        if price is not None:
            prices[t] = float(price)
        if p.get("average_purchase_price") is not None:
            basis[t] = float(p["average_purchase_price"])

    for b in bal_list:
        code = str(((b.get("currency") or {}).get("code") or base_currency)).upper()
        if code != base_currency:
            warnings.append(f"Cash balance in {code} ignored (no FX conversion yet).")
            continue
        if b.get("cash") is not None:
            cash += float(b["cash"])
    if cash < 0:
        warnings.append(f"Negative cash balance ({cash:.2f}): margin debt; treated as 0 for planning.")
        cash = 0.0

    return AccountSnapshot(holdings=holdings, cash=round(cash, 2), current_prices=prices,
                           cost_basis=basis, currency=base_currency,
                           account_name=account.get("name"),
                           institution=account.get("institution_name"), warnings=warnings)
