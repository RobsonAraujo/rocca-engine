"""SnapTrade inputs: the current positions/all format and the older ones give the same account,
and a format the adapter does not recognise is an error, never a silent all-cash account."""
import json

from engine import portfolio_model as pm
from engine import snaptrade_adapter as st
from engine.rocca_api import recommend_for_client

BAL = json.load(open("samples/snaptrade_balances.json"))
LEGACY = st.from_snaptrade("samples/snaptrade_positions.json", BAL)

# The sample account, as GET /accounts/{id}/positions/all returns it (decimal strings).
POSITIONS_ALL = {
    "results": [
        {"instrument": {"kind": "stock", "symbol": "NVDA", "currency": "USD"},
         "units": "10", "price": "201.15", "currency": "USD"},
        {"instrument": {"kind": "stock", "symbol": "TSLA", "currency": "USD"}, "units": "25", "price": "50.59"},
        {"instrument": {"kind": "stock", "symbol": "AAPL"}, "units": "20.5", "price": "92.01",
         "currency": {"code": "USD"}},
        {"instrument": {"kind": "mutualfund", "symbol": "SPAXX", "currency": "USD"},
         "units": "300", "price": "1", "cash_equivalent": True},
        {"instrument": {"kind": "crypto", "symbol": "BTC", "currency": "USD"}, "units": "0.01", "price": "95000"},
        # cash is reported again by the balances: skipped, no warning
        {"instrument": {"kind": "cash", "symbol": None, "currency": "USD"}, "units": "1500", "price": "1"},
        {"instrument": {"kind": "option", "symbol": "AAPL 260116C00100000"}, "units": "1", "price": "3.2"},
        {"instrument": {"kind": "etf", "symbol": "VXUS", "currency": "CAD"}, "units": "3", "price": "70"},
    ],
    "data_freshness": {"as_of": "2026-12-08T21:00:00Z"},
}

# 1. same holdings, cash and prices as the legacy sample
for form in (POSITIONS_ALL, POSITIONS_ALL["results"]):
    snap = st.from_snaptrade(form, BAL)
    assert snap.holdings == LEGACY.holdings, snap.holdings
    assert snap.cash == LEGACY.cash, (snap.cash, LEGACY.cash)
    assert snap.current_prices == LEGACY.current_prices
w = " | ".join(st.from_snaptrade(POSITIONS_ALL, BAL).warnings)
assert "crypto" in w and "option" in w and "CAD" in w and "cash-equivalent" in w, w
assert "Skipped a position" not in w, "cash items are skipped without a warning"

# 2. the web app's normalised kinds (stock, etf, fund, crypto, option, bond, other) work too
web = [{"instrument": {"kind": "etf", "symbol": "VOO", "currency": "USD"}, "units": "2.5", "price": "600"},
       {"instrument": {"kind": "bond", "symbol": "912828XX1", "currency": "USD"}, "units": "1", "price": "990"},
       {"instrument": {"kind": "other", "symbol": "BRK.B", "currency": "USD"}, "units": "1", "price": "480"}]
snap = st.from_snaptrade(web, BAL)
assert snap.holdings == {"VOO": 2.5, "BRK.B": 1.0}, snap.holdings
assert any("'bond'" in x for x in snap.warnings)

# 3. accounts concatenated: units of the same ticker add up
both = st.from_snaptrade(POSITIONS_ALL["results"] + POSITIONS_ALL["results"], BAL + BAL)
assert both.holdings["NVDA"] == 2 * LEGACY.holdings["NVDA"] and both.cash == 2 * LEGACY.cash

# 4. unrecognised formats fail loudly
for bad in ({"foo": 1}, [{"foo": 1}], [{"instrument": {"kind": "stock"}, "units": "1"}], ["AAPL"]):
    try:
        st.from_snaptrade(bad, BAL)
        raise AssertionError(f"should fail: {bad}")
    except ValueError as e:
        assert "positions" in str(e), e

# 5. an account with only cash positions is fine
assert st.from_snaptrade({"results": [POSITIONS_ALL["results"][5]]}, BAL).holdings == {}

# 6. end to end: the same recommendation from either format
TK = ["AAPL", "TSLA", "NVDA", "VOO", "BND", "VTI", "VXUS", "GLD"]
prices = pm._synthetic_prices(TK)
prefs = json.load(open("samples/preferences.json"))
a = recommend_for_client("samples/snaptrade_positions.json", BAL, prefs, prices)
b = recommend_for_client(POSITIONS_ALL, BAL, prefs, prices)
assert a["trades"] == b["trades"] and a["portfolio_value_usd"] == b["portfolio_value_usd"]

# 7. coverage: tickers without prices are listed, not silently dropped
c = recommend_for_client(POSITIONS_ALL["results"] + [
    {"instrument": {"kind": "stock", "symbol": "AMZN", "currency": "USD"}, "units": "3", "price": "180"}],
    BAL, prefs, prices)
assert c["coverage"]["unpriced"] == ["AMZN"] and c["coverage"]["fetching"] == [], c["coverage"]
assert b["coverage"] == {"unpriced": [], "frozen": [], "fetching": []}, b["coverage"]

print("ALL SNAPTRADE-FORMAT CHECKS PASSED")
