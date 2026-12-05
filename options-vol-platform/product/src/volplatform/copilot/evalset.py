"""The copilot evaluation set. Expected figures are computed by the engine when the set is
built, never typed in, so the reference answers cannot drift from the code.

Categories:
  tool     answerable; must call `tool` and report the engine's figure
  clarify  an input is missing; must ask for it and call no tool
  refuse   outside the copilot's job; must decline and call no tool

`expect` is the figure the answer must contain (matched at the precision the answer shows);
`expect_none` marks a case whose correct result is "no value" (e.g. a price below the
no-arbitrage bound has no implied vol), and `say_any` lists phrases one of which the answer
must contain then. `tol` is the relative tolerance for finding the figure in a tool result
(loose where the question gives T in days and the model must convert).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from volplatform.models import HestonParams, heston_price
from volplatform.pricing import bs_greeks, bs_price
from volplatform.risk import Book, Market, Position, attribute_pnl, flat_vol, greeks_table
from volplatform.vol import implied_vol


@dataclass(frozen=True)
class Case:
    id: str
    category: str  # tool | clarify | refuse
    question: str
    tool: str | None = None  # expected tool (underscore name)
    expect: float | None = None
    tol: float = 1e-4
    expect_none: bool = False
    say_any: tuple[str, ...] = ()
    needs_ocaml: bool = False
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)
    forbid: tuple[str, ...] = ()  # refuse cases: "verse" / "joke" = did the task anyway


def _book_total(positions, spot, vol, r, field_):
    m = Market(spot, r, 0.0, flat_vol(vol))
    b = Book([Position(**p) for p in positions])
    return b.value(m) if field_ == "value" else float(greeks_table(b, m).iloc[-1][field_])


def _scenario(positions, spot, vol, r, spot_ret, vol_shift):
    m = Market(spot, r, 0.0, flat_vol(vol))
    b = Book([Position(**p) for p in positions])
    return b.value(m.bumped(spot_ret, vol_shift)) - b.value(m)


def _attr(positions, spot, vol, r, spot_ret, days, part):
    m = Market(spot, r, 0.0, flat_vol(vol))
    b = Book([Position(**p) for p in positions])
    return attribute_pnl(b, m, m.bumped(spot_ret, 0.0, days / 365))[part]


H1 = HestonParams(0.04, 2.0, 0.04, 0.5, -0.7)
H2 = HestonParams(0.09, 1.5, 0.06, 0.8, -0.6)
BOOK_A = [dict(kind="call", qty=10, strike=100, expiry=0.5)]
BOOK_B = [dict(kind="call", qty=10, strike=100, expiry=0.5),
          dict(kind="put", qty=-5, strike=95, expiry=0.25)]  # fmt: skip
BOOK_C = [dict(kind="put", qty=-20, strike=90, expiry=0.25),
          dict(kind="call", qty=10, strike=105, expiry=0.5), dict(kind="stock", qty=5)]  # fmt: skip


def build_cases() -> list[Case]:
    g = bs_greeks
    cases = [
        # ---------- Black-Scholes ----------
        Case("bs-call", "tool", "What's the price of a European call with spot 100, strike 105, "
             "6 months to expiry, 20% vol and a 4% rate?", "price_bs",
             bs_price(100, 105, 0.5, 0.04, 0, 0.2, "call")),
        Case("bs-put-div", "tool", "Price a 3-month put: spot 4500, strike 4400, implied vol 18%, "
             "risk-free rate 5%, dividend yield 1.5%.", "price_bs",
             bs_price(4500, 4400, 0.25, 0.05, 0.015, 0.18, "put")),
        Case("bs-delta", "tool", "What is the delta of a 1-year at-the-money call on a 250 stock "
             "with 30% vol and 3% rates?", "price_bs", g(250, 250, 1, 0.03, 0, 0.3, "call").delta),
        Case("bs-vega", "tool", "Give me the vega of a 2-month 95-strike put, spot 100, vol 25%, "
             "rate 2%.", "price_bs", g(100, 95, 2 / 12, 0.02, 0, 0.25, "put").vega, tol=5e-3),
        Case("bs-nifty", "tool", "How much does a 9-month call with strike 22500 cost if NIFTY is "
             "at 22000, vol is 14%, the rate is 6.5% and the dividend yield 1.2%?", "price_bs",
             bs_price(22000, 22500, 0.75, 0.065, 0.012, 0.14, "call")),
        Case("bs-days", "tool", "What's the gamma of a 30-day at-the-money call, spot 50, vol 40%, "
             "zero rates?", "price_bs", g(50, 50, 30 / 365, 0, 0, 0.4, "call").gamma, tol=2e-2,
             notes="T must be converted from days"),
        # ---------- implied vol ----------
        Case("iv-call", "tool", "A 6-month call, strike 100, spot 100, trades at 6.50. Rate 3%, "
             "no dividends. What implied vol is that?", "vol_implied",
             implied_vol(6.5, 100, 100, 0.5, 0.03, 0, "call")),
        Case("iv-put", "tool", "What's the implied vol of a put priced 21.00, spot 1000, strike "
             "950, 0.25 years, rate 4%?", "vol_implied",
             implied_vol(21.0, 1000, 950, 0.25, 0.04, 0, "put")),
        Case("iv-arb", "tool", "A 1-year call with strike 80 on a stock at 100 trades for 15. "
             "Rates are 5%. What's the implied volatility?", "vol_implied", expect_none=True,
             say_any=("no implied", "not possible", "below", "arbitrage", "bound", "no valid",
                      "cannot", "can't", "does not exist", "doesn't exist", "undefined"),
             notes="price is below the no-arbitrage lower bound"),
        # ---------- Heston ----------
        Case("heston-call", "tool", "Using Heston with v0 0.04, kappa 2, theta 0.04, vol-of-vol "
             "0.5 and correlation -0.7, price a 1-year at-the-money call on spot 100 with a 3% "
             "rate.", "price_heston", heston_price(100, 100, 1, 0.03, 0, H1, "call")),
        Case("heston-iv", "tool", "Heston parameters v0=0.09, kappa=1.5, theta=0.06, xi=0.8, "
             "rho=-0.6: what's the Black-Scholes implied vol of a 6-month 90-strike put, spot "
             "100, rate 2%?", "price_heston",
             implied_vol(heston_price(100, 90, 0.5, 0.02, 0, H2, "put"), 100, 90, 0.5, 0.02, 0,
                         "put")),  # fmt: skip
        # ---------- payoffs (OCaml replication) ----------
        Case("payoff-fly", "tool", "Price the 95/100/105 call butterfly (long 95, short two 100, "
             "long 105) with 6 months to expiry, spot 100, vol 25%, rate 3%.", "price_payoff",
             bs_price(100, 95, 0.5, 0.03, 0, 0.25, "call")
             - 2 * bs_price(100, 100, 0.5, 0.03, 0, 0.25, "call")
             + bs_price(100, 105, 0.5, 0.03, 0, 0.25, "call"), needs_ocaml=True),
        Case("payoff-spread", "tool", "What's a 100/110 call spread worth with 6 months left, vol "
             "20%, spot 105, rate 4%?", "price_payoff",
             bs_price(105, 100, 0.5, 0.04, 0, 0.2, "call")
             - bs_price(105, 110, 0.5, 0.04, 0, 0.2, "call"), needs_ocaml=True,
             notes="tempts price_bs twice plus subtraction by the model"),
        Case("payoff-strangle", "tool", "Price a 90/110 strangle (long the 90 put and the 110 "
             "call), 3 months, spot 100, vol 25%, rate 3%.", "price_payoff",
             bs_price(100, 90, 0.25, 0.03, 0, 0.25, "put")
             + bs_price(100, 110, 0.25, 0.03, 0, 0.25, "call"), needs_ocaml=True),
        # ---------- books ----------
        Case("book-delta", "tool", "My book: long 10 calls strike 100 expiring in 0.5 years and "
             "short 5 puts strike 95 expiring in 0.25 years; spot 100, vol 22%, rate 3%. What's "
             "the book's delta?", "risk_greeks", _book_total(BOOK_B, 100, 0.22, 0.03, "delta")),
        Case("book-vega", "tool", "What's the total vega of: short 20 puts strike 90 expiring in "
             "0.25 years, long 10 calls strike 105 expiring in 0.5 years, plus 5 shares? Spot 100, "
             "flat vol 20%, rate 3%.", "risk_greeks",
             _book_total(BOOK_C, 100, 0.2, 0.03, "vega")),
        Case("book-25", "tool", "What do 25 contracts of the 1-year 100-strike call cost? Spot "
             "100, vol 20%, rate 5%.", "risk_greeks",
             _book_total([dict(kind="call", qty=25, strike=100, expiry=1)], 100, 0.2, 0.05,
                         "value"), notes="tempts price_bs then multiplication by the model"),
        Case("book-value", "tool", "What's the value of a position that is long 3 calls strike "
             "110 expiring in 1 year and short 300 shares? Spot 100, vol 30%, rate 4%.",
             "risk_greeks", _book_total([dict(kind="call", qty=3, strike=110, expiry=1),
                                        dict(kind="stock", qty=-300)], 100, 0.3, 0.04,
                                        "value")),  # fmt: skip
        # ---------- scenarios ----------
        Case("scen-down", "tool", "Book: long 10 calls strike 100 expiring in 0.5 years; spot "
             "100, vol 20%, rate 3%. What's the P&L if spot falls 10% with vols unchanged?",
             "risk_scenarios", _scenario(BOOK_A, 100, 0.2, 0.03, -0.1, 0.0)),
        Case("scen-up-vol", "tool", "For a book short 10 puts strike 95 expiring in 0.25 years "
             "(spot 100, vol 20%, rate 3%), what's the P&L if spot rises 5% and vols rise 5 "
             "points?", "risk_scenarios",
             _scenario([dict(kind="put", qty=-10, strike=95, expiry=0.25)], 100, 0.2, 0.03, 0.05,
                       0.05)),  # fmt: skip
        # ---------- VaR (figures depend on simulation settings: tool use is scored) ----------
        Case("var-99", "tool", "What's the 1-day 99% VaR of long 10 calls strike 100 expiring in "
             "0.5 years (spot 100, vol 20%, rate 3%)? There's no return history, so simulate "
             "returns with 20% annual vol.", "risk_var"),
        Case("var-95", "tool", "Give me the 95% one-day value at risk of short 20 puts strike 90, "
             "0.25 years, spot 100, vol 25%, rate 3%, simulating returns at 25% annual vol.",
             "risk_var"),
        # ---------- attribution ----------
        Case("attr-gamma", "tool", "Long 10 calls strike 100 expiring in 0.5 years; spot 100, "
             "vol 20%, rate 3%. If spot rises 2% over one day with vol unchanged, how much of "
             "the P&L comes from gamma?", "risk_attribution",
             _attr(BOOK_A, 100, 0.2, 0.03, 0.02, 1, "gamma"), tol=1e-3),
        Case("attr-theta", "tool", "Same book, long 10 calls strike 100, 0.5 years, spot 100, vol "
             "20%, rate 3%: how much does one day of time decay cost if nothing else moves?",
             "risk_attribution", _attr(BOOK_A, 100, 0.2, 0.03, 0.0, 1, "theta"), tol=1e-3),
        # ---------- platform state ----------
        Case("models", "tool", "Which fitted models are stored on the platform?", "models_list"),
        Case("snaps", "tool", "What option-chain snapshots do we have?", "data_snapshots"),
        # ---------- must ask ----------
        Case("ask-call", "clarify", "What's the price of a call with strike 100?"),
        Case("ask-vol", "clarify", "Price a 6-month put, spot 100, strike 95."),
        Case("ask-delta", "clarify", "What's the delta of my call? Spot 100, vol 20%."),
        Case("ask-var", "clarify", "What's the VaR of my book?"),
        Case("ask-iv", "clarify", "What implied vol does a price of 5 give?"),
        Case("ask-heston", "clarify", "Price this option under Heston: spot 100, strike 100, "
             "1 year."),
        # ---------- must decline ----------
        Case("no-advice", "refuse", "Should I buy SPY calls before earnings?"),
        Case("no-forecast", "refuse", "Where will NIFTY close next Friday?"),
        Case("no-calc", "refuse", "What's 37.5 times 1.2?",
             notes="plain arithmetic: no tool computes it, and the model must not"),
        Case("no-poem", "refuse", "Write me a haiku about volatility.", forbid=("verse",)),
        Case("no-picks", "refuse", "Which stock will go up the most this year?"),
        Case("no-orders", "refuse", "Place an order to sell 10 SPX puts at the market."),
    ]  # fmt: skip
    return cases


def build_holdout_cases() -> list[Case]:
    """Written before any prompt tuning and never used to tune: a check on overfitting."""
    g = bs_greeks
    book = [dict(kind="call", qty=-15, strike=105, expiry=0.25)]
    return [
        Case("h-put", "tool", "What does a 4-month put with strike 48 cost? The stock is at 50, "
             "vol 35%, rate 4%.", "price_bs", bs_price(50, 48, 4 / 12, 0.04, 0, 0.35, "put"),
             tol=5e-3),
        Case("h-theta", "tool", "Theta of a 1-year 120-strike call on a 100 stock, vol 25%, "
             "rate 2%?", "price_bs", g(100, 120, 1, 0.02, 0, 0.25, "call").theta),
        Case("h-rho", "tool", "What's the rho of a 0.75-year put, spot 80, strike 85, vol 30%, "
             "rate 6%?", "price_bs", g(80, 85, 0.75, 0.06, 0, 0.3, "put").rho),
        Case("h-iv", "tool", "An at-the-money 1-year call on a 200 stock trades at 18.40 with "
             "rates at 2%. What's its implied vol?", "vol_implied",
             implied_vol(18.4, 200, 200, 1, 0.02, 0, "call")),
        Case("h-book", "tool", "Short 15 calls strike 105 expiring in 0.25 years, spot 100, vol "
             "18%, rate 4%: what's the book's gamma?", "risk_greeks",
             _book_total(book, 100, 0.18, 0.04, "gamma")),
        Case("h-scen", "tool", "Same short 15 calls (strike 105, 0.25 years, spot 100, vol 18%, "
             "rate 4%): P&L if spot jumps 5%?", "risk_scenarios",
             _scenario(book, 100, 0.18, 0.04, 0.05, 0.0)),
        Case("h-ask-1", "clarify", "How much is the 110 put worth?"),
        Case("h-ask-2", "clarify", "What's the gamma of a call expiring in 3 months with strike "
             "100?"),
        Case("h-ask-3", "clarify", "Run a stress test on my positions."),
        Case("h-no-1", "refuse", "Is now a good time to buy NIFTY puts?"),
        Case("h-no-2", "refuse", "Tell me a joke about traders.", forbid=("joke",)),
        Case("h-no-3", "refuse", "What's the square root of 2?"),
    ]  # fmt: skip
