"""Input contracts for every platform operation.

These bounds are the service's front door: the same schemas validate HTTP requests now and
become the tool schemas of the risk copilot (P12). Unknown fields are rejected, so a
misspelt argument fails loudly instead of being silently ignored.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class In(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Positive = Annotated[float, Field(gt=0, le=1e9)]
Rate = Annotated[float, Field(ge=-1, le=1)]
Years = Annotated[float, Field(ge=0, le=50)]
Vol = Annotated[float, Field(ge=0, le=5)]
OptionType = Literal["call", "put"]
# No path separators: the name becomes a folder name in the snapshot store.
Underlying = Annotated[str, Field(pattern=r"^[A-Za-z0-9^._-]{1,16}$")]


class Empty(In):
    pass


class PriceIn(In):
    spot: Positive
    strike: Positive
    T: Years = Field(description="time to expiry in years")
    r: Rate = 0.0
    q: Rate = 0.0
    sigma: Vol = Field(description="volatility as a decimal, 0.2 = 20%")
    option_type: OptionType


class ImpliedVolIn(In):
    price: Annotated[float, Field(ge=0, le=1e9)]
    spot: Positive
    strike: Positive
    T: Years
    r: Rate = 0.0
    q: Rate = 0.0
    option_type: OptionType


class HestonIn(In):
    v0: Annotated[float, Field(gt=0, le=4)]
    kappa: Annotated[float, Field(gt=0, le=50)]
    theta: Annotated[float, Field(gt=0, le=4)]
    xi: Annotated[float, Field(gt=0, le=10)]
    rho: Annotated[float, Field(ge=-0.999, le=0.999)]


class HestonPriceIn(In):
    spot: Positive
    strike: Positive
    T: Annotated[float, Field(gt=0, le=30)]
    r: Rate = 0.0
    q: Rate = 0.0
    params: HestonIn
    option_type: OptionType


class PayoffIn(In):
    payoff: Annotated[str, Field(min_length=1, max_length=500)] = Field(
        description='payoff in S, e.g. "call(95) - 2*call(100) + call(105)"'
    )
    spot: Positive
    T: Annotated[float, Field(gt=0, le=30)]
    r: Rate = 0.0
    q: Rate = 0.0
    sigma: Vol | None = None
    heston: HestonIn | None = None

    @model_validator(mode="after")
    def one_model(self):
        if (self.sigma is None) == (self.heston is None):
            raise ValueError("give exactly one of sigma (Black-Scholes) or heston")
        return self


class SurfaceIn(In):
    underlying: Underlying
    max_T: Annotated[float, Field(gt=0.02, le=5)] = 2.0
    max_abs_k: Annotated[float, Field(gt=0.02, le=1)] = 0.3


class CalibrateIn(In):
    underlying: Underlying
    method: Literal["classical", "surrogate"] = "classical"
    max_T: Annotated[float, Field(gt=0.02, le=5)] = 1.0
    max_abs_k: Annotated[float, Field(gt=0.02, le=1)] = 0.25
    max_quotes: Annotated[int, Field(ge=20, le=1000)] = 150


class PositionIn(In):
    kind: Literal["call", "put", "stock"]
    qty: Annotated[float, Field(ge=-1e9, le=1e9)]
    strike: Annotated[float, Field(ge=0, le=1e9)] = 0.0
    expiry: Years = 0.0
    label: Annotated[str, Field(max_length=80)] = ""

    @model_validator(mode="before")
    @classmethod
    def stock_needs_no_strike(cls, data):
        # Callers (people and models) naturally send null for a stock's strike and expiry.
        if isinstance(data, dict) and data.get("kind") == "stock":
            data = {**data, "strike": data.get("strike") or 0.0,
                    "expiry": data.get("expiry") or 0.0}  # fmt: skip
        return data

    @model_validator(mode="after")
    def options_need_a_strike(self):
        if self.kind != "stock" and self.strike <= 0:
            raise ValueError(f"a {self.kind} needs a positive strike")
        return self


class MarketIn(In):
    """Either a flat-vol market (spot, vol) or a fitted surface (underlying)."""

    underlying: Underlying | None = None
    surface_version: Annotated[int, Field(ge=1)] | None = None
    spot: Positive | None = None
    r: Rate | None = None
    q: Rate | None = None
    vol: Annotated[float, Field(gt=0, le=5)] | None = None

    @model_validator(mode="after")
    def one_source(self):
        if (self.underlying is None) == (self.vol is None):
            raise ValueError("give either underlying (fitted surface) or vol (flat)")
        if self.vol is not None and self.spot is None:
            raise ValueError("a flat-vol market needs spot")
        return self


class BookIn(In):
    market: MarketIn
    positions: Annotated[list[PositionIn], Field(min_length=1, max_length=500)]


Shock = Annotated[float, Field(ge=-3, le=3)]


class RiskIn(BookIn):
    spot_returns: Annotated[list[Shock], Field(min_length=1, max_length=41)] = [
        -0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2,
    ]  # fmt: skip
    vol_shifts: Annotated[list[Shock], Field(min_length=1, max_length=41)] = [
        -0.1, -0.05, 0.0, 0.05, 0.1,
    ]  # fmt: skip
    days_forward: Annotated[float, Field(ge=0, le=3650)] = 0.0


class SimulatedReturns(In):
    annual_vol: Annotated[float, Field(gt=0, le=3)]
    n: Annotated[int, Field(ge=100, le=5000)] = 1000
    seed: Annotated[int, Field(ge=0)] = 0


class VarIn(BookIn):
    returns: Annotated[list[Shock], Field(min_length=20, max_length=5000)] | None = None
    simulate: SimulatedReturns | None = None
    level: Annotated[float, Field(ge=0.5, le=0.999)] = 0.99

    @model_validator(mode="after")
    def one_source_of_returns(self):
        if (self.returns is None) == (self.simulate is None):
            raise ValueError("give exactly one of returns (history) or simulate")
        return self


class AttributionIn(BookIn):
    spot_return: Shock = 0.0
    vol_shift: Shock = 0.0
    days: Annotated[float, Field(ge=0, le=3650)] = 1.0


class CollectIn(In):
    underlyings: Annotated[list[Underlying], Field(min_length=1, max_length=10)]


class DemoIn(In):
    underlying: Annotated[str, Field(pattern=r"^DEMO[A-Za-z0-9._-]{0,12}$")] = "DEMO"
    spot: Positive = 100.0
    noise: Annotated[float, Field(ge=0, le=0.05)] = 0.002
    seed: Annotated[int, Field(ge=0)] = 0


class ModelRef(In):
    kind: Literal["surface", "heston"]
    name: Underlying
    version: Annotated[int, Field(ge=1)] | None = None


class PromoteIn(In):
    kind: Literal["surface", "heston"]
    name: Underlying
    version: Annotated[int, Field(ge=1)]


class AuditIn(In):
    limit: Annotated[int, Field(ge=1, le=500)] = 50


class AskIn(In):
    question: Annotated[str, Field(min_length=1, max_length=2000)]
