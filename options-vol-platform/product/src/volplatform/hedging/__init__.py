"""P9 hedging: simulation, losses, benchmark strategies and the deep hedger (needs torch)."""

from volplatform.hedging.core import (
    HedgeSetup,
    Paths,
    bs_delta_hedge,
    bs_delta_hedge_local_vol,
    cvar,
    hedge_loss,
    no_hedge,
    simulate,
    summary,
)

__all__ = [
    "HedgeSetup", "Paths", "bs_delta_hedge", "bs_delta_hedge_local_vol", "cvar", "hedge_loss",
    "no_hedge", "simulate", "summary",
]  # fmt: skip
