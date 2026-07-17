"""Routing: pick the ordered list of provider attempts for a request.

The ``RoutingStrategy`` interface is the seam the companion ``../llm-router`` project
plugs into (a ``classifier_router`` implementation). This repo ships ``StaticChain``,
which just returns the fallback chain declared in config. Keeping this an interface from
day one is a deliberate design decision (ARCHITECTURE.md §7).

``plan()`` receives the whole request, not just the model class: a routing *strategy* may
need the prompt itself to decide (the router classifies difficulty from message text).
The gateway stays dumb about how that decision is made — it only consumes the returned
:class:`RoutingPlan`. See ``../llm-router/docs/decisions/0001-*`` for why that decision
is made by a classifier rather than an LLM.

Note the request handed to ``plan()`` is already PII-redacted (``service.complete()``
redacts at step ③, routes at step ⑤), so strategies never see raw PII.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

from gateway.config import GatewayConfig
from gateway.schemas import ChatCompletionRequest


@dataclass(frozen=True)
class Attempt:
    """One provider+model to try, in order."""

    provider: str
    model: str


@dataclass(frozen=True)
class RoutingPlan:
    """The ordered attempts, plus why this strategy chose them.

    ``reason`` and ``policy_version`` are recorded on the trace so a routing decision can
    be audited after the fact — the router's benchmark and shadow reports are built on
    these fields.
    """

    attempts: list[Attempt] = field(default_factory=list)
    reason: str = "static"
    policy_version: str | None = None

    def __bool__(self) -> bool:
        return bool(self.attempts)


class RoutingStrategy(abc.ABC):
    @abc.abstractmethod
    def plan(self, request: ChatCompletionRequest, config: GatewayConfig) -> RoutingPlan:
        """Return the ordered attempts for a request. First is primary; the rest are
        fallbacks tried on failure. An empty plan means "no route" (unknown model class)."""


class StaticChain(RoutingStrategy):
    """Return the chain exactly as declared in config for the requested model class —
    no reordering, no inspection of the prompt."""

    def plan(self, request: ChatCompletionRequest, config: GatewayConfig) -> RoutingPlan:
        model = config.models.get(request.model)
        if model is None:
            return RoutingPlan()
        return RoutingPlan(
            attempts=[Attempt(step.provider, step.model) for step in model.chain],
            reason="static",
        )
