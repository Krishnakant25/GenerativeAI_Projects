"""Routing: pick the ordered list of provider attempts for a model class.

The ``RoutingStrategy`` interface is the seam the companion ``../llm-router`` project
plugs into later (a ``classifier_router`` implementation). Phase 1 ships ``StaticChain``,
which just returns the fallback chain declared in config. Keeping this an interface from
day one is a deliberate design decision (ARCHITECTURE.md §7).
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

from gateway.config import GatewayConfig


@dataclass(frozen=True)
class Attempt:
    """One provider+model to try, in order."""

    provider: str
    model: str


class RoutingStrategy(abc.ABC):
    @abc.abstractmethod
    def plan(self, model_class: str, config: GatewayConfig) -> list[Attempt]:
        """Return the ordered attempts for a model class. First is primary; the rest
        are fallbacks tried on failure."""


class StaticChain(RoutingStrategy):
    """Return the chain exactly as declared in config — no reordering."""

    def plan(self, model_class: str, config: GatewayConfig) -> list[Attempt]:
        model = config.models.get(model_class)
        if model is None:
            return []
        return [Attempt(step.provider, step.model) for step in model.chain]
