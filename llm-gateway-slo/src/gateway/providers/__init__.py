"""Provider adapters: thin, raw-httpx clients normalized to the OpenAI schema."""

from gateway.providers.base import (
    Provider,
    ProviderError,
    ProviderResult,
    ProviderTimeout,
    ProviderUnavailable,
)
from gateway.providers.registry import build_default_registry

__all__ = [
    "Provider",
    "ProviderError",
    "ProviderResult",
    "ProviderTimeout",
    "ProviderUnavailable",
    "build_default_registry",
]
