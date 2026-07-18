"""Load and validate gateway configuration (YAML + environment).

Config is loaded once at startup. Provider secrets come from the environment; routing
and key policy come from the YAML file so config changes are git-tracked deploys.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ChainStep(BaseModel):
    provider: str
    model: str


class ModelClass(BaseModel):
    chain: list[ChainStep]


class BudgetSettings(BaseModel):
    """Per-key spend caps. ``None`` means unlimited for that dimension."""

    requests_per_day: int | None = None
    tokens_per_day: int | None = None
    usd_per_month: float | None = None


class RateLimitSettings(BaseModel):
    """Token-bucket rate limit. ``rate_per_sec`` refill, ``burst`` bucket capacity."""

    rate_per_sec: float
    burst: int


class PIISettings(BaseModel):
    enabled: bool = True
    mode: str = "redact"  # "redact" (reversible mask) | "block" (reject request)


class KeyPolicy(BaseModel):
    name: str
    key_hash: str
    models: list[str]
    cache: bool = True  # per-key semantic-cache opt-out
    priority: Literal["interactive", "standard", "batch"] = "standard"
    budget: BudgetSettings = Field(default_factory=BudgetSettings)
    rate_limit: RateLimitSettings | None = None
    pii: PIISettings = Field(default_factory=PIISettings)


class ProviderPrice(BaseModel):
    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0


class BreakerSettings(BaseModel):
    fail_threshold: int = 5
    window_s: float = 30.0
    cooldown_s: float = 15.0


class ProviderSettings(BaseModel):
    """Per-provider reliability knobs (timeout budget + circuit breaker)."""

    timeout_s: float = 30.0
    breaker: BreakerSettings = Field(default_factory=BreakerSettings)


class RetrySettings(BaseModel):
    max_attempts: int = 2
    base_delay_s: float = 0.1
    max_delay_s: float = 1.0


class SLOSettings(BaseModel):
    """Published SLO targets (ARCHITECTURE.md §1). The status page grades against these."""

    availability_target: float = 0.995
    latency_p95_ms: float = 3500.0
    window_days: int = 30


class AdmissionSettings(BaseModel):
    """Priority admission control (step ②). ``max_concurrent`` is the number of provider
    dispatch slots; ``None`` disables admission entirely. Queue limits are per priority
    class — batch defaults to 0 so it sheds immediately when the gateway is saturated."""

    max_concurrent: int | None = None
    queue_limit_interactive: int = 32
    queue_limit_standard: int = 16
    queue_limit_batch: int = 0
    retry_after_s: float = 1.0

    def queue_limits(self) -> dict[str, int]:
        return {
            "interactive": self.queue_limit_interactive,
            "standard": self.queue_limit_standard,
            "batch": self.queue_limit_batch,
        }


class SpendWatchSettings(BaseModel):
    """Spend-anomaly detection (control plane). A key alerts when today's spend exceeds
    ``multiplier`` × its trailing ``baseline_days`` daily average — and never below the
    ``min_usd`` floor. A key with no history alerts on any spend above the floor (a key
    that historically spends nothing suddenly spending *is* the anomaly)."""

    enabled: bool = True
    multiplier: float = 3.0
    min_usd: float = 0.05
    baseline_days: int = 7
    interval_s: float = 3600.0


class CacheSettings(BaseModel):
    enabled: bool = True
    embedder: str = "sentence-transformers"  # or "hashing" (offline/tests)
    model_name: str = "all-MiniLM-L6-v2"
    similarity_threshold: float = 0.90  # chosen operating point, see docs/cache-eval.md
    ttl_s: float = 86_400.0
    max_entries: int = 10_000


class GatewayConfig(BaseModel):
    models: dict[str, ModelClass]
    keys: list[KeyPolicy] = Field(default_factory=list)
    pricing: dict[str, ProviderPrice] = Field(default_factory=dict)
    providers: dict[str, ProviderSettings] = Field(default_factory=dict)
    retry: RetrySettings = Field(default_factory=RetrySettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    slo: SLOSettings = Field(default_factory=SLOSettings)
    admission: AdmissionSettings = Field(default_factory=AdmissionSettings)
    spendwatch: SpendWatchSettings = Field(default_factory=SpendWatchSettings)

    def provider_settings(self, provider: str) -> ProviderSettings:
        return self.providers.get(provider, ProviderSettings())

    def resolve_key(self, presented: str) -> KeyPolicy | None:
        """Match a presented plaintext key against configured hashes (constant work)."""
        digest = _hash_key(presented)
        for policy in self.keys:
            if policy.key_hash == digest:
                return policy
        return None

    def price_for(self, provider: str) -> ProviderPrice:
        return self.pricing.get(provider, ProviderPrice())


def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def load_config(path: str | os.PathLike | None = None) -> GatewayConfig:
    """Parse the YAML config. Accepts either plaintext ``key`` or precomputed
    ``key_hash`` per entry; plaintext is hashed on load so it never persists in memory."""
    cfg_path = Path(path or os.getenv("GATEWAY_CONFIG_PATH", "config/gateway.yaml"))
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    keys = []
    for entry in raw.get("keys", []):
        key_hash = entry.get("key_hash")
        if not key_hash and entry.get("key"):
            key_hash = _hash_key(entry["key"])
        keys.append(
            KeyPolicy(
                name=entry["name"],
                key_hash=key_hash,
                models=entry["models"],
                cache=entry.get("cache", True),
                priority=entry.get("priority", "standard"),
                budget=BudgetSettings(**entry.get("budget", {})),
                rate_limit=(
                    RateLimitSettings(**entry["rate_limit"])
                    if entry.get("rate_limit")
                    else None
                ),
                pii=PIISettings(**entry.get("pii", {})),
            )
        )

    return GatewayConfig(
        models={name: ModelClass(**spec) for name, spec in raw.get("models", {}).items()},
        keys=keys,
        pricing={p: ProviderPrice(**v) for p, v in raw.get("pricing", {}).items()},
        providers={p: ProviderSettings(**v) for p, v in raw.get("providers", {}).items()},
        retry=RetrySettings(**raw.get("retry", {})),
        cache=CacheSettings(**raw.get("cache", {})),
        slo=SLOSettings(**raw.get("slo", {})),
        admission=AdmissionSettings(**raw.get("admission", {})),
        spendwatch=SpendWatchSettings(**raw.get("spendwatch", {})),
    )


@lru_cache
def get_config() -> GatewayConfig:
    return load_config()
