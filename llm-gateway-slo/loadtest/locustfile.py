"""Locust load test for the gateway (PLAN.md Phase 6 → docs/loadtest.md).

The point of this file is *not* a single headline RPS number. The gateway sits in front of
backends whose latencies differ by three orders of magnitude, so a blended p95 would be
meaningless — it would mostly report which mix of traffic happened to run. Each task therefore
reports under its own Locust name, and the writeup keeps them as separate numbers:

  cache-hit       served from the semantic cache; no provider call. Measures *gateway overhead* —
                  auth, budget, rate limit, PII, cache lookup, trace enqueue.
  provider-miss   a unique prompt every time, so it must traverse the fallback chain. Measures
                  gateway overhead + whichever provider actually answered. Read this alongside
                  /metrics `gateway_provider_served_total` to know which one that was; a run that
                  fell through to local Ollama is a *local-fallback* number, not a hosted one,
                  and must be labeled as such.

Run against a gateway that is already up:

    pip install -e ".[load]"
    locust -f loadtest/locustfile.py --host http://127.0.0.1:8000

Headless, matching the published run:

    locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 \
           --headless -u 20 -r 5 -t 2m --csv docs/loadtest-run

Set GATEWAY_LOAD_KEY to the API key to send. The default matches the `loadtest` key in
config/gateway.yaml, which carries limits high enough not to throttle the run itself — pointing
this at a normally-provisioned key measures that key's rate limit, not the gateway.
"""

from __future__ import annotations

import os
import random

from locust import HttpUser, between, events, task

API_KEY = os.environ.get("GATEWAY_LOAD_KEY", "loadtest-key-local")
# Separate key with `cache: false`. Isolating the provider path by key is the only reliable way
# to do it: making prompts textually unique does not defeat a *semantic* cache (see below), and
# a pool of genuinely distinct prompts large enough for a full run is impractical to curate.
NOCACHE_KEY = os.environ.get("GATEWAY_LOAD_NOCACHE_KEY", "loadtest-nocache-key-local")
MODEL = os.environ.get("GATEWAY_LOAD_MODEL", "chat-default")

# Every user sends this same prompt, so after the first response it is a cache hit for all of
# them. Kept free of PII so the redaction path is exercised but never rewrites the cache key.
CACHED_PROMPT = "Summarize what an LLM gateway does in one sentence."

# Prompts for the miss path must be *semantically* distinct, not merely textually unique.
# The first version of this file used "give me fact number {uuid}" and 93% of those requests
# were served from the semantic cache: a UUID barely moves a MiniLM embedding, so every one
# scored above the 0.90 threshold and the "provider" numbers were really cache numbers.
# See docs/loadtest.md §"A load test that measured the wrong thing".
DISTINCT_PROMPTS = [
    "Explain how TCP congestion control works.",
    "What causes a stack overflow in recursive code?",
    "Describe the difference between a mutex and a semaphore.",
    "How does DNS resolution find an authoritative nameserver?",
    "Why do databases use write-ahead logging?",
    "Explain the CAP theorem with a concrete example.",
    "What is the purpose of a bloom filter?",
    "How does garbage collection differ from reference counting?",
    "Describe how TLS certificate chain validation works.",
    "What problem does consistent hashing solve?",
]


class GatewayUser(HttpUser):
    """A client of the gateway, pointed at it exactly like an OpenAI SDK would be."""

    wait_time = between(0.1, 0.5)

    def _post(self, name: str, content: str, key: str = API_KEY) -> None:
        with self.client.post(
            "/v1/chat/completions",
            name=name,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": MODEL, "messages": [{"role": "user", "content": content}]},
            catch_response=True,
        ) as resp:
            if resp.status_code == 429:
                # Deliberate backpressure (rate limit or admission shed), not a gateway failure.
                # Counted separately so shedding under overload doesn't read as an error rate —
                # per ARCHITECTURE.md a shed is excluded from availability.
                resp.failure("429 throttled/shed")
            elif resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            else:
                resp.success()

    @task(9)
    def cache_hit(self) -> None:
        """The steady-state path once a prompt is warm — no provider call."""
        self._post("cache-hit", CACHED_PROMPT)

    @task(1)
    def provider_miss(self) -> None:
        """Semantically distinct prompt → real cache miss → full fallback chain.

        Verify with /metrics: `gateway_provider_served_total{provider="cache"}` should not grow
        by more than the number of cache-hit requests. If it does, these prompts are colliding
        and the miss numbers are not measuring the provider path.
        """
        prompt = random.choice(DISTINCT_PROMPTS)
        self._post("provider-miss", prompt, key=NOCACHE_KEY)


@events.test_start.add_listener
def _warm_cache(environment, **_kwargs) -> None:
    """Prime the cached prompt once before measuring.

    Without this the first cache-hit sample is really a provider call and drags the reported
    cache p95 up by whatever the backend took — on a cold local Ollama that is tens of seconds
    against a sub-millisecond true figure.
    """
    host = environment.host
    if not host:
        return
    import httpx

    try:
        httpx.post(
            f"{host}/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={"model": MODEL, "messages": [{"role": "user", "content": CACHED_PROMPT}]},
            timeout=120.0,
        )
    except Exception as exc:  # noqa: BLE001 - warmup is best effort; the run is still valid
        print(f"[warmup] cache prime failed ({exc}); first cache-hit samples will be misses")
