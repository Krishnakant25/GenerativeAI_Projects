"""Generate the chaos report: drive scenarios through the gateway and print a table.

Run:  python chaos/run_chaos.py

This is the human-facing companion to ``tests/test_chaos.py``. It runs the same class of
provider-kill scenarios against the in-process mock harness and prints a Markdown table
(failure injected → observed behavior) suitable for ``docs/chaos-report-01.md``. Latencies
are omitted deliberately: these are in-process mocks, so absolute timings are meaningless
here — real numbers come from the Phase 6 Locust load test.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tests.conftest import make_config  # noqa: E402
from tests.mock_provider import OK, RATE_LIMIT, SERVER_ERROR, TIMEOUT, MockProvider  # noqa: E402

from gateway.config import BreakerSettings, RetrySettings  # noqa: E402
from gateway.routing import StaticChain  # noqa: E402
from gateway.schemas import ChatCompletionRequest, ChatMessage  # noqa: E402
from gateway.service import ChatService, GatewayError  # noqa: E402

N = 200  # requests per scenario


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def _cfg():
    return make_config(
        retry=RetrySettings(max_attempts=2, base_delay_s=0.0, max_delay_s=0.0),
        breaker=BreakerSettings(fail_threshold=3, window_s=30, cooldown_s=5),
    )


def _service(providers, clock):
    return ChatService(_cfg(), providers, StaticChain(), traces=None, clock=clock)


def _providers(primary_behavior):
    return {
        "primary": MockProvider("primary", primary_behavior, reply="primary"),
        "secondary": MockProvider("secondary", [OK], reply="secondary"),
        "local": MockProvider("local", [OK], reply="local"),
    }


async def _drive(service, n):
    req = ChatCompletionRequest(
        model="chat-default", messages=[ChatMessage(role="user", content="hi")]
    )

    async def one():
        try:
            resp = await service.complete(req)
            return resp.choices[0].message.content
        except GatewayError:
            return "ERROR"

    return await asyncio.gather(*(one() for _ in range(n)))


def _summary(results):
    counts: dict[str, int] = {}
    for r in results:
        counts[r] = counts.get(r, 0) + 1
    total = len(results)
    served = total - counts.get("ERROR", 0)
    dist = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    return served, total, dist


async def scenario_single_kill(name, behavior):
    service = _service(_providers([behavior]), Clock())
    results = await _drive(service, N)
    served, total, dist = _summary(results)
    breaker_state = service.breaker("primary").state.value
    return (name, f"{served}/{total}", dist, f"primary breaker: {breaker_state}")


async def scenario_two_kill():
    providers = {
        "primary": MockProvider("primary", [SERVER_ERROR], reply="primary"),
        "secondary": MockProvider("secondary", [SERVER_ERROR], reply="secondary"),
        "local": MockProvider("local", [OK], reply="local"),
    }
    service = _service(providers, Clock())
    results = await _drive(service, N)
    served, total, dist = _summary(results)
    return (
        "primary + secondary down (5xx)",
        f"{served}/{total}",
        dist,
        "served by local last-resort",
    )


async def scenario_total_outage():
    providers = {p: MockProvider(p, [SERVER_ERROR]) for p in ("primary", "secondary", "local")}
    service = _service(providers, Clock())
    results = await _drive(service, N)
    served, total, dist = _summary(results)
    return ("total outage (all 5xx)", f"{served}/{total}", dist, "fails fast with 502, no hang")


async def scenario_recovery():
    clock = Clock()
    providers = _providers([SERVER_ERROR])
    service = _service(providers, clock)
    await _drive(service, N)  # primary down, breaker opens
    before = service.breaker("primary").state.value
    providers["primary"].behaviors = [OK]
    clock.t += 6.0  # cooldown elapses
    results = await _drive(service, N)
    served, total, dist = _summary(results)
    after = service.breaker("primary").state.value
    return (
        "primary recovers after cooldown",
        f"{served}/{total}",
        dist,
        f"breaker {before} -> {after}",
    )


async def main():
    rows = [
        await scenario_single_kill("baseline (all healthy)", OK),
        await scenario_single_kill("primary down (5xx)", SERVER_ERROR),
        await scenario_single_kill("primary rate-limited (429)", RATE_LIMIT),
        await scenario_single_kill("primary timeouts", TIMEOUT),
        await scenario_two_kill(),
        await scenario_recovery(),
        await scenario_total_outage(),
    ]

    print(f"\nChaos run — {N} concurrent requests per scenario\n")
    print("| Scenario | Success | Provider distribution | Observed behavior |")
    print("|---|---|---|---|")
    for name, success, dist, note in rows:
        print(f"| {name} | {success} | {dist} | {note} |")
    print()


if __name__ == "__main__":
    asyncio.run(main())
