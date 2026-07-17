"""Token-bucket rate limiter."""

from gateway.config import RateLimitSettings
from gateway.ratelimit import RateLimiter


def test_burst_then_throttle():
    now = {"t": 0.0}
    rl = RateLimiter(clock=lambda: now["t"])
    s = RateLimitSettings(rate_per_sec=1.0, burst=3)
    # Bucket starts full: 3 immediate allows, 4th denied.
    assert [rl.allow("k", s) for _ in range(4)] == [True, True, True, False]


def test_refill_over_time():
    now = {"t": 0.0}
    rl = RateLimiter(clock=lambda: now["t"])
    s = RateLimitSettings(rate_per_sec=2.0, burst=2)
    assert rl.allow("k", s) and rl.allow("k", s)  # drain
    assert rl.allow("k", s) is False
    now["t"] += 1.0  # 2 tokens/sec → 2 refilled
    assert rl.allow("k", s) and rl.allow("k", s)
    assert rl.allow("k", s) is False


def test_buckets_are_per_key():
    now = {"t": 0.0}
    rl = RateLimiter(clock=lambda: now["t"])
    s = RateLimitSettings(rate_per_sec=1.0, burst=1)
    assert rl.allow("a", s) is True
    assert rl.allow("b", s) is True  # separate bucket
    assert rl.allow("a", s) is False
