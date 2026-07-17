"""Circuit breaker exercised as an explicit state machine with a fake clock."""

import pytest

from gateway.reliability.breaker import BreakerState, CircuitBreaker


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


@pytest.fixture
def clock():
    return FakeClock()


def make(clock, **kw) -> CircuitBreaker:
    defaults = dict(fail_threshold=3, window_s=10.0, cooldown_s=5.0, clock=clock)
    defaults.update(kw)
    return CircuitBreaker(**defaults)


def test_starts_closed_and_allows(clock):
    b = make(clock)
    assert b.state == BreakerState.CLOSED
    assert b.allow() is True


def test_opens_after_threshold_failures(clock):
    b = make(clock, fail_threshold=3)
    for _ in range(3):
        b.on_failure()
    assert b.state == BreakerState.OPEN
    assert b.allow() is False


def test_failures_outside_window_do_not_trip(clock):
    b = make(clock, fail_threshold=3, window_s=10.0)
    b.on_failure()
    b.on_failure()
    clock.advance(11.0)  # first two fall out of the window
    b.on_failure()
    assert b.state == BreakerState.CLOSED


def test_success_resets_failure_count(clock):
    b = make(clock, fail_threshold=3)
    b.on_failure()
    b.on_failure()
    b.on_success()
    b.on_failure()
    b.on_failure()
    assert b.state == BreakerState.CLOSED  # only 2 since reset


def test_open_transitions_to_half_open_after_cooldown(clock):
    b = make(clock, fail_threshold=1, cooldown_s=5.0)
    b.on_failure()
    assert b.state == BreakerState.OPEN
    assert b.allow() is False
    clock.advance(5.0)
    assert b.state == BreakerState.HALF_OPEN


def test_half_open_admits_one_probe_only(clock):
    b = make(clock, fail_threshold=1, cooldown_s=5.0)
    b.on_failure()
    clock.advance(5.0)
    assert b.allow() is True   # the probe
    assert b.allow() is False  # second caller is refused while probing


def test_half_open_success_closes(clock):
    b = make(clock, fail_threshold=1, cooldown_s=5.0)
    b.on_failure()
    clock.advance(5.0)
    b.allow()
    b.on_success()
    assert b.state == BreakerState.CLOSED
    assert b.allow() is True


def test_half_open_failure_reopens_for_another_cooldown(clock):
    b = make(clock, fail_threshold=1, cooldown_s=5.0)
    b.on_failure()
    clock.advance(5.0)
    b.allow()
    b.on_failure()
    assert b.state == BreakerState.OPEN
    assert b.allow() is False
    clock.advance(5.0)
    assert b.state == BreakerState.HALF_OPEN


def test_throttle_until_forces_open(clock):
    b = make(clock)
    b.throttle_until(clock.t + 30.0)
    assert b.state == BreakerState.OPEN
    assert b.allow() is False
    clock.advance(29.0)
    assert b.allow() is False
    clock.advance(1.0)
    assert b.state == BreakerState.HALF_OPEN


def test_throttle_never_shortens_existing_open(clock):
    b = make(clock)
    b.throttle_until(clock.t + 60.0)
    b.throttle_until(clock.t + 5.0)  # a shorter throttle must not win
    clock.advance(6.0)
    assert b.state == BreakerState.OPEN


def test_invalid_threshold_rejected(clock):
    with pytest.raises(ValueError):
        make(clock, fail_threshold=0)
