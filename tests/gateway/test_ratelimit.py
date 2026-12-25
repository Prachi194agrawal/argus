"""Rate limiter: minute windows wait, day windows raise with the reset time (ADR-0006)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from argus.gateway.errors import QuotaExhausted
from argus.gateway.providers import Limits
from argus.gateway.ratelimit import RateLimiter, Scope, day_bounds
from tests.conftest import FakeClock


def limiter(tmp_path: Path, clock: FakeClock, **kw: float) -> RateLimiter:
    return RateLimiter(tmp_path / "rl.sqlite", clock=clock, sleep=clock.sleep, **kw)


async def test_rpm_waits_for_window(tmp_path: Path, clock: FakeClock) -> None:
    rl = limiter(tmp_path, clock)
    s = Scope("p/m", Limits(rpm=2))
    await rl.acquire([s], 10)
    clock.now += 5
    await rl.acquire([s], 10)
    await rl.acquire([s], 10)  # third in the same minute -> waits until the first expires
    assert len(clock.sleeps) == 1 and clock.sleeps[0] == pytest.approx(55.01, abs=0.02)


async def test_rpd_raises_with_reset_time(tmp_path: Path, clock: FakeClock) -> None:
    rl = limiter(tmp_path, clock)
    s = Scope("p/m", Limits(rpd=2), tz="America/Los_Angeles")
    await rl.acquire([s], 1)
    await rl.acquire([s], 1)
    with pytest.raises(QuotaExhausted) as ei:
        await rl.acquire([s], 1)
    _, end = day_bounds(clock.now, "America/Los_Angeles")
    assert ei.value.window == "requests/day" and ei.value.retry_at == end
    assert rl.remaining_today(s) == (0, None)


async def test_token_limits(tmp_path: Path, clock: FakeClock) -> None:
    rl = limiter(tmp_path, clock)
    with pytest.raises(QuotaExhausted, match="per-minute token limit"):
        await rl.acquire([Scope("p/a", Limits(tpm=100))], 500)
    s = Scope("p/b", Limits(tpm=100, tpd=250))
    ids = await rl.acquire([s], 80)
    rl.settle(ids, 90)
    await rl.acquire([s], 50)  # 90 + 50 > 100 -> wait a minute
    assert clock.sleeps and clock.sleeps[-1] == pytest.approx(60.01, abs=0.02)
    with pytest.raises(QuotaExhausted, match="daily token limit"):
        await rl.acquire([s], 120)  # 90 + 50 + 120 > 250
    assert rl.usage_today(s) == (2, 140)


async def test_max_wait_exceeded(tmp_path: Path, clock: FakeClock) -> None:
    rl = limiter(tmp_path, clock, max_wait_s=10)
    s = Scope("p/m", Limits(rpm=1))
    await rl.acquire([s], 1)
    with pytest.raises(QuotaExhausted, match="per-minute"):
        await rl.acquire([s], 1)


async def test_usage_persists_across_instances(tmp_path: Path, clock: FakeClock) -> None:
    s = Scope("p/m", Limits(rpd=1))
    await limiter(tmp_path, clock).acquire([s], 1)
    with pytest.raises(QuotaExhausted):
        await limiter(tmp_path, clock).acquire([s], 1)


async def test_new_day_resets(tmp_path: Path, clock: FakeClock) -> None:
    rl = limiter(tmp_path, clock)
    s = Scope("p/m", Limits(rpd=1))
    await rl.acquire([s], 1)
    _, end = day_bounds(clock.now, "UTC")
    clock.now = end + 1
    await rl.acquire([s], 1)
    assert rl.remaining_today(Scope("p/m", Limits())) == (None, None)


def test_day_bounds_timezone() -> None:
    ts = datetime(2026, 12, 15, 3, 0, tzinfo=ZoneInfo("UTC")).timestamp()  # 19:00 previous day in LA
    start, end = day_bounds(ts, "America/Los_Angeles")
    assert (
        datetime.fromtimestamp(start, ZoneInfo("America/Los_Angeles"))
        .isoformat()
        .startswith("2026-12-14T00:00")
    )
    assert end - start == 24 * 3600
