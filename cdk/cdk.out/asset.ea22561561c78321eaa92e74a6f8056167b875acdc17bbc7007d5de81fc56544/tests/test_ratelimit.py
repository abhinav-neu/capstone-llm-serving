"""The token bucket Lua scripts, run for real against fakeredis (which executes Lua)."""
import asyncio

import fakeredis
import pytest

from ratelimit import LOCK_TTL_MS, TokenBucketLimiter


class Clock:
    def __init__(self):
        self.ms = 1_000_000

    def __call__(self):
        return self.ms


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def limiter(clock):
    client = fakeredis.aioredis.FakeRedis()
    # 6,000-token bucket, 3,000 tokens a minute = 0.05 tokens per ms.
    return TokenBucketLimiter(client, capacity=6000, refill_per_min=3000, now_ms=clock)


async def test_new_user_starts_full_and_is_charged_the_estimate(limiter):
    d = await limiter.acquire("alice", 1012)
    assert d.allowed and d.charged == 1012
    assert d.tokens_left == pytest.approx(6000 - 1012)


async def test_second_send_while_streaming_is_busy(limiter):
    first = await limiter.acquire("alice", 100)
    second = await limiter.acquire("alice", 100)
    assert first.allowed
    assert not second.allowed and second.reason == "busy"


async def test_settle_refunds_unused_tokens_and_releases_the_lock(limiter):
    d = await limiter.acquire("alice", 1012)
    left = await limiter.settle("alice", d, actual_tokens=630)
    assert left == pytest.approx(6000 - 630)
    assert (await limiter.acquire("alice", 10)).allowed


async def test_under_estimate_charges_the_difference_floored_at_zero(limiter):
    d = await limiter.acquire("alice", 5900)
    left = await limiter.settle("alice", d, actual_tokens=7000)
    assert left == 0


async def test_short_bucket_is_rate_limited_with_retry_after_from_refill_rate(limiter, clock):
    d = await limiter.acquire("alice", 5500)
    await limiter.settle("alice", d, actual_tokens=5500)   # 500 left
    denied = await limiter.acquire("alice", 2000)
    assert not denied.allowed and denied.reason == "rate_limited"
    # 1,500 short at 3,000 a minute = 30 s.
    assert denied.retry_after_s == 30
    clock.ms += 30_000
    assert (await limiter.acquire("alice", 2000)).allowed


async def test_refill_never_exceeds_capacity(limiter, clock):
    d = await limiter.acquire("alice", 100)
    await limiter.settle("alice", d, actual_tokens=100)
    clock.ms += 10 * 60_000
    d = await limiter.acquire("alice", 1)
    assert d.tokens_left == pytest.approx(5999)


async def test_users_have_separate_buckets(limiter):
    d = await limiter.acquire("alice", 6000)
    assert d.allowed
    assert (await limiter.acquire("bob", 6000)).allowed


async def test_cost_above_capacity_is_clamped_so_it_can_still_run(limiter):
    d = await limiter.acquire("alice", 50_000)
    assert d.allowed and d.charged == 6000


async def test_simultaneous_sends_from_one_user_admit_exactly_one(limiter):
    results = await asyncio.gather(*[limiter.acquire("alice", 100) for _ in range(20)])
    assert sum(r.allowed for r in results) == 1
    assert all(r.reason == "busy" for r in results if not r.allowed)


async def test_simultaneous_settles_and_sends_never_overdraw(limiter):
    # Ten users race; each bucket is charged exactly once.
    results = await asyncio.gather(*[limiter.acquire("u{}".format(i % 10), 4000) for i in range(30)])
    assert sum(r.allowed for r in results) == 10


async def test_stale_owner_cannot_release_a_newer_lock(limiter, clock):
    old = await limiter.acquire("alice", 100)
    clock.ms += LOCK_TTL_MS + 1
    await limiter.client.delete("llm:rl:{alice}:active")   # the TTL expired (fakeredis clock is real)
    new = await limiter.acquire("alice", 100)
    assert new.allowed
    await limiter.settle("alice", old, actual_tokens=100)  # late cleanup of the crashed stream
    assert (await limiter.acquire("alice", 100)).reason == "busy"  # new lock still held


async def test_lock_has_a_ttl_so_a_crash_cannot_lock_a_user_out(limiter):
    await limiter.acquire("alice", 100)
    ttl = await limiter.client.pttl("llm:rl:{alice}:active")
    assert 0 < ttl <= LOCK_TTL_MS
