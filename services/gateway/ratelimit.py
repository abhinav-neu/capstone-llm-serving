"""Per-user token bucket + one-stream-per-user lock, in Valkey, one Lua script each.

docs/DESIGN.md, "Per-user token bucket". The bucket is charged the ESTIMATED cost (input
estimate + max_tokens) before generation, and the difference to the ACTUAL usage is settled
when the stream ends. Each step is one Lua script, so two sends from the same user can never
both see the same balance (the mid-term 2 pattern: Valkey runs a script to completion before
serving any other client).

Keys (hash tag {user_id}, so both keys of a user land in one cluster slot):
    llm:rl:{<user_id>}          HASH  tokens, updated_ms
    llm:rl:{<user_id>}:active   STRING lock token, PX = LOCK_TTL_MS

Backends:
    CACHE_ENDPOINT set  -> ElastiCache Serverless, TLS + IAM auth (deployed)
    REDIS_URL set       -> any Redis/Valkey URL (local docker, tests)
    neither             -> limiter disabled (local development only), logged at startup
"""
import os
import secrets
import time
from dataclasses import dataclass
from typing import Optional

import redis.asyncio as aioredis

LOCK_TTL_MS = 120_000

# Returns {status, value}:
#   status 0: user already has a stream (value unused)
#   status 1: bucket short; value = milliseconds until the cost would fit
#   status 2: charged; value = tokens left (string, may be fractional)
CHARGE_LUA = """
local cap = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local now = tonumber(ARGV[4])
if redis.call('EXISTS', KEYS[2]) == 1 then
  return {0, '0'}
end
local t = redis.call('HMGET', KEYS[1], 'tokens', 'updated_ms')
local tokens = tonumber(t[1])
local updated = tonumber(t[2])
if tokens == nil or updated == nil then
  tokens = cap
  updated = now
end
tokens = math.min(cap, tokens + math.max(0, now - updated) * rate)
local idle_ttl = math.ceil(cap / rate) + 60000
if tokens < cost then
  redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'updated_ms', tostring(now))
  redis.call('PEXPIRE', KEYS[1], idle_ttl)
  return {1, tostring(math.ceil((cost - tokens) / rate))}
end
tokens = tokens - cost
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'updated_ms', tostring(now))
redis.call('PEXPIRE', KEYS[1], idle_ttl)
redis.call('SET', KEYS[2], ARGV[6], 'PX', ARGV[5])
return {2, tostring(tokens)}
"""

# Settle the estimate against actual usage and release the lock (only if we still own it).
# ARGV[3] = estimate - actual: positive refunds, negative charges the shortfall. The balance
# is floored at 0, so an under-estimate costs the user at most their remaining tokens.
SETTLE_LUA = """
local cap = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local delta = tonumber(ARGV[3])
local now = tonumber(ARGV[4])
local t = redis.call('HMGET', KEYS[1], 'tokens', 'updated_ms')
local tokens = tonumber(t[1])
local updated = tonumber(t[2])
if tokens == nil or updated == nil then
  tokens = cap
  updated = now
end
tokens = math.min(cap, tokens + math.max(0, now - updated) * rate)
tokens = math.max(0, math.min(cap, tokens + delta))
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'updated_ms', tostring(now))
redis.call('PEXPIRE', KEYS[1], math.ceil(cap / rate) + 60000)
if redis.call('GET', KEYS[2]) == ARGV[5] then
  redis.call('DEL', KEYS[2])
end
return tostring(tokens)
"""

# Keep the lock alive during a long stream (only if we still own it).
RENEW_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('PEXPIRE', KEYS[1], ARGV[2])
end
return 0
"""


class LimiterUnavailable(Exception):
    """Valkey could not be reached. The gateway fails closed: 503."""


@dataclass
class Decision:
    allowed: bool
    reason: str = ""                 # "busy" | "rate_limited" | ""
    retry_after_s: int = 0
    tokens_left: float = 0.0
    lock_token: str = ""
    charged: int = 0
    cost: int = 0                    # what this request needed (after the capacity cap)
    tokens_available: float = 0.0    # balance when a rate_limited request was refused


def _keys(user_id: str):
    base = "llm:rl:{%s}" % user_id
    return base, base + ":active"


class TokenBucketLimiter:
    def __init__(self, client, capacity: int, refill_per_min: float, now_ms=None):
        self.client = client
        self.capacity = capacity
        self.rate_per_ms = refill_per_min / 60_000.0
        self._now_ms = now_ms or (lambda: int(time.time() * 1000))
        self._charge = client.register_script(CHARGE_LUA)
        self._settle = client.register_script(SETTLE_LUA)
        self._renew = client.register_script(RENEW_LUA)

    async def acquire(self, user_id: str, cost: int) -> Decision:
        # A request can never cost more than the whole bucket, or it could never run.
        cost = min(int(cost), self.capacity)
        lock_token = secrets.token_hex(16)
        try:
            status, value = await self._charge(
                keys=list(_keys(user_id)),
                args=[self.capacity, self.rate_per_ms, cost, self._now_ms(), LOCK_TTL_MS, lock_token],
            )
        except (aioredis.RedisError, OSError) as exc:
            raise LimiterUnavailable(str(exc)) from exc
        status = int(status)
        if status == 0:
            return Decision(allowed=False, reason="busy")
        if status == 1:
            wait_ms = float(value)
            return Decision(allowed=False, reason="rate_limited", retry_after_s=max(1, int(-(-wait_ms // 1000))),
                            cost=cost, tokens_available=max(0.0, cost - wait_ms * self.rate_per_ms))
        return Decision(allowed=True, tokens_left=float(value), lock_token=lock_token, charged=cost, cost=cost)

    @property
    def refill_per_min(self) -> float:
        return self.rate_per_ms * 60_000.0

    async def peek(self, user_id: str) -> float:
        """Current balance without charging anything (read-only, for the UI's budget meter)."""
        try:
            tokens, updated = await self.client.hmget(_keys(user_id)[0], "tokens", "updated_ms")
        except (aioredis.RedisError, OSError) as exc:
            raise LimiterUnavailable(str(exc)) from exc
        if tokens is None or updated is None:
            return float(self.capacity)
        elapsed = max(0, self._now_ms() - float(updated))
        return min(float(self.capacity), float(tokens) + elapsed * self.rate_per_ms)

    async def settle(self, user_id: str, decision: Decision, actual_tokens: int) -> float:
        delta = decision.charged - int(actual_tokens)
        try:
            left = await self._settle(
                keys=list(_keys(user_id)),
                args=[self.capacity, self.rate_per_ms, delta, self._now_ms(), decision.lock_token],
            )
        except (aioredis.RedisError, OSError) as exc:
            # The lock expires by itself (LOCK_TTL_MS); the user only loses this refund.
            raise LimiterUnavailable(str(exc)) from exc
        return float(left)

    async def renew(self, user_id: str, decision: Decision) -> None:
        try:
            await self._renew(keys=[_keys(user_id)[1]], args=[decision.lock_token, LOCK_TTL_MS])
        except (aioredis.RedisError, OSError):
            pass  # best effort; the next renew or the TTL covers it


class NoopLimiter:
    """Local development without Valkey: everything allowed, nothing counted."""

    async def acquire(self, user_id: str, cost: int) -> Decision:
        return Decision(allowed=True, charged=int(cost))

    async def settle(self, user_id, decision, actual_tokens) -> float:
        return 0.0

    async def renew(self, user_id, decision) -> None:
        return None


# ---------------------------------------------------------------------------------------
# Client construction
# ---------------------------------------------------------------------------------------
def _elasticache_client():
    """TLS + IAM auth to ElastiCache Serverless, the mid-term 2 credential provider."""
    from elasticache_iam import ElastiCacheIAMProvider

    provider = ElastiCacheIAMProvider(
        user_id=os.environ.get("CACHE_USER_ID", "default.iam-user"),
        cache_name=os.environ["CACHE_NAME"],
        region=os.environ.get("REGION") or os.environ.get("AWS_REGION") or os.environ["AWS_DEFAULT_REGION"],
    )
    return aioredis.Redis(
        host=os.environ["CACHE_ENDPOINT"],
        port=int(os.environ.get("CACHE_PORT", "6379")),
        ssl=True,
        ssl_cert_reqs="required",
        credential_provider=provider,
        socket_connect_timeout=2,
        socket_timeout=2,
        lib_name=None,
        lib_version=None,
        decode_responses=False,
        max_connections=50,
    )


def make_limiter():
    capacity = int(os.environ.get("USER_BUCKET_TOKENS", "1200"))
    refill = float(os.environ.get("USER_REFILL_PER_MIN", "200"))
    if os.environ.get("CACHE_ENDPOINT"):
        return TokenBucketLimiter(_elasticache_client(), capacity, refill), "elasticache"
    if os.environ.get("REDIS_URL"):
        return TokenBucketLimiter(aioredis.from_url(os.environ["REDIS_URL"]), capacity, refill), "redis_url"
    return NoopLimiter(), "disabled"
