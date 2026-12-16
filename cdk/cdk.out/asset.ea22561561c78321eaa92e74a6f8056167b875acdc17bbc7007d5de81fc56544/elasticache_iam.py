"""ElastiCache IAM authentication for redis-py: the cache's "password" is a short-lived
SigV4 presigned connect URL, regenerated in-process.

Copied from mid-term 2 (lambdas/waiting_room/wr_cache.py), where it ran against a
serverless Valkey cache under a 1,500-visitor stampede.
"""
import threading
import time
from urllib.parse import ParseResult, urlencode, urlunparse

import botocore.session
from botocore.model import ServiceId
from botocore.signers import RequestSigner
from redis.credentials import CredentialProvider

TOKEN_TTL_SECONDS = 900          # the maximum ElastiCache allows
TOKEN_REFRESH_AFTER = 840        # re-sign with a minute of headroom


class ElastiCacheIAMProvider(CredentialProvider):
    """The cache's password: a SigV4 presigned 'connect' URL, cached per execution environment.

    Three details here are each worth a WRONGPASS if you get them wrong:

      * ResourceType=ServerlessCache is REQUIRED for a serverless cache. It is absent from the
        redis-py documentation sample, which targets node-based clusters.
      * The signed host is the CACHE NAME, lowercased - not the DNS endpoint. ElastiCache
        lowercases cache names at creation, and the signature has to match.
      * The botocore session is held on self. Created as a local it is garbage collected, and
        signing then dies with "ReferenceError: weakly-referenced object no longer exists"
        (redis-py#2987, closed "not planned": it is ours to work around, not theirs to fix).
    """

    def __init__(self, user_id, cache_name, region):
        self.user_id = user_id
        self.cache_name = cache_name.lower()
        self.region = region
        self._session = botocore.session.get_session()
        self._signer = RequestSigner(
            ServiceId("elasticache"),   # by name, so botocore does not load the (large)
            self.region,                # elasticache service model on every cold start
            "elasticache",
            "v4",                       # SigV4, not SigV4a
            self._session.get_credentials(),
            self._session.get_component("event_emitter"),
        )
        self._lock = threading.Lock()
        self._token = None
        self._minted_at = 0.0

    def _sign(self):
        url = urlunparse(ParseResult(
            scheme="http",
            netloc=self.cache_name,
            path="/",
            query=urlencode({
                "Action": "connect",
                "User": self.user_id,
                "ResourceType": "ServerlessCache",
            }),
            params="", fragment="",
        ))
        signed = self._signer.generate_presigned_url(
            {"method": "GET", "url": url, "body": {}, "headers": {}, "context": {}},
            operation_name="connect",
            expires_in=TOKEN_TTL_SECONDS,
            region_name=self.region,
        )
        return signed.removeprefix("http://")

    def get_credentials(self):
        now = time.monotonic()
        if self._token is None or now - self._minted_at > TOKEN_REFRESH_AFTER:
            with self._lock:
                if self._token is None or time.monotonic() - self._minted_at > TOKEN_REFRESH_AFTER:
                    self._token = self._sign()
                    self._minted_at = time.monotonic()
        return (self.user_id, self._token)
