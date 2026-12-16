"""Chat search. docs/DESIGN.md, "Search".

OpenSearchSearch (deployed, SEARCH_ENDPOINT set): queries the `chats` alias on the stack's
OpenSearch domain, signing each request with SigV4 as the gateway's task role. The index is
filled by the search indexer Lambda from the DynamoDB streams; the gateway only reads it.

MemorySearch (local dev and tests): a case-insensitive substring match over MemoryStore.

Both return hits in score order, one per conversation:
    {"conversation_id", "snippet", "match": {"kind", "role", "seq"}}
The snippet marks matched words with MARK_START / MARK_END (private-use characters, not HTML),
so the browser can build <mark> elements itself and chat text can never inject markup.

Isolation: user_id always comes from the verified token and goes into a `filter` clause; the
route then drops any hit whose conversation is not the caller's (store.get_conversations).
"""
import json
import math
import os
import time
from typing import List, Optional

import httpx

MARK_START = ""
MARK_END = ""
SEARCH_TIMEOUT_S = float(os.environ.get("SEARCH_TIMEOUT_S", "2"))
SNIPPET_CHARS = 120


class SearchUnavailable(Exception):
    pass


def build_query(user_id: str, q: str, size: int) -> dict:
    """The OpenSearch query body. `q` is only ever a match value, never query syntax."""
    fields = ["title^3", "content"]
    return {
        "size": size,
        "query": {
            "bool": {
                "filter": [{"term": {"user_id": user_id}}],
                "should": [
                    {"multi_match": {"query": q, "fields": fields, "operator": "and", "fuzziness": "AUTO"}},
                    {"multi_match": {"query": q, "fields": fields, "type": "bool_prefix"}},
                ],
                "minimum_should_match": 1,
            }
        },
        "collapse": {"field": "conversation_id"},
        "highlight": {
            "pre_tags": [MARK_START],
            "post_tags": [MARK_END],
            "fields": {
                "content": {"fragment_size": SNIPPET_CHARS, "number_of_fragments": 1},
                "title": {"number_of_fragments": 0},
            },
        },
        "_source": ["conversation_id", "kind", "role", "seq"],
    }


def parse_hits(body: dict) -> List[dict]:
    out = []
    for hit in body.get("hits", {}).get("hits", []):
        src = hit.get("_source", {})
        hl = hit.get("highlight", {})
        snippet = (hl.get("content") or hl.get("title") or [""])[0]
        out.append({
            "conversation_id": src.get("conversation_id"),
            "snippet": snippet,
            "match": {"kind": src.get("kind"), "role": src.get("role"), "seq": src.get("seq")},
        })
    return [h for h in out if h["conversation_id"]]


class OpenSearchSearch:
    def __init__(self, endpoint: str, index: str, region: str):
        import botocore.session

        self.url = endpoint.rstrip("/") + "/" + index + "/_search"
        self.region = region
        # Held on self: botocore's refreshable credentials renew the task role's keys.
        self._session = botocore.session.get_session()
        self._client = httpx.AsyncClient(timeout=SEARCH_TIMEOUT_S)

    def _signed_headers(self, body: bytes) -> dict:
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        creds = self._session.get_credentials()
        if creds is None:
            raise SearchUnavailable("no AWS credentials")
        req = AWSRequest(method="POST", url=self.url, data=body, headers={"Content-Type": "application/json"})
        SigV4Auth(creds.get_frozen_credentials(), "es", self.region).add_auth(req)
        return dict(req.headers.items())

    async def search(self, user_id: str, q: str, limit: int) -> List[dict]:
        body = json.dumps(build_query(user_id, q, limit)).encode()
        try:
            resp = await self._client.post(self.url, content=body, headers=self._signed_headers(body))
        except httpx.HTTPError as exc:
            raise SearchUnavailable(type(exc).__name__)
        if resp.status_code == 404:
            return []  # the index is created by the indexer on its first event
        if resp.status_code != 200:
            raise SearchUnavailable("HTTP {}: {}".format(resp.status_code, resp.text[:200]))
        return parse_hits(resp.json())

    async def aclose(self):
        await self._client.aclose()


class MemorySearch:
    """Substring search over MemoryStore, newest chat first. Good enough for local runs."""

    def __init__(self, store):
        self.store = store

    @staticmethod
    def _mark(text: str, q: str) -> Optional[str]:
        i = text.lower().find(q.lower())
        if i < 0:
            return None
        start = max(0, i - SNIPPET_CHARS // 2)
        end = min(len(text), i + len(q) + SNIPPET_CHARS // 2)
        return (("…" if start else "") + text[start:i] + MARK_START + text[i:i + len(q)] + MARK_END
                + text[i + len(q):end] + ("…" if end < len(text) else ""))

    async def search(self, user_id: str, q: str, limit: int) -> List[dict]:
        convs = [c for (uid, _), c in self.store.conversations.items() if uid == user_id]
        convs.sort(key=lambda c: c["updated_at"], reverse=True)
        hits = []
        for c in convs:
            cid = c["conversation_id"]
            hit = None
            title = self._mark(c.get("title") or "", q)
            if title:
                hit = {"conversation_id": cid, "snippet": title,
                       "match": {"kind": "conversation", "role": None, "seq": None}}
            for m in self.store.messages.get(cid, []):
                if hit or m.get("status") in ("blocked", "error"):
                    break
                snippet = self._mark(m.get("content") or "", q)
                if snippet:
                    hit = {"conversation_id": cid, "snippet": snippet,
                           "match": {"kind": "message", "role": m["role"], "seq": m["seq"]}}
            if hit:
                hits.append(hit)
            if len(hits) >= limit:
                break
        return hits

    async def aclose(self):
        pass


def make_search(store):
    endpoint = os.environ.get("SEARCH_ENDPOINT")
    if endpoint:
        index = os.environ.get("SEARCH_INDEX", "chats")
        return OpenSearchSearch(endpoint, index, os.environ.get("REGION") or os.environ.get("AWS_REGION", "us-east-1")), "opensearch"
    return MemorySearch(store), "memory"


async def charge_search(client, user_id: str, per_minute: int, now: Optional[float] = None) -> Optional[int]:
    """Fixed-window cap on searches per user per minute, in Valkey. Returns seconds to wait
    when over the cap, else None. Valkey trouble lets the search through: it spends no
    model tokens, and the 2 s timeout protects OpenSearch."""
    if client is None or per_minute <= 0:
        return None
    now = time.time() if now is None else now
    minute = int(now // 60)
    key = "llm:search:{%s}:%d" % (user_id, minute)
    try:
        count = await client.incr(key)
        if count == 1:
            await client.expire(key, 61)
    except Exception:
        return None
    if count > per_minute:
        return max(1, math.ceil((minute + 1) * 60 - now))
    return None
