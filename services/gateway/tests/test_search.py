"""GET /api/search with MemorySearch, plus the OpenSearch query builder and the per-minute cap."""
import asyncio

import fakeredis
import pytest

import main
import search
from auth import User, current_user
from search import MARK_END, MARK_START, build_query, charge_search, parse_hits

from test_api import api, events  # noqa: F401  (fixture and helper)


def as_user(user_id):
    main.app.dependency_overrides[current_user] = lambda: User(user_id=user_id, username=user_id)


def chat(api, text):
    cid = api.post("/api/conversations").json()["conversation_id"]
    events(api.post("/api/conversations/{}/messages".format(cid), json={"content": text}))
    return cid


def test_finds_a_chat_by_message_text_and_marks_the_match(api):
    cid = chat(api, "How does the Valkey token bucket refill?")
    chat(api, "Something unrelated")
    resp = api.get("/api/search", params={"q": "valkey"})
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert [i["conversation_id"] for i in items] == [cid]
    assert MARK_START + "Valkey" + MARK_END in items[0]["snippet"]
    assert items[0]["title"].startswith("How does the Valkey")


def test_matches_answers_too(api):
    cid = chat(api, "Say hello")          # the fake model answers "Hello!"
    items = api.get("/api/search", params={"q": "hello!"}).json()["items"]
    assert [i["conversation_id"] for i in items] == [cid]


def test_renamed_chat_is_found_by_its_new_title(api):
    cid = chat(api, "first message")
    api.patch("/api/conversations/" + cid, json={"title": "Budget planning"})
    items = api.get("/api/search", params={"q": "budget"}).json()["items"]
    assert items[0]["conversation_id"] == cid and items[0]["title"] == "Budget planning"


def test_deleted_chat_disappears(api):
    cid = chat(api, "temporary secret plan")
    api.delete("/api/conversations/" + cid)
    assert api.get("/api/search", params={"q": "secret"}).json()["items"] == []


def test_one_user_never_sees_another_users_chats(api):
    as_user("alice")
    chat(api, "alice private notes")
    as_user("bob")
    assert api.get("/api/search", params={"q": "private"}).json()["items"] == []


def test_hits_the_store_does_not_confirm_are_dropped(api, monkeypatch):
    cid = chat(api, "real chat")

    async def fake_search(user_id, q, limit):
        return [{"conversation_id": "someone-elses", "snippet": "x", "match": {}},
                {"conversation_id": cid, "snippet": "y", "match": {}}]

    monkeypatch.setattr(main.searcher, "search", fake_search)
    items = api.get("/api/search", params={"q": "anything"}).json()["items"]
    assert [i["conversation_id"] for i in items] == [cid]


@pytest.mark.parametrize("q", ["", "   ", "x" * 101])
def test_bad_query_is_422(api, q):
    assert api.get("/api/search", params={"q": q}).status_code == 422


def test_backend_failure_is_503(api, monkeypatch):
    async def broken(user_id, q, limit):
        raise search.SearchUnavailable("down")

    monkeypatch.setattr(main.searcher, "search", broken)
    assert api.get("/api/search", params={"q": "hi"}).status_code == 503


def test_search_cap_returns_429_with_retry_after(api, monkeypatch):
    monkeypatch.setattr(main, "SEARCH_PER_MIN", 2)
    assert api.get("/api/search", params={"q": "a"}).status_code == 200
    assert api.get("/api/search", params={"q": "a"}).status_code == 200
    resp = api.get("/api/search", params={"q": "a"})
    assert resp.status_code == 429 and int(resp.headers["Retry-After"]) >= 1


def test_missing_token_is_401_when_cognito_auth_is_on(api, monkeypatch):
    import auth
    monkeypatch.setattr(auth, "AUTH_MODE", "cognito")
    monkeypatch.setattr(auth, "LOADTEST_OPEN", False)
    assert api.get("/api/search", params={"q": "a"}).status_code == 401


def test_query_always_filters_on_the_given_user_and_treats_q_as_text():
    body = build_query("user-1", 'title:* OR "x"', 20)
    assert body["query"]["bool"]["filter"] == [{"term": {"user_id": "user-1"}}]
    for clause in body["query"]["bool"]["should"]:
        assert clause["multi_match"]["query"] == 'title:* OR "x"'
    assert body["collapse"] == {"field": "conversation_id"}


def test_parse_hits_prefers_the_content_highlight():
    body = {"hits": {"hits": [
        {"_source": {"conversation_id": "c1", "kind": "message", "role": "user", "seq": 3},
         "highlight": {"content": ["a " + MARK_START + "b" + MARK_END], "title": ["t"]}},
        {"_source": {"conversation_id": "c2", "kind": "conversation"}, "highlight": {"title": ["T"]}},
    ]}}
    hits = parse_hits(body)
    assert hits[0]["snippet"].endswith(MARK_END) and hits[0]["match"]["seq"] == 3
    assert hits[1]["snippet"] == "T"


def test_charge_search_counts_per_minute_and_fails_open():
    r = fakeredis.aioredis.FakeRedis()
    run = asyncio.run
    assert run(charge_search(r, "u", 1, now=120.0)) is None
    assert run(charge_search(r, "u", 1, now=150.0)) == 30
    assert run(charge_search(r, "u", 1, now=180.0)) is None      # a new minute

    class Broken:
        async def incr(self, key):
            raise OSError("valkey down")

    assert run(charge_search(Broken(), "u", 1)) is None


def test_opensearch_client_signs_and_parses(monkeypatch):
    import json as _json

    import httpx

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    seen = {}

    def fake_domain(request):
        seen["auth"] = request.headers.get("authorization", "")
        seen["body"] = _json.loads(request.content)
        return httpx.Response(200, json={"hits": {"hits": [
            {"_source": {"conversation_id": "c1", "kind": "message", "role": "assistant", "seq": 2},
             "highlight": {"content": ["x"]}}]}})

    async def go():
        s = search.OpenSearchSearch("https://vpc-chats.us-east-1.es.amazonaws.com", "chats", "us-east-1")
        s._client = httpx.AsyncClient(transport=httpx.MockTransport(fake_domain))
        try:
            return await s.search("user-9", "vpc", 5)
        finally:
            await s.aclose()

    hits = asyncio.run(go())
    assert seen["auth"].startswith("AWS4-HMAC-SHA256") and "/us-east-1/es/aws4_request" in seen["auth"]
    assert seen["body"]["query"]["bool"]["filter"] == [{"term": {"user_id": "user-9"}}]
    assert hits[0]["conversation_id"] == "c1"
