"""The /api routes end to end: memory store, fakeredis limiter, a fake llama-server."""
import functools
import json

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

import main
from auth import User, current_user
from ratelimit import TokenBucketLimiter

UPSTREAM_CALLS = []


def fake_llama(request: httpx.Request) -> httpx.Response:
    if request.url.path != "/v1/chat/completions":
        return httpx.Response(404)
    body = json.loads(request.content)
    UPSTREAM_CALLS.append(body)
    chunks = [
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo!"}}]},
        {"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": 2}},
    ]
    text = "".join("data: {}\n\n".format(json.dumps(c)) for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})


@pytest.fixture
def api():
    UPSTREAM_CALLS.clear()
    with TestClient(main.app) as c:
        main.client = httpx.AsyncClient(transport=httpx.MockTransport(fake_llama))
        main.token_limiter = TokenBucketLimiter(fakeredis.aioredis.FakeRedis(), 6000, 3000)
        yield c
    main.app.dependency_overrides.clear()


def events(resp):
    return [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_health(api):
    assert api.get("/api/health").json() == {"status": "ok"}


def test_full_chat_turn_streams_and_is_saved(api):
    cid = api.post("/api/conversations").json()["conversation_id"]
    resp = api.post("/api/conversations/{}/messages".format(cid), json={"content": "Say hello"})
    assert resp.status_code == 200
    evs = events(resp)
    assert [e["type"] for e in evs] == ["start", "delta", "delta", "done"]
    assert evs[-1]["assistant_message"]["content"] == "Hello!"
    assert evs[-1]["assistant_message"]["status"] == "complete"

    convo = api.get("/api/conversations/{}".format(cid)).json()
    assert convo["conversation"]["title"] == "Say hello"
    assert [(m["role"], m["content"]) for m in convo["messages"]] == [("user", "Say hello"), ("assistant", "Hello!")]

    listing = api.get("/api/conversations").json()
    assert [c["conversation_id"] for c in listing["items"]] == [cid]


def test_second_turn_sends_stored_history_and_server_capped_max_tokens(api):
    cid = api.post("/api/conversations").json()["conversation_id"]
    api.post("/api/conversations/{}/messages".format(cid), json={"content": "first"})
    api.post("/api/conversations/{}/messages".format(cid), json={"content": "second", "max_tokens": 99999})
    sent = UPSTREAM_CALLS[-1]
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "user"]
    assert sent["messages"][-1]["content"] == "second"
    assert sent["max_tokens"] == main.MAX_OUTPUT_TOKENS


def test_bucket_is_settled_to_actual_usage(api):
    cid = api.post("/api/conversations").json()["conversation_id"]
    evs = events(api.post("/api/conversations/{}/messages".format(cid), json={"content": "hi"}))
    charged = evs[0]["input_tokens_est"] + evs[0]["max_tokens"]
    assert evs[0]["tokens_left"] == 6000 - charged
    # After settle the bucket holds 6000 - 42 (plus a little refill); the next start shows it.
    evs = events(api.post("/api/conversations/{}/messages".format(cid), json={"content": "hi"}))
    nxt = evs[0]["input_tokens_est"] + evs[0]["max_tokens"]
    assert 6000 - 42 - nxt <= evs[0]["tokens_left"] <= 6000 - 42 - nxt + 5


def test_rate_limited_send_gets_429_and_is_not_stored(api):
    # Spend the whole bucket first.
    lim = main.token_limiter
    d = api.portal.call(lim.acquire, "local-dev-user", 6000)
    api.portal.call(lim.settle, "local-dev-user", d, 6000)
    cid = api.post("/api/conversations").json()["conversation_id"]
    resp = api.post("/api/conversations/{}/messages".format(cid), json={"content": "hi"})
    assert resp.status_code == 429
    assert int(resp.headers["Retry-After"]) >= 1
    assert resp.json()["error"] == "rate_limited"
    assert api.get("/api/conversations/{}".format(cid)).json()["messages"] == []


def test_send_while_streaming_gets_409(api):
    cid = api.post("/api/conversations").json()["conversation_id"]
    client = main.token_limiter.client
    api.portal.call(functools.partial(client.set, "llm:rl:{local-dev-user}:active", "someone-else", px=60_000))
    resp = api.post("/api/conversations/{}/messages".format(cid), json={"content": "hi"})
    assert resp.status_code == 409


def test_other_users_conversation_is_404(api):
    cid = api.post("/api/conversations").json()["conversation_id"]
    main.app.dependency_overrides[current_user] = lambda: User(user_id="mallory", username="m")
    assert api.get("/api/conversations/{}".format(cid)).status_code == 404
    assert api.post("/api/conversations/{}/messages".format(cid), json={"content": "x"}).status_code == 404
    assert api.delete("/api/conversations/{}".format(cid)).status_code == 404
    assert api.get("/api/conversations").json()["items"] == []


def test_rename_and_delete(api):
    cid = api.post("/api/conversations").json()["conversation_id"]
    assert api.patch("/api/conversations/{}".format(cid), json={"title": "Trip plan"}).json()["title"] == "Trip plan"
    assert api.delete("/api/conversations/{}".format(cid)).status_code == 204
    assert api.get("/api/conversations/{}".format(cid)).status_code == 404


def test_upstream_failure_is_stored_as_error_and_fully_refunded(api):
    main.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500, text="boom")))
    cid = api.post("/api/conversations").json()["conversation_id"]
    evs = events(api.post("/api/conversations/{}/messages".format(cid), json={"content": "hi"}))
    assert [e["type"] for e in evs] == ["start", "error", "done"]
    assert evs[-1]["assistant_message"]["status"] == "error"
    # Nothing was generated, so the whole estimate came back.
    main.client = httpx.AsyncClient(transport=httpx.MockTransport(fake_llama))
    evs = events(api.post("/api/conversations/{}/messages".format(cid), json={"content": "hi"}))
    cost = evs[0]["input_tokens_est"] + evs[0]["max_tokens"]
    assert evs[0]["tokens_left"] >= 6000 - cost - 1


def test_missing_token_is_401_when_cognito_auth_is_on(api, monkeypatch):
    import auth
    monkeypatch.setattr(auth, "AUTH_MODE", "cognito")
    assert api.get("/api/conversations").status_code == 401
    assert api.get("/api/health").status_code == 200


def test_loadtest_switch_lets_tokenless_calls_in_as_separate_users(api, monkeypatch):
    import auth
    monkeypatch.setattr(auth, "AUTH_MODE", "cognito")
    monkeypatch.setattr(auth, "LOADTEST_OPEN", True)
    a = api.post("/api/conversations", json={}, headers={"X-Loadtest-User": "vu-1"})
    assert a.status_code == 201
    # Another load-test user cannot see vu-1's chat.
    assert api.get("/api/conversations/" + a.json()["conversation_id"], headers={"X-Loadtest-User": "vu-2"}).status_code == 404
    assert len(api.get("/api/conversations", headers={"X-Loadtest-User": "vu-1"}).json()["items"]) == 1
    # A request that does carry a token is still verified, never treated as load test.
    from fastapi import HTTPException

    class Rejecting:
        def verify(self, token):
            raise HTTPException(status_code=401, detail="invalid token")

    monkeypatch.setattr(auth, "_get_verifier", lambda: Rejecting())
    assert api.get("/api/conversations", headers={"Authorization": "Bearer not-a-jwt"}).status_code == 401
