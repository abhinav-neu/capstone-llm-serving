"""The indexer's record handling, with OpenSearch replaced by a recorder."""
import json
import os
import sys

os.environ.update(SEARCH_ENDPOINT="https://search.example", CONVERSATIONS_TABLE="Conv", MESSAGES_TABLE="Msgs",
                  AWS_REGION="us-east-1", AWS_ACCESS_KEY_ID="x", AWS_SECRET_ACCESS_KEY="y")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest  # noqa: E402

import handler  # noqa: E402

ARN = "arn:aws:dynamodb:us-east-1:1:table/{}/stream/2026"


def S(v):
    return {"S": v}


def N(v):
    return {"N": str(v)}


def rec(table, event, keys, new=None, seq="1"):
    d = {"Keys": keys, "SequenceNumber": seq}
    if new is not None:
        d["NewImage"] = new
    return {"eventName": event, "eventSourceARN": ARN.format(table), "dynamodb": d}


def msg(seq, content, status="complete", user="u1", role="user"):
    keys = {"conversation_id": S("c1"), "seq": N(seq)}
    new = dict(keys, content=S(content), status=S(status), role=S(role), created_at=N(5))
    if user:
        new["user_id"] = S(user)
    return rec("Msgs", "INSERT", keys, new, seq=str(seq))


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake_request(method, path, body=None, ndjson=False):
        seen.append((method, path, body))
        if path == "/_bulk":
            lines = [json.loads(l) for l in body.splitlines()]
            items = [{op: {"status": 404 if op == "delete" else 201}} for l in lines for op in l if op in ("index", "delete")]
            return 200, {"items": items}
        return 200, {}

    monkeypatch.setattr(handler, "request", fake_request)
    handler._index_ready = True
    return seen


def bulk_lines(calls):
    return [json.loads(l) for (_, p, b) in calls if p == "/_bulk" for l in b.splitlines()]


def test_message_insert_is_indexed_with_its_owner(calls):
    out = handler.handler({"Records": [msg(3, "about Valkey")]}, None)
    assert out == {"batchItemFailures": []}
    action, doc = bulk_lines(calls)
    assert action == {"index": {"_index": "chats", "_id": "msg:c1:3"}}
    assert doc["user_id"] == "u1" and doc["content"] == "about Valkey" and doc["seq"] == 3


@pytest.mark.parametrize("record", [msg(1, "I can't share that.", status="blocked"), msg(2, "   "), msg(3, "old", user=None)])
def test_unsearchable_messages_are_skipped(calls, record):
    handler.handler({"Records": [record]}, None)
    assert bulk_lines(calls) == []


def test_conversation_modify_upserts_the_title(calls):
    keys = {"user_id": S("u1"), "conversation_id": S("c1")}
    new = dict(keys, title=S("Budget"), created_at=N(1), updated_at=N(9), message_count=N(2))
    handler.handler({"Records": [rec("Conv", "MODIFY", keys, new)]}, None)
    action, doc = bulk_lines(calls)
    assert action["index"]["_id"] == "conv:c1" and doc["title"] == "Budget" and doc["kind"] == "conversation"


def test_conversation_remove_deletes_the_whole_chat_for_that_user(calls):
    keys = {"user_id": S("u1"), "conversation_id": S("c1")}
    handler.handler({"Records": [rec("Conv", "REMOVE", keys)]}, None)
    (method, path, body), = calls
    assert path.startswith("/chats/_delete_by_query")
    assert body["query"]["bool"]["filter"] == [{"term": {"user_id": "u1"}}, {"term": {"conversation_id": "c1"}}]


def test_message_remove_tolerates_404(calls):
    keys = {"conversation_id": S("c1"), "seq": N(4)}
    out = handler.handler({"Records": [rec("Msgs", "REMOVE", keys)]}, None)
    assert out == {"batchItemFailures": []}
    assert bulk_lines(calls) == [{"delete": {"_index": "chats", "_id": "msg:c1:4"}}]


def test_replaying_a_batch_writes_the_same_ids(calls):
    batch = {"Records": [msg(1, "hello"), msg(2, "world")]}
    handler.handler(batch, None)
    handler.handler(batch, None)
    ids = [l["index"]["_id"] for l in bulk_lines(calls) if "index" in l]
    assert ids == ["msg:c1:1", "msg:c1:2", "msg:c1:1", "msg:c1:2"]


def test_failed_items_are_reported_for_retry(monkeypatch):
    def failing(method, path, body=None, ndjson=False):
        return 200, {"items": [{"index": {"status": 201}}, {"index": {"status": 429}}]}

    monkeypatch.setattr(handler, "request", failing)
    handler._index_ready = True
    out = handler.handler({"Records": [msg(1, "a"), msg(2, "b")]}, None)
    assert out == {"batchItemFailures": [{"itemIdentifier": "2"}]}
