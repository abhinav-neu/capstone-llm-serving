"""Search indexer: copies chat changes from the DynamoDB streams into OpenSearch.
docs/DESIGN.md, "Search".

Triggered by both tables' streams:
  Conversations INSERT/MODIFY -> index conv:<conversation_id> (title, user, times)
  Conversations REMOVE        -> delete_by_query on user_id + conversation_id (chat + messages)
  Messages INSERT/MODIFY      -> index msg:<conversation_id>:<seq>, unless blocked/error/empty
  Messages REMOVE             -> delete msg:<conversation_id>:<seq> (404 counts as done)

Document ids come from DynamoDB keys, so a replayed record overwrites, never duplicates.
Failed records are reported back (ReportBatchItemFailures) so Lambda retries from there.

Invoked with {"action": "backfill"} it scans both tables and indexes everything, for chats
written before search existed or after an outage longer than the 24 h stream retention.

Only the standard library and the runtime's boto3/botocore: nothing to bundle.
"""
import json
import os
import urllib.error
import urllib.request
from decimal import Decimal

import boto3
import botocore.session
from boto3.dynamodb.types import TypeDeserializer
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

ENDPOINT = os.environ.get("SEARCH_ENDPOINT", "").rstrip("/")
ALIAS = os.environ.get("SEARCH_INDEX", "chats")
INDEX = ALIAS + "-v1"
REGION = os.environ.get("AWS_REGION", "us-east-1")
CONVERSATIONS_TABLE = os.environ.get("CONVERSATIONS_TABLE", "")
MESSAGES_TABLE = os.environ.get("MESSAGES_TABLE", "")
SKIP_STATUSES = {"blocked", "error"}

MAPPING = {
    "settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "1s"},
    "mappings": {
        "dynamic": "strict",
        "properties": {
            "user_id": {"type": "keyword"},
            "conversation_id": {"type": "keyword"},
            "kind": {"type": "keyword"},
            "title": {"type": "text", "analyzer": "english", "fields": {"raw": {"type": "keyword", "ignore_above": 256}}},
            "content": {"type": "text", "analyzer": "english"},
            "role": {"type": "keyword"},
            "seq": {"type": "integer"},
            "status": {"type": "keyword"},
            "created_at": {"type": "date", "format": "epoch_millis"},
            "updated_at": {"type": "date", "format": "epoch_millis"},
        },
    },
    "aliases": {ALIAS: {}},
}

_session = botocore.session.get_session()
_deserializer = TypeDeserializer()
_index_ready = False


# --------------------------------------------------------------------------------------
# OpenSearch over signed HTTPS
# --------------------------------------------------------------------------------------
def request(method, path, body=None, ndjson=False):
    """Signed request; returns (status, parsed JSON or {})."""
    data = None
    headers = {}
    if body is not None:
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        headers["Content-Type"] = "application/x-ndjson" if ndjson else "application/json"
    url = ENDPOINT + path
    aws_req = AWSRequest(method=method, url=url, data=data, headers=headers)
    SigV4Auth(_session.get_credentials().get_frozen_credentials(), "es", REGION).add_auth(aws_req)
    req = urllib.request.Request(url, data=data, method=method, headers=dict(aws_req.headers.items()))
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read()
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw)
        except ValueError:
            return exc.code, {"raw": raw[:500].decode("utf-8", "replace")}


def ensure_index():
    global _index_ready
    if _index_ready:
        return
    status, _ = request("GET", "/_alias/" + ALIAS)
    if status == 404:
        status, body = request("PUT", "/" + INDEX, MAPPING)
        already = status == 400 and "resource_already_exists" in json.dumps(body)
        if status != 200 and not already:
            raise RuntimeError("could not create index: {} {}".format(status, body))
        print(json.dumps({"event": "index_created", "index": INDEX, "alias": ALIAS}))
    elif status != 200:
        raise RuntimeError("alias check failed: HTTP {}".format(status))
    _index_ready = True


# --------------------------------------------------------------------------------------
# Records -> actions
# --------------------------------------------------------------------------------------
def _plain(value):
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def _image(raw):
    return _plain({k: _deserializer.deserialize(v) for k, v in (raw or {}).items()})


def conversation_doc(item):
    return {
        "kind": "conversation",
        "user_id": item["user_id"],
        "conversation_id": item["conversation_id"],
        "title": item.get("title") or "",
        "created_at": item.get("created_at"),
        "updated_at": item.get("updated_at"),
    }


def message_doc(item):
    """None when the message should not be searchable."""
    content = (item.get("content") or "").strip()
    if not item.get("user_id") or not content or item.get("status") in SKIP_STATUSES:
        return None
    return {
        "kind": "message",
        "user_id": item["user_id"],
        "conversation_id": item["conversation_id"],
        "seq": item["seq"],
        "role": item.get("role"),
        "content": content,
        "status": item.get("status", "complete"),
        "created_at": item.get("created_at"),
    }


def table_of(record):
    # arn:aws:dynamodb:region:acct:table/<name>/stream/<label>
    arn = record.get("eventSourceARN", "")
    name = arn.split(":table/", 1)[-1].split("/", 1)[0]
    if name == CONVERSATIONS_TABLE:
        return "conversations"
    if name == MESSAGES_TABLE:
        return "messages"
    return None


def action_for(record):
    """One of ("bulk", [lines...]), ("dbq", (user_id, conversation_id)), ("skip", None)."""
    table = table_of(record)
    event = record.get("eventName")
    ddb = record.get("dynamodb", {})
    if table == "conversations":
        if event == "REMOVE":
            keys = _image(ddb.get("Keys"))
            return "dbq", (keys["user_id"], keys["conversation_id"])
        item = _image(ddb.get("NewImage"))
        doc_id = "conv:" + item["conversation_id"]
        return "bulk", [{"index": {"_index": ALIAS, "_id": doc_id}}, conversation_doc(item)]
    if table == "messages":
        keys = _image(ddb.get("Keys"))
        doc_id = "msg:{}:{}".format(keys["conversation_id"], keys["seq"])
        if event == "REMOVE":
            return "bulk", [{"delete": {"_index": ALIAS, "_id": doc_id}}]
        doc = message_doc(_image(ddb.get("NewImage")))
        if doc is None:
            return "skip", None
        return "bulk", [{"index": {"_index": ALIAS, "_id": doc_id}}, doc]
    return "skip", None


def send_bulk(lines):
    """Returns the per-action results, in order."""
    body = "".join(json.dumps(line) + "\n" for line in lines)
    status, resp = request("POST", "/_bulk", body, ndjson=True)
    if status != 200:
        raise RuntimeError("bulk failed: HTTP {} {}".format(status, json.dumps(resp)[:300]))
    return resp.get("items", [])


def bulk_item_ok(item):
    (op, result), = item.items()
    code = result.get("status", 500)
    return code < 300 or (op == "delete" and code == 404)


def delete_chat(user_id, conversation_id):
    query = {"query": {"bool": {"filter": [
        {"term": {"user_id": user_id}}, {"term": {"conversation_id": conversation_id}}]}}}
    status, resp = request("POST", "/{}/_delete_by_query?conflicts=proceed&refresh=true".format(ALIAS), query)
    if status not in (200, 404):
        raise RuntimeError("delete_by_query failed: HTTP {} {}".format(status, json.dumps(resp)[:300]))


# --------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------
def handle_stream(records):
    failed = []          # sequence numbers of records that did not land
    bulk_lines, bulk_owner = [], []   # owner record per bulk action
    deletes = []
    skipped = 0
    for record in records:
        seq_no = record.get("dynamodb", {}).get("SequenceNumber")
        try:
            kind, payload = action_for(record)
        except (KeyError, TypeError) as exc:
            print(json.dumps({"event": "bad_record", "error": repr(exc), "seq": seq_no}))
            skipped += 1
            continue
        if kind == "bulk":
            bulk_lines += payload
            bulk_owner.append(seq_no)
        elif kind == "dbq":
            deletes.append((seq_no, payload))
        else:
            skipped += 1

    if bulk_lines:
        try:
            items = send_bulk(bulk_lines)
            for seq_no, item in zip(bulk_owner, items):
                if not bulk_item_ok(item):
                    print(json.dumps({"event": "bulk_item_failed", "seq": seq_no, "item": item}))
                    failed.append(seq_no)
        except Exception as exc:
            print(json.dumps({"event": "bulk_failed", "error": str(exc)[:300]}))
            failed += bulk_owner
    for seq_no, (user_id, conversation_id) in deletes:
        try:
            delete_chat(user_id, conversation_id)
        except Exception as exc:
            print(json.dumps({"event": "delete_failed", "error": str(exc)[:300], "seq": seq_no}))
            failed.append(seq_no)

    print(json.dumps({"event": "batch", "records": len(records), "bulk_actions": len(bulk_owner),
                      "chat_deletes": len(deletes), "skipped": skipped, "failed": len(failed)}))
    # Lambda retries from the earliest failed record, so report them all (in stream order).
    order = {r.get("dynamodb", {}).get("SequenceNumber"): i for i, r in enumerate(records)}
    failed.sort(key=lambda s: order.get(s, 0))
    return {"batchItemFailures": [{"itemIdentifier": s} for s in failed]}


def _scan(table):
    start = None
    while True:
        kwargs = {"ExclusiveStartKey": start} if start else {}
        resp = table.scan(**kwargs)
        for item in resp.get("Items", []):
            yield _plain(item)
        start = resp.get("LastEvaluatedKey")
        if not start:
            return


def backfill():
    ddb = boto3.resource("dynamodb", region_name=REGION)
    owners = {}
    lines, counts = [], {"conversations": 0, "messages": 0, "skipped": 0, "failed": 0}

    def flush():
        if lines:
            counts["failed"] += sum(1 for i in send_bulk(lines) if not bulk_item_ok(i))
            del lines[:]

    for item in _scan(ddb.Table(CONVERSATIONS_TABLE)):
        owners[item["conversation_id"]] = item["user_id"]
        lines += [{"index": {"_index": ALIAS, "_id": "conv:" + item["conversation_id"]}}, conversation_doc(item)]
        counts["conversations"] += 1
        if len(lines) >= 1000:
            flush()
    for item in _scan(ddb.Table(MESSAGES_TABLE)):
        # Messages written before search existed have no user_id: take it from the chat.
        item.setdefault("user_id", owners.get(item["conversation_id"]))
        doc = message_doc(item)
        if doc is None:
            counts["skipped"] += 1
            continue
        lines += [{"index": {"_index": ALIAS, "_id": "msg:{}:{}".format(item["conversation_id"], item["seq"])}}, doc]
        counts["messages"] += 1
        if len(lines) >= 1000:
            flush()
    flush()
    print(json.dumps({"event": "backfill_done", **counts}))
    return counts


def handler(event, context):
    ensure_index()
    if isinstance(event, dict) and event.get("action") == "backfill":
        return backfill()
    if isinstance(event, dict) and event.get("action") == "count":
        status, body = request("GET", "/{}/_count".format(ALIAS))
        return {"status": status, "count": body.get("count")}
    return handle_stream(event.get("Records", []))
