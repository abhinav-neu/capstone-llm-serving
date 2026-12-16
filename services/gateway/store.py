"""Conversation and message storage. docs/DESIGN.md, "DynamoDB".

  Conversations  PK user_id, SK conversation_id; GSI by_updated (user_id, updated_at)
  Messages       PK conversation_id, SK seq

Every method takes the caller's user_id and checks ownership, so one user cannot read or
write another's conversation by guessing its id.

DynamoStore is used when CONVERSATIONS_TABLE is set; MemoryStore otherwise (local dev, tests).
boto3 is blocking, so DynamoStore runs each call in a worker thread.
"""
import asyncio
import base64
import json
import os
import secrets
import time
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

PAGE_SIZE = 50
TITLE_CHARS = 60


def now_ms() -> int:
    return int(time.time() * 1000)


def new_conversation_id() -> str:
    # Sortable by creation time, like a ULID: 13-digit ms timestamp + 64 random bits.
    return "{:013d}{}".format(now_ms(), secrets.token_hex(8))


def make_title(text: str) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= TITLE_CHARS else one_line[: TITLE_CHARS - 1].rstrip() + "…"


def _plain(value):
    """DynamoDB returns numbers as Decimal; JSON wants int/float."""
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    return value


def _public_conversation(item: dict) -> dict:
    item = _plain(item)
    return {
        "conversation_id": item["conversation_id"],
        "title": item.get("title") or "New chat",
        "created_at": item.get("created_at"),
        "updated_at": item.get("updated_at"),
        "message_count": item.get("message_count", 0),
    }


class NotFound(Exception):
    pass


# ---------------------------------------------------------------------------------------
class MemoryStore:
    def __init__(self):
        self.conversations: Dict[Tuple[str, str], dict] = {}
        self.messages: Dict[str, List[dict]] = {}

    async def list_conversations(self, user_id: str, cursor: Optional[str] = None) -> Tuple[List[dict], Optional[str]]:
        items = [c for (uid, _), c in self.conversations.items() if uid == user_id]
        items.sort(key=lambda c: c["updated_at"], reverse=True)
        start = int(cursor) if cursor else 0
        page = items[start : start + PAGE_SIZE]
        nxt = str(start + PAGE_SIZE) if start + PAGE_SIZE < len(items) else None
        return [_public_conversation(c) for c in page], nxt

    async def create_conversation(self, user_id: str) -> dict:
        ts = now_ms()
        item = {"user_id": user_id, "conversation_id": new_conversation_id(),
                "created_at": ts, "updated_at": ts, "message_count": 0}
        self.conversations[(user_id, item["conversation_id"])] = item
        self.messages[item["conversation_id"]] = []
        return _public_conversation(item)

    async def get_conversation(self, user_id: str, conversation_id: str) -> dict:
        item = self.conversations.get((user_id, conversation_id))
        if item is None:
            raise NotFound()
        return _public_conversation(item)

    async def rename(self, user_id: str, conversation_id: str, title: str) -> dict:
        item = self.conversations.get((user_id, conversation_id))
        if item is None:
            raise NotFound()
        item["title"] = title
        return _public_conversation(item)

    async def delete(self, user_id: str, conversation_id: str) -> None:
        if self.conversations.pop((user_id, conversation_id), None) is None:
            raise NotFound()
        self.messages.pop(conversation_id, None)

    async def list_messages(self, user_id: str, conversation_id: str) -> List[dict]:
        await self.get_conversation(user_id, conversation_id)
        return [dict(m) for m in self.messages.get(conversation_id, [])]

    async def get_conversations(self, user_id: str, conversation_ids: List[str]) -> Dict[str, dict]:
        """The caller's conversations among these ids, keyed by id; others are left out."""
        out = {}
        for cid in conversation_ids:
            item = self.conversations.get((user_id, cid))
            if item is not None:
                out[cid] = _public_conversation(item)
        return out

    async def append_message(self, user_id: str, conversation_id: str, message: dict) -> dict:
        item = self.conversations.get((user_id, conversation_id))
        if item is None:
            raise NotFound()
        item["message_count"] += 1
        item["updated_at"] = now_ms()
        if message["role"] == "user" and not item.get("title"):
            item["title"] = make_title(message["content"])
        stored = dict(message, seq=item["message_count"], conversation_id=conversation_id,
                      user_id=user_id, created_at=item["updated_at"])
        self.messages.setdefault(conversation_id, []).append(stored)
        return stored


# ---------------------------------------------------------------------------------------
class DynamoStore:
    def __init__(self, conversations_table: str, messages_table: str, region: Optional[str] = None):
        import boto3
        from boto3.dynamodb.conditions import Key

        self._Key = Key
        ddb = boto3.resource("dynamodb", region_name=region)
        self._ddb = ddb
        self.conv = ddb.Table(conversations_table)
        self.msgs = ddb.Table(messages_table)

    @staticmethod
    async def _run(fn, *args, **kwargs):
        return await asyncio.to_thread(fn, *args, **kwargs)

    async def list_conversations(self, user_id: str, cursor: Optional[str] = None):
        kwargs = dict(
            IndexName="by_updated",
            KeyConditionExpression=self._Key("user_id").eq(user_id),
            ScanIndexForward=False,
            Limit=PAGE_SIZE,
        )
        if cursor:
            kwargs["ExclusiveStartKey"] = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        resp = await self._run(self.conv.query, **kwargs)
        nxt = None
        if resp.get("LastEvaluatedKey"):
            nxt = base64.urlsafe_b64encode(json.dumps(_plain(resp["LastEvaluatedKey"])).encode()).decode()
        return [_public_conversation(i) for i in resp.get("Items", [])], nxt

    async def create_conversation(self, user_id: str) -> dict:
        ts = now_ms()
        item = {"user_id": user_id, "conversation_id": new_conversation_id(),
                "created_at": ts, "updated_at": ts, "message_count": 0}
        await self._run(self.conv.put_item, Item=item,
                        ConditionExpression="attribute_not_exists(conversation_id)")
        return _public_conversation(item)

    async def get_conversation(self, user_id: str, conversation_id: str) -> dict:
        resp = await self._run(self.conv.get_item,
                               Key={"user_id": user_id, "conversation_id": conversation_id})
        if "Item" not in resp:
            raise NotFound()
        return _public_conversation(resp["Item"])

    async def rename(self, user_id: str, conversation_id: str, title: str) -> dict:
        from botocore.exceptions import ClientError

        try:
            resp = await self._run(
                self.conv.update_item,
                Key={"user_id": user_id, "conversation_id": conversation_id},
                UpdateExpression="SET title = :t",
                ConditionExpression="attribute_exists(conversation_id)",
                ExpressionAttributeValues={":t": title},
                ReturnValues="ALL_NEW",
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
                raise NotFound()
            raise
        return _public_conversation(resp["Attributes"])

    async def delete(self, user_id: str, conversation_id: str) -> None:
        from botocore.exceptions import ClientError

        try:
            await self._run(
                self.conv.delete_item,
                Key={"user_id": user_id, "conversation_id": conversation_id},
                ConditionExpression="attribute_exists(conversation_id)",
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
                raise NotFound()
            raise
        # Then the messages, 25 per batch (batch_writer does the batching).
        keys = await self._message_keys(conversation_id)

        def _delete_all():
            with self.msgs.batch_writer() as batch:
                for seq in keys:
                    batch.delete_item(Key={"conversation_id": conversation_id, "seq": seq})

        await self._run(_delete_all)

    async def _message_keys(self, conversation_id: str) -> List[int]:
        keys, start = [], None
        while True:
            kwargs = dict(KeyConditionExpression=self._Key("conversation_id").eq(conversation_id),
                          ProjectionExpression="seq")
            if start:
                kwargs["ExclusiveStartKey"] = start
            resp = await self._run(self.msgs.query, **kwargs)
            keys += [i["seq"] for i in resp.get("Items", [])]
            start = resp.get("LastEvaluatedKey")
            if not start:
                return keys

    async def list_messages(self, user_id: str, conversation_id: str) -> List[dict]:
        await self.get_conversation(user_id, conversation_id)  # ownership
        items, start = [], None
        while True:
            kwargs = dict(KeyConditionExpression=self._Key("conversation_id").eq(conversation_id),
                          ScanIndexForward=True)
            if start:
                kwargs["ExclusiveStartKey"] = start
            resp = await self._run(self.msgs.query, **kwargs)
            items += resp.get("Items", [])
            start = resp.get("LastEvaluatedKey")
            if not start:
                return [_plain(i) for i in items]

    async def get_conversations(self, user_id: str, conversation_ids: List[str]) -> Dict[str, dict]:
        """The caller's conversations among these ids, keyed by id. One BatchGetItem per 100
        ids; a key that is not the caller's simply comes back missing."""
        out: Dict[str, dict] = {}
        ids = list(dict.fromkeys(conversation_ids))
        name = self.conv.name
        for i in range(0, len(ids), 100):
            pending = {name: {"Keys": [{"user_id": user_id, "conversation_id": c} for c in ids[i:i + 100]]}}
            for _ in range(5):
                resp = await self._run(self._ddb.batch_get_item, RequestItems=pending)
                for item in resp.get("Responses", {}).get(name, []):
                    out[item["conversation_id"]] = _public_conversation(item)
                pending = resp.get("UnprocessedKeys") or {}
                if not pending:
                    break
                await asyncio.sleep(0.05)
        return out

    async def append_message(self, user_id: str, conversation_id: str, message: dict) -> dict:
        """Allocates the next seq atomically on the conversation row (which also proves
        ownership), then writes the message."""
        from botocore.exceptions import ClientError

        ts = now_ms()
        update = "SET updated_at = :ts ADD message_count :one"
        values = {":ts": ts, ":one": 1}
        if message["role"] == "user":
            update = "SET updated_at = :ts, title = if_not_exists(title, :title) ADD message_count :one"
            values[":title"] = make_title(message["content"])
        try:
            resp = await self._run(
                self.conv.update_item,
                Key={"user_id": user_id, "conversation_id": conversation_id},
                UpdateExpression=update,
                ConditionExpression="attribute_exists(conversation_id)",
                ExpressionAttributeValues=values,
                ReturnValues="UPDATED_NEW",
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
                raise NotFound()
            raise
        seq = int(resp["Attributes"]["message_count"])
        item = {k: v for k, v in message.items() if v is not None}
        # user_id lets the search indexer file the message under its owner without a lookup.
        item.update(conversation_id=conversation_id, user_id=user_id, seq=seq, created_at=ts)
        item = json.loads(json.dumps(item), parse_float=Decimal)  # floats -> Decimal for boto3
        await self._run(self.msgs.put_item, Item=item)
        return _plain(item)


def make_store():
    conv = os.environ.get("CONVERSATIONS_TABLE")
    msgs = os.environ.get("MESSAGES_TABLE")
    if conv and msgs:
        return DynamoStore(conv, msgs, region=os.environ.get("REGION")), "dynamodb"
    return MemoryStore(), "memory"
