import os
import sys

# Local-dev defaults before main.py reads its environment.
os.environ.setdefault("AUTH_MODE", "off")
os.environ.setdefault("EMIT_METRICS", "false")
os.environ.setdefault("METRICS_POLL_S", "3600")
for var in ("CACHE_ENDPOINT", "REDIS_URL", "CONVERSATIONS_TABLE", "MESSAGES_TABLE"):
    os.environ.pop(var, None)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
