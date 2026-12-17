"""Token estimation and prompt trimming. Pure functions, no I/O.

docs/DESIGN.md, "Estimating a request's tokens":
  input tokens  = ceil(characters of system prompt + trimmed history + new message / 4)
  output tokens = max_tokens (the most the answer can use)
  cost          = input + output, never more than one slot's context

Each past message is first cut to its first `history_msg_tokens` tokens (100 by default),
so one long answer cannot bloat every later prompt. Then history is dropped oldest first
until system + history + new message + max_tokens fits in one llama-server slot
(ctx_size / parallel). The new message is never cut.
"""
import math
from dataclasses import dataclass
from typing import List, Optional

CHARS_PER_TOKEN = 4
# llama-server wraps every message in the chat template (role markers, separators). The
# 4-characters rule does not see those, so trimming keeps this much of the slot free.
TEMPLATE_RESERVE_TOKENS = 64


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


TRUNCATION_MARK = " …"


def clip(text: str, max_tokens: int) -> str:
    """The first `max_tokens` tokens (by the 4-characters rule) of text, cut at a word
    boundary when one is near, with a mark so the model can tell it was cut."""
    limit = max_tokens * CHARS_PER_TOKEN
    if len(text) <= limit:
        return text
    cut = text[:limit - len(TRUNCATION_MARK)]
    space = cut.rfind(" ")
    if space > len(cut) * 0.8:
        cut = cut[:space]
    return cut.rstrip() + TRUNCATION_MARK


class MessageTooLong(Exception):
    """The new message alone does not fit in one slot with room for an answer."""


@dataclass
class Prompt:
    messages: List[dict]        # system + kept history + new user message, ready for llama-server
    input_tokens_est: int       # ceil(all characters / 4)
    max_tokens: int             # possibly reduced so the request fits the slot
    dropped: int                # history messages left out

    @property
    def cost(self) -> int:
        return self.input_tokens_est + self.max_tokens


def build_prompt(
    system_prompt: str,
    history: List[dict],
    new_message: str,
    max_tokens: int,
    slot_ctx: int,
    min_output_tokens: int = 64,
    history_msg_tokens: Optional[int] = None,
) -> Prompt:
    """history: oldest first, each {"role": "user"|"assistant", "content": str}."""
    if history_msg_tokens:
        history = [dict(m, content=clip(m["content"], history_msg_tokens)) for m in history]
    fixed = estimate_tokens(system_prompt) + estimate_tokens(new_message) + TEMPLATE_RESERVE_TOKENS
    room = slot_ctx - fixed
    if room < min_output_tokens:
        raise MessageTooLong()
    # A long message shrinks the answer budget before it is refused outright.
    max_tokens = max(min(max_tokens, room), min_output_tokens)
    budget = room - max_tokens

    kept: List[dict] = []
    for msg in reversed(history):
        cost = estimate_tokens(msg["content"])
        if cost > budget:
            break
        kept.append(msg)
        budget -= cost
    kept.reverse()
    # A transcript must start with a user turn: drop a leading assistant message.
    while kept and kept[0]["role"] != "user":
        kept.pop(0)

    messages = [{"role": "system", "content": system_prompt}]
    messages += [{"role": m["role"], "content": m["content"]} for m in kept]
    messages.append({"role": "user", "content": new_message})
    total_chars = sum(len(m["content"]) for m in messages)
    return Prompt(
        messages=messages,
        input_tokens_est=math.ceil(total_chars / CHARS_PER_TOKEN),
        max_tokens=max_tokens,
        dropped=len(history) - len(kept),
    )
