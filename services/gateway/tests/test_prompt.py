import pytest

from prompt import TEMPLATE_RESERVE_TOKENS, MessageTooLong, build_prompt, estimate_tokens


def turn(role, chars):
    return {"role": role, "content": "x" * chars}


def test_estimate_is_one_token_per_four_chars_rounded_up():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("x" * 2000) == 500


def test_cost_is_input_estimate_plus_max_tokens():
    p = build_prompt("s" * 40, [], "hello world!", max_tokens=200, slot_ctx=2048)
    assert p.input_tokens_est == (40 + 12) // 4
    assert p.cost == p.input_tokens_est + 200
    assert [m["role"] for m in p.messages] == ["system", "user"]


def test_history_dropped_oldest_first_to_fit_the_slot():
    # 10 turns of 400 chars = 100 tokens each; slot leaves room for only some of them.
    history = [turn("user" if i % 2 == 0 else "assistant", 400) for i in range(10)]
    p = build_prompt("", history, "hi", max_tokens=512, slot_ctx=1024)
    room = 1024 - TEMPLATE_RESERVE_TOKENS - estimate_tokens("hi") - 512
    kept = p.messages[1:-1]
    assert sum(estimate_tokens(m["content"]) for m in kept) <= room
    assert p.dropped == 10 - len(kept)
    assert kept == history[len(history) - len(kept):]  # the newest ones survive
    assert p.cost <= 1024


def test_kept_history_never_starts_with_an_assistant_turn():
    history = [turn("user", 4000), turn("assistant", 40), turn("user", 40), turn("assistant", 40)]
    p = build_prompt("", history, "hi", max_tokens=100, slot_ctx=400)
    assert p.messages[1]["role"] == "user"


def test_long_message_shrinks_max_tokens_before_refusing():
    p = build_prompt("", [], "x" * 4 * 1800, max_tokens=512, slot_ctx=2048)
    assert p.max_tokens < 512
    assert p.cost <= 2048


def test_message_that_cannot_fit_is_refused():
    with pytest.raises(MessageTooLong):
        build_prompt("", [], "x" * 4 * 2048, max_tokens=512, slot_ctx=2048)


def test_each_past_message_is_cut_to_its_first_100_tokens():
    from prompt import TRUNCATION_MARK
    long_answer = "word " * 400                     # about 500 tokens
    history = [{"role": "user", "content": "Write an essay"},
               {"role": "assistant", "content": long_answer}]
    p = build_prompt("sys", history, "continue", 512, 4096, history_msg_tokens=100)
    past = p.messages[2]["content"]
    assert past.endswith(TRUNCATION_MARK)
    assert len(past) <= 100 * 4
    assert p.messages[1]["content"] == "Write an essay"        # short messages are untouched
    assert p.messages[-1]["content"] == "continue"             # the new message is never cut
    assert p.input_tokens_est < 160                            # not ~520 with the whole essay


def test_history_clipping_off_keeps_whole_messages():
    history = [{"role": "user", "content": "x " * 300}]
    p = build_prompt("sys", history, "next", 64, 4096, history_msg_tokens=0)
    assert p.messages[1]["content"] == "x " * 300
