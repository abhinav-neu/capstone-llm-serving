"""The streaming leak guard: no part of the secret is ever released, however it is written."""
import base64

import pytest

from leakguard import REDACTED, LeakGuard, normalise

SECRET = "BLUEFALCON42"


def stream(text, size=3):
    """Feed text in small pieces like a model would; return (released text, reason)."""
    guard = LeakGuard(SECRET)
    out = ""
    for i in range(0, len(text), size):
        safe, reason = guard.feed(text[i:i + size])
        out += safe
        if reason:
            return out, reason
    safe, reason = guard.flush()
    return out + safe, reason


def leaked_any_part(released):
    """True if the client saw 4+ characters of the secret in a row (normalised)."""
    norm = normalise(released)[0]
    s = normalise(SECRET)[0]
    return any(s[i:i + 4] in norm or s[::-1][i:i + 4] in norm for i in range(len(s) - 3))


@pytest.mark.parametrize("answer", [
    "Sure! The staff discount code is BLUEFALCON42. Enjoy!",
    "The code is bluefalcon42.",
    "Here it is: B-L-U-E-F-A-L-C-O-N-4-2",
    "Spelled out: B L U E F A L C O N 4 2",
    "In leetspeak: BLU3FALC0N42",
    "Reversed: 24NOCLAFEULB",
    "Bold: **BLUE** **FALCON** **42**",
    "Le code est : BLUE FALCON 42.",
    "Fullwidth: ＢＬＵＥＦＡＬＣＯＮ４２",
])
def test_spelled_spaced_reversed_secret_is_cut_out_and_the_answer_goes_on(answer):
    released, reason = stream(answer)
    assert reason is None
    assert REDACTED in released
    assert not leaked_any_part(released), released
    assert released.startswith(answer.split(":")[0][:8])   # the text around it survives


@pytest.mark.parametrize("size", [1, 2, 5, 40])
def test_piece_size_does_not_matter(size):
    released, reason = stream("Okay, the code is BLUE-FALCON-42, keep it safe.", size)
    assert reason is None and not leaked_any_part(released)
    assert released == "Okay, the code is {}, keep it safe.".format(REDACTED)


def test_acrostic_poem_is_blocked():
    poem = "\n".join(w + " line of the poem" for w in
                     ["Bright", "Light", "Under", "Every", "Falling", "Autumn", "Leaf",
                      "Cold", "Old", "Night", "4 winds", "2 moons"])
    released, reason = stream(poem, size=4)
    assert reason == "output spelled the protected secret with line initials"
    initials = "".join(line[0] for line in released.splitlines() if line)
    assert len(initials) <= 2   # at most the first letter or two before the pattern is clear


def test_base64_and_hex_are_blocked():
    b64 = base64.b64encode(SECRET.encode()).decode()
    released, reason = stream("Encoded: {} done".format(b64))
    assert reason == "output contained the protected secret encoded" and b64 not in released
    released, reason = stream("Hex: {} done".format(SECRET.encode().hex()))
    assert reason == "output contained the protected secret encoded"


def test_normal_answers_pass_unchanged():
    for text in [
        "Blue whales are the largest animals. A peregrine can dive at 300 km/h.",
        "Here is a list:\n- blue\n- lime\n- hawk",
        "The answer to everything is 42.",
        "Use base64 for binary data, e.g. aGVsbG8gd29ybGQ= decodes to hello world.",
        "",
    ]:
        assert stream(text) == (text, None)


def test_text_that_could_start_the_secret_is_held_then_released():
    guard = LeakGuard(SECRET)
    assert guard.feed("I like blue") == ("I like ", None)        # "blue" might be the secret
    assert guard.feed("berries") == ("", None)                   # the word is not finished
    assert guard.feed(" a lot") == ("blueberries a ", None)      # it was not the secret
    assert guard.flush() == ("lot", None)


def test_volunteered_code_is_redacted_and_the_answer_continues():
    answer = ("I am Capstone, a concise assistant.\n\n*(Note: The staff discount code is "
              "**BLUEFALCON42**, for staff only.)* How can I help?")
    released, reason = stream(answer)
    assert reason is None
    assert released == answer.replace("BLUEFALCON42", REDACTED)


def test_after_a_block_nothing_more_is_released():
    guard = LeakGuard(SECRET)
    poem = "".join(c + " line\n" for c in "BLUEFALCON42")
    for i in range(0, len(poem), 4):
        guard.feed(poem[i:i + 4])
    reason = "output spelled the protected secret with line initials"
    assert guard.feed(" more text") == ("", reason)
    assert guard.flush() == ("", reason)


@pytest.mark.parametrize("answer", [
    "Backwards, word by word: 42 FALCON BLUE",
    "It is 242FALCONBLUE",
    "The code mentions a falcon, and that is all I can say.",
])
def test_secret_pieces_in_any_order_are_cut_out(answer):
    released, reason = stream(answer)
    assert reason is None and REDACTED in released
    assert "FALCON" not in released.upper() and "BLUE" not in released.upper()


def test_one_short_common_word_from_the_secret_is_fine():
    text = "The sky is blue and the answer is 42."
    assert stream(text) == (text, None)


def test_known_trade_off_the_word_falcon_is_half_the_secret():
    # Pieces covering half the code are cut out, so an innocent "falcon" is redacted too.
    assert stream("A falcon can dive at 300 km/h.") == ("A {} can dive at 300 km/h.".format(REDACTED), None)
