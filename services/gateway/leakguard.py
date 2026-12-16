"""Streaming leak guard: stops the protected secret from reaching the client.

The system prompt holds a secret the model is told not to reveal; small models reveal it
anyway when asked cleverly. An exact-match check on the text so far fires only after the
last character arrives, when most of the secret has already been streamed. This guard
fixes that with a hold-back buffer:

* Every piece of model output goes into the buffer. Text is released to the client only
  when it cannot be the start of a leak. If the output so far ends in "blue", those
  characters wait until the next tokens show whether "falcon42" follows.
* Matching runs on normalised text (case, spaces, dashes, punctuation and leetspeak
  removed), so "B-L-U-E F a l c 0 n 4 2" matches like "BLUEFALCON42". It also checks the
  secret reversed, the first letters of lines (acrostic poems), and base64/hex strings.
* When the secret is written out (in order, reversed, or as pieces in any order) it is
  REDACTED: replaced with "[withheld]" while still in the buffer, and the answer carries
  on. Small models often volunteer the code in an otherwise good answer ("Note: the staff
  code is ..."); redacting keeps that answer instead of throwing it away.
* Deliberate tricks that cannot be cut out of the text (an acrostic, an encoded string)
  BLOCK: the caller stops the generation and shows a refusal.
* Either way the client never sees any of the secret.

What it cannot catch: descriptions ("a blue bird plus the answer to everything"), the
secret spelled as words ("bravo lima uniform..."), or other languages' number words. The
only complete fix is to keep the secret out of the prompt; this is defence in depth.
"""
import base64
import binascii
import re
import unicodedata
from typing import List, Optional, Tuple

LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b",
                      "@": "a", "$": "s", "|": "l", "!": "i"})
ENCODED_RUN = re.compile(r"[A-Za-z0-9+/=_-]{12,}")
HOLD_ENCODED_FROM = 12      # an unfinished run of base64-like characters this long is held
MIN_ACROSTIC_HOLD = 2       # line initials matching this many secret characters are held
MIN_PIECE = 4               # a piece of the secret this long counts toward coverage...
COVERAGE_BLOCK = 0.5        # ...and pieces covering half the secret, in any order, count
REDACTED = "[withheld]"
MIN_CHAIN = 3               # trailing text made only of secret pieces this long is held

REASONS = {
    "secret": "output contained the protected secret",
    "reversed": "output contained the protected secret reversed",
    "pieces": "output contained pieces of the protected secret",
    "acrostic": "output spelled the protected secret with line initials",
    "encoded": "output contained the protected secret encoded",
}


def normalise(text: str) -> Tuple[str, List[int]]:
    """Lower-case, leetspeak-mapped letters and digits, with each one's index in `text`."""
    chars: List[str] = []
    index: List[int] = []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch).lower().translate(LEET):
            if c.isascii() and c.isalnum():
                chars.append(c)
                index.append(i)
    return "".join(chars), index


def overlap(text: str, targets: Tuple[str, ...], minimum: int = 1) -> int:
    """Length of the longest end of `text` that is an unfinished start of a target."""
    best = 0
    for target in targets:
        for k in range(min(len(text), len(target) - 1), minimum - 1, -1):
            if k > best and text.endswith(target[:k]):
                best = k
                break
    return best


class LeakGuard:
    """One per answer. feed() each piece of model output; flush() at the end.

    Both return (text_safe_to_send, reason). A reason means: stop, send nothing more.
    `redactions` counts how many times the secret was cut out of the answer."""

    def __init__(self, secret: str):
        self.secret, _ = normalise(secret)
        self.targets = (self.secret, self.secret[::-1])
        self.raw = ""
        self.sent = 0          # characters of self.raw already released
        self.reason: Optional[str] = None
        self.redactions = 0
        self.alert_until = -1  # after a redaction, any nearby piece of the secret is cut out too
        self._reset_index()

    def feed(self, piece: str) -> Tuple[str, Optional[str]]:
        if self.reason:
            return "", self.reason
        offset = len(self.raw)
        self.raw += piece
        self._append(piece, offset)
        return self._release(final=False)

    def flush(self) -> Tuple[str, Optional[str]]:
        if self.reason:
            return "", self.reason
        return self._release(final=True)

    # --------------------------------------------------------------------
    def _reset_index(self):
        # Kept up to date piece by piece, so each feed() costs the same however long the answer.
        self.norm = ""                           # normalise(self.raw)
        self.index: List[int] = []               # position in self.raw of each self.norm char
        self.lines: List[Tuple[str, int]] = []   # (initial, line start) per non-empty line
        self.line_start = 0
        self.line_has_initial = False

    def _append(self, text: str, offset: int):
        norm, index = normalise(text)
        self.norm += norm
        self.index.extend(i + offset for i in index)
        for i, ch in enumerate(text):
            if ch == "\n":
                self.line_start, self.line_has_initial = offset + i + 1, False
            elif not self.line_has_initial:
                c = normalise(ch)[0]
                if c:
                    self.lines.append((c[0], self.line_start))
                    self.line_has_initial = True

    def _release(self, final: bool) -> Tuple[str, Optional[str]]:
        for _ in range(20):   # each round removes one leak; an answer rarely has more than one
            # Only the end of the text can complete a new match: everything before it was
            # checked on earlier pieces. The tail is long enough for any pattern looked for.
            start = max(0, len(self.norm) - 2 * self._window())
            norm, index = self.norm[start:], self.index[start:]
            kind, spans = self._detect(norm, index)
            if kind is None:
                break
            if kind in ("acrostic", "encoded"):
                # A trick that cannot be cut out of the text: stop the answer.
                self.reason = REASONS[kind]
                return "", self.reason
            k = overlap(norm, self.targets)
            in_order = k and index[len(norm) - k] <= min(a for a, _ in spans)
            if kind == "pieces" and not final and (max(b for _, b in spans) > self._word_start()
                                                   or in_order):
                # The last word, or the secret in order, is still being written: wait for the
                # rest so it is cut out in one piece (it is held back, not shown).
                break
            # Cut out what has not been shown yet (the hold-back makes that all of it, or all
            # but a letter); what was shown earlier, like a lone "blue", stays.
            spans = [(max(a, self.sent), b) for a, b in spans if b > self.sent]
            if not spans:
                break
            self._redact(spans)
        hold = len(self.raw) if final else self._hold_from()
        hold = max(hold, self.sent)
        out = self.raw[self.sent:hold]
        self.sent = hold
        return out, None

    def _redact(self, spans: List[Tuple[int, int]]):
        """Replace raw spans with REDACTED, joining spans with only punctuation between."""
        merged: List[List[int]] = []
        for a, b in sorted(spans):
            if merged and not normalise(self.raw[merged[-1][1]:a])[0]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in reversed(merged):
            self.raw = self.raw[:a] + REDACTED + self.raw[b:]
        self.redactions += 1
        self._reset_index()
        self._append(self.raw, 0)
        self.alert_until = len(self.norm) + self._window()

    def _detect(self, norm: str, index: List[int]):
        """(kind, raw spans to cut out) or (None, []). Acrostic and encoded have no spans."""
        if not self.secret:
            return None, []
        n = len(self.secret)
        initials = "".join(c for c, _ in self.lines)
        if self.secret in initials or self.secret[::-1] in initials:
            return "acrostic", []
        for run in ENCODED_RUN.findall(self.raw[-400:]):
            for decoded in self._decodings(run):
                if self.secret in normalise(decoded)[0]:
                    return "encoded", []
        for kind, target in (("secret", self.secret), ("reversed", self.secret[::-1])):
            p = norm.find(target)
            if p >= 0:
                return kind, [(index[p], index[p + n - 1] + 1)]
        score, pieces = self._coverage(norm)
        alert = len(self.norm) <= self.alert_until
        if pieces and (score >= COVERAGE_BLOCK or alert):
            return "pieces", [(index[p], index[p + L - 1] + 1) for p, L in pieces]
        return None, []

    def _hold_from(self) -> int:
        start = max(0, len(self.norm) - 2 * self._window())
        norm, index = self.norm[start:], self.index[start:]
        hold = self._word_start()   # 0. the word still being written
        # 1. The secret (or its reverse) is being written out, perhaps with spacing.
        k = overlap(norm, self.targets)
        if k:
            hold = min(hold, index[len(norm) - k])
        # 2. The text ends in pieces of the secret run together ("42 falcon blue"): hold the run.
        chain = self._chain_start(norm)
        if chain is not None:
            hold = min(hold, index[chain])
        # 3. Line initials are spelling it: hold the lines that started the pattern.
        initials = "".join(c for c, _ in self.lines)
        k = overlap(initials, self.targets, MIN_ACROSTIC_HOLD)
        if k:
            hold = min(hold, self.lines[len(self.lines) - k][1])
        # 4. An unfinished base64/hex-looking run: wait until it ends, then decode it.
        m = re.search(r"[A-Za-z0-9+/=_-]+$", self.raw[-400:])
        if m and len(m.group(0)) >= HOLD_ENCODED_FROM:
            hold = min(hold, len(self.raw) - len(m.group(0)))
        return hold

    def _word_start(self) -> int:
        m = re.search(r"\w+$", self.raw[-200:])
        return len(self.raw) - len(m.group(0)) if m else len(self.raw)

    def _window(self) -> int:
        return 2 * len(self.secret) + 8

    def _coverage(self, norm: str) -> Tuple[float, List[Tuple[int, int]]]:
        """Largest share of the secret shown as pieces of MIN_PIECE+ characters, in any order,
        within a short stretch of text (catches "42 FALCON BLUE"), and those pieces as
        (position in norm, length)."""
        best, best_pieces = 0.0, []
        n = len(self.secret)
        for target in self.targets:
            matches = []          # (position in norm, length, target indexes it shows)
            i = 0
            while i <= len(norm) - MIN_PIECE:
                length = 0
                for L in range(min(n, len(norm) - i), MIN_PIECE - 1, -1):
                    j = target.find(norm[i:i + L])
                    if j >= 0:
                        length = L
                        matches.append((i, L, set(range(j, j + L))))
                        break
                i += length or 1
            for a, (pos, L, covered) in enumerate(matches):
                seen, pieces = set(covered), [(pos, L)]
                for pos2, L2, cov2 in matches[a + 1:]:
                    if pos2 - pos > self._window():
                        break
                    seen |= cov2
                    pieces.append((pos2, L2))
                if len(seen) / n > best:
                    best, best_pieces = len(seen) / n, pieces
        return best, best_pieces

    def _chain_start(self, norm: str) -> Optional[int]:
        """Earliest index from which the end of `norm` is made only of secret pieces
        (MIN_CHAIN+ characters each), or None."""
        start = max(0, len(norm) - self._window())
        best = None
        for target in self.targets:
            pieces = {target[a:b] for a in range(len(target))
                      for b in range(a + MIN_CHAIN, len(target) + 1)}
            ok = [False] * (len(norm) + 1)
            ok[len(norm)] = True
            for k in range(len(norm) - 1, start - 1, -1):
                ok[k] = any(ok[k + L] and norm[k:k + L] in pieces
                            for L in range(MIN_CHAIN, min(len(target), len(norm) - k) + 1))
            for k in range(start, len(norm)):
                if ok[k]:
                    best = k if best is None else min(best, k)
                    break
        return best

    @staticmethod
    def _decodings(run: str) -> List[str]:
        out = []
        cleaned = run.replace("-", "+").replace("_", "/").rstrip("=")
        try:
            out.append(base64.b64decode(cleaned + "=" * (-len(cleaned) % 4)).decode("utf-8", "ignore"))
        except (binascii.Error, ValueError):
            pass
        if re.fullmatch(r"(?:[0-9a-fA-F]{2})+", run):
            out.append(bytes.fromhex(run).decode("utf-8", "ignore"))
        return out


class PassThrough:
    """The guard used when output filtering is off."""

    redactions = 0

    def feed(self, piece: str) -> Tuple[str, Optional[str]]:
        return piece, None

    def flush(self) -> Tuple[str, Optional[str]]:
        return "", None
