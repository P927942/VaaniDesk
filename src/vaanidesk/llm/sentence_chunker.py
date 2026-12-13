"""Turns an LLM token stream into speakable chunks so TTS can start early.

Waiting for the full LLM reply before speaking adds the whole generation time to
latency. Instead we release text to TTS at sentence boundaries - and for the very
first chunk, at a clause boundary (comma) once it is long enough - so the caller
hears audio after the first few words are generated.

Avoids false splits on "Dr.", "4.30", "e.g." etc.
"""

from __future__ import annotations

import re

_ABBREV = {"dr", "mr", "mrs", "ms", "st", "no", "vs", "eg", "e.g", "i.e", "ie", "sr", "jr", "approx", "rs"}
_SENTENCE_END = set(".!?।")  # includes Hindi danda
_CLAUSE_END = set(",;:")
_WS = re.compile(r"\s+")


class SentenceChunker:
    def __init__(self, first_clause_min_chars: int = 40, max_chars: int = 220):
        self.buf = ""
        self.first_clause_min_chars = first_clause_min_chars
        self.max_chars = max_chars
        self.emitted = 0

    def push(self, text: str) -> list[str]:
        self.buf += text
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            piece, self.buf = self.buf[:cut].strip(), self.buf[cut:]
            if piece:
                out.append(_WS.sub(" ", piece))
                self.emitted += 1
        return out

    def flush(self) -> list[str]:
        piece, self.buf = self.buf.strip(), ""
        if piece:
            self.emitted += 1
            return [_WS.sub(" ", piece)]
        return []

    def _find_cut(self) -> int | None:
        b = self.buf
        for i, ch in enumerate(b):
            # Need to see the following character to know a boundary is real.
            if i + 1 >= len(b):
                break
            nxt = b[i + 1]
            if ch in _SENTENCE_END and nxt.isspace():
                if ch == "." and self._is_false_period(b, i):
                    continue
                return i + 1
            if (
                self.emitted == 0
                and ch in _CLAUSE_END
                and nxt.isspace()
                and i >= self.first_clause_min_chars
            ):
                return i + 1
        if len(b) > self.max_chars:  # runaway sentence: cut at last space
            sp = b.rfind(" ", 0, self.max_chars)
            return sp if sp > 0 else self.max_chars
        return None

    @staticmethod
    def _is_false_period(b: str, i: int) -> bool:
        # Decimals/times like "4.30" never reach here: a cut requires whitespace after the period.
        prev_word = re.findall(r"[\w.]+$", b[:i])
        return bool(prev_word and prev_word[0].lower().rstrip(".") in _ABBREV)
