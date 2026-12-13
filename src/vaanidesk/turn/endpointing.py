"""Accumulates STT segments into one user utterance.

Deepgram emits many interim results, then `is_final` segments, then `speech_final`
when it detects end of speech. A single user turn can span several final segments
("I want to book... for tomorrow"), so we join them here.
"""

from __future__ import annotations


class UtteranceBuffer:
    def __init__(self) -> None:
        self._finals: list[str] = []
        self.interim: str = ""
        self.last_language: str | None = None

    def add_interim(self, text: str) -> None:
        self.interim = text

    def add_final(self, text: str, language: str | None = None) -> None:
        if text.strip():
            self._finals.append(text.strip())
        self.interim = ""
        if language:
            self.last_language = language

    @property
    def text(self) -> str:
        return " ".join(self._finals).strip()

    @property
    def text_with_interim(self) -> str:
        return " ".join([*self._finals, self.interim]).strip()

    def has_content(self) -> bool:
        return bool(self.text)

    def restore(self, text: str) -> None:
        """Put back a turn we rolled back (user kept talking before the agent spoke)."""
        if text:
            self._finals.insert(0, text)

    def take(self) -> str:
        t = self.text
        self._finals.clear()
        self.interim = ""
        return t
