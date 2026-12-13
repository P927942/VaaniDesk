"""Streaming, cancellable text-to-speech interface."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def detect_tts_language(text: str, default: str = "en") -> str:
    """Pick the TTS language per sentence: Hindi if the sentence contains Devanagari."""
    return "hi" if _DEVANAGARI.search(text) else default


class StreamingTTS(ABC):
    """Synthesize text to 8 kHz mu-law audio chunks, streamed as they are produced."""

    characters: int = 0  # billed characters, for cost tracking

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    def synthesize(self, text: str, context_id: str, language: str | None = None) -> AsyncIterator[bytes]:
        """Yield mu-law audio chunks for `text`. Must stop promptly when cancel(context_id) is called."""

    @abstractmethod
    async def cancel(self, context_id: str) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...
