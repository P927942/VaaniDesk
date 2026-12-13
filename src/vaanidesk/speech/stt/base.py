"""Streaming speech-to-text interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from vaanidesk.pipeline.events import Event


class StreamingSTT(ABC):
    """Push PCM16 audio in; consume Transcript / UtteranceEnd / STTError events out."""

    audio_seconds: float = 0.0  # billed audio, for cost tracking

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def send_audio(self, pcm16: bytes) -> None: ...

    @abstractmethod
    def events(self) -> AsyncIterator[Event]: ...

    async def finalize(self) -> None:
        """Ask the provider to flush pending audio into a final transcript now (optional)."""
        return None

    @abstractmethod
    async def close(self) -> None: ...
