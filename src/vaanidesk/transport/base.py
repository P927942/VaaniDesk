"""Transport interface: how audio gets in and out of a call (phone, WebRTC, test fake)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from vaanidesk.pipeline.events import Event


class AudioTransport(ABC):
    """Bidirectional audio channel.

    Outbound audio is 8 kHz mu-law. Inbound events are AudioIn (PCM16), MarkPlayed and CallEnded.
    `send_mark` inserts a marker into the playback queue; the transport emits MarkPlayed
    once all audio queued before it has actually been played to the caller. This is how
    we know exactly what the caller heard when they interrupt.
    """

    call_id: str = ""
    caller: str = ""

    @abstractmethod
    async def start(self) -> None:
        """Wait for the call to be established; populate call_id / caller."""

    @abstractmethod
    def events(self) -> AsyncIterator[Event]: ...

    @abstractmethod
    async def send_audio(self, ulaw: bytes) -> None: ...

    @abstractmethod
    async def send_mark(self, name: str) -> None: ...

    @abstractmethod
    async def clear(self) -> None:
        """Drop all audio queued for playback (used on barge-in)."""

    @abstractmethod
    async def hangup(self) -> None: ...

    async def transfer(self, number: str) -> bool:
        """Transfer the call to a human. Returns False if unsupported."""
        return False
