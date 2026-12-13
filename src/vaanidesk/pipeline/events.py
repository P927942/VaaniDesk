"""Typed events flowing through the call pipeline.

All asynchronous sources (transport, STT, VAD, timers) publish into ONE queue,
and the orchestrator consumes them sequentially. This removes race conditions
between e.g. "user started talking" and "agent finished a sentence".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from vaanidesk.utils.clock import mono_ms


@dataclass(slots=True)
class Event:
    ts: float = field(default_factory=mono_ms, kw_only=True)


# ---------- transport ----------
@dataclass(slots=True)
class CallStarted(Event):
    call_id: str
    caller: str = ""


@dataclass(slots=True)
class AudioIn(Event):
    pcm16: bytes  # 8 kHz mono PCM16


@dataclass(slots=True)
class MarkPlayed(Event):
    name: str


@dataclass(slots=True)
class CallEnded(Event):
    reason: str = "hangup"


# ---------- VAD ----------
class VADKind(StrEnum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


@dataclass(slots=True)
class VADEvent(Event):
    kind: VADKind


# ---------- STT ----------
@dataclass(slots=True)
class Transcript(Event):
    text: str
    is_final: bool
    speech_final: bool = False
    language: str | None = None


@dataclass(slots=True)
class UtteranceEnd(Event):
    pass


@dataclass(slots=True)
class STTError(Event):
    message: str


# ---------- internal ----------
@dataclass(slots=True)
class Tick(Event):
    pass


@dataclass(slots=True)
class CommitTurn(Event):
    generation: int  # guards against stale timers


@dataclass(slots=True)
class ResponseFinished(Event):
    response_id: int
