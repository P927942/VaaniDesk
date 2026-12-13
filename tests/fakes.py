"""Deterministic fakes for every external dependency, so the full pipeline runs offline."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from vaanidesk.llm.client import LLMClient, LLMEvent, TextDelta, ToolCallRequest, Usage
from vaanidesk.pipeline.events import CallEnded, Event, MarkPlayed
from vaanidesk.speech.stt.base import StreamingSTT
from vaanidesk.speech.tts.base import StreamingTTS
from vaanidesk.transport.base import AudioTransport


class FakeTransport(AudioTransport):
    """Plays queued audio in (scaled) real time and echoes marks when audio 'finishes', like Twilio."""

    def __init__(self, playback_speed: float = 1.0):
        self.call_id = "CA-test"
        self.caller = "+919812345678"
        self.inbound: asyncio.Queue[Event | None] = asyncio.Queue()
        self.sent_audio = bytearray()
        self.marks_sent: list[str] = []
        self.marks_played: list[str] = []
        self.clears = 0
        self.hung_up = False
        self.transferred_to: str | None = None
        self.speed = playback_speed
        self._play_until = 0.0
        self._pending: dict[str, asyncio.TimerHandle] = {}

    async def start(self) -> None:
        return None

    async def events(self) -> AsyncIterator[Event]:
        while True:
            ev = await self.inbound.get()
            if ev is None:
                return
            yield ev

    async def send_audio(self, ulaw: bytes) -> None:
        loop = asyncio.get_running_loop()
        now = loop.time()
        self._play_until = max(self._play_until, now) + len(ulaw) / 8000.0 * self.speed
        self.sent_audio.extend(ulaw)

    async def send_mark(self, name: str) -> None:
        loop = asyncio.get_running_loop()
        self.marks_sent.append(name)
        delay = max(0.0, self._play_until - loop.time())

        def played() -> None:
            self._pending.pop(name, None)
            self.marks_played.append(name)
            self.inbound.put_nowait(MarkPlayed(name=name))

        self._pending[name] = loop.call_later(delay, played)

    async def clear(self) -> None:
        self.clears += 1
        self._play_until = 0.0
        for name, handle in list(self._pending.items()):  # Twilio echoes cleared marks
            handle.cancel()
            self.inbound.put_nowait(MarkPlayed(name=name))
        self._pending.clear()

    async def hangup(self) -> None:
        self.hung_up = True
        self.inbound.put_nowait(CallEnded(reason="agent_hangup"))

    async def transfer(self, number: str) -> bool:
        self.transferred_to = number
        return bool(number)


class FakeSTT(StreamingSTT):
    def __init__(self) -> None:
        self.q: asyncio.Queue[Event | None] = asyncio.Queue()
        self.audio_seconds = 0.0

    async def start(self) -> None:
        return None

    async def send_audio(self, pcm16: bytes) -> None:
        self.audio_seconds += len(pcm16) / 16000

    async def events(self) -> AsyncIterator[Event]:
        while True:
            ev = await self.q.get()
            if ev is None:
                return
            yield ev

    async def close(self) -> None:
        self.q.put_nowait(None)


class FakeTTS(StreamingTTS):
    """Each sentence -> `chunks` x 100 ms of mu-law silence, produced with a small TTFB."""

    def __init__(self, chunks: int = 3, ttfb_s: float = 0.01):
        self.chunks = chunks
        self.ttfb_s = ttfb_s
        self.cancelled: set[str] = set()
        self.spoken: list[str] = []
        self.characters = 0

    async def start(self) -> None:
        return None

    async def synthesize(self, text: str, context_id: str, language: str | None = None) -> AsyncIterator[bytes]:
        self.spoken.append(text)
        self.characters += len(text)
        await asyncio.sleep(self.ttfb_s)
        for _ in range(self.chunks):
            if context_id in self.cancelled:
                return
            yield b"\xff" * 800
            await asyncio.sleep(0)

    async def cancel(self, context_id: str) -> None:
        self.cancelled.add(context_id)

    async def close(self) -> None:
        return None


class FakeVAD:
    """The orchestrator calls process() per frame; tests inject VADEvents directly instead."""

    speaking = False

    def process(self, pcm16: bytes, ts: float):
        return None


class ScriptedLLM(LLMClient):
    """Returns scripted rounds. Each round: list of str (text tokens) or ToolCallRequest."""

    def __init__(self, rounds: list[list], token_delay_s: float = 0.0, first_token_delay_s: float = 0.0):
        self.rounds = list(rounds)
        self.token_delay_s = token_delay_s
        self.first_token_delay_s = first_token_delay_s
        self.calls: list[list[dict]] = []

    async def stream_chat(self, messages: list[dict], tools: list[dict] | None = None) -> AsyncIterator[LLMEvent]:
        self.calls.append([dict(m) for m in messages])
        script = self.rounds.pop(0) if self.rounds else []
        await asyncio.sleep(self.first_token_delay_s)
        for item in script:
            if isinstance(item, ToolCallRequest):
                yield item
            else:
                yield TextDelta(item)
                await asyncio.sleep(self.token_delay_s)
        yield Usage(100, 20)


class ScriptedCaller:
    """Stand-in for the LLM caller simulator in eval-runner tests."""

    def __init__(self, lines: list[str]):
        self.lines = list(lines)
        self.heard: list[str] = []

    def hear(self, text: str) -> None:
        self.heard.append(text)

    async def speak(self) -> tuple[str, bool]:
        if not self.lines:
            return "", True
        line = self.lines.pop(0)
        return line.replace("[END]", "").strip(), "[END]" in line
