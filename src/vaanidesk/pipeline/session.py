"""State of one agent response (one assistant turn) as it streams to the caller."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from vaanidesk.agent.agent import ControlAction
from vaanidesk.observability.latency import TurnLatency


@dataclass
class Response:
    id: int
    history_checkpoint: int
    user_text: str = ""
    static: bool = False  # greeting / reprompt / goodbye - no LLM involved
    latency: TurnLatency | None = None
    task: asyncio.Task | None = None

    sentences: list[str] = field(default_factory=list)  # text sent to TTS, in order
    audio_ms: list[float] = field(default_factory=list)  # duration of each sentence's audio
    marks_sent: int = 0  # sentences fully sent, with a playback mark after them
    played: int = 0  # sentences the transport confirmed as played
    current_tts_ctx: str | None = None

    audio_started: bool = False
    play_start_ts: float | None = None  # when the currently playing sentence started
    generation_done: bool = False
    tools_ran: bool = False
    pending_control: ControlAction | None = None

    @property
    def complete(self) -> bool:
        return self.generation_done and self.played >= self.marks_sent

    def partial_fraction(self, now: float) -> float:
        """Estimate how much of the currently-playing sentence the caller heard."""
        if self.play_start_ts is None or self.played >= len(self.sentences):
            return 0.0
        elapsed = now - self.play_start_ts
        if self.played < len(self.audio_ms) and self.audio_ms[self.played] > 0:
            return min(elapsed / self.audio_ms[self.played], 1.0)
        # audio for this sentence still streaming: assume ~380 ms per word
        n_words = max(len(self.sentences[self.played].split()), 1)
        return min(elapsed / (n_words * 380.0), 1.0)
