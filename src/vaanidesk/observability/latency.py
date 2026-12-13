"""Per-turn latency breakdown.

Voice-to-voice latency = time from when the caller STOPPED speaking (VAD speech end,
back-dated to the start of silence) to when the first byte of reply audio left our
server. It excludes telephony network + jitter buffer (~100-200 ms on PSTN), which we
cannot observe server-side; docs/latency.md explains this honestly.

Stages:
  endpointing   user_speech_end   -> stt_final        (STT decides the utterance ended)
  eot_wait      stt_final         -> turn_commit      (semantic end-of-turn grace)
  llm_ttft      turn_commit       -> llm_first_token
  first_chunk   llm_first_token   -> first_sentence   (sentence chunker)
  tts_ttfb      first_sentence    -> first_audio      (TTS time-to-first-byte)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

STAGES = [
    ("endpointing", "user_speech_end", "stt_final"),
    ("eot_wait", "stt_final", "turn_commit"),
    ("llm_ttft", "turn_commit", "llm_first_token"),
    ("first_chunk", "llm_first_token", "first_sentence"),
    ("tts_ttfb", "first_sentence", "first_audio"),
]


@dataclass
class TurnLatency:
    turn: int
    user_text: str = ""
    user_speech_end: float | None = None
    stt_final: float | None = None
    turn_commit: float | None = None
    llm_first_token: float | None = None
    first_sentence: float | None = None
    first_audio: float | None = None
    used_tools: bool = False
    filler_used: bool = False
    interrupted: bool = False

    def mark(self, name: str, ts: float, overwrite: bool = False) -> None:
        if overwrite or getattr(self, name) is None:
            setattr(self, name, ts)

    @property
    def voice_to_voice_ms(self) -> float | None:
        start = self.user_speech_end if self.user_speech_end is not None else self.stt_final
        if start is None or self.first_audio is None:
            return None
        return max(self.first_audio - start, 0.0)

    def stages(self) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for name, a, b in STAGES:
            va, vb = getattr(self, a), getattr(self, b)
            out[name] = round(vb - va, 1) if va is not None and vb is not None else None
        return out

    def summary(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k in ("turn", "user_text", "used_tools", "filler_used",
                                                             "interrupted")}
        v2v = self.voice_to_voice_ms
        d["voice_to_voice_ms"] = round(v2v, 1) if v2v is not None else None
        d["stages_ms"] = self.stages()
        return d


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 1)
