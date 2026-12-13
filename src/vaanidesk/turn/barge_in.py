"""Barge-in (interruption) detection while the agent is speaking.

Naive barge-in stops the agent on ANY sound, which makes it unusable: coughs,
background TV, and backchannels like "haan", "okay", "uh-huh" would all cut it off.

Decision rules, evaluated on every tick / transcript while the caller talks over the agent:
  1. Speech shorter than `min_speech_ms`             -> ignore (cough, click).
  2. Explicit stop word ("wait", "ruko", "stop")      -> interrupt immediately.
  3. Transcript is only backchannel words             -> ignore.
  4. >= `confirm_words` real words, or a FINAL transcript
     with at least one real word ("Tuesday")         -> interrupt.
  5. Sustained speech >= `force_after_ms`, no words yet -> interrupt (STT is lagging).
"""

from __future__ import annotations

from dataclasses import dataclass

from vaanidesk.config import BargeInCfg
from vaanidesk.turn.text import words

BACKCHANNELS = {
    "ok", "okay", "k", "yes", "yeah", "yep", "yup", "right", "sure", "mhm", "mm", "hmm", "uh", "huh",
    "uhhuh", "uh-huh", "alright", "got", "it", "fine", "cool", "great", "thanks", "thank", "you",
    "haan", "han", "haa", "ha", "ji", "achha", "acha", "accha", "theek", "thik", "hai", "sahi",
    "हाँ", "हां", "जी", "अच्छा", "ठीक", "है", "सही", "हम्म",
}
STOP_WORDS = {"wait", "stop", "sorry", "hold", "no", "nahi", "nahin", "ruko", "ruk", "suniye", "excuse",
              "रुको", "रुकिए", "नहीं", "सुनिए"}


@dataclass(slots=True)
class BargeInDecision:
    interrupt: bool
    reason: str = ""


class BargeInDetector:
    def __init__(self, cfg: BargeInCfg):
        self.cfg = cfg
        self.speech_start: float | None = None

    @property
    def active(self) -> bool:
        return self.speech_start is not None

    def on_speech_start(self, ts: float) -> None:
        self.speech_start = ts

    def on_speech_end(self) -> None:
        self.speech_start = None

    def reset(self) -> None:
        self.speech_start = None

    def check(self, now: float, text: str, is_final: bool = False) -> BargeInDecision:
        if self.speech_start is None:
            return BargeInDecision(False)
        elapsed = now - self.speech_start
        if elapsed < self.cfg.min_speech_ms:
            return BargeInDecision(False)
        ws = words(text)
        if any(w in STOP_WORDS for w in ws):
            return BargeInDecision(True, "stop_word")
        content = [w for w in ws if w not in BACKCHANNELS]
        if ws and not content:
            return BargeInDecision(False, "backchannel")
        if len(content) >= self.cfg.confirm_words:
            return BargeInDecision(True, "words")
        if content and is_final:  # a finished one-word answer like "Tuesday" is a real turn
            return BargeInDecision(True, "final_word")
        if not ws and elapsed >= self.cfg.force_after_ms:
            return BargeInDecision(True, "sustained_speech")
        if content and elapsed >= self.cfg.force_after_ms:
            return BargeInDecision(True, "sustained_words")
        return BargeInDecision(False)
