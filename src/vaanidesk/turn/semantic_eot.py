"""Semantic end-of-turn detection: "has the caller actually finished?"

Pure silence-based endpointing cuts people off when they pause mid-sentence
("I want to book for... umm... Tuesday"). We look at the words: if the utterance
trails off on a connector/preposition/filler, we wait longer before responding.

Two modes:
  * heuristic - zero latency, bilingual (English + Hindi/Hinglish) word lists
  * llm       - a tiny classification call with a hard timeout, falling back to heuristic
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from vaanidesk.config import TurnCfg
from vaanidesk.turn.text import words

log = logging.getLogger(__name__)

# Utterances ending on these are very likely unfinished.
TRAILING_INCOMPLETE = {
    # English connectors / prepositions / determiners / fillers
    "and", "but", "or", "so", "because", "for", "to", "the", "a", "an", "with", "at", "on", "in",
    "of", "my", "about", "like", "um", "uh", "umm", "uhh", "hmm", "is", "if", "then", "also",
    "actually", "basically", "maybe", "from", "by", "your", "our",
    # Hindi / Hinglish (romanised)
    "aur", "lekin", "par", "toh", "ki", "ke", "ka", "mein", "se", "ko", "matlab",
    "wo", "woh", "jo", "ya", "phir", "kyunki", "ek", "mera", "meri", "mujhe",
    # Hindi (Devanagari)
    "और", "लेकिन", "पर", "तो", "की", "के", "का", "में", "से", "को", "मतलब", "वो", "जो", "या",
    "फिर", "क्योंकि", "एक", "मेरा", "मेरी", "मुझे",
}


@dataclass(slots=True)
class EOTDecision:
    complete: bool
    wait_ms: int
    source: str


class EndOfTurnDetector:
    def __init__(self, cfg: TurnCfg, llm_client=None, prompt_template: str | None = None, model: str = ""):
        self.cfg = cfg
        self.llm = llm_client
        self.prompt_template = prompt_template
        self.model = model

    def heuristic(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        if stripped.endswith((",", "-", "...", "…")):
            return False
        ws = words(stripped)
        if not ws:
            return False
        return ws[-1] not in TRAILING_INCOMPLETE

    async def evaluate(self, text: str) -> EOTDecision:
        complete = self.heuristic(text)
        source = "heuristic"
        if self.cfg.eot_mode == "llm" and self.llm is not None and self.prompt_template:
            try:
                complete = await asyncio.wait_for(
                    self._llm_classify(text), timeout=self.cfg.llm_eot_timeout_ms / 1000
                )
                source = "llm"
            except Exception as e:  # timeout or API error -> keep heuristic result
                log.debug("llm eot fallback: %s", e)
        wait = self.cfg.complete_wait_ms if complete else self.cfg.incomplete_wait_ms
        return EOTDecision(complete=complete, wait_ms=wait, source=source)

    async def _llm_classify(self, text: str) -> bool:
        resp = await self.llm.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": self.prompt_template.format(text=text)}],
            max_tokens=1,
            temperature=0,
        )
        return (resp.choices[0].message.content or "C").strip().upper().startswith("C")
