"""Small text helpers shared by turn-taking logic (works for Latin + Devanagari)."""

from __future__ import annotations

import re

_PUNCT = re.compile(r"[^\w\sऀ-ॿ']+", re.UNICODE)
_DANDA = re.compile(r"[।॥]")  # Hindi full stops


def words(text: str) -> list[str]:
    cleaned = _PUNCT.sub(" ", _DANDA.sub(" ", text.lower()))
    return [w for w in cleaned.split() if w]
