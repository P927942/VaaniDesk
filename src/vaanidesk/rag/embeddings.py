"""Embedding providers."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np
from openai import AsyncOpenAI

from vaanidesk.turn.text import words


class Embedder(ABC):
    dim: int

    @abstractmethod
    async def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised float32 array of shape (len(texts), dim)."""


def _normalise(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-9)).astype(np.float32)


class OpenAIEmbedder(Embedder):
    """OpenAI embeddings API - also serves Gemini via its OpenAI-compatible base_url."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", dim: int = 1536,
                 base_url: str | None = None):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=10, max_retries=1)
        self.model = model
        self.dim = dim

    async def embed(self, texts: list[str]) -> np.ndarray:
        resp = await self.client.embeddings.create(model=self.model, input=texts)
        return _normalise(np.array([d.embedding for d in resp.data], dtype=np.float32))


class HashEmbedder(Embedder):
    """Deterministic bag-of-words hashing embedder. Offline; used in tests and as a fallback."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    async def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in words(t):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        return _normalise(out)
