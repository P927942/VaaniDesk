"""Vector stores and retriever (in-memory numpy index, or Postgres pgvector)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from vaanidesk.rag.embeddings import Embedder
from vaanidesk.rag.ingest import Chunk


class VectorStore(ABC):
    @abstractmethod
    async def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]: ...


class InMemoryVectorStore(VectorStore):
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        assert len(chunks) == len(vectors)
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)

    async def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        sims = self.vectors @ query_vec.astype(np.float32)
        top = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in top]

    def save(self, path: str | Path, embedder_name: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "embedder": embedder_name,
            "chunks": [c.as_dict() for c in self.chunks],
            "vectors": self.vectors.round(6).tolist(),
        }, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> tuple[InMemoryVectorStore, str]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in data["chunks"]]
        return cls(chunks, np.array(data["vectors"], dtype=np.float32)), data.get("embedder", "")


class PgVectorStore(VectorStore):
    def __init__(self, session_factory):
        self.sf = session_factory

    async def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        from sqlalchemy import select

        from vaanidesk.db.models import KBChunkRow

        dist = KBChunkRow.embedding.cosine_distance(query_vec.tolist())
        async with self.sf() as s:
            rows = await s.execute(select(KBChunkRow, dist.label("d")).order_by(dist).limit(k))
            return [(Chunk(r.source, r.title, r.text), 1.0 - float(d)) for r, d in rows]


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore, k: int = 3, min_score: float = 0.2):
        self.embedder = embedder
        self.store = store
        self.k = k
        self.min_score = min_score

    async def search(self, query: str) -> list[dict]:
        qv = (await self.embedder.embed([query]))[0]
        hits = await self.store.search(qv, self.k)
        return [
            {"title": c.title, "text": c.text, "score": round(s, 3)}
            for c, s in hits if s >= self.min_score
        ]
