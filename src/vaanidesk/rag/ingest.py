"""Chunk knowledge-base markdown by headings and build an index."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

_HEADING = re.compile(r"^(#{1,3})\s+(.*)$")


@dataclass
class Chunk:
    source: str
    title: str
    text: str

    def as_dict(self) -> dict:
        return asdict(self)


def chunk_markdown(md: str, source: str, max_chars: int = 700) -> list[Chunk]:
    """Split on headings; each chunk keeps its heading path as title for better retrieval."""
    chunks: list[Chunk] = []
    path: list[str] = []
    body: list[str] = []

    def flush() -> None:
        text = "\n".join(body).strip()
        if not text:
            return
        title = " > ".join(path) or source
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        cur = ""
        for p in paragraphs:
            if cur and len(cur) + len(p) > max_chars:
                chunks.append(Chunk(source, title, cur.strip()))
                cur = ""
            cur += p + "\n\n"
        if cur.strip():
            chunks.append(Chunk(source, title, cur.strip()))

    for line in md.splitlines():
        m = _HEADING.match(line)
        if m:
            flush()
            body = []
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2).strip()]
        else:
            body.append(line)
    flush()
    return chunks


def load_documents(folder: str | Path) -> list[Chunk]:
    out: list[Chunk] = []
    for p in sorted(Path(folder).glob("**/*.md")):
        out.extend(chunk_markdown(p.read_text(encoding="utf-8"), p.name))
    return out
