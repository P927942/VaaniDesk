"""Build the knowledge-base index.

    python scripts/ingest_kb.py                 # provider embeddings (OpenAI or Gemini, per settings) -> JSON index
    python scripts/ingest_kb.py --offline       # hashing embedder, no API key needed
    python scripts/ingest_kb.py --postgres      # write chunks + vectors into pgvector
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vaanidesk.config import get_settings  # noqa: E402
from vaanidesk.rag.embeddings import HashEmbedder  # noqa: E402
from vaanidesk.rag.ingest import load_documents  # noqa: E402
from vaanidesk.rag.retriever import InMemoryVectorStore  # noqa: E402
from vaanidesk.services import default_embedder  # noqa: E402


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/knowledge")
    ap.add_argument("--offline", action="store_true", help="use the hashing embedder (no API calls)")
    ap.add_argument("--postgres", action="store_true", help="store in Postgres/pgvector instead of a JSON index")
    args = ap.parse_args()

    settings = get_settings()
    app, sec = settings.app, settings.secrets
    print(f"LLM provider: {app.llm.provider}")
    chunks = load_documents(app.path(args.source))
    print(f"loaded {len(chunks)} chunks")

    if args.offline:
        embedder, name = HashEmbedder(), "hash"
    else:
        if not settings.llm_api_key:
            key = "GOOGLE_API_KEY" if app.llm.is_gemini else "OPENAI_API_KEY"
            raise SystemExit(f"{key} missing in .env (or use --offline)")
        embedder, name = default_embedder(settings)

    texts = [f"{c.title}\n{c.text}" for c in chunks]
    vectors = await embedder.embed(texts)

    if args.postgres:
        from sqlalchemy import delete

        from vaanidesk.db.engine import init_engine
        from vaanidesk.db.models import EMBED_DIM, KBChunkRow

        if vectors.shape[1] != EMBED_DIM:
            raise SystemExit(f"--postgres expects {EMBED_DIM}-d embeddings, got {vectors.shape[1]}. "
                             "Use the JSON index (STORAGE_BACKEND=memory) or change EMBED_DIM in db/models.py.")
        engine, sf = await init_engine(sec.database_url)
        async with sf() as s:
            await s.execute(delete(KBChunkRow))
            s.add_all(KBChunkRow(source=c.source, title=c.title, text=c.text, embedding=v.tolist())
                      for c, v in zip(chunks, vectors, strict=True))
            await s.commit()
        await engine.dispose()
        print("wrote chunks to pgvector")
    else:
        out = app.path(app.knowledge_index)
        InMemoryVectorStore(chunks, vectors).save(out, name)
        print(f"wrote {out} ({name})")


if __name__ == "__main__":
    asyncio.run(main())
