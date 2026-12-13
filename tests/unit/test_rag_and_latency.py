from pathlib import Path

from vaanidesk.config import CostCfg
from vaanidesk.observability.cost import estimate_cost
from vaanidesk.observability.latency import TurnLatency, percentile
from vaanidesk.rag.embeddings import HashEmbedder
from vaanidesk.rag.ingest import chunk_markdown, load_documents
from vaanidesk.rag.retriever import InMemoryVectorStore, Retriever

ROOT = Path(__file__).resolve().parents[2]


def test_chunk_markdown_keeps_heading_path():
    md = "# KB\n## Parking\nFree basement parking.\n\n## Fees\nRs 500."
    chunks = chunk_markdown(md, "kb.md")
    assert [c.title for c in chunks] == ["KB > Parking", "KB > Fees"]


async def test_retrieval_finds_relevant_chunk(tmp_path):
    chunks = load_documents(ROOT / "data" / "knowledge")
    emb = HashEmbedder()
    vecs = await emb.embed([f"{c.title}\n{c.text}" for c in chunks])
    store = InMemoryVectorStore(chunks, vecs)
    store.save(tmp_path / "idx.json", "hash")
    loaded, name = InMemoryVectorStore.load(tmp_path / "idx.json")
    assert name == "hash"
    hits = await Retriever(emb, loaded, k=2, min_score=0.0).search("parking metro station")
    assert "Parking" in hits[0]["title"]


def test_turn_latency_breakdown():
    t = TurnLatency(turn=1, user_speech_end=1000, stt_final=1250, turn_commit=1270, llm_first_token=1600,
                    first_sentence=1700, first_audio=1790)
    assert t.voice_to_voice_ms == 790
    assert t.stages() == {"endpointing": 250, "eot_wait": 20, "llm_ttft": 330, "first_chunk": 100, "tts_ttfb": 90}
    assert sum(t.stages().values()) == t.voice_to_voice_ms


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([100, 200, 300, 400], 50) == 250
    assert abs(percentile(list(range(1, 101)), 95) - 95.05) < 0.1


def test_cost_model():
    c = estimate_cost(CostCfg(), stt_seconds=120, prompt_tokens=20000, completion_tokens=800, tts_chars=1500,
                      call_seconds=120)
    d = c.as_dict(120)
    assert d["total_inr"] > 0 and d["inr_per_min"] == round(d["total_inr"] / 2, 2)
