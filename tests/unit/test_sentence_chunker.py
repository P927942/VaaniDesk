from vaanidesk.llm.sentence_chunker import SentenceChunker


def stream(chunker: SentenceChunker, text: str, step: int = 3) -> list[str]:
    out = []
    for i in range(0, len(text), step):
        out += chunker.push(text[i:i + step])
    return out + chunker.flush()


def test_splits_sentences_while_streaming():
    out = stream(SentenceChunker(), "Sure. Dr. Mehta is free at 4.30 PM tomorrow! Shall I book it?")
    assert out == ["Sure.", "Dr. Mehta is free at 4.30 PM tomorrow!", "Shall I book it?"]


def test_first_chunk_released_at_clause_when_long():
    c = SentenceChunker(first_clause_min_chars=20)
    out = stream(c, "I checked the schedule for tomorrow, and Dr. Mehta has two evening slots.")
    assert out[0] == "I checked the schedule for tomorrow,"
    assert out[1].startswith("and Dr. Mehta")


def test_hindi_danda_boundary():
    out = stream(SentenceChunker(), "ज़रूर, मैं देखती हूँ। कल शाम 5 बजे का slot खाली है।")
    assert len(out) == 2 and out[0].endswith("।")


def test_emits_nothing_until_boundary_confirmed():
    c = SentenceChunker()
    assert c.push("Hello there.") == []  # can't know yet: could be "there.com" etc
    assert c.push(" How") == ["Hello there."]
    assert c.flush() == ["How"]


def test_runaway_sentence_is_cut():
    c = SentenceChunker(max_chars=50)
    out = c.push("word " * 30)
    assert out and all(len(s) <= 50 for s in out)
