from src.rag.chunking import chunk_text


def test_chunk_text_basic():
    text = "A" * 2500
    chunks = chunk_text(text, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) == 3
    assert len(chunks[0]) == 1000
    assert len(chunks[1]) == 1000
    assert len(chunks[2]) > 0


def test_chunk_text_overlap_constraints():
    try:
        chunk_text("hello", chunk_size=10, chunk_overlap=10)
        assert False, "Expected ValueError"
    except ValueError:
        assert True
