from pathlib import Path

from src.rag.embeddings import HashingEmbedder
from src.rag.llm import FakeLLM
from src.rag.pipeline import RAGSystem
from src.rag.vector_store import LocalCosineVectorStore


def test_retrieval_returns_relevant_chunk(tmp_path: Path):
    store = LocalCosineVectorStore(storage_dir=str(tmp_path))
    store.reset()

    embedder = HashingEmbedder(dim=64)
    rag = RAGSystem(embedder=embedder, vector_store=store, llm=FakeLLM(), default_top_k=3)

    # Simulate ingestion by direct add via ingest_file is file-based; use a temp txt
    doc = tmp_path / "doc.txt"
    doc.write_text(
        "Python is a programming language.\n\nFlask is a web framework.\n\nPinecone is a vector database.",
        encoding="utf-8",
    )

    res = rag.ingest_file(doc, doc_id="doc1")
    assert res.chunks_indexed > 0

    retrieved = rag.retrieve("What is Pinecone used for?", top_k=3)
    assert retrieved

    combined = " ".join(r.text.lower() for r in retrieved)
    assert "pinecone" in combined


def test_answer_returns_sources(tmp_path: Path):
    store = LocalCosineVectorStore(storage_dir=str(tmp_path))
    store.reset()

    rag = RAGSystem(
        embedder=HashingEmbedder(dim=64),
        vector_store=store,
        llm=FakeLLM(),
        default_top_k=2,
    )

    doc = tmp_path / "doc.txt"
    doc.write_text("FAISS enables fast similarity search.", encoding="utf-8")
    rag.ingest_file(doc, doc_id="doc2")

    answer, sources = rag.answer("What does FAISS do?", top_k=2)
    assert "ANSWER:" in answer
    assert len(sources) >= 1
