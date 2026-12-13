from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import uuid

import numpy as np

from .chunking import chunk_text
from .embeddings import Embedder
from .llm import LLMClient
from .models import Chunk, RetrievedChunk
from .parsing import parse_document
from .vector_store import LocalCosineVectorStore


INSUFFICIENT_EVIDENCE = "Not enough evidence in the indexed documents to answer."


@dataclass
class IngestResult:
    doc_id: str
    chunks_indexed: int


class RAGSystem:
    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: LocalCosineVectorStore,
        llm: LLMClient | None,
        default_top_k: int = 5,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_score: float | None = None,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm = llm
        self.default_top_k = default_top_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_score = min_score

    def ingest_file(self, path: str | Path, *, doc_id: str | None = None) -> IngestResult:
        text = parse_document(path)
        doc_id = doc_id or str(uuid.uuid4())

        chunk_texts = chunk_text(text, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        chunks = [Chunk(doc_id=doc_id, chunk_id=i, text=t) for i, t in enumerate(chunk_texts)]
        if not chunks:
            return IngestResult(doc_id=doc_id, chunks_indexed=0)

        vectors = self.embedder.embed([c.text for c in chunks])
        self.vector_store.add(chunks, vectors)
        return IngestResult(doc_id=doc_id, chunks_indexed=len(chunks))

    def retrieve(self, question: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = int(top_k or self.default_top_k)
        qvec = self.embedder.embed([question])[0]
        return self.vector_store.search(qvec, top_k=top_k)

    def build_context(self, retrieved: list[RetrievedChunk]) -> str:
        blocks: list[str] = []
        for r in retrieved:
            blocks.append(
                f"[doc_id={r.doc_id} chunk_id={r.chunk_id} score={r.score:.4f}]\n{r.text}"
            )
        return "\n\n".join(blocks)

    def answer(self, question: str, *, top_k: int | None = None) -> tuple[str, list[RetrievedChunk]]:
        retrieved = self.retrieve(question, top_k=top_k)
        if self.min_score is not None:
            retrieved = [
                chunk
                for chunk in retrieved
                if isfinite(chunk.score) and chunk.score >= self.min_score
            ]
        if not retrieved:
            return INSUFFICIENT_EVIDENCE, []

        if self.llm is None:
            return "LLM is not configured. Set OPENAI_API_KEY.", retrieved

        answer = self.llm.answer(question=question, context=self.build_context(retrieved))
        return answer, retrieved


def ensure_float32(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32, copy=False)
