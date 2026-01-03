from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from .models import Chunk, RetrievedChunk
from .embeddings import cosine_similarity_matrix, normalize_rows


class LocalCosineVectorStore:
    """Simple local vector store using in-memory vectors + JSON persistence.

    This backend works everywhere (including Windows) without native FAISS wheels.
    """

    def __init__(self, *, storage_dir: str):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._vectors_path = self.storage_dir / "vectors.npy"
        self._meta_path = self.storage_dir / "metadata.json"

        self._vectors: np.ndarray | None = None
        self._chunks: list[Chunk] = []

        self._load()

    def _load(self) -> None:
        if self._vectors_path.exists() and self._meta_path.exists():
            self._vectors = np.load(self._vectors_path)
            raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self._chunks = [Chunk(**item) for item in raw["chunks"]]
        else:
            self._vectors = None
            self._chunks = []

    def _save(self) -> None:
        if self._vectors is None:
            return
        np.save(self._vectors_path, self._vectors)
        payload = {"chunks": [asdict(c) for c in self._chunks]}
        self._meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def reset(self) -> None:
        self._vectors = None
        self._chunks = []
        if self._vectors_path.exists():
            self._vectors_path.unlink()
        if self._meta_path.exists():
            self._meta_path.unlink()

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks and vectors must have matching lengths")

        vectors = normalize_rows(vectors)
        if self._vectors is None or self.size == 0:
            self._vectors = vectors.astype(np.float32)
            self._chunks = list(chunks)
        else:
            self._vectors = np.vstack([self._vectors, vectors]).astype(np.float32)
            self._chunks.extend(chunks)

        self._save()

    def search(self, query_vector: np.ndarray, *, top_k: int = 5) -> list[RetrievedChunk]:
        if self._vectors is None or self.size == 0:
            return []

        q = query_vector.reshape(1, -1).astype(np.float32)
        scores = cosine_similarity_matrix(q, self._vectors)[0]
        top_k = max(1, min(int(top_k), self.size))
        idxs = np.argsort(scores)[::-1][:top_k]
        results: list[RetrievedChunk] = []
        for i in idxs:
            c = self._chunks[int(i)]
            results.append(
                RetrievedChunk(doc_id=c.doc_id, chunk_id=c.chunk_id, text=c.text, score=float(scores[int(i)]))
            )
        return results


# Optional adapters placeholders for future extension without breaking API.
class PineconeVectorStore:
    def __init__(self, **_: Any):
        raise NotImplementedError(
            "Pinecone adapter is optional. Install pinecone-client and implement credentials wiring."
        )


class FaissVectorStore:
    def __init__(self, **_: Any):
        raise NotImplementedError(
            "FAISS adapter is optional. On Windows, consider conda install faiss."
        )
