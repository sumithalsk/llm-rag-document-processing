from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
from typing import Iterable

import numpy as np


class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vectors.astype(np.float32)


class HashingEmbedder(Embedder):
    """Deterministic lightweight embedder for tests.

    Produces unit-normalized vectors based on a hash of the text.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _hash_to_vector(self, text: str) -> np.ndarray:
        h = hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()
        # Expand hash bytes deterministically to dim floats
        raw = np.frombuffer(h, dtype=np.uint8).astype(np.float32)
        reps = int(np.ceil(self.dim / raw.size))
        vec = np.tile(raw, reps)[: self.dim]
        vec = vec - vec.mean()
        norm = float(np.linalg.norm(vec) + 1e-12)
        return (vec / norm).astype(np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._hash_to_vector(t) for t in texts], axis=0)


def create_embedder(embed_model: str) -> Embedder:
    """Factory for embedders.

    Supported values:
    - `sentence-transformers/<model>` (default)
    - `hashing:<dim>` (e.g., `hashing:256`) for fast deterministic tests
    """

    val = (embed_model or "").strip()
    if val.lower().startswith("hashing"):
        # Accept both `hashing` and `hashing:<dim>`.
        dim = 256
        if ":" in val:
            _, dim_str = val.split(":", 1)
            dim = int(dim_str.strip())
        return HashingEmbedder(dim=dim)

    return SentenceTransformerEmbedder(model_name=val)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return (x / norms).astype(np.float32)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = normalize_rows(a)
    b = normalize_rows(b)
    return a @ b.T
