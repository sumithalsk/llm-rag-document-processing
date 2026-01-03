from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    chunk_id: int
    text: str
    score: float
