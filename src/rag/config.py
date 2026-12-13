from __future__ import annotations

import os
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Settings:
    storage_dir: str
    embed_model: str
    top_k: int
    openai_api_key: str | None
    openai_model: str
    min_score: float | None = None


def parse_min_score(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        score = float(value)
    except ValueError:
        raise ValueError("RAG_MIN_SCORE must be a finite cosine score from -1 to 1") from None
    if not isfinite(score) or not -1 <= score <= 1:
        raise ValueError("RAG_MIN_SCORE must be a finite cosine score from -1 to 1")
    return score


def load_settings() -> Settings:
    storage_dir = os.getenv("RAG_STORAGE_DIR", "./data")
    embed_model = os.getenv(
        "RAG_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    top_k = int(os.getenv("RAG_TOP_K", "5"))

    openai_api_key = os.getenv("OPENAI_API_KEY")
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    return Settings(
        storage_dir=storage_dir,
        embed_model=embed_model,
        top_k=top_k,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
        min_score=parse_min_score(os.getenv("RAG_MIN_SCORE")),
    )
