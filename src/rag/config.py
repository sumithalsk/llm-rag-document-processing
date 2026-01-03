from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    storage_dir: str
    embed_model: str
    top_k: int
    openai_api_key: str | None
    openai_model: str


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
    )
