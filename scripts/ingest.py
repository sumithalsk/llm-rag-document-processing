from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from src.rag.config import load_settings
from src.rag.embeddings import SentenceTransformerEmbedder
from src.rag.llm import OpenAIChatClient
from src.rag.pipeline import RAGSystem
from src.rag.vector_store import LocalCosineVectorStore


def iter_files(root: Path) -> list[Path]:
    exts = {".pdf", ".txt", ".md"}
    if root.is_file():
        return [root]
    out: list[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            out.append(p)
    return out


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Ingest documents into the local vector store")
    parser.add_argument("--path", required=True, help="File or directory containing documents")
    args = parser.parse_args()

    settings = load_settings()

    embedder = SentenceTransformerEmbedder(settings.embed_model)
    store = LocalCosineVectorStore(storage_dir=settings.storage_dir)

    llm = None
    if settings.openai_api_key:
        llm = OpenAIChatClient(api_key=settings.openai_api_key, model=settings.openai_model)

    rag = RAGSystem(embedder=embedder, vector_store=store, llm=llm, default_top_k=settings.top_k)

    root = Path(args.path)
    files = iter_files(root)
    if not files:
        print("No supported documents found.")
        return 1

    total = 0
    for f in files:
        res = rag.ingest_file(f)
        print(f"Ingested {f} -> doc_id={res.doc_id}, chunks={res.chunks_indexed}")
        total += res.chunks_indexed

    print(f"Done. Total chunks indexed: {total}. Store size: {store.size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
