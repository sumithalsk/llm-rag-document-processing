from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request

from src.rag.config import load_settings
from src.rag.embeddings import create_embedder
from src.rag.llm import OpenAIChatClient
from src.rag.pipeline import RAGSystem
from src.rag.vector_store import LocalCosineVectorStore


def create_app() -> Flask:
    load_dotenv()
    settings = load_settings()

    app = Flask(__name__)

    embedder = create_embedder(settings.embed_model)
    store = LocalCosineVectorStore(storage_dir=settings.storage_dir)

    llm = None
    if settings.openai_api_key:
        llm = OpenAIChatClient(api_key=settings.openai_api_key, model=settings.openai_model)

    rag = RAGSystem(
        embedder=embedder,
        vector_store=store,
        llm=llm,
        default_top_k=settings.top_k,
        min_score=settings.min_score,
    )

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "indexed_chunks": store.size})

    @app.post("/v1/query")
    def query():
        payload = request.get_json(silent=True) or {}
        question = (payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "question is required"}), 400

        top_k = payload.get("top_k")
        answer, retrieved = rag.answer(question, top_k=top_k)
        return jsonify(
            {
                "answer": answer,
                "sources": [
                    {
                        "doc_id": r.doc_id,
                        "chunk_id": r.chunk_id,
                        "score": r.score,
                        "text": r.text,
                    }
                    for r in retrieved
                ],
            }
        )

    @app.post("/v1/ingest")
    def ingest():
        if "file" not in request.files:
            return jsonify({"error": "file is required"}), 400

        f = request.files["file"]
        filename = (f.filename or "").strip()
        if not filename:
            return jsonify({"error": "file must have a filename"}), 400

        # Save to temp under storage dir
        tmp_dir = Path(settings.storage_dir) / "uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / filename
        f.save(str(tmp_path))

        res = rag.ingest_file(tmp_path)
        return jsonify({"doc_id": res.doc_id, "chunks_indexed": res.chunks_indexed})

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)
