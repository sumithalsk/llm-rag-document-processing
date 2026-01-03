from pathlib import Path

import pytest

from src.api.app import create_app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch):
    # Force storage dir to tmp
    monkeypatch.setenv("RAG_STORAGE_DIR", str(tmp_path))
    # Use lightweight deterministic embeddings for tests
    monkeypatch.setenv("RAG_EMBED_MODEL", "hashing:64")
    # Avoid needing OpenAI key during tests
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = create_app()
    app.testing = True
    return app.test_client()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"


def test_query_requires_question(client):
    resp = client.post("/v1/query", json={})
    assert resp.status_code == 400


def test_query_works_without_llm(client):
    resp = client.post("/v1/query", json={"question": "Hello"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert "answer" in data
    assert "sources" in data
