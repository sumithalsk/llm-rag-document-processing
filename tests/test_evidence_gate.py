from importlib import import_module
import io

import pytest

from src.rag.config import parse_min_score
from src.rag.pipeline import INSUFFICIENT_EVIDENCE


class RecordingLLM:
    def __init__(self):
        self.calls = []

    def answer(self, *, question, context):
        self.calls.append((question, context))
        return "Offline test answer"


@pytest.fixture
def app_factory(tmp_path, monkeypatch):
    api = import_module("src.api.app")
    monkeypatch.setattr(api, "load_dotenv", lambda: None)
    monkeypatch.setenv("RAG_STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_EMBED_MODEL", "hashing:64")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-stub")
    fake = RecordingLLM()
    monkeypatch.setattr(api, "OpenAIChatClient", lambda **_: fake)

    def make(floor=None):
        if floor is None:
            monkeypatch.delenv("RAG_MIN_SCORE", raising=False)
        else:
            monkeypatch.setenv("RAG_MIN_SCORE", floor)
        return api.create_app().test_client(), fake

    return make


def ingest(client, text):
    resp = client.post(
        "/v1/ingest", data={"file": (io.BytesIO(text.encode()), "fixture.txt")}
    )
    assert resp.status_code == 200
    return resp.json["doc_id"]


def test_empty_index_abstains_before_model_call(app_factory):
    client, fake = app_factory()
    response = client.post("/v1/query", json={"question": "When does it expire?"})
    assert response.status_code == 200
    assert response.json == {"answer": INSUFFICIENT_EVIDENCE, "sources": []}
    assert fake.calls == []


def test_weak_evidence_is_rejected_before_model_call(app_factory):
    client, fake = app_factory("0.9")
    ingest(client, "The starter plan retains audit logs for 30 days.")
    response = client.post("/v1/query", json={"question": "Where is the help desk?"})
    assert response.status_code == 200
    assert response.json == {"answer": INSUFFICIENT_EVIDENCE, "sources": []}
    assert fake.calls == []


def test_only_qualifying_passages_reach_answer_and_model(app_factory):
    client, fake = app_factory("0.9")
    phrase = "The starter plan retains audit logs for 30 days."
    expected_id = ingest(client, phrase)
    ingest(client, "An administrator can reset a guest password.")
    body = client.post("/v1/query", json={"question": phrase, "top_k": 2}).json
    assert body["answer"] == "Offline test answer"
    assert [source["doc_id"] for source in body["sources"]] == [expected_id]
    assert len(fake.calls) == 1
    question, context = fake.calls[0]
    assert question == phrase and phrase in context
    assert "reset a guest password" not in context


def test_unset_floor_preserves_ranked_sources_for_nonempty_index(app_factory):
    client, fake = app_factory()
    for text in ("The starter plan retains logs for 30 days.", "Guests can reset passwords."):
        ingest(client, text)
    body = client.post("/v1/query", json={"question": "Where is the help desk?"}).json
    assert len(body["sources"]) == 2
    assert len(fake.calls) == 1


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "-1.1", "1.1", "foo"])
def test_invalid_floor_is_rejected(raw):
    with pytest.raises(ValueError, match="RAG_MIN_SCORE"):
        parse_min_score(raw)


@pytest.mark.parametrize("raw, expected", [(None, None), ("  ", None), ("0", 0), (" .5 ", 0.5)])
def test_optional_floor_configuration(raw, expected):
    assert parse_min_score(raw) == expected
