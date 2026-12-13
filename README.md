# Document RAG API

A local Flask application for asking questions over PDF and text files. It chunks documents, embeds them with MiniLM, and retrieves passages from a local cosine-similarity index. If an OpenAI API key is configured, it can pass the selected passages to an answer model. Retrieval and the evaluation below work without a key.

## Evidence before generation

The API retrieves once. If `RAG_MIN_SCORE` is set, it drops candidates below that cosine score before building the prompt. When nothing qualifies (or the index is empty), it returns an explicit abstention and does not call the model. Only retained passages appear in the prompt and the `sources` response. With the floor unset, non-empty retrieval preserves the original top-k behavior.

This is a similarity gate, not a factual entailment check. A closely related passage can still omit the exact fact the user asked for. The benchmark measures that failure mode instead of treating retrieval score as confidence.

## Run the offline experiment

Use Python 3.11 or 3.12. From the repo root on macOS or Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
python -m benchmark.evidence_eval
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The first MiniLM run may download public embedding weights; the experiment uses only synthetic text, a temporary index and an in-process recording stub. No answer model, API key, or service deployment is needed. See [the evaluation notes](benchmark/README.md) and [saved results](benchmark/evidence_results.json).

## Try the API locally

```sh
python -m src.api.app
```

In another terminal, write a sample file and send it to the local API:

```sh
printf 'The starter plan retains audit logs for 30 days.\n' > /tmp/sample-policy.txt
curl -s -F 'file=@/tmp/sample-policy.txt' http://127.0.0.1:5000/v1/ingest
curl -s http://127.0.0.1:5000/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"How long are audit logs retained?","top_k":3}'
```

The query returns an `answer` string and `sources` containing document and chunk IDs, scores and text. If no passage qualifies:

```json
{"answer":"Not enough evidence in the indexed documents to answer.","sources":[]}
```

| Variable | Default | Purpose |
|---|---|---|
| `RAG_STORAGE_DIR` | `./data` | Vector index and uploaded documents |
| `RAG_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model; use a fresh index if changing it |
| `RAG_TOP_K` | `5` | Default number of retrieval candidates |
| `RAG_MIN_SCORE` | Unset | Optional minimum finite cosine score, from −1 to 1 |
| `OPENAI_API_KEY` | Unset | Enable optional answer generation |
| `OPENAI_MODEL` | `gpt-4o-mini` | Answer model when enabled |

Select a floor using labelled cases from your own corpus; the example measurement is not a production default. Only enable an answer model for data you are permitted to send to that provider. This repository is a local prototype, not a hardened public upload service. Pinecone and FAISS classes are placeholders rather than implemented backends.
