# LLM-Powered Document Processing & RAG System

A production-oriented Retrieval-Augmented Generation (RAG) system that ingests documents (PDF/TXT), chunks and embeds them using `sentence-transformers`, stores embeddings in a vector store (local cosine-similarity store by default; optional Pinecone/FAISS adapters), and serves context-aware answers through a Flask REST API.

## Features

- Document ingestion & preprocessing: PDF parsing, cleaning, chunking with overlap
- Vector embeddings using `sentence-transformers`
- Retrieval pipeline with similarity search (top-k)
- LLM integration with prompt optimization and source grounding
- REST API endpoint for Q&A queries
- Automated testing for retrieval relevance and API behavior

## Repo layout

- `src/rag/` core RAG pipeline
- `src/api/` Flask app + routes
- `scripts/` ingestion CLI
- `data/` default local storage (gitignored)
- `tests/` pytest suite

## Quickstart (Windows PowerShell)

### 1) Create venv + install deps

```powershell
cd llm-rag-document-processing
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2) Configure environment variables

Create a `.env` file (or set env vars) with:

```env
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
RAG_STORAGE_DIR=./data
RAG_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
RAG_TOP_K=5
```

### 3) Ingest documents

```powershell
python scripts/ingest.py --path "./sample_docs"
```

### 4) Run the API

```powershell
python -m src.api.app
```

### 5) Query

```powershell
curl -Method POST http://127.0.0.1:5000/v1/query -ContentType "application/json" -Body '{"question":"What is this project?"}'
```

## API

### `POST /v1/query`

Request:

```json
{ "question": "...", "top_k": 5 }
```

Response:

```json
{
  "answer": "...",
  "sources": [
    {"doc_id":"...","chunk_id":3,"score":0.82,"text":"..."}
  ]
}
```

### `POST /v1/ingest`

Multipart upload (PDF/TXT). The server extracts text, chunks, embeds, and indexes it.

## Testing

```powershell
pytest -q
```

Tests mock the LLM for determinism and verify retrieval relevance.

## Optional: Pinecone / FAISS

- Pinecone: supported via `PINECONE_API_KEY`, `PINECONE_INDEX`, `PINECONE_ENV` (adapter included).
- FAISS: adapter is included but may require conda on Windows. Local cosine store works everywhere.

## Resume-ready bullets

- Built a Flask-based RAG backend that ingests PDFs, chunks content, generates embeddings via `sentence-transformers`, and retrieves top-k context for grounded LLM answers.
- Implemented vector-store abstraction supporting local similarity search and optional Pinecone/FAISS backends.
- Added automated `pytest` suite validating chunking, retrieval relevance, and REST API contract.

## Create a public GitHub repo + get a link

1. On GitHub: **New repository** → name it `llm-rag-document-processing` → set **Public** → Create.
2. Back here in this workspace, push the folder:

```powershell
cd ..
# assuming you have git installed and configured
cd llm-rag-document-processing
git init
git add .
git commit -m "Initial commit: RAG system"
git branch -M main
git remote add origin https://github.com/<your-username>/llm-rag-document-processing.git
git push -u origin main
```

After that, your resume link will be:

`https://github.com/<your-username>/llm-rag-document-processing`
