# vector-search-demo

> Semantic search from scratch — sentence-transformers for embeddings, FAISS for indexing, FastAPI for the REST API. No OpenAI key needed — everything runs locally.

![Python](https://img.shields.io/badge/python-3.10+-blue) ![FAISS](https://img.shields.io/badge/FAISS-1.8-orange) ![License](https://img.shields.io/badge/license-MIT-green)

```
Query: 'How do I build a web API?'
  [0.721] FastAPI is a modern web framework for building APIs with Python.
  [0.534] REST APIs use HTTP methods to expose data and functionality.
  [0.421] Python is a high-level programming language known for readability.

Query: 'container orchestration platform'
  [0.812] Kubernetes orchestrates containerized applications at scale.
  [0.683] Docker containers package applications with their dependencies.
```

## How It Works

1. **Embed** — `sentence-transformers` converts text into dense vectors (384 dimensions)
2. **Index** — `faiss` stores vectors in an optimized structure for fast similarity search
3. **Search** — cosine similarity between query vector and all document vectors
4. **API** — FastAPI exposes `POST /documents` and `POST /search` endpoints

## Quick Start

```bash
git clone https://github.com/bhupendra05/vector-search-demo.git
cd vector-search-demo
pip install -r requirements.txt

# Run the demo
python demo.py

# Start the API server
uvicorn vector_search.api:app --reload
```

## REST API

```bash
# Add documents
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '[
    {"id": "1", "text": "FastAPI is a Python web framework"},
    {"id": "2", "text": "Django is another Python web framework"},
    {"id": "3", "text": "PostgreSQL is a relational database"}
  ]'

# Search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "web framework", "top_k": 5}'

# GET search
curl "http://localhost:8000/search?q=web+framework&top_k=5"
```

## Architecture

```
vector_search/
├── embedder.py   # sentence-transformers wrapper, normalize embeddings
├── index.py      # FAISS index (flat/IVF/HNSW) + metadata storage, save/load
└── api.py        # FastAPI endpoints: /documents, /search, /health
demo.py           # Local demo without the API
```

## Index Types

| Type | Use case | Accuracy | Speed |
|------|----------|----------|-------|
| `flat` | < 100k docs | Exact | Moderate |
| `ivf` | 100k–10M docs | ~95% | Fast |
| `hnsw` | Any size | ~98% | Very fast |

## License

MIT © bhupendra05
