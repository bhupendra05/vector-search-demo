"""FastAPI REST API for semantic search."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .embedder import Embedder
from .index import VectorIndex

app = FastAPI(
    title="Vector Search API",
    description="Semantic search over text documents using FAISS + sentence-transformers",
    version="0.1.0",
)

# Global state
_embedder: Optional[Embedder] = None
_index: Optional[VectorIndex] = None


class Document(BaseModel):
    id: str
    text: str
    metadata: dict = {}


class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    score_threshold: float = 0.0


class SearchResult(BaseModel):
    id: str
    text: str
    score: float
    metadata: dict


@app.on_event("startup")
async def startup():
    global _embedder, _index
    model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    index_dir = os.getenv("INDEX_DIR", "vector_index")
    _embedder = Embedder(model)
    if Path(index_dir).exists():
        _index = VectorIndex.load(index_dir)
    else:
        _index = VectorIndex(dimension=_embedder.dimension)


@app.get("/health")
async def health():
    return {"status": "ok", "documents": len(_index) if _index else 0}


@app.post("/documents", status_code=201)
async def add_documents(documents: List[Document]):
    """Add documents to the search index."""
    texts = [doc.text for doc in documents]
    vectors = _embedder.embed(texts)
    metadata = [{"id": doc.id, "text": doc.text, **doc.metadata} for doc in documents]
    _index.add(vectors, metadata)

    index_dir = os.getenv("INDEX_DIR", "vector_index")
    _index.save(index_dir)

    return {"added": len(documents), "total": len(_index)}


@app.post("/search", response_model=List[SearchResult])
async def search(request: SearchRequest):
    """Semantic search over indexed documents."""
    if len(_index) == 0:
        return []
    query_vec = _embedder.embed(request.query)
    results = _index.search(query_vec, top_k=request.top_k, score_threshold=request.score_threshold)
    return [SearchResult(
        id=r.get("id", ""),
        text=r.get("text", ""),
        score=r["score"],
        metadata={k: v for k, v in r.items() if k not in ("id", "text", "score")},
    ) for r in results]


@app.get("/search")
async def search_get(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(10, ge=1, le=100),
):
    """GET endpoint for simple search queries."""
    return await search(SearchRequest(query=q, top_k=top_k))
