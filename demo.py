"""
Quick demo — build an index and run semantic search locally.

Run: python demo.py
"""
from vector_search.embedder import Embedder
from vector_search.index import VectorIndex

DOCUMENTS = [
    {"id": "1", "text": "Python is a high-level programming language known for readability."},
    {"id": "2", "text": "FastAPI is a modern web framework for building APIs with Python."},
    {"id": "3", "text": "Machine learning enables computers to learn from data."},
    {"id": "4", "text": "Docker containers package applications with their dependencies."},
    {"id": "5", "text": "PostgreSQL is a powerful open-source relational database."},
    {"id": "6", "text": "Redis is an in-memory data structure store used as cache."},
    {"id": "7", "text": "Kubernetes orchestrates containerized applications at scale."},
    {"id": "8", "text": "Natural language processing enables computers to understand text."},
    {"id": "9", "text": "Neural networks are inspired by biological brain structures."},
    {"id": "10", "text": "REST APIs use HTTP methods to expose data and functionality."},
]

QUERIES = [
    "How do I build a web API?",
    "What is deep learning?",
    "container orchestration platform",
    "caching layer for applications",
    "relational databases",
]

if __name__ == "__main__":
    embedder = Embedder()
    index = VectorIndex(dimension=embedder.dimension)

    print("\n📥 Indexing documents...")
    texts = [d["text"] for d in DOCUMENTS]
    vectors = embedder.embed(texts)
    index.add(vectors, DOCUMENTS)
    print(f"   Indexed {len(index)} documents")

    print("\n🔍 Running semantic searches...\n")
    for query in QUERIES:
        print(f"Query: '{query}'")
        query_vec = embedder.embed(query)
        results = index.search(query_vec, top_k=3, score_threshold=0.3)
        for r in results:
            print(f"  [{r['score']:.3f}] {r['text']}")
        print()
