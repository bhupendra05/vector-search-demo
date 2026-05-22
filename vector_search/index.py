"""
FAISS vector index with metadata storage.
Supports add, search, save, and load operations.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


class VectorIndex:
    """
    FAISS-backed vector index with associated metadata.

    Stores vectors in FAISS for fast ANN search and metadata in a Python list.
    Supports saving/loading to disk.
    """

    def __init__(self, dimension: int, index_type: str = "flat"):
        """
        Args:
            dimension:   Embedding dimension (must match embedder output).
            index_type:  'flat' (exact, small datasets) or
                         'ivf' (approximate, millions of vectors) or
                         'hnsw' (approximate, fast query, good recall)
        """
        import faiss

        self.dimension = dimension
        self._metadata: List[Dict[str, Any]] = []

        if index_type == "flat":
            # Exact search — use for < 100k vectors
            self._index = faiss.IndexFlatIP(dimension)  # Inner product (= cosine for normalized vectors)
        elif index_type == "ivf":
            # Inverted File Index — use for > 100k vectors
            quantizer = faiss.IndexFlatIP(dimension)
            self._index = faiss.IndexIVFFlat(quantizer, dimension, 100, faiss.METRIC_INNER_PRODUCT)
        elif index_type == "hnsw":
            # HNSW — best recall/speed tradeoff, but no GPU support
            self._index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
        else:
            raise ValueError(f"Unknown index type: {index_type}")

    def add(self, vectors: np.ndarray, metadata: List[Dict[str, Any]]) -> None:
        """
        Add vectors and their associated metadata.

        Args:
            vectors:  np.ndarray of shape (n, dimension), float32
            metadata: list of dicts, one per vector
        """
        if len(vectors) != len(metadata):
            raise ValueError("vectors and metadata must have the same length")

        vectors = np.array(vectors, dtype=np.float32)

        # Train IVF index if needed
        if hasattr(self._index, 'is_trained') and not self._index.is_trained:
            self._index.train(vectors)

        self._index.add(vectors)
        self._metadata.extend(metadata)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        score_threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Find the top-k most similar vectors.

        Returns:
            List of metadata dicts, each enriched with a 'score' key (0-1).
        """
        query = np.array([query_vector], dtype=np.float32)
        scores, indices = self._index.search(query, min(top_k, len(self._metadata)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or score < score_threshold:
                continue
            result = dict(self._metadata[idx])
            result["score"] = float(score)
            results.append(result)
        return results

    def save(self, directory: str) -> None:
        """Save index and metadata to disk."""
        import faiss
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump(self._metadata, f)
        with open(path / "config.json", "w") as f:
            json.dump({"dimension": self.dimension, "size": len(self._metadata)}, f)
        print(f"Saved {len(self._metadata)} vectors to {directory}/")

    @classmethod
    def load(cls, directory: str) -> "VectorIndex":
        """Load index and metadata from disk."""
        import faiss
        path = Path(directory)
        with open(path / "config.json") as f:
            config = json.load(f)
        instance = cls.__new__(cls)
        instance.dimension = config["dimension"]
        instance._index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "metadata.pkl", "rb") as f:
            instance._metadata = pickle.load(f)
        print(f"Loaded {len(instance._metadata)} vectors from {directory}/")
        return instance

    def __len__(self) -> int:
        return len(self._metadata)
