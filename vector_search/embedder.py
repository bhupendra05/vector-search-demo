"""Text embedding using sentence-transformers (runs locally, no API needed)."""
from __future__ import annotations

import numpy as np
from typing import List, Union


class Embedder:
    """
    Wraps sentence-transformers for text embedding.

    Default model: all-MiniLM-L6-v2 (80MB, fast, good quality)
    Alternatives: all-mpnet-base-v2 (better quality, slower)
                  paraphrase-multilingual-MiniLM-L12-v2 (multilingual)
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        print(f"Loading embedding model: {model_name}")
        self._model = SentenceTransformer(model_name)
        self.dimension = self._model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.dimension}")

    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Embed one or more texts into vectors.

        Returns:
            np.ndarray of shape (n_texts, dimension) or (dimension,) for single text.
        """
        if isinstance(texts, str):
            return self._model.encode(texts, normalize_embeddings=True)
        return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 100)
