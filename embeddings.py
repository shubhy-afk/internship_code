"""
Embedding module — wraps sentence-transformers (all-MiniLM-L6-v2).
Produces 384-dimensional dense vectors for semantic similarity search.
"""

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Singleton wrapper around the MiniLM embedding model."""

    _instance = None
    MODEL_NAME = "all-MiniLM-L6-v2"
    DIMENSION = 384

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def _load(self):
        if self._model is None:
            self._model = SentenceTransformer(self.MODEL_NAME)

    def encode(self, text: str) -> np.ndarray:
        """Convert a text string into a 384-d unit vector."""
        self._load()
        vec = self._model.encode(text, normalize_embeddings=True)
        return vec.astype(np.float32)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of texts. Returns (N, 384) array."""
        self._load()
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        return vecs.astype(np.float32)
