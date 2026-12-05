"""Local embeddings; importing this module never loads a model."""
import hashlib
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    model: str

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def normalize(values) -> np.ndarray:
    vectors = np.asarray(values, dtype=float)
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths != 0)


class FastEmbedder:
    _models = {}
    _lock = Lock()

    def __init__(self, model='intfloat/multilingual-e5-large', cache_dir='~/.cache/muninn/models'):
        self.model = model
        self.cache_dir = str(Path(cache_dir).expanduser())

    def _model(self):
        key = (self.model, self.cache_dir)
        with self._lock:
            if key not in self._models:
                from fastembed import TextEmbedding

                # The cache is prepared at installation; a run must work offline.
                self._models[key] = TextEmbedding(model_name=self.model, cache_dir=self.cache_dir, local_files_only=True)
            return self._models[key]

    def embed_passages(self, texts):
        return normalize(list(self._model().embed(['passage: ' + text for text in texts])))

    def embed_query(self, text):
        return normalize(list(self._model().embed(['query: ' + text])))[0]


class FakeEmbedder:
    """Deterministic vectors, optionally supplied by exact unprefixed text."""

    def __init__(self, vectors=None, model='fake-embedding', dim=64):
        self.model = model
        self.vectors = vectors or {}
        self.dim = len(next(iter(self.vectors.values()))) if self.vectors else dim

    def _vector(self, text):
        if text in self.vectors:
            return normalize(self.vectors[text])
        raw = hashlib.shake_256(text.encode()).digest(self.dim * 4)
        return normalize(np.frombuffer(raw, dtype='<u4').astype(float) / (2**32 - 1) - .5)

    def embed_passages(self, texts):
        return np.asarray([self._vector(text) for text in texts])

    def embed_query(self, text):
        return self._vector(text)
