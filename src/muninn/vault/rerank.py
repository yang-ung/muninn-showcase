"""Offline cross-encoder scores; importing this module never loads a model."""
from pathlib import Path
from threading import Lock
from typing import Protocol


class Reranker(Protocol):
    def rerank(self, query: str, texts: list[str]) -> list[float]: ...


class FastReranker:
    _models = {}
    _lock = Lock()

    def __init__(self, model='BAAI/bge-reranker-v2-m3', cache_dir='~/.cache/muninn/models'):
        self.model = model
        self.cache_dir = str(Path(cache_dir).expanduser())

    def rerank(self, query, texts):
        key = (self.model, self.cache_dir)
        with self._lock:
            if key not in self._models:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                self._models[key] = TextCrossEncoder(model_name=self.model, cache_dir=self.cache_dir, local_files_only=True)
            return list(self._models[key].rerank(query, texts))


class FakeReranker:
    def __init__(self, scores=None):
        self.scores = scores or {}

    def rerank(self, query, texts):
        return [self.scores.get((query, text), self.scores.get(text, -10.)) for text in texts]
