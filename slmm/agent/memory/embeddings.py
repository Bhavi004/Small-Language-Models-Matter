"""
EmbeddingsCache — compute, store, and search embeddings locally.
Uses sentence-transformers/all-MiniLM-L6-v2 for local embedding.
Falls back to simple TF-IDF if sentence-transformers is not available.
"""

from __future__ import annotations

import math
from typing import Any

from slmm.constants import EMBEDDING_MODEL, EMBEDDING_DIM

# Lazy-load sentence-transformers to avoid import cost on every startup
_model = None
_USE_SENTENCE_TRANSFORMERS = True


def _get_model():
    global _model, _USE_SENTENCE_TRANSFORMERS
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(EMBEDDING_MODEL)
        except ImportError:
            _USE_SENTENCE_TRANSFORMERS = False
            _model = "tfidf_fallback"
    return _model


def compute_embedding(text: str) -> list[float]:
    """Compute embedding vector for text."""
    model = _get_model()
    if _USE_SENTENCE_TRANSFORMERS and model != "tfidf_fallback":
        vec = model.encode(text, normalize_embeddings=True)
        return vec.tolist()
    else:
        return _tfidf_embedding(text)


def compute_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Batch-compute embeddings."""
    model = _get_model()
    if _USE_SENTENCE_TRANSFORMERS and model != "tfidf_fallback":
        vecs = model.encode(texts, normalize_embeddings=True, batch_size=32)
        return [v.tolist() for v in vecs]
    else:
        return [_tfidf_embedding(t) for t in texts]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def semantic_search(
    query_embedding: list[float],
    embeddings: dict[str, list[float]],
    top_k: int = 5,
    threshold: float = 0.0,
) -> list[tuple[str, float]]:
    """
    Search embeddings cache for most similar entries.
    Returns list of (key, score) sorted by score descending.
    """
    results = []
    for key, emb in embeddings.items():
        score = cosine_similarity(query_embedding, emb)
        if score >= threshold:
            results.append((key, score))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


class EmbeddingsCache:
    """Manages embedding computation and caching."""

    def __init__(self, cache: dict[str, list[float]]):
        self.cache = cache

    def get_or_compute(self, key: str, text: str) -> list[float]:
        """Get cached embedding or compute and cache it."""
        if key not in self.cache:
            self.cache[key] = compute_embedding(text)
        return self.cache[key]

    def update(self, key: str, text: str) -> list[float]:
        """Force recompute and cache."""
        self.cache[key] = compute_embedding(text)
        return self.cache[key]

    def remove(self, key: str):
        self.cache.pop(key, None)

    def search(self, query: str, top_k: int = 5, threshold: float = 0.0) -> list[tuple[str, float]]:
        """Semantic search across all cached embeddings."""
        if not self.cache:
            return []
        query_emb = compute_embedding(query)
        return semantic_search(query_emb, self.cache, top_k, threshold)

    def reindex(self, entries: dict[str, str]):
        """Reindex all entries (key -> text to embed)."""
        if not entries:
            return
        keys = list(entries.keys())
        texts = [entries[k] for k in keys]
        embeddings = compute_embeddings_batch(texts)
        for key, emb in zip(keys, embeddings):
            self.cache[key] = emb


# ── TF-IDF fallback ─────────────────────────────────────

def _tfidf_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Simple hash-based embedding fallback when sentence-transformers isn't available."""
    vec = [0.0] * dim
    words = text.lower().split()
    for word in words:
        h = hash(word) % dim
        vec[h] += 1.0
    # Normalize
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [x / norm for x in vec]
    return vec
