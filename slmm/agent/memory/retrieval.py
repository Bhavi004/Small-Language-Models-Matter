"""
RetrievalEngine — three retrieval modes with merged scoring.
Direct lookup, semantic search, fuzzy/keyword search.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from slmm.constants import (
    MEMORY_SIMILARITY_THRESHOLD,
    MEMORY_FUZZY_THRESHOLD,
    MEMORY_TOP_K,
    RETRIEVAL_WEIGHTS,
    FRESHNESS_WARN_DAYS,
    FRESHNESS_STALE_DAYS,
)

from .embeddings import EmbeddingsCache
from .store import MemoryStore
from .types import RetrievedMemory


def _fuzzy_match(query: str, text: str) -> float:
    """Token-set-ratio fuzzy match. Uses rapidfuzz if available, else simple overlap."""
    try:
        from rapidfuzz import fuzz
        return fuzz.token_set_ratio(query.lower(), text.lower()) / 100.0
    except ImportError:
        # Simple fallback: word overlap ratio
        q_words = set(query.lower().split())
        t_words = set(text.lower().split())
        if not q_words or not t_words:
            return 0.0
        overlap = len(q_words & t_words)
        return overlap / max(len(q_words), len(t_words))


def _assess_freshness(entry: dict[str, Any]) -> str:
    """Assess freshness of an entry based on its updated_at timestamp."""
    updated = entry.get("updated_at", entry.get("created_at", ""))
    if not updated:
        return "possibly_stale"
    try:
        dt = datetime.fromisoformat(updated)
        age = datetime.now() - dt
        if age < timedelta(days=FRESHNESS_WARN_DAYS):
            return "current"
        elif age < timedelta(days=FRESHNESS_STALE_DAYS):
            return "possibly_stale"
        else:
            return "likely_stale"
    except (ValueError, TypeError):
        return "possibly_stale"


def _assess_trust(entry: dict[str, Any]) -> str:
    """Assess trust based on confidence score."""
    conf = entry.get("confidence", 0.5)
    if conf >= 0.8:
        return "trust"
    elif conf >= 0.5:
        return "verify_before_use"
    else:
        return "ignore"


class RetrievalEngine:
    """
    Three-mode retrieval with merged scoring.
    Searches across all stores in a MemoryStore.
    """

    def __init__(self, memory_store: MemoryStore, embeddings_cache: EmbeddingsCache):
        self.store = memory_store
        self.embeddings = embeddings_cache

    def retrieve(
        self,
        query: str,
        top_k: int = MEMORY_TOP_K,
        stores: list[str] | None = None,
    ) -> list[RetrievedMemory]:
        """
        Retrieve relevant memories using all three modes.
        Returns top-K scored and deduplicated results.
        """
        if stores is None:
            stores = ["facts", "episodes", "procedures", "relations"]

        candidates: dict[str, dict[str, Any]] = {}  # key -> {entry, store, scores}

        for store_name in stores:
            store_data = self.store.get_all(store_name)

            # 1. Direct lookup — exact key or prefix
            direct_results = self._direct_lookup(query, store_data)
            for key, entry in direct_results.items():
                self._add_candidate(candidates, key, entry, store_name, "direct", 1.0)

            # 2. Semantic search
            semantic_results = self._semantic_search(query, store_data, top_k * 2)
            for key, score in semantic_results:
                entry = store_data.get(key, {})
                self._add_candidate(candidates, key, entry, store_name, "semantic", score)

            # 3. Fuzzy/keyword search
            fuzzy_results = self._fuzzy_search(query, store_data, top_k * 2)
            for key, score in fuzzy_results:
                entry = store_data.get(key, {})
                self._add_candidate(candidates, key, entry, store_name, "fuzzy", score)

        # Merge scores and rank
        results = []
        for key, cand in candidates.items():
            scores = cand["scores"]
            combined = (
                scores.get("semantic", 0.0) * RETRIEVAL_WEIGHTS["semantic"]
                + scores.get("fuzzy", 0.0) * RETRIEVAL_WEIGHTS["fuzzy"]
                + scores.get("direct", 0.0) * RETRIEVAL_WEIGHTS["direct"]
            )
            entry = cand["entry"]
            results.append(RetrievedMemory(
                entry=entry if isinstance(entry, dict) else {"value": str(entry)},
                store_name=cand["store"],
                score=round(combined, 4),
                freshness=_assess_freshness(entry if isinstance(entry, dict) else {}),
                trust=_assess_trust(entry if isinstance(entry, dict) else {}),
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def _direct_lookup(self, query: str, store_data: dict) -> dict[str, Any]:
        """Exact key or prefix match."""
        results = {}
        query_lower = query.lower().replace(" ", ".")

        for key, entry in store_data.items():
            if key == query_lower or key.startswith(query_lower + "."):
                results[key] = entry
            # Also check if any query word is in the key
            for word in query.lower().split():
                if word in key.lower():
                    results[key] = entry

        return results

    def _semantic_search(self, query: str, store_data: dict, top_k: int) -> list[tuple[str, float]]:
        """Embedding-based semantic search."""
        if not store_data:
            return []

        # Ensure all entries have embeddings
        for key, entry in store_data.items():
            text = _entry_to_text(key, entry)
            self.embeddings.get_or_compute(key, text)

        return self.embeddings.search(
            query,
            top_k=top_k,
            threshold=MEMORY_SIMILARITY_THRESHOLD,
        )

    def _fuzzy_search(self, query: str, store_data: dict, top_k: int) -> list[tuple[str, float]]:
        """Fuzzy/keyword matching."""
        results = []
        for key, entry in store_data.items():
            text = _entry_to_text(key, entry)
            score = _fuzzy_match(query, text)
            threshold = MEMORY_FUZZY_THRESHOLD / 100.0
            if score >= threshold:
                results.append((key, score))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def _add_candidate(
        self,
        candidates: dict,
        key: str,
        entry: Any,
        store_name: str,
        mode: str,
        score: float,
    ):
        if key not in candidates:
            candidates[key] = {"entry": entry, "store": store_name, "scores": {}}
        candidates[key]["scores"][mode] = max(
            candidates[key]["scores"].get(mode, 0.0), score
        )


def _entry_to_text(key: str, entry: Any) -> str:
    """Convert a memory entry to searchable text."""
    parts = [key]
    if isinstance(entry, dict):
        for field in ("value", "summary", "description", "trigger"):
            if field in entry:
                parts.append(str(entry[field]))
        for tag in entry.get("tags", []):
            parts.append(str(tag))  # coerce — LLMs sometimes emit year-tags as ints
    elif isinstance(entry, str):
        parts.append(entry)
    return " ".join(parts)
