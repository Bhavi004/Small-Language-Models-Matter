"""Tests for the Memory system — store, persistence, embeddings, retrieval, types."""

import json
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch

from slmm.agent.memory.types import (
    MemoryEntry,
    EpisodeEntry,
    ProcedureEntry,
    RelationEntry,
    RetrievedMemory,
    MemoryType,
)
from slmm.agent.memory.persistence import load_store, save_store, ensure_dir, cleanup_backups
from slmm.agent.memory.store import MemoryStore, _project_hash
from slmm.agent.memory.embeddings import (
    compute_embedding,
    cosine_similarity,
    semantic_search,
    EmbeddingsCache,
    _tfidf_embedding,
)
from slmm.agent.memory.retrieval import RetrievalEngine, _fuzzy_match, _assess_freshness, _assess_trust


# ══════════════════════════════════════════════════════
# Memory Types
# ══════════════════════════════════════════════════════

class TestMemoryEntry:
    def test_create(self):
        entry = MemoryEntry(key="project.test_command", value="pytest")
        assert entry.key == "project.test_command"
        assert entry.value == "pytest"
        assert entry.memory_type == MemoryType.FACT
        assert entry.confidence == 0.8
        assert entry.access_count == 0

    def test_touch(self):
        entry = MemoryEntry(key="test", value="val")
        entry.touch()
        assert entry.access_count == 1

    def test_to_dict_roundtrip(self):
        entry = MemoryEntry(key="test", value="val", tags=["code"])
        d = entry.to_dict()
        restored = MemoryEntry.from_dict(d)
        assert restored.key == "test"
        assert restored.tags == ["code"]


class TestEpisodeEntry:
    def test_create(self):
        ep = EpisodeEntry(
            key="ep_20260321",
            summary="Refactored auth module",
            files_touched=["src/auth.py"],
            decisions=["Use middleware pattern"],
            outcome="success",
        )
        assert ep.key == "ep_20260321"
        assert len(ep.files_touched) == 1
        assert ep.confidence == 0.9


class TestRelationEntry:
    def test_key_generation(self):
        rel = RelationEntry(
            source="codebase.auth",
            target="codebase.jwt",
            relation_type="uses",
        )
        assert rel.key == "codebase.auth--uses-->codebase.jwt"


class TestRetrievedMemory:
    def test_create(self):
        rm = RetrievedMemory(
            entry={"key": "test", "value": "val"},
            store_name="facts",
            score=0.85,
            relevance="high",
        )
        assert rm.score == 0.85


# ══════════════════════════════════════════════════════
# Persistence
# ══════════════════════════════════════════════════════

class TestPersistence:
    def test_save_and_load(self, tmp_path):
        filepath = tmp_path / "test.json"
        data = {"key1": {"value": "hello"}, "key2": {"value": "world"}}
        save_store(filepath, data, backup=False)
        loaded = load_store(filepath)
        assert loaded == data

    def test_load_missing_file(self, tmp_path):
        filepath = tmp_path / "nonexistent.json"
        assert load_store(filepath) == {}

    def test_load_corrupt_file(self, tmp_path):
        filepath = tmp_path / "corrupt.json"
        filepath.write_text("not valid json {{{")
        assert load_store(filepath) == {}

    def test_backup_on_save(self, tmp_path):
        filepath = tmp_path / "test.json"
        save_store(filepath, {"v": 1}, backup=False)
        save_store(filepath, {"v": 2}, backup=True)
        backups = list(tmp_path.glob("*.bak"))
        assert len(backups) >= 1

    def test_ensure_dir(self, tmp_path):
        new_dir = tmp_path / "a" / "b" / "c"
        ensure_dir(new_dir)
        assert new_dir.is_dir()

    def test_cleanup_backups(self, tmp_path):
        filepath = tmp_path / "facts.json"
        for i in range(10):
            bak = tmp_path / f"facts.2026010{i}_120000.bak"
            bak.write_text("{}")
        cleanup_backups(tmp_path, keep=3)
        remaining = list(tmp_path.glob("facts.*.bak"))
        assert len(remaining) == 3


# ══════════════════════════════════════════════════════
# Memory Store
# ══════════════════════════════════════════════════════

class TestMemoryStore:
    @pytest.fixture
    def store(self, tmp_path):
        with patch("slmm.agent.memory.store.MEMORY_DIR", tmp_path / "memory"):
            with patch("slmm.agent.memory.store.GLOBAL_MEMORY_DIR", tmp_path / "global"):
                return MemoryStore("/test/project")

    def test_put_and_get(self, store):
        store.put("facts", "test.key", {"value": "hello", "confidence": 0.9})
        result = store.get("facts", "test.key")
        assert result["value"] == "hello"

    def test_delete(self, store):
        store.put("facts", "test.key", {"value": "hello"})
        assert store.delete("facts", "test.key")
        assert store.get("facts", "test.key") is None

    def test_delete_nonexistent(self, store):
        assert not store.delete("facts", "nonexistent")

    def test_get_prefix(self, store):
        store.put("facts", "codebase.auth.jwt", {"value": "uses JWT"})
        store.put("facts", "codebase.auth.middleware", {"value": "FastAPI middleware"})
        store.put("facts", "codebase.db.postgres", {"value": "PostgreSQL"})

        auth = store.get_prefix("facts", "codebase.auth.")
        assert len(auth) == 2

    def test_list_keys(self, store):
        store.put("facts", "a", {"v": 1})
        store.put("facts", "b", {"v": 2})
        keys = store.list_keys("facts")
        assert set(keys) == {"a", "b"}

    def test_count(self, store):
        store.put("facts", "a", {"v": 1})
        store.put("facts", "b", {"v": 2})
        assert store.count("facts") == 2

    def test_save_and_reload(self, store, tmp_path):
        store.put("facts", "test.key", {"value": "persist me"})
        store.save()
        assert not store.dirty

        # Create new store pointing to same dir
        with patch("slmm.agent.memory.store.MEMORY_DIR", tmp_path / "memory"):
            with patch("slmm.agent.memory.store.GLOBAL_MEMORY_DIR", tmp_path / "global"):
                store2 = MemoryStore("/test/project")
        result = store2.get("facts", "test.key")
        assert result is not None
        assert result["value"] == "persist me"

    def test_merged_facts(self, store):
        store.put("global_facts", "user.style", {"value": "concise"})
        store.put("facts", "project.framework", {"value": "fastapi"})
        merged = store.get_merged_facts()
        assert "user.style" in merged
        assert "project.framework" in merged

    def test_stats(self, store):
        store.put("facts", "a", {"v": 1})
        store.put("episodes", "b", {"v": 2})
        stats = store.stats()
        assert stats["total_entries"] == 2
        assert stats["stores"]["facts"] == 1
        assert stats["stores"]["episodes"] == 1

    def test_invalid_store_raises(self, store):
        with pytest.raises(KeyError):
            store.get("invalid_store", "key")

    def test_project_hash_deterministic(self):
        h1 = _project_hash("/test/project")
        h2 = _project_hash("/test/project")
        h3 = _project_hash("/different/project")
        assert h1 == h2
        assert h1 != h3


# ══════════════════════════════════════════════════════
# Embeddings
# ══════════════════════════════════════════════════════

class TestEmbeddings:
    def test_tfidf_embedding(self):
        vec = _tfidf_embedding("hello world")
        assert len(vec) == 384  # EMBEDDING_DIM
        # Should be normalized
        norm = sum(x * x for x in vec) ** 0.5
        assert abs(norm - 1.0) < 0.01

    def test_cosine_similarity_identical(self):
        vec = [1.0, 0.0, 0.0]
        assert cosine_similarity(vec, vec) == pytest.approx(1.0)

    def test_cosine_similarity_orthogonal(self):
        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        assert cosine_similarity(a, b) == pytest.approx(0.0)

    def test_cosine_similarity_empty(self):
        assert cosine_similarity([], []) == 0.0

    def test_semantic_search(self):
        embeddings = {
            "key1": _tfidf_embedding("python programming"),
            "key2": _tfidf_embedding("java development"),
            "key3": _tfidf_embedding("python coding language"),
        }
        query_emb = _tfidf_embedding("python code")
        results = semantic_search(query_emb, embeddings, top_k=2)
        assert len(results) <= 2
        # Python-related keys should score higher
        keys = [r[0] for r in results]
        assert "key1" in keys or "key3" in keys

    def test_embeddings_cache(self):
        cache_dict = {}
        cache = EmbeddingsCache(cache_dict)
        emb = cache.get_or_compute("test", "hello world")
        assert len(emb) == 384
        assert "test" in cache_dict

        # Second call should return cached
        emb2 = cache.get_or_compute("test", "different text")
        assert emb == emb2  # Same because cached

    def test_embeddings_cache_update(self):
        cache_dict = {}
        cache = EmbeddingsCache(cache_dict)
        emb1 = cache.get_or_compute("test", "hello")
        emb2 = cache.update("test", "completely different text")
        # Updated should be different (with high probability)
        assert emb1 != emb2

    def test_embeddings_cache_remove(self):
        cache_dict = {"test": [0.0] * 384}
        cache = EmbeddingsCache(cache_dict)
        cache.remove("test")
        assert "test" not in cache_dict

    def test_embeddings_cache_search(self):
        cache_dict = {}
        cache = EmbeddingsCache(cache_dict)
        cache.get_or_compute("auth", "authentication jwt token")
        cache.get_or_compute("db", "database postgresql queries")
        cache.get_or_compute("api", "api endpoint routes")

        results = cache.search("authentication", top_k=2)
        assert len(results) <= 2


# ══════════════════════════════════════════════════════
# Retrieval helpers
# ══════════════════════════════════════════════════════

class TestRetrievalHelpers:
    def test_fuzzy_match_exact(self):
        score = _fuzzy_match("python", "python")
        assert score > 0.8

    def test_fuzzy_match_partial(self):
        score = _fuzzy_match("authentication", "authentication middleware")
        assert score > 0.0

    def test_fuzzy_match_no_match(self):
        score = _fuzzy_match("xyz123", "hello world")
        assert score < 0.5

    def test_assess_freshness_current(self):
        from datetime import datetime
        entry = {"updated_at": datetime.now().isoformat()}
        assert _assess_freshness(entry) == "current"

    def test_assess_freshness_stale(self):
        entry = {"updated_at": "2020-01-01T00:00:00"}
        assert _assess_freshness(entry) == "likely_stale"

    def test_assess_freshness_missing(self):
        assert _assess_freshness({}) == "possibly_stale"

    def test_assess_trust_high(self):
        assert _assess_trust({"confidence": 0.9}) == "trust"

    def test_assess_trust_medium(self):
        assert _assess_trust({"confidence": 0.6}) == "verify_before_use"

    def test_assess_trust_low(self):
        assert _assess_trust({"confidence": 0.3}) == "ignore"


class TestRetrievalEngine:
    @pytest.fixture
    def engine(self, tmp_path):
        with patch("slmm.agent.memory.store.MEMORY_DIR", tmp_path / "memory"):
            with patch("slmm.agent.memory.store.GLOBAL_MEMORY_DIR", tmp_path / "global"):
                store = MemoryStore("/test/project")
        store.put("facts", "project.test_command", {
            "key": "project.test_command",
            "value": "pytest",
            "confidence": 0.9,
            "updated_at": "2026-03-20T10:00:00",
        })
        store.put("facts", "codebase.auth.uses_jwt", {
            "key": "codebase.auth.uses_jwt",
            "value": "Uses JWT for authentication with PyJWT library",
            "confidence": 0.85,
            "updated_at": "2026-03-20T10:00:00",
        })
        store.put("facts", "codebase.db.postgres", {
            "key": "codebase.db.postgres",
            "value": "PostgreSQL database with SQLAlchemy ORM",
            "confidence": 0.8,
            "updated_at": "2026-03-20T10:00:00",
        })

        embeddings_cache = EmbeddingsCache(store.embeddings_cache)
        return RetrievalEngine(store, embeddings_cache)

    def test_retrieve_returns_results(self, engine):
        results = engine.retrieve("JWT authentication token")
        assert len(results) > 0

    def test_retrieve_relevance(self, engine):
        results = engine.retrieve("test command")
        # Should find project.test_command
        keys = [r.entry.get("key", "") for r in results]
        assert "project.test_command" in keys

    def test_retrieve_top_k(self, engine):
        results = engine.retrieve("something", top_k=2)
        assert len(results) <= 2

    def test_retrieve_empty_store(self, tmp_path):
        with patch("slmm.agent.memory.store.MEMORY_DIR", tmp_path / "memory"):
            with patch("slmm.agent.memory.store.GLOBAL_MEMORY_DIR", tmp_path / "global"):
                store = MemoryStore("/empty/project")
        cache = EmbeddingsCache(store.embeddings_cache)
        engine = RetrievalEngine(store, cache)
        results = engine.retrieve("anything")
        assert results == []
