"""
MemoryStore — five dictionaries persisted as JSON files.
Supports CRUD, prefix scans, and dirty tracking.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from slmm.constants import MEMORY_DIR, GLOBAL_MEMORY_DIR

from .persistence import load_store, save_store, ensure_dir, cleanup_backups
from .types import MemoryEntry, EpisodeEntry, ProcedureEntry, RelationEntry


def _project_hash(working_dir: str) -> str:
    """Stable hash for a project directory path."""
    return hashlib.sha256(working_dir.encode()).hexdigest()[:12]


class MemoryStore:
    """
    Five-store memory system with project + global tiers.

    Stores: facts, episodes, procedures, relations, embeddings_cache
    Each is a dict[str, dict] persisted as JSON.
    """

    STORE_NAMES = ("facts", "episodes", "procedures", "relations", "embeddings_cache")

    def __init__(self, working_dir: str):
        self.working_dir = working_dir
        project_hash = _project_hash(working_dir)

        self.project_dir = MEMORY_DIR / project_hash
        self.global_dir = GLOBAL_MEMORY_DIR
        ensure_dir(self.project_dir)
        ensure_dir(self.global_dir)

        # Project-level stores
        self.facts: dict[str, dict[str, Any]] = load_store(self.project_dir / "facts.json")
        self.episodes: dict[str, dict[str, Any]] = load_store(self.project_dir / "episodes.json")
        self.procedures: dict[str, dict[str, Any]] = load_store(self.project_dir / "procedures.json")
        self.relations: dict[str, dict[str, Any]] = load_store(self.project_dir / "relations.json")
        self.embeddings_cache: dict[str, list[float]] = load_store(self.project_dir / "embeddings_cache.json")

        # Global stores
        self.global_facts: dict[str, dict[str, Any]] = load_store(self.global_dir / "facts.json")
        self.global_procedures: dict[str, dict[str, Any]] = load_store(self.global_dir / "procedures.json")

        self._dirty = False
        self._save_counter = 0

    @property
    def dirty(self) -> bool:
        return self._dirty

    def _mark_dirty(self):
        self._dirty = True
        self._save_counter += 1

    # ── CRUD ─────────────────────────────────────────────

    def get(self, store_name: str, key: str) -> dict[str, Any] | None:
        """Get a single entry by key."""
        store = self._get_store(store_name)
        entry = store.get(key)
        if entry and isinstance(entry, dict):
            entry["access_count"] = entry.get("access_count", 0) + 1
            self._mark_dirty()
        return entry

    def put(self, store_name: str, key: str, value: dict[str, Any]):
        """Insert or update an entry."""
        store = self._get_store(store_name)
        store[key] = value
        self._mark_dirty()

    def delete(self, store_name: str, key: str) -> bool:
        """Delete an entry. Returns True if it existed."""
        store = self._get_store(store_name)
        if key in store:
            del store[key]
            self._mark_dirty()
            return True
        return False

    def get_prefix(self, store_name: str, prefix: str) -> dict[str, dict[str, Any]]:
        """Get all entries whose key starts with prefix."""
        store = self._get_store(store_name)
        return {k: v for k, v in store.items() if k.startswith(prefix)}

    def list_keys(self, store_name: str) -> list[str]:
        """List all keys in a store."""
        return list(self._get_store(store_name).keys())

    def get_all(self, store_name: str) -> dict[str, dict[str, Any]]:
        """Get all entries from a store."""
        return dict(self._get_store(store_name))

    def count(self, store_name: str) -> int:
        return len(self._get_store(store_name))

    # ── Merged retrieval (project + global) ──────────────

    def get_merged_facts(self) -> dict[str, dict[str, Any]]:
        """Facts from both tiers. Project takes priority on conflicts."""
        merged = dict(self.global_facts)
        merged.update(self.facts)  # Project overrides global
        return merged

    def get_merged_procedures(self) -> dict[str, dict[str, Any]]:
        merged = dict(self.global_procedures)
        merged.update(self.procedures)
        return merged

    # ── Persistence ──────────────────────────────────────

    def save(self):
        """Persist all dirty stores to disk."""
        if not self._dirty:
            return

        save_store(self.project_dir / "facts.json", self.facts)
        save_store(self.project_dir / "episodes.json", self.episodes)
        save_store(self.project_dir / "procedures.json", self.procedures)
        save_store(self.project_dir / "relations.json", self.relations)
        save_store(self.project_dir / "embeddings_cache.json", self.embeddings_cache)

        save_store(self.global_dir / "facts.json", self.global_facts)
        save_store(self.global_dir / "procedures.json", self.global_procedures)

        cleanup_backups(self.project_dir)
        cleanup_backups(self.global_dir)
        self._dirty = False

    def stats(self) -> dict[str, Any]:
        """Return counts and disk size info."""
        total_entries = sum(self.count(s) for s in self.STORE_NAMES)
        disk_bytes = sum(
            f.stat().st_size
            for f in self.project_dir.glob("*.json")
            if f.exists()
        )
        return {
            "project_dir": str(self.project_dir),
            "stores": {name: self.count(name) for name in self.STORE_NAMES},
            "total_entries": total_entries,
            "disk_bytes": disk_bytes,
            "global_facts": len(self.global_facts),
            "global_procedures": len(self.global_procedures),
        }

    # ── Internal ─────────────────────────────────────────

    def _get_store(self, name: str) -> dict:
        stores = {
            "facts": self.facts,
            "episodes": self.episodes,
            "procedures": self.procedures,
            "relations": self.relations,
            "embeddings_cache": self.embeddings_cache,
            "global_facts": self.global_facts,
            "global_procedures": self.global_procedures,
        }
        if name not in stores:
            raise KeyError(f"Unknown store: {name}. Valid: {list(stores.keys())}")
        return stores[name]
