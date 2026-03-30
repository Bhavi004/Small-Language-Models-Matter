"""
ConsolidationEngine — extract, conflict-check, and arbitrate new memories.
Called after task completion to persist learned knowledge.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

import yaml

from pydantic_ai import Agent

from slmm.constants import MODEL_NAME, CONSOLIDATION_CONFLICT_TOP_K
from slmm.utils.model import ModelProvider
from slmm.utils.prompt_utils import get_system_prompt

from .embeddings import EmbeddingsCache
from .store import MemoryStore

if TYPE_CHECKING:
    from slmm.utils.logger import SessionLogger

_MEMORY_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


class ConsolidationEngine:
    """
    Pipeline: extract candidate memories → find conflicts → arbitrate → persist.
    """

    def __init__(
        self,
        memory_store: MemoryStore,
        embeddings_cache: EmbeddingsCache,
        model_name: str = MODEL_NAME,
        logger: SessionLogger | None = None,
    ):
        self.store = memory_store
        self.embeddings = embeddings_cache
        self.model = ModelProvider().get_model(model_name=model_name)
        self.agent = Agent(model=self.model)
        self.logger = logger

    async def consolidate(
        self,
        task_summary: str,
        files_touched: list[str] | None = None,
        decisions: list[str] | None = None,
        outcome: str = "",
        session_context: str = "",
    ) -> dict[str, Any]:
        """
        Full consolidation pipeline. Returns stats about what was created/updated.
        """
        stats = {"created": 0, "updated": 0, "merged": 0, "discarded": 0}

        # Step 1: Extract candidate memories from the task
        candidates = await self._extract_candidates(
            task_summary, files_touched or [], decisions or [], outcome
        )

        if not candidates:
            return stats

        # Step 2: For each candidate, find conflicts and arbitrate
        for candidate in candidates:
            key = candidate.get("key", "")
            value = candidate.get("value", "")
            store_name = candidate.get("store", "facts")
            action = candidate.get("action", "create")

            if action == "discard":
                stats["discarded"] += 1
                continue

            if action == "create":
                entry = {
                    "key": key,
                    "value": value,
                    "confidence": candidate.get("confidence", 0.8),
                    "tags": [str(t) for t in candidate.get("tags", [])],
                    "created_at": datetime.now().isoformat(),
                    "updated_at": datetime.now().isoformat(),
                    "access_count": 0,
                }
                self.store.put(store_name, key, entry)
                # Update embedding
                self.embeddings.update(key, f"{key} {value}")
                stats["created"] += 1

            elif action == "update":
                existing = self.store.get(store_name, key)
                if existing:
                    existing["value"] = value
                    existing["updated_at"] = datetime.now().isoformat()
                    existing["confidence"] = max(
                        existing.get("confidence", 0.5),
                        candidate.get("confidence", 0.8),
                    )
                    self.store.put(store_name, key, existing)
                    self.embeddings.update(key, f"{key} {value}")
                    stats["updated"] += 1
                else:
                    # Key doesn't exist — create instead
                    entry = {
                        "key": key,
                        "value": value,
                        "confidence": candidate.get("confidence", 0.8),
                        "tags": [str(t) for t in candidate.get("tags", [])],
                        "created_at": datetime.now().isoformat(),
                        "updated_at": datetime.now().isoformat(),
                        "access_count": 0,
                    }
                    self.store.put(store_name, key, entry)
                    self.embeddings.update(key, f"{key} {value}")
                    stats["created"] += 1

            elif action == "merge":
                existing = self.store.get(store_name, key)
                if existing:
                    existing_val = existing.get("value", "")
                    merged_val = f"{existing_val}; {value}"
                    existing["value"] = merged_val
                    existing["updated_at"] = datetime.now().isoformat()
                    self.store.put(store_name, key, existing)
                    self.embeddings.update(key, f"{key} {merged_val}")
                    stats["merged"] += 1
                else:
                    entry = {
                        "key": key,
                        "value": value,
                        "confidence": candidate.get("confidence", 0.8),
                        "tags": [str(t) for t in candidate.get("tags", [])],
                        "created_at": datetime.now().isoformat(),
                        "updated_at": datetime.now().isoformat(),
                        "access_count": 0,
                    }
                    self.store.put(store_name, key, entry)
                    self.embeddings.update(key, f"{key} {value}")
                    stats["created"] += 1

        # Save stores
        self.store.save()

        if self.logger:
            self.logger.log_system_event("memory_consolidation", details=stats)

        return stats

    async def _extract_candidates(
        self,
        task_summary: str,
        files_touched: list[str],
        decisions: list[str],
        outcome: str,
    ) -> list[dict[str, Any]]:
        """Use LLM to extract candidate memories from task results."""
        instructions = get_system_prompt(
            template_dir=_MEMORY_TEMPLATE_DIR,
            template_path="memory-consolidate.j2",
            prompt_args={
                "current_date": datetime.now().strftime("%Y-%m-%d"),
                "task_summary": task_summary,
                "files_touched": files_touched,
                "decisions": decisions,
                "outcome": outcome,
            },
        )

        prompt = f"Extract memories from this task completion:\n{task_summary}"

        t0 = time.perf_counter()
        result = await self.agent.run(prompt, instructions=instructions)
        duration_ms = (time.perf_counter() - t0) * 1000

        raw = str(result.output)

        if self.logger:
            self.logger.log_llm_request(
                purpose="memory_consolidation",
                model=MODEL_NAME,
                system_prompt=instructions,
                user_input=prompt,
                raw_response=raw,
                duration_ms=duration_ms,
            )

        return self._parse_candidates(raw)

    def _parse_candidates(self, raw: str) -> list[dict[str, Any]]:
        """Parse YAML candidate list from LLM output."""
        import re
        # Try fenced block
        match = re.search(r"```(?:yaml)?\s*\n(.*?)```", raw, re.DOTALL)
        yaml_str = match.group(1) if match else raw

        try:
            data = yaml.safe_load(yaml_str)
        except Exception:
            return []

        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
        if isinstance(data, dict) and "memories" in data:
            return [d for d in data["memories"] if isinstance(d, dict)]
        if isinstance(data, dict):
            return [data]
        return []

    async def handle_contradiction(
        self,
        key: str,
        store_name: str,
        new_value: str,
        reason: str,
    ):
        """
        Mid-loop contradiction: execution agent discovers stored memory is wrong.
        Update immediately.
        """
        existing = self.store.get(store_name, key)
        if existing:
            existing["value"] = new_value
            existing["updated_at"] = datetime.now().isoformat()
            # Lower confidence temporarily since it was contradicted
            existing["confidence"] = max(0.3, existing.get("confidence", 0.5) - 0.2)
            self.store.put(store_name, key, existing)
        else:
            self.store.put(store_name, key, {
                "key": key,
                "value": new_value,
                "confidence": 0.6,
                "tags": ["contradiction_fix"],
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "access_count": 0,
            })

        self.embeddings.update(key, f"{key} {new_value}")
        self.store.save()

        if self.logger:
            self.logger.log_system_event(
                "memory_contradiction",
                details={"key": key, "new_value": new_value, "reason": reason},
            )
