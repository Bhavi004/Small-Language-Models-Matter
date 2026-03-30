"""
Memory Agent — wraps retrieval + consolidation with LLM evaluation.
"""

from __future__ import annotations

import time
import yaml
from datetime import datetime
from pathlib import Path
from typing import Any, TYPE_CHECKING

from pydantic_ai import Agent

from slmm.constants import MODEL_NAME, MEMORY_PAYLOAD_BUDGET
from slmm.utils.model import ModelProvider
from slmm.utils.prompt_utils import get_system_prompt

from .consolidation import ConsolidationEngine
from .embeddings import EmbeddingsCache
from .retrieval import RetrievalEngine
from .store import MemoryStore
from .types import RetrievedMemory

if TYPE_CHECKING:
    from slmm.utils.logger import SessionLogger

_MEMORY_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


class MemoryAgent:
    """
    High-level memory interface for the Orchestrator.
    Handles retrieval with LLM evaluation and consolidation.
    """

    def __init__(
        self,
        working_dir: str,
        model_name: str = MODEL_NAME,
        logger: SessionLogger | None = None,
    ):
        self.store = MemoryStore(working_dir)
        self.embeddings = EmbeddingsCache(self.store.embeddings_cache)
        self.retrieval = RetrievalEngine(self.store, self.embeddings)
        self.consolidation = ConsolidationEngine(
            self.store, self.embeddings, model_name=model_name, logger=logger
        )
        self.model = ModelProvider().get_model(model_name=model_name)
        self.eval_agent = Agent(model=self.model)
        self.logger = logger

    async def retrieve(
        self,
        query: str,
        task_context: str = "",
    ) -> str:
        """
        Retrieve and evaluate memories for the current query.
        Returns a formatted YAML payload ready for Brain injection.
        """
        t0 = time.perf_counter()

        # Get candidates
        candidates = self.retrieval.retrieve(query)

        if not candidates:
            if self.logger:
                self.logger.log_system_event(
                    "memory_retrieval",
                    details={"query": query, "candidates": 0, "payload": ""},
                )
            return ""

        # Evaluate with LLM
        evaluated = await self._evaluate_candidates(query, task_context, candidates)

        # Format as YAML payload
        payload = self._format_payload(evaluated)
        duration_ms = (time.perf_counter() - t0) * 1000

        if self.logger:
            self.logger.log_system_event(
                "memory_retrieval",
                details={
                    "query": query,
                    "candidates": len(candidates),
                    "selected": len(evaluated),
                    "payload_chars": len(payload),
                    "duration_ms": round(duration_ms),
                },
            )

        return payload

    async def consolidate(
        self,
        task_summary: str,
        files_touched: list[str] | None = None,
        decisions: list[str] | None = None,
        outcome: str = "",
        session_context: str = "",
    ) -> dict[str, Any]:
        """Consolidate memories after task completion."""
        stats = await self.consolidation.consolidate(
            task_summary=task_summary,
            files_touched=files_touched,
            decisions=decisions,
            outcome=outcome,
            session_context=session_context,
        )
        return stats

    async def _evaluate_candidates(
        self,
        query: str,
        task_context: str,
        candidates: list[RetrievedMemory],
    ) -> list[RetrievedMemory]:
        """Use LLM to evaluate which candidates are actually relevant."""
        if not candidates:
            return []

        # Build candidate list for evaluation
        candidate_text = yaml.dump(
            [
                {
                    "key": c.entry.get("key", "unknown"),
                    "value": c.entry.get("value", c.entry.get("summary", str(c.entry))),
                    "score": c.score,
                    "freshness": c.freshness,
                    "trust": c.trust,
                }
                for c in candidates
            ],
            default_flow_style=False,
        )

        instructions = get_system_prompt(
            template_dir=_MEMORY_TEMPLATE_DIR,
            template_path="memory-evaluate.j2",
            prompt_args={
                "current_date": datetime.now().strftime("%Y-%m-%d"),
                "query": query,
                "task_context": task_context,
                "candidates": candidate_text,
            },
        )

        try:
            t0 = time.perf_counter()
            result = await self.eval_agent.run(candidate_text, instructions=instructions)
            duration_ms = (time.perf_counter() - t0) * 1000

            raw = str(result.output)

            if self.logger:
                self.logger.log_llm_request(
                    purpose="memory_evaluate",
                    model=MODEL_NAME,
                    system_prompt=instructions,
                    user_input=candidate_text[:500],
                    raw_response=raw,
                    duration_ms=duration_ms,
                )

            # Parse evaluation results
            return self._parse_evaluation(raw, candidates)

        except Exception:
            # On failure, return all candidates above threshold
            return [c for c in candidates if c.score > 0.3]

    def _parse_evaluation(
        self,
        raw: str,
        candidates: list[RetrievedMemory],
    ) -> list[RetrievedMemory]:
        """Parse LLM evaluation to filter candidates."""
        import re
        # Try to extract YAML
        match = re.search(r"```(?:yaml)?\s*\n(.*?)```", raw, re.DOTALL)
        yaml_str = match.group(1) if match else raw

        try:
            data = yaml.safe_load(yaml_str)
        except Exception:
            # Fallback: return top candidates
            return candidates[:3]

        if not isinstance(data, list):
            data = data.get("memories", data.get("selected", [])) if isinstance(data, dict) else []

        # Match evaluated entries back to candidates
        selected_keys = set()
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    key = item.get("key", "")
                    relevance = item.get("relevance", "medium")
                    if relevance in ("high", "medium"):
                        selected_keys.add(key)
                elif isinstance(item, str):
                    selected_keys.add(item)

        if not selected_keys:
            return candidates[:3]

        evaluated = []
        for c in candidates:
            entry_key = c.entry.get("key", "")
            if entry_key in selected_keys:
                evaluated.append(c)

        return evaluated if evaluated else candidates[:3]

    def _format_payload(self, memories: list[RetrievedMemory]) -> str:
        """Format evaluated memories into a YAML payload for Brain context."""
        if not memories:
            return ""

        entries = []
        for m in memories:
            entry = {
                "key": m.entry.get("key", "unknown"),
                "value": m.entry.get("value", m.entry.get("summary", str(m.entry))),
            }
            if m.freshness != "current":
                entry["freshness"] = m.freshness
            if m.trust != "trust":
                entry["trust"] = m.trust
            entries.append(entry)

        payload = yaml.dump(entries, default_flow_style=False)

        # Enforce token budget
        estimated_tokens = len(payload) // 4
        if estimated_tokens > MEMORY_PAYLOAD_BUDGET:
            # Truncate to budget
            char_limit = MEMORY_PAYLOAD_BUDGET * 4
            payload = payload[:char_limit] + "\n# ... (truncated, use memory_lookup for details)"

        return payload

    # ── Direct access methods ────────────────────────────

    def search(self, query: str, top_k: int = 5) -> list[RetrievedMemory]:
        """Direct semantic + fuzzy search without LLM evaluation."""
        return self.retrieval.retrieve(query, top_k=top_k)

    def get(self, store_name: str, key: str) -> dict[str, Any] | None:
        return self.store.get(store_name, key)

    def forget(self, store_name: str, key: str) -> bool:
        self.embeddings.remove(key)
        return self.store.delete(store_name, key)

    def stats(self) -> dict[str, Any]:
        return self.store.stats()

    def list_keys(self, store_name: str) -> list[str]:
        return self.store.list_keys(store_name)

    def save(self):
        self.store.save()
