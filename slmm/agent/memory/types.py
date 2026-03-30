"""
Type definitions for the memory system.
All memory entries carry metadata for confidence, timestamps, and access tracking.
"""

from __future__ import annotations

from datetime import datetime
try:
    from enum import StrEnum
except ImportError:
    from enum import Enum
    class StrEnum(str, Enum): pass
from typing import Any

from pydantic import BaseModel, Field


class MemoryType(StrEnum):
    FACT = "fact"
    EPISODE = "episode"
    PROCEDURE = "procedure"
    RELATION = "relation"


class MemoryEntry(BaseModel):
    """Base memory entry — a single fact or piece of knowledge."""
    key: str = Field(description="Dot-separated key, e.g. 'project.test_command'")
    value: str = Field(description="The stored knowledge")
    memory_type: MemoryType = Field(default=MemoryType.FACT)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    access_count: int = Field(default=0)

    def touch(self):
        """Record an access."""
        self.access_count += 1
        self.updated_at = datetime.now().isoformat()

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryEntry:
        return cls(**data)


class EpisodeEntry(BaseModel):
    """Compressed past interaction."""
    key: str = Field(description="Episode key, e.g. 'ep_20260321_refactor_auth'")
    summary: str = Field(description="Compressed summary of the interaction")
    files_touched: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    outcome: str = Field(default="")
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    access_count: int = Field(default=0)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeEntry:
        return cls(**data)


class ProcedureEntry(BaseModel):
    """Learned behavioral pattern."""
    key: str = Field(description="Procedure key, e.g. 'proc.always_run_tests_after_edit'")
    description: str = Field(description="What the procedure does")
    trigger: str = Field(default="", description="When to apply this procedure")
    steps: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    tags: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    access_count: int = Field(default=0)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProcedureEntry:
        return cls(**data)


class RelationEntry(BaseModel):
    """Entity relationship with temporal validity."""
    source: str = Field(description="Source entity key")
    target: str = Field(description="Target entity key")
    relation_type: str = Field(description="Type of relationship, e.g. 'uses', 'depends_on'")
    description: str = Field(default="")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    valid_from: str = Field(default_factory=lambda: datetime.now().isoformat())
    valid_until: str = Field(default="")
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())

    @property
    def key(self) -> str:
        return f"{self.source}--{self.relation_type}-->{self.target}"

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RelationEntry:
        return cls(**data)


class RetrievedMemory(BaseModel):
    """A memory candidate returned from retrieval with relevance scoring."""
    entry: dict[str, Any] = Field(description="The raw memory entry")
    store_name: str = Field(description="Which store it came from")
    score: float = Field(default=0.0, description="Combined relevance score 0-1")
    relevance: str = Field(default="medium", description="high | medium | low | none")
    freshness: str = Field(default="current", description="current | possibly_stale | likely_stale")
    trust: str = Field(default="trust", description="trust | verify_before_use | ignore")
