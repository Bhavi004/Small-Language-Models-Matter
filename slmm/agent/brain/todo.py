"""
TodoList data structure for Brain task management.
Tracks tasks, their status, dependencies, and results.
"""

from __future__ import annotations

try:
    from enum import StrEnum
except ImportError:
    from enum import Enum
    class StrEnum(str, Enum): pass
from typing import Any

from pydantic import BaseModel, Field


class TaskStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class TodoItem(BaseModel):
    """A single task in the Brain's plan."""
    id: str = Field(description="Short identifier for the task")
    instruction: str = Field(description="What the execution agent should do")
    tools_needed: list[str] = Field(default_factory=list, description="Tool families required: filesystem, shell, search, web")
    depends_on: list[str] = Field(default_factory=list, description="Task IDs this depends on")
    context_keys: list[str] = Field(default_factory=list, description="Memory keys or file paths needed")
    expected_outcome: str = Field(default="", description="What success looks like")
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    result: str = Field(default="", description="Compressed result after execution")
    error: str = Field(default="", description="Error message if failed")

    def mark_done(self, result: str):
        self.status = TaskStatus.COMPLETED
        self.result = result

    def mark_failed(self, error: str):
        self.status = TaskStatus.FAILED
        self.error = error

    def to_compact(self) -> dict[str, Any]:
        """Compact YAML-friendly representation for context injection."""
        d: dict[str, Any] = {"id": self.id, "instruction": self.instruction}
        if self.tools_needed:
            d["tools"] = self.tools_needed
        if self.depends_on:
            d["depends_on"] = self.depends_on
        if self.expected_outcome:
            d["expected"] = self.expected_outcome
        if self.status != TaskStatus.PENDING:
            d["status"] = self.status.value
        if self.result:
            d["result"] = self.result
        if self.error:
            d["error"] = self.error
        return d


class BrainPlan(BaseModel):
    """The Brain's output: a plan with strategy and tasks."""
    complexity: float = Field(default=1.0, ge=1.0, le=10.0, description="Complexity score 1-10")
    strategy: str = Field(default="single", description="single | sequential | parallel | hierarchical")
    tasks: list[TodoItem] = Field(default_factory=list)
    reasoning: str = Field(default="", description="Brief explanation of the plan")


class BrainDecision(BaseModel):
    """The Brain's evaluation of a completed task."""
    action: str = Field(description="next | adjust | retry | ask_human | complete")
    reasoning: str = Field(default="", description="Why this decision")
    adjusted_tasks: list[TodoItem] = Field(default_factory=list, description="New task list if action=adjust")
    retry_instruction: str = Field(default="", description="Adjusted instruction if action=retry")
    question: str = Field(default="", description="Question for user if action=ask_human")
    final_summary: str = Field(default="", description="Final response if action=complete")


class TodoList:
    """Manages task execution state for the Brain."""

    def __init__(self, plan: BrainPlan):
        self.plan = plan
        self.completed: list[TodoItem] = []
        self.iteration = 0

    @property
    def pending(self) -> list[TodoItem]:
        return [t for t in self.plan.tasks if t.status == TaskStatus.PENDING]

    @property
    def all_done(self) -> bool:
        return all(t.status in (TaskStatus.COMPLETED, TaskStatus.SKIPPED) for t in self.plan.tasks)

    @property
    def next_ready(self) -> list[TodoItem]:
        """Tasks whose dependencies are all completed."""
        completed_ids = {t.id for t in self.plan.tasks if t.status == TaskStatus.COMPLETED}
        return [
            t for t in self.plan.tasks
            if t.status == TaskStatus.PENDING
            and all(dep in completed_ids for dep in t.depends_on)
        ]

    def complete_task(self, task_id: str, result: str):
        for t in self.plan.tasks:
            if t.id == task_id:
                t.mark_done(result)
                self.completed.append(t)
                return
        raise KeyError(f"Task {task_id} not found")

    def fail_task(self, task_id: str, error: str):
        for t in self.plan.tasks:
            if t.id == task_id:
                t.mark_failed(error)
                return
        raise KeyError(f"Task {task_id} not found")

    def replace_remaining(self, new_tasks: list[TodoItem]):
        """Replace all pending tasks with a new list (for plan adjustment)."""
        kept = [t for t in self.plan.tasks if t.status != TaskStatus.PENDING]
        self.plan.tasks = kept + new_tasks

    def get_compact_state(self) -> dict[str, Any]:
        """Compact representation of current state for Brain context."""
        return {
            "strategy": self.plan.strategy,
            "complexity": self.plan.complexity,
            "completed": [t.to_compact() for t in self.completed],
            "remaining": [t.to_compact() for t in self.pending],
            "iteration": self.iteration,
        }
