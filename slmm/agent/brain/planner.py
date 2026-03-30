"""
Task decomposition, dependency analysis, and strategy selection.
Parses LLM output into structured BrainPlan objects.
"""

from __future__ import annotations

import re
import yaml
from typing import Any

from .todo import BrainPlan, BrainDecision, TodoItem


def parse_plan_yaml(raw: str) -> BrainPlan:
    """Parse the Brain's YAML output into a BrainPlan."""
    yaml_block = _extract_yaml(raw)
    if not yaml_block:
        # Fallback: single task from raw text
        return BrainPlan(
            complexity=1.0,
            strategy="single",
            tasks=[TodoItem(
                id="task_1",
                instruction=raw.strip()[:500],
                tools_needed=["filesystem", "shell", "search"],
                expected_outcome="Complete the user request",
            )],
            reasoning="Could not parse structured plan; falling back to single task.",
        )

    try:
        data = yaml.safe_load(yaml_block)
        if not isinstance(data, dict):
            raise ValueError("YAML did not produce a dict")
    except Exception:
        return BrainPlan(
            complexity=1.0,
            strategy="single",
            tasks=[TodoItem(
                id="task_1",
                instruction=raw.strip()[:500],
                tools_needed=["filesystem", "shell", "search"],
                expected_outcome="Complete the user request",
            )],
            reasoning="YAML parse failed; falling back to single task.",
        )

    tasks = []
    raw_tasks = data.get("tasks", [])
    if isinstance(raw_tasks, list):
        for i, t in enumerate(raw_tasks):
            if isinstance(t, dict):
                tasks.append(TodoItem(
                    id=str(t.get("id", f"task_{i+1}")),
                    instruction=str(t.get("instruction", "")),
                    tools_needed=_ensure_list(t.get("tools_needed", [])),
                    depends_on=_ensure_list(t.get("depends_on", [])),
                    context_keys=_ensure_list(t.get("context_keys", [])),
                    expected_outcome=str(t.get("expected_outcome", "")),
                ))
            elif isinstance(t, str):
                tasks.append(TodoItem(
                    id=f"task_{i+1}",
                    instruction=t,
                    tools_needed=["filesystem", "shell", "search"],
                ))

    if not tasks:
        tasks = [TodoItem(
            id="task_1",
            instruction=raw.strip()[:500],
            tools_needed=["filesystem", "shell", "search"],
            expected_outcome="Complete the user request",
        )]

    strategy = str(data.get("strategy", "single"))
    if strategy not in ("single", "sequential", "parallel", "hierarchical"):
        strategy = "sequential" if len(tasks) > 1 else "single"

    return BrainPlan(
        complexity=float(data.get("complexity", 1.0)),
        strategy=strategy,
        tasks=tasks,
        reasoning=str(data.get("reasoning", "")),
    )


def parse_decision_yaml(raw: str) -> BrainDecision:
    """Parse the Brain's evaluation YAML into a BrainDecision."""
    yaml_block = _extract_yaml(raw)

    if not yaml_block:
        # Try to infer from raw text
        lower = raw.lower()
        if "complete" in lower:
            return BrainDecision(action="complete", final_summary=raw.strip())
        return BrainDecision(action="next", reasoning="Could not parse decision; proceeding to next.")

    try:
        data = yaml.safe_load(yaml_block)
        if not isinstance(data, dict):
            return BrainDecision(action="next", reasoning="YAML did not produce dict.")
    except Exception:
        return BrainDecision(action="next", reasoning="YAML parse failed; proceeding to next.")

    action = str(data.get("action", "next"))
    if action not in ("next", "adjust", "retry", "ask_human", "complete"):
        action = "next"

    adjusted_tasks = []
    if action == "adjust":
        raw_tasks = data.get("adjusted_tasks", data.get("tasks", []))
        if isinstance(raw_tasks, list):
            for i, t in enumerate(raw_tasks):
                if isinstance(t, dict):
                    adjusted_tasks.append(TodoItem(
                        id=str(t.get("id", f"adj_{i+1}")),
                        instruction=str(t.get("instruction", "")),
                        tools_needed=_ensure_list(t.get("tools_needed", [])),
                        depends_on=_ensure_list(t.get("depends_on", [])),
                        expected_outcome=str(t.get("expected_outcome", "")),
                    ))

    return BrainDecision(
        action=action,
        reasoning=str(data.get("reasoning", "")),
        adjusted_tasks=adjusted_tasks,
        retry_instruction=str(data.get("retry_instruction", "")),
        question=str(data.get("question", "")),
        final_summary=str(data.get("final_summary", data.get("summary", ""))),
    )


def _extract_yaml(text: str) -> str | None:
    """Extract YAML block from text, handling ```yaml fences."""
    # Try fenced block first
    match = re.search(r"```(?:yaml)?\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Try raw YAML (starts with key: or -)
    lines = text.strip().split("\n")
    yaml_lines = []
    started = False
    for line in lines:
        stripped = line.strip()
        if not started and (re.match(r"^[a-zA-Z_]\w*:", stripped) or stripped.startswith("-")):
            started = True
        if started:
            yaml_lines.append(line)

    if yaml_lines:
        return "\n".join(yaml_lines)
    return None


def _ensure_list(val: Any) -> list[str]:
    """Coerce a value to a list of strings."""
    if isinstance(val, list):
        return [str(v) for v in val]
    if isinstance(val, str):
        return [v.strip() for v in val.split(",") if v.strip()]
    return []
