"""
Brain Agent — the strategic planning layer.
Never touches files, never runs commands. Only thinks and plans.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, ThinkingPart

from slmm.constants import MODEL_NAME
from slmm.utils.model import ModelProvider
from slmm.utils.prompt_utils import get_system_prompt

from .planner import parse_plan_yaml, parse_decision_yaml
from .todo import BrainPlan, BrainDecision, TodoList

if TYPE_CHECKING:
    from slmm.utils.logger import SessionLogger

_BRAIN_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

# Terminal colors
_DIM = "\033[2m"
_THINK = "\033[90m"
_RESET = "\033[0m"


def _now_args(working_dir: str = "") -> dict:
    """Return current date/time/working_dir for template injection."""
    now = datetime.now()
    return {
        "current_date": now.strftime("%Y-%m-%d"),
        "current_time": now.strftime("%H:%M:%S"),
        "working_dir": working_dir,
    }


def _display_thinking(messages: list, label: str = "brain"):
    """Print ThinkingPart content from the last ModelResponse, if any."""
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ThinkingPart) and part.content:
                    print(f"\n{_DIM}── {label} thinking ──{_RESET}")
                    print(f"{_THINK}{part.content.strip()}{_RESET}")
            return


class BrainAgent:
    """Planning agent that decomposes tasks and evaluates progress."""

    def __init__(self, model_name: str = MODEL_NAME, logger: SessionLogger | None = None, working_dir: str = ""):
        self.model = ModelProvider().get_model(model_name=model_name)
        self.agent = Agent(model=self.model)
        self.logger = logger
        self.working_dir = working_dir

    async def plan(
        self,
        query: str,
        memory_payload: str = "",
        session_context: str = "",
    ) -> BrainPlan:
        """Produce a task plan for the given user query."""
        instructions = get_system_prompt(
            template_dir=_BRAIN_TEMPLATE_DIR,
            template_path="brain-plan.j2",
            prompt_args={
                **_now_args(self.working_dir),
                "compressed_session_context": session_context,
                "memory_payload": memory_payload,
                "user_query": query,
            },
        )

        t0 = time.perf_counter()
        result = await self.agent.run(query, instructions=instructions)
        duration_ms = (time.perf_counter() - t0) * 1000

        _display_thinking(result.all_messages(), label="brain:plan")

        raw_output = str(result.output)
        plan = parse_plan_yaml(raw_output)

        if self.logger:
            self.logger.log_llm_request(
                purpose="brain_plan",
                model=MODEL_NAME,
                system_prompt=instructions,
                user_input=query,
                raw_response=raw_output,
                duration_ms=duration_ms,
            )

        return plan

    async def evaluate(
        self,
        todo_list: TodoList,
        completed_task_id: str,
        compressed_result: str,
        session_context: str = "",
    ) -> BrainDecision:
        """Evaluate completed task and decide next action."""
        state = todo_list.get_compact_state()
        completed_task = None
        for t in todo_list.plan.tasks:
            if t.id == completed_task_id:
                completed_task = t
                break

        instructions = get_system_prompt(
            template_dir=_BRAIN_TEMPLATE_DIR,
            template_path="brain-evaluate.j2",
            prompt_args={
                **_now_args(self.working_dir),
                "current_plan": state,
                "task_id": completed_task_id,
                "task_instruction": completed_task.instruction if completed_task else "",
                "compressed_result": compressed_result,
                "remaining_tasks": [t.to_compact() for t in todo_list.pending],
            },
        )

        prompt = f"Task '{completed_task_id}' completed. Result: {compressed_result}"

        t0 = time.perf_counter()
        result = await self.agent.run(prompt, instructions=instructions)
        duration_ms = (time.perf_counter() - t0) * 1000

        _display_thinking(result.all_messages(), label="brain:evaluate")

        raw_output = str(result.output)
        decision = parse_decision_yaml(raw_output)

        if self.logger:
            self.logger.log_llm_request(
                purpose="brain_evaluate",
                model=MODEL_NAME,
                system_prompt=instructions,
                user_input=prompt,
                raw_response=raw_output,
                duration_ms=duration_ms,
            )

        return decision

    async def synthesize(
        self,
        todo_list: TodoList,
        user_query: str,
        session_context: str = "",
    ) -> str:
        """Produce a final response summarizing all completed tasks."""
        state = todo_list.get_compact_state()

        instructions = get_system_prompt(
            template_dir=_BRAIN_TEMPLATE_DIR,
            template_path="brain-synthesize.j2",
            prompt_args={
                **_now_args(self.working_dir),
                "user_query": user_query,
                "completed_tasks": state["completed"],
                "session_context": session_context,
            },
        )

        prompt = f"All tasks complete for: {user_query}\nSummarize what was accomplished."

        t0 = time.perf_counter()
        result = await self.agent.run(prompt, instructions=instructions)
        duration_ms = (time.perf_counter() - t0) * 1000

        _display_thinking(result.all_messages(), label="brain:synthesize")

        raw_output = str(result.output)

        if self.logger:
            self.logger.log_llm_request(
                purpose="brain_synthesize",
                model=MODEL_NAME,
                system_prompt=instructions,
                user_input=prompt,
                raw_response=raw_output,
                duration_ms=duration_ms,
            )

        return raw_output
