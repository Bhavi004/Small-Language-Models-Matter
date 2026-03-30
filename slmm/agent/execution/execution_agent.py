"""
Execution Agent — the hands of the swarm.
Receives a single focused task from the Brain and executes it using tools.
Does not know about the overall plan — only sees its current task.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, ThinkingPart

from slmm.constants import (
    MODEL_NAME,
    MODEL_PROVIDER,
    MLX_PROVIDER,
    MAX_REASONING_TOKENS,
)
from slmm.agent.tools import get_agent_tools
from slmm.agent.tools.tool_context import ToolRuntimeContext
from slmm.utils.model import ModelProvider
from slmm.utils.prompt_utils import get_system_prompt

if TYPE_CHECKING:
    from slmm.agent.brain.todo import TodoItem
    from slmm.utils.logger import SessionLogger

_EXEC_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

# Terminal colors
_DIM = "\033[2m"
_THINK = "\033[90m"
_CYAN = "\033[36m"
_COMPRESS = "\033[36m"
_RESET = "\033[0m"


def _display_thinking(messages: list, label: str = "execution"):
    """Print ThinkingPart content from the last ModelResponse."""
    for msg in reversed(messages):
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ThinkingPart) and part.content:
                    print(f"\n{_DIM}── {label} thinking ──{_RESET}")
                    print(f"{_THINK}{part.content.strip()}{_RESET}")
            return


class ExecutionAgent:
    """Executes a single task using the available tools."""

    def __init__(
        self,
        working_dir: str,
        tool_context: ToolRuntimeContext,
        model_name: str = MODEL_NAME,
        logger: SessionLogger | None = None,
    ):
        self.model = ModelProvider().get_model(model_name=model_name)
        self.working_dir = working_dir
        self.tool_context = tool_context
        self.logger = logger

        self.toolset = get_agent_tools(working_dir=working_dir, tool_context=tool_context)
        self.agent = Agent(
            model=self.model,
            toolsets=[self.toolset],
            end_strategy="exhaustive",
            retries=5,
        )

    async def execute(
        self,
        task: TodoItem,
        memory_slice: str = "",
        file_context: str = "",
        session_context: str = "",
    ) -> str:
        """
        Execute a single task and return the result text.
        Streams output for Ollama, uses blocking run for MLX.
        In both cases, reasoning (ThinkingPart / <think> tokens) is displayed.
        """
        now = datetime.now()
        instructions = get_system_prompt(
            template_dir=_EXEC_TEMPLATE_DIR,
            template_path="execution-task.j2",
            prompt_args={
                "current_date": now.strftime("%Y-%m-%d"),
                "current_time": now.strftime("%H:%M:%S"),
                "working_dir": self.working_dir,
                "task_instruction": task.instruction,
                "expected_outcome": task.expected_outcome,
                "memory_slice": memory_slice,
                "file_context": file_context,
                "session_context": session_context,
                "tools_needed": ", ".join(task.tools_needed) if task.tools_needed else "all",
            },
        )

        self.tool_context.update(
            user_query=task.instruction,
            compressed_context=session_context,
        )

        t0 = time.perf_counter()

        try:
            if MODEL_PROVIDER == MLX_PROVIDER:
                response_text = await self._run_blocking(task, instructions)
            else:
                response_text = await self._run_streaming(task, instructions)

            duration_ms = (time.perf_counter() - t0) * 1000

            if self.logger:
                self.logger.log_agent_response(
                    stage="execution_complete",
                    output=response_text[:2000],
                    duration_ms=duration_ms,
                )

            return response_text

        except Exception as e:
            duration_ms = (time.perf_counter() - t0) * 1000
            error_msg = f"Execution failed: {e}"
            if self.logger:
                self.logger.log_error(
                    message=error_msg,
                    details={"task_id": task.id, "duration_ms": duration_ms},
                )
            return error_msg

    async def _run_blocking(self, task: TodoItem, instructions: str) -> str:
        """
        Blocking run for MLX. Displays ThinkingPart after completion.
        """
        result = await self.agent.run(task.instruction, instructions=instructions)
        # Display reasoning if the model produced it (ThinkingPart in messages)
        _display_thinking(result.all_messages(), label=task.id)

        if self.logger:
            self.logger.log_llm_request(
                purpose="execution_task",
                model=MODEL_NAME,
                system_prompt=instructions,
                user_input=task.instruction,
                raw_response=str(result.output)[:2000],
            )

        return str(result.output)

    async def _run_streaming(self, task: TodoItem, instructions: str) -> str:
        """
        Streaming run for Ollama. Shows <think> tokens live with ThinkingStreamParser,
        compresses if thinking exceeds MAX_REASONING_TOKENS.
        """
        from slmm.agent.orchestrator import ThinkingStreamParser

        interrupted = True
        max_retries = 5
        retry_count = 0
        response_text = ""

        while interrupted and retry_count < max_retries:
            interrupted = False
            retry_count += 1
            parser = ThinkingStreamParser()

            async with self.agent.run_stream(
                task.instruction,
                instructions=instructions,
            ) as result:
                async for chunk in result.stream_text(delta=True):
                    was_thinking = parser.is_thinking
                    parser.feed(chunk)

                    if was_thinking and not parser.is_thinking:
                        print(f"\n{_DIM}── executing ──{_RESET}", flush=True)

                    if parser.is_thinking and parser.thinking_tokens >= MAX_REASONING_TOKENS:
                        parser.flush()
                        print(f"\n{_COMPRESS}[thinking ~{parser.thinking_tokens} tok — compressing]{_RESET}")

                        if self.tool_context.context_engine:
                            compressed_output, _, compress_ms = (
                                await self.tool_context.context_engine.compress_reasoning(
                                    task.instruction, parser.thinking
                                )
                            )
                            if self.logger:
                                self.logger.log_reasoning_compression(
                                    user_query=task.instruction,
                                    raw_reasoning=parser.thinking,
                                    compressed_output=compressed_output,
                                    duration_ms=compress_ms,
                                )

                        interrupted = True
                        break

                if not interrupted:
                    parser.flush()
                    response_text = parser.get_response()

                    if self.logger:
                        self.logger.log_llm_request(
                            purpose="execution_task",
                            model=MODEL_NAME,
                            system_prompt=instructions,
                            user_input=task.instruction,
                            raw_response=response_text[:2000],
                        )

        return response_text
