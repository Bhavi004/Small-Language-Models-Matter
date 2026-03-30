import time
from pydantic import BaseModel, Field
from pydantic_ai import Agent
from slmm.constants import TEMPLATE_DIR, SESSION_CONTEXT_BUDGET
from slmm.utils.model import ModelProvider
from slmm.utils.prompt_utils import get_system_prompt

# Terminal colors
_CYAN = "\033[36m"
_DIM = "\033[2m"
_RESET = "\033[0m"


class ReasoningCompressionOutput(BaseModel):
    thoughts: str = Field(
        default="",
        description="Key findings and conclusions so far, concisely in 50 words or less",
    )
    next_actionable_step: str = Field(
        default="",
        description="The single most important next step to take, in 30 words or less",
    )
    course_corrections: str = Field(
        default="",
        description="What was wrong or missing in reasoning so far (empty if nothing), 30 words or less",
    )


class ContextEngine:
    def __init__(self, model_name: str):
        self.model = ModelProvider().get_model(model_name=model_name)

        self.reasoning_agent = Agent(
            model=self.model,
            output_type=ReasoningCompressionOutput,
            end_strategy="exhaustive",
            output_retries=5,
        )

        # Plain text agent — small Ollama models choke on output_type
        self.tool_output_agent = Agent(model=self.model)

        # Loop compression agent — plain text
        self.loop_agent = Agent(model=self.model)

        self.prev_compressed_output = None

    # ── Reasoning compression ────────────────────────────

    async def compress_reasoning(
        self, user_query: str, reasoning: str
    ) -> tuple:
        """
        Returns (output: ReasoningCompressionOutput, prompt: str, duration_ms: float).
        """
        sys_prompt = get_system_prompt(
            template_dir=TEMPLATE_DIR,
            template_path="context-compression.j2",
            prompt_args={
                "user_query": user_query,
                "reasoning": reasoning,
                "previous_compressed_context": (
                    self.prev_compressed_output.model_dump(exclude_defaults=True)
                    if self.prev_compressed_output
                    else None
                ),
            },
        )

        t0 = time.perf_counter()
        response = await self.reasoning_agent.run(reasoning, instructions=sys_prompt)
        duration_ms = (time.perf_counter() - t0) * 1000

        print(f"\n{_CYAN}[compressed reasoning]{_RESET}")
        print(f"{_DIM}{response.output}{_RESET}")

        self.prev_compressed_output = response.output
        return response.output, sys_prompt, duration_ms

    # ── Tool output compression ──────────────────────────

    async def compress_tool_output(
        self,
        user_query: str,
        reasoning_context: str,
        tool_name: str,
        tool_output: str,
    ) -> tuple[str, str]:
        """
        Returns (compressed_text: str, prompt_used: str).
        """
        sys_prompt = get_system_prompt(
            template_dir=TEMPLATE_DIR,
            template_path="tool-output-compression.j2",
            prompt_args={
                "user_query": user_query,
                "reasoning_context": reasoning_context,
                "tool_name": tool_name,
                "tool_output": tool_output,
            },
        )

        response = await self.tool_output_agent.run(tool_output, instructions=sys_prompt)
        return response.output, sys_prompt

    # ── Loop history compression ─────────────────────────

    async def compress_loop_history(
        self,
        completed_tasks: list[dict],
        target_tokens: int = SESSION_CONTEXT_BUDGET,
    ) -> tuple[str, float]:
        """
        Compress the history of completed Brain↔Execution exchanges.
        Returns (compressed_summary: str, duration_ms: float).
        """
        sys_prompt = get_system_prompt(
            template_dir=TEMPLATE_DIR,
            template_path="loop-compression.j2",
            prompt_args={
                "completed_tasks": completed_tasks,
                "target_tokens": target_tokens,
            },
        )

        task_summary = "\n".join(
            f"- {t.get('id', '?')}: {t.get('instruction', '')} → {t.get('result', 'done')}"
            for t in completed_tasks
        )

        t0 = time.perf_counter()
        response = await self.loop_agent.run(task_summary, instructions=sys_prompt)
        duration_ms = (time.perf_counter() - t0) * 1000

        return str(response.output), duration_ms

    # ── Task result compression ──────────────────────────

    async def compress_task_result(
        self,
        task_instruction: str,
        raw_result: str,
    ) -> tuple[str, float]:
        """
        Compress a single task's execution result for the Brain.
        Returns (compressed: str, duration_ms: float).
        """
        estimated_tokens = len(raw_result) // 4
        # Pass through if small enough
        if estimated_tokens <= 300:
            return raw_result, 0.0

        sys_prompt = get_system_prompt(
            template_dir=TEMPLATE_DIR,
            template_path="tool-output-compression.j2",
            prompt_args={
                "user_query": task_instruction,
                "reasoning_context": "",
                "tool_name": "execution_agent",
                "tool_output": raw_result,
            },
        )

        t0 = time.perf_counter()
        response = await self.tool_output_agent.run(raw_result, instructions=sys_prompt)
        duration_ms = (time.perf_counter() - t0) * 1000

        return str(response.output), duration_ms
