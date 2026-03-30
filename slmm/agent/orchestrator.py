"""
Orchestrator — the conductor of the SLMM swarm.
Routes between Brain, Execution Agent, Memory Agent, and Context Compactor.
Supports single, sequential, parallel, and hierarchical strategies.
"""

import asyncio
import time
import uuid
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, ThinkingPart
from rich.console import Console as RichConsole
from rich.markdown import Markdown as RichMarkdown

from slmm.cli.input_handler import InputHandler
from slmm.agent.brain import BrainAgent
from slmm.agent.brain.todo import BrainPlan, TodoList, TodoItem, TaskStatus
from slmm.agent.context.context_engine import ContextEngine
from slmm.agent.context.schema import SessionContext, WorkingDirectoryContext
from slmm.agent.execution import ExecutionAgent
from slmm.agent.memory import MemoryAgent
from slmm.agent.response_formatter import ResponseFormatter
from slmm.agent.tools import get_agent_tools
from slmm.agent.tools.tool_context import ToolRuntimeContext
from slmm.agent.ui.progress import SwarmProgress
from slmm.constants import (
    MODEL_NAME,
    MODEL_PROVIDER,
    SYSTEM_PROMPT,
    TEMPLATE_DIR,
    MAX_REASONING_TOKENS,
    MAX_ITERATIONS,
    LOOP_COMPRESSION_THRESHOLD,
)
from slmm.utils.logger import SessionLogger
from slmm.utils.messages import sanitize_history
from slmm.utils.model import ModelProvider
from slmm.utils.prompt_utils import get_system_prompt
from slmm.utils.metrics import extract_usage, extract_model_info, extract_tool_calls

# Terminal Colors
COLOR_USER = "\033[1;34m"
COLOR_THINK = "\033[90m"
COLOR_RESPONSE = "\033[0m"
COLOR_AGENT = "\033[92m"
COLOR_COMPRESS = "\033[36m"
COLOR_ERROR = "\033[91m"
COLOR_DIM = "\033[2m"
COLOR_RESET = "\033[0m"


def _needs_planning(query: str) -> bool:
    """
    Lightweight heuristic: does this query need Brain planning?

    Returns False for simple factual/informational questions → skip Brain,
    go straight to Execution Agent.
    Returns True for multi-step tasks, code work, etc. → use Brain.
    """
    q = query.lower().strip()

    # Definite planning triggers (code work, file ops, multi-step)
    planning_keywords = (
        "refactor", "implement", "create", "build", "migrate", "fix",
        "debug", "add feature", "remove", "edit", "write", "rewrite",
        "test", "deploy", "install", "configure", "setup", "update",
        "change", "modify", "rename", "move", "delete", "replace",
        "and then", "first", "then", "after that", "finally",
        "multiple", "all files", "every file", "each file",
    )
    if any(k in q for k in planning_keywords):
        return True

    # Simple question starters → direct execution
    direct_keywords = (
        "what", "when", "where", "who", "which", "how many", "how much",
        "is there", "are there", "tell me", "show me", "give me", "list",
        "find", "search", "look up", "whats", "what's", "whos", "who's",
        "whens", "when's", "hows", "how's",
    )
    if any(q.startswith(k) for k in direct_keywords):
        return False

    # Short queries are usually direct questions
    if len(q.split()) <= 8:
        return False

    return True  # Default: plan


class SessionState(BaseModel):
    """Tracks session state across turns."""
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    start_time: str = Field(default_factory=lambda: datetime.now().isoformat())
    turn_count: int = 0
    compressed_context: str = ""
    active_plan: dict | None = None
    working_dir: str = "."
    files_modified: list[str] = Field(default_factory=list)
    memory_dirty: bool = False


def _build_session_context(working_dir: str) -> SessionContext:
    """Build a SessionContext with current time and repo info."""
    wd = Path(working_dir).resolve()
    now = datetime.now()
    return SessionContext(
        current_date=now.strftime("%Y-%m-%d"),
        current_time=now.strftime("%H:%M:%S"),
        current_folder=str(wd),
        wkd_context=WorkingDirectoryContext(
            repo_root=str(wd),
            repo_name=wd.name,
            has_git=(wd / ".git").is_dir(),
        ),
    )


class ThinkingStreamParser:
    """
    Parses a token stream with <think>...</think> blocks.
    Tracks state so the orchestrator knows whether the model is
    still reasoning (compressible) or already responding (let it finish).
    """

    def __init__(self):
        self.state = "init"  # init | thinking | response
        self.thinking = ""
        self.response = ""
        self._buffer = ""
        self._response_header_printed = False

    @property
    def is_thinking(self) -> bool:
        return self.state in ("init", "thinking")

    @property
    def thinking_tokens(self) -> int:
        return len(self.thinking) // 4

    def feed(self, chunk: str):
        self._buffer += chunk

        while self._buffer:
            if self.state == "init":
                if self._buffer.startswith("<think>"):
                    self.state = "thinking"
                    self._buffer = self._buffer[7:]
                    print(f"\n{COLOR_DIM}── thinking ──{COLOR_RESET}")
                elif "<think>" in self._buffer:
                    idx = self._buffer.index("<think>")
                    pre = self._buffer[:idx]
                    self._buffer = self._buffer[idx:]
                    if pre.strip():
                        self._enter_response()
                        self._emit(pre, COLOR_RESPONSE)
                        self.response += pre
                elif len(self._buffer) >= 7:
                    self._enter_response()
                    self._emit(self._buffer, COLOR_RESPONSE)
                    self.response += self._buffer
                    self._buffer = ""
                else:
                    break

            elif self.state == "thinking":
                if "</think>" in self._buffer:
                    idx = self._buffer.index("</think>")
                    think_text = self._buffer[:idx]
                    self._buffer = self._buffer[idx + 8:]
                    self._emit(think_text, COLOR_THINK)
                    self.thinking += think_text
                    self._enter_response()
                elif len(self._buffer) > 8:
                    safe = self._buffer[:-8]
                    self._buffer = self._buffer[-8:]
                    self._emit(safe, COLOR_THINK)
                    self.thinking += safe
                else:
                    break

            elif self.state == "response":
                self._emit(self._buffer, COLOR_RESPONSE)
                self.response += self._buffer
                self._buffer = ""

    def flush(self):
        if self._buffer:
            if self.state == "thinking":
                self._emit(self._buffer, COLOR_THINK)
                self.thinking += self._buffer
            else:
                if not self._response_header_printed:
                    self._enter_response()
                self._emit(self._buffer, COLOR_RESPONSE)
                self.response += self._buffer
            self._buffer = ""

    def get_response(self) -> str:
        return self.response.strip()

    def _emit(self, text: str, color: str):
        if text and color == COLOR_THINK:
            print(f"{color}{text}{COLOR_RESET}", end="", flush=True)

    def _enter_response(self):
        if not self._response_header_printed:
            self._response_header_printed = True
        self.state = "response"


class Orchestrator:
    def __init__(self, working_dir: str = ".", headless: bool = False):
        self.model = ModelProvider().get_model(model_name=MODEL_NAME)
        self.context_engine = ContextEngine(model_name=MODEL_NAME)
        self.working_dir = str(Path(working_dir).resolve())
        self.logger = SessionLogger()
        self.headless = headless

        # Session state
        self.session_state = SessionState(working_dir=self.working_dir)
        self.session_context = _build_session_context(self.working_dir)

        # Shared tool context
        self.tool_context = ToolRuntimeContext(
            context_engine=self.context_engine,
            logger=self.logger,
        )

        # Legacy single-agent toolset (kept for simple queries)
        self.toolset = get_agent_tools(working_dir=self.working_dir, tool_context=self.tool_context)
        self.agent = Agent(
            model=self.model,
            toolsets=[self.toolset],
            end_strategy="exhaustive",
            retries=5,
        )

        # Swarm agents
        self.brain = BrainAgent(model_name=MODEL_NAME, logger=self.logger, working_dir=self.working_dir)
        self.execution_agent = ExecutionAgent(
            working_dir=self.working_dir,
            tool_context=self.tool_context,
            model_name=MODEL_NAME,
            logger=self.logger,
        )
        self.memory_agent = MemoryAgent(
            working_dir=self.working_dir,
            model_name=MODEL_NAME,
            logger=self.logger,
        )

        self.message_history: list = []
        self.prev_compressed_context = ""
        self._tool_names = [
            "read_file", "write_file", "edit_file", "list_files",
            "execute_command", "search_files", "web_research",
        ]

        self.formatter = ResponseFormatter(model_name=MODEL_NAME)
        self._input = None if headless else InputHandler(working_dir=self.working_dir)
        self.progress = SwarmProgress(verbose=not headless)

    def _system_prompt(self, prev_compressed="", user_query="") -> str:
        return get_system_prompt(
            template_dir=TEMPLATE_DIR,
            template_path=SYSTEM_PROMPT,
            prompt_args={
                "previous_compressed_context": prev_compressed,
                "user_query": user_query,
                "context": "",
                "relevant_conversation_events": "",
                "session": self.session_context.model_dump(),
            },
        )

    def _print_banner(self):
        sc = self.session_context
        print(f"\n{COLOR_DIM}┌──────────────────────────────────────────┐{COLOR_RESET}")
        print(f"{COLOR_DIM}│  Model:    {COLOR_RESET}{MODEL_NAME}")
        print(f"{COLOR_DIM}│  Provider: {COLOR_RESET}{MODEL_PROVIDER}")
        print(f"{COLOR_DIM}│  Repo:     {COLOR_RESET}{sc.wkd_context.repo_name} ({sc.current_folder})")
        print(f"{COLOR_DIM}│  Git:      {COLOR_RESET}{'yes' if sc.wkd_context.has_git else 'no'}")
        print(f"{COLOR_DIM}│  Tools:    {COLOR_RESET}{len(self._tool_names)} ({', '.join(self._tool_names)})")
        print(f"{COLOR_DIM}│  Memory:   {COLOR_RESET}{self.memory_agent.stats().get('total_entries', 0)} entries")
        print(f"{COLOR_DIM}│  Log:      {COLOR_RESET}{self.logger.main_log_file}")
        print(f"{COLOR_DIM}└──────────────────────────────────────────┘{COLOR_RESET}")

    def _print_usage(self, usage: dict, duration_ms: float):
        if not usage:
            return
        inp = usage.get("input_tokens", 0)
        out = usage.get("output_tokens", 0)
        reqs = usage.get("requests", 0)
        tc = usage.get("tool_calls", 0)
        secs = duration_ms / 1000
        tps = round(out / secs, 1) if secs > 0 else 0
        print(f"\n{COLOR_DIM}  {inp} in / {out} out | {reqs} req | {tc} tools | {secs:.1f}s ({tps} tok/s){COLOR_RESET}")

    def _display_thinking(self, messages: list):
        for msg in reversed(messages):
            if isinstance(msg, ModelResponse):
                for part in msg.parts:
                    if isinstance(part, ThinkingPart) and part.content:
                        print(f"\n{COLOR_DIM}── thinking ──{COLOR_RESET}")
                        print(f"{COLOR_THINK}{part.content.strip()}{COLOR_RESET}")
                return

    # ══════════════════════════════════════════════════════
    # SWARM TURN — the main new flow
    # ══════════════════════════════════════════════════════

    async def run_turn(self, user_input: str):
        """
        Full swarm turn: Memory → [Brain] → Execute → Consolidate → Respond.

        Routing:
        - Simple/direct queries: skip Brain, go straight to Execution Agent.
        - Complex/multi-step: Brain plans, Execution executes.

        Output:
        - Single-task result: show the raw execution output (not a meta-summary).
        - Multi-task result: Brain synthesizes across all task results.
        """
        turn_start = time.perf_counter()
        self.session_state.turn_count += 1

        needs_planning = _needs_planning(user_input)

        self.logger.log_system_event(
            "swarm_turn_start",
            details={
                "turn": self.session_state.turn_count,
                "query": user_input,
                "needs_planning": needs_planning,
            },
        )

        # 1. Memory retrieval (always)
        self.progress.memory_start()
        memory_payload = await self.memory_agent.retrieve(
            query=user_input,
            task_context=self.session_state.compressed_context,
        )
        memory_count = memory_payload.count("key:") if memory_payload else 0
        self.progress.memory_done(memory_count)

        if needs_planning:
            # 2a. Brain planning
            self.progress.brain_start()
            plan = await self.brain.plan(
                query=user_input,
                memory_payload=memory_payload,
                session_context=self.session_state.compressed_context,
            )
            self.logger.log_system_event(
                "brain_plan",
                details={
                    "strategy": plan.strategy,
                    "complexity": plan.complexity,
                    "task_count": len(plan.tasks),
                    "tasks": [t.to_compact() for t in plan.tasks],
                },
            )
            self.progress.brain_plan(
                strategy=plan.strategy,
                task_count=len(plan.tasks),
                tasks=[t.to_compact() for t in plan.tasks],
            )
        else:
            # 2b. Direct path — create a single-task plan without calling Brain
            from slmm.agent.brain.todo import TodoItem
            plan = BrainPlan(
                complexity=1.0,
                strategy="single",
                tasks=[TodoItem(
                    id="direct",
                    instruction=user_input,
                    tools_needed=["filesystem", "shell", "search", "web"],
                    expected_outcome="Answer the user's question directly",
                )],
            )
            self.logger.log_system_event("direct_route", details={"query": user_input})
            self.progress.info("Direct route (no planning needed)")
            self.progress.brain_plan("direct", 1, [{"instruction": user_input}])

        # 3. Strategy dispatch — track raw result for single-task turns
        todo = TodoList(plan)
        raw_execution_result = ""

        if plan.strategy == "single":
            raw_execution_result = await self._run_single_raw(todo, user_input)
        elif plan.strategy == "sequential":
            await self._run_sequential(todo, user_input)
        elif plan.strategy == "parallel":
            await self._run_parallel(todo, user_input)
        elif plan.strategy == "hierarchical":
            await self._run_hierarchical(todo, user_input)
        else:
            await self._run_sequential(todo, user_input)

        # 4. Final response:
        #    - Single task: use the raw execution output directly (not a meta-summary)
        #    - Multi-task: Brain synthesizes across all results
        if plan.strategy == "single" and raw_execution_result:
            final_response = raw_execution_result
        else:
            final_response = await self.brain.synthesize(
                todo_list=todo,
                user_query=user_input,
                session_context=self.session_state.compressed_context,
            )

        # 5. Memory consolidation
        files_touched = list(self.session_state.files_modified)
        consolidation_stats = await self.memory_agent.consolidate(
            task_summary=final_response,
            files_touched=files_touched,
            outcome="completed" if todo.all_done else "partial",
        )

        self.progress.all_done(
            files_modified=files_touched if files_touched else None,
            memory_stats=consolidation_stats,
        )

        # 6. Format and display
        formatted = await self.formatter.format_response(user_input, final_response)
        _rich_console = RichConsole()
        print(f"\n{COLOR_DIM}── response ──{COLOR_RESET}\n")
        _rich_console.print(RichMarkdown(formatted.response or final_response))

        duration_ms = (time.perf_counter() - turn_start) * 1000

        self.logger.log_agent_response(
            stage="swarm_completed",
            output=final_response[:2000],
            duration_ms=duration_ms,
        )

        self.logger.log_system_event(
            "swarm_turn_end",
            details={
                "turn": self.session_state.turn_count,
                "duration_ms": round(duration_ms),
                "tasks_completed": len(todo.completed),
                "tasks_total": len(plan.tasks),
                "memory_consolidation": consolidation_stats,
            },
        )

        print(f"\n{COLOR_DIM}  Turn {self.session_state.turn_count} | {duration_ms/1000:.1f}s | {len(todo.completed)}/{len(plan.tasks)} tasks{COLOR_RESET}")

    # ── Strategy implementations ─────────────────────────

    async def _run_single_raw(self, todo: TodoList, user_query: str) -> str:
        """
        Execute a single task and return the RAW (uncompressed) result.
        Used when the execution output IS the final response.
        """
        if not todo.plan.tasks:
            return ""

        task = todo.plan.tasks[0]
        task.status = TaskStatus.IN_PROGRESS
        self.progress.task_start(1, 1, task.instruction)

        result = await self.execution_agent.execute(
            task=task,
            session_context=self.session_state.compressed_context,
        )

        # Compress only for Brain feedback / memory — keep raw for display
        compressed, _ = await self.context_engine.compress_task_result(
            task.instruction, result
        )

        todo.complete_task(task.id, compressed)
        success = "failed" not in result.lower()[:50] and "error" not in result.lower()[:50]
        self.progress.task_done(1, success, result[:100])

        self.logger.log_system_event(
            "task_completed",
            details={"task_id": task.id, "compressed_result": compressed[:500]},
        )

        return result  # raw, uncompressed

    async def _run_single(self, todo: TodoList, user_query: str) -> list[str]:
        """Execute a single task and return compressed results (used by hierarchical)."""
        raw = await self._run_single_raw(todo, user_query)
        return [raw]

    async def _run_sequential(self, todo: TodoList, user_query: str) -> list[str]:
        """Sequential execution with Brain evaluation loop."""
        results = []
        iteration = 0

        while not todo.all_done and iteration < MAX_ITERATIONS:
            ready = todo.next_ready
            if not ready:
                break

            task = ready[0]
            task.status = TaskStatus.IN_PROGRESS
            iteration += 1
            todo.iteration = iteration

            task_num = len(todo.completed) + 1
            total = len(todo.plan.tasks)
            self.progress.task_start(task_num, total, task.instruction)

            # Execute
            result = await self.execution_agent.execute(
                task=task,
                session_context=self.session_state.compressed_context,
            )

            # Compress result
            compressed, compress_ms = await self.context_engine.compress_task_result(
                task.instruction, result
            )
            todo.complete_task(task.id, compressed)
            results.append(compressed)

            success = "failed" not in compressed.lower() and "error" not in compressed.lower()[:50]
            self.progress.task_done(task_num, success, compressed[:100])

            self.logger.log_system_event(
                "task_completed",
                details={
                    "task_id": task.id,
                    "iteration": iteration,
                    "compressed_result": compressed[:500],
                },
            )

            # Compress loop history if growing too large
            loop_tokens = sum(len(r) // 4 for r in results)
            if loop_tokens > LOOP_COMPRESSION_THRESHOLD:
                self.session_state.compressed_context, _ = await self.context_engine.compress_loop_history(
                    [t.to_compact() for t in todo.completed]
                )
                self.logger.log_system_event(
                    "loop_compression",
                    details={"loop_tokens_before": loop_tokens},
                )

            # Brain evaluation
            if todo.pending:
                decision = await self.brain.evaluate(
                    todo_list=todo,
                    completed_task_id=task.id,
                    compressed_result=compressed,
                    session_context=self.session_state.compressed_context,
                )

                self.progress.brain_evaluate(decision.action, decision.reasoning[:80])

                self.logger.log_system_event(
                    "brain_decision",
                    details={
                        "action": decision.action,
                        "reasoning": decision.reasoning,
                    },
                )

                if decision.action == "next":
                    continue
                elif decision.action == "adjust":
                    todo.replace_remaining(decision.adjusted_tasks)
                elif decision.action == "retry":
                    retry_task = TodoItem(
                        id=f"{task.id}_retry",
                        instruction=decision.retry_instruction or task.instruction,
                        tools_needed=task.tools_needed,
                        expected_outcome=task.expected_outcome,
                    )
                    todo.replace_remaining([retry_task] + list(todo.pending))
                elif decision.action == "ask_human":
                    self.progress.ask_human(decision.question)
                    if self._input:
                        answer = await self._input.get_input()
                    else:
                        answer = None
                    if answer:
                        new_task = TodoItem(
                            id=f"clarified_{iteration}",
                            instruction=f"User clarified: {answer}. {task.instruction}",
                            tools_needed=task.tools_needed,
                        )
                        todo.replace_remaining([new_task] + list(todo.pending))
                elif decision.action == "complete":
                    break

        if iteration >= MAX_ITERATIONS:
            self.logger.log_error(
                message=f"Max iterations ({MAX_ITERATIONS}) reached",
                details={"completed": len(todo.completed), "remaining": len(todo.pending)},
            )

        return results

    async def _run_parallel(self, todo: TodoList, user_query: str) -> list[str]:
        """Parallel execution — run independent tasks concurrently."""
        results = []
        levels = self._topological_sort(todo.plan.tasks)

        for level_idx, level in enumerate(levels):
            self.logger.log_system_event(
                "parallel_level_start",
                details={"level": level_idx, "tasks": [t.id for t in level]},
            )

            # Run all tasks in this level concurrently
            coros = []
            for task in level:
                task.status = TaskStatus.IN_PROGRESS
                coros.append(self._execute_and_compress(task))

            level_results = await asyncio.gather(*coros, return_exceptions=True)

            for task, result in zip(level, level_results):
                if isinstance(result, Exception):
                    compressed = f"Error: {result}"
                    todo.fail_task(task.id, str(result))
                    self.progress.task_done(0, False, str(result)[:100])
                else:
                    compressed = result
                    todo.complete_task(task.id, compressed)
                    self.progress.task_done(0, True, compressed[:100])
                results.append(compressed if isinstance(compressed, str) else str(compressed))

            self.logger.log_system_event(
                "parallel_level_end",
                details={"level": level_idx, "completed": len(level)},
            )

        return results

    async def _run_hierarchical(self, todo: TodoList, user_query: str) -> list[str]:
        """
        Hierarchical execution for complex tasks.
        Groups tasks into sub-plans, runs each sub-plan sequentially or in parallel.
        """
        self.logger.log_system_event(
            "hierarchical_start",
            details={"total_tasks": len(todo.plan.tasks)},
        )

        # Group tasks by dependency clusters
        levels = self._topological_sort(todo.plan.tasks)
        results = []

        for level in levels:
            if len(level) == 1:
                sub_plan = BrainPlan(strategy="single", tasks=level)
                sub_todo = TodoList(sub_plan)
                level_results = await self._run_single(sub_todo, user_query)  # noqa: F841
            else:
                sub_plan = BrainPlan(strategy="parallel", tasks=level)
                sub_todo = TodoList(sub_plan)
                level_results = await self._run_parallel(sub_todo, user_query)  # noqa: F841

            results.extend(level_results)

            # Update main todo from sub-results
            for task in level:
                for st in sub_todo.plan.tasks:
                    if st.id == task.id:
                        task.status = st.status
                        task.result = st.result
                        if st.status == TaskStatus.COMPLETED:
                            todo.completed.append(task)

        return results

    async def _execute_and_compress(self, task: TodoItem) -> str:
        """Execute a task and compress its result."""
        result = await self.execution_agent.execute(
            task=task,
            session_context=self.session_state.compressed_context,
        )
        compressed, _ = await self.context_engine.compress_task_result(
            task.instruction, result
        )
        return compressed

    def _topological_sort(self, tasks: list[TodoItem]) -> list[list[TodoItem]]:
        """Group tasks into dependency levels for parallel execution."""
        levels: list[list[TodoItem]] = []
        placed = set()

        remaining = list(tasks)
        max_rounds = len(tasks) + 1

        for _ in range(max_rounds):
            if not remaining:
                break

            current_level = []
            still_remaining = []

            for task in remaining:
                deps_met = all(d in placed for d in task.depends_on)
                if deps_met:
                    current_level.append(task)
                else:
                    still_remaining.append(task)

            if not current_level:
                # Circular dependency — just add remaining as a single level
                levels.append(still_remaining)
                break

            levels.append(current_level)
            placed.update(t.id for t in current_level)
            remaining = still_remaining

        return levels

    # ══════════════════════════════════════════════════════
    # LEGACY SINGLE-AGENT PATHS (kept for streaming support)
    # ══════════════════════════════════════════════════════

    async def _run_blocking(self, user_query: str, instructions: str, turn_start: float, base_prompt: str):
        result = await self.agent.run(
            user_query,
            message_history=self.message_history,
            instructions=instructions,
        )

        duration_ms = (time.perf_counter() - turn_start) * 1000
        messages = result.all_messages()
        usage = extract_usage(result)
        model_info = extract_model_info(result)
        tool_calls = extract_tool_calls(result)

        self._display_thinking(messages)

        response_text = result.output or ""
        formatted = await self.formatter.format_response(user_query, response_text)
        print(f"\n{COLOR_DIM}── response ──{COLOR_RESET}\n")
        RichConsole().print(RichMarkdown(formatted.response or response_text))

        self._print_usage(usage, duration_ms)
        self.message_history = sanitize_history(messages)
        self.prev_compressed_context = ""

        self.logger.log_agent_response(
            stage="completed",
            output=response_text,
            usage=usage,
            model_name=model_info.get("model_name"),
            tool_calls=tool_calls,
            duration_ms=duration_ms,
        )

    async def _run_streaming(self, user_query: str, instructions: str, turn_start: float, base_prompt: str):
        interrupted = True
        max_retries = 5
        retry_count = 0
        _rich_console = RichConsole()

        while interrupted and retry_count < max_retries:
            interrupted = False
            retry_count += 1

            parser = ThinkingStreamParser()
            full_text = ""

            async with self.agent.run_stream(
                user_query,
                message_history=self.message_history,
                instructions=instructions,
            ) as result:
                async for chunk in result.stream_text(delta=True):
                    was_thinking = parser.is_thinking
                    parser.feed(chunk)
                    full_text += chunk

                    if was_thinking and not parser.is_thinking:
                        print(f"\n{COLOR_DIM}── generating ──{COLOR_RESET}", flush=True)

                    if parser.is_thinking and parser.thinking_tokens >= MAX_REASONING_TOKENS:
                        parser.flush()
                        print(f"\n\n{COLOR_COMPRESS}[Thinking exceeded ~{parser.thinking_tokens} tokens. Compressing...]{COLOR_RESET}")

                        self.logger.log_interruption(
                            reason="thinking_limit",
                            estimated_tokens=parser.thinking_tokens,
                        )

                        compressed_output, compression_prompt, compress_ms = (
                            await self.context_engine.compress_reasoning(user_query, parser.thinking)
                        )

                        self.prev_compressed_context = (
                            compressed_output.model_dump()
                            if hasattr(compressed_output, "model_dump")
                            else str(compressed_output)
                        )
                        self.tool_context.update(
                            user_query=user_query,
                            compressed_context=str(self.prev_compressed_context),
                        )
                        self.logger.log_reasoning_compression(
                            user_query=user_query,
                            raw_reasoning=parser.thinking,
                            compressed_output=compressed_output,
                            compression_prompt=compression_prompt,
                            duration_ms=compress_ms,
                        )

                        interrupted = True
                        break

                if interrupted:
                    continue

                parser.flush()

                duration_ms = (time.perf_counter() - turn_start) * 1000
                usage = extract_usage(result)
                model_info = extract_model_info(result)
                tool_calls = extract_tool_calls(result)
                response_text = parser.get_response() or full_text.strip()

                formatted = await self.formatter.format_response(user_query, response_text)
                print(f"\n{COLOR_DIM}── response ──{COLOR_RESET}\n", flush=True)
                _rich_console.print(RichMarkdown(formatted.response or response_text))

                self._print_usage(usage, duration_ms)
                self.message_history = sanitize_history(result.all_messages())
                self.prev_compressed_context = ""
                retry_count = 0

                self.logger.log_agent_response(
                    stage="completed",
                    output=response_text,
                    usage=usage,
                    model_name=model_info.get("model_name"),
                    tool_calls=tool_calls,
                    duration_ms=duration_ms,
                )

        if retry_count >= max_retries:
            print(f"\n{COLOR_ERROR}[Max retries ({max_retries}) reached.]{COLOR_RESET}")
            self.logger.log_error(message=f"Max retries reached after {max_retries} attempts")
            self.prev_compressed_context = ""

    # ══════════════════════════════════════════════════════
    # SLASH COMMAND HANDLERS
    # ══════════════════════════════════════════════════════

    async def _handle_slash_command(self, command: str) -> bool:
        """Handle slash commands. Returns True if handled."""
        parts = command.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd == "/plan":
            if self.session_state.active_plan:
                print(f"\n{COLOR_DIM}Current plan:{COLOR_RESET}")
                import yaml
                print(yaml.dump(self.session_state.active_plan, default_flow_style=False))
            else:
                print(f"{COLOR_DIM}No active plan.{COLOR_RESET}")
            return True

        elif cmd == "/memory":
            return await self._handle_memory_command(arg)

        elif cmd == "/context":
            ctx = self.session_state.compressed_context or "(empty)"
            print(f"\n{COLOR_DIM}Compressed session context:{COLOR_RESET}\n{ctx}")
            return True

        elif cmd == "/tools":
            from slmm.agent.tools.loader import get_tool_token_costs
            costs = get_tool_token_costs()
            print(f"\n{COLOR_DIM}Tool families and estimated token costs:{COLOR_RESET}")
            for name, tokens in costs.items():
                print(f"  {name}: ~{tokens} tokens")
            return True

        elif cmd == "/cost":
            cu = self.logger._session_data.get("cumulative_usage", {})
            print(f"\n{COLOR_DIM}Session token usage:{COLOR_RESET}")
            for k, v in cu.items():
                print(f"  {k}: {v}")
            return True

        elif cmd == "/compact":
            if self.session_state.compressed_context:
                print(f"{COLOR_DIM}Forcing context compression...{COLOR_RESET}")
                # Already compressed — just show it
            else:
                print(f"{COLOR_DIM}No context to compress.{COLOR_RESET}")
            return True

        elif cmd == "/export":
            log_path = self.logger.main_log_file
            print(f"\n{COLOR_DIM}Session log: {log_path}{COLOR_RESET}")
            mem_dir = self.memory_agent.store.project_dir
            print(f"{COLOR_DIM}Memory dir: {mem_dir}{COLOR_RESET}")
            return True

        return False

    async def _handle_memory_command(self, arg: str) -> bool:
        """Handle /memory subcommands."""
        parts = arg.strip().split(maxsplit=1)
        subcmd = parts[0].lower() if parts else "stats"
        subarg = parts[1] if len(parts) > 1 else ""

        if subcmd == "stats":
            stats = self.memory_agent.stats()
            print(f"\n{COLOR_DIM}Memory stats:{COLOR_RESET}")
            for k, v in stats.items():
                print(f"  {k}: {v}")

        elif subcmd == "search":
            if not subarg:
                print(f"{COLOR_DIM}Usage: /memory search <query>{COLOR_RESET}")
                return True
            results = self.memory_agent.search(subarg)
            if results:
                for r in results:
                    key = r.entry.get("key", "?")
                    val = r.entry.get("value", str(r.entry))[:80]
                    print(f"  {COLOR_AGENT}{key}{COLOR_RESET}: {val} (score: {r.score:.2f})")
            else:
                print(f"{COLOR_DIM}No results.{COLOR_RESET}")

        elif subcmd == "list":
            store = subarg or "facts"
            keys = self.memory_agent.list_keys(store)
            print(f"\n{COLOR_DIM}{store} ({len(keys)} entries):{COLOR_RESET}")
            for k in keys[:50]:
                print(f"  {k}")
            if len(keys) > 50:
                print(f"  ... and {len(keys) - 50} more")

        elif subcmd == "get":
            if not subarg:
                print(f"{COLOR_DIM}Usage: /memory get <key>{COLOR_RESET}")
                return True
            # Search across all stores
            for store in ("facts", "episodes", "procedures", "relations"):
                entry = self.memory_agent.get(store, subarg)
                if entry:
                    print(f"\n{COLOR_DIM}[{store}] {subarg}:{COLOR_RESET}")
                    import json
                    print(json.dumps(entry, indent=2))
                    return True
            print(f"{COLOR_DIM}Key not found.{COLOR_RESET}")

        elif subcmd == "forget":
            if not subarg:
                print(f"{COLOR_DIM}Usage: /memory forget <key>{COLOR_RESET}")
                return True
            for store in ("facts", "episodes", "procedures", "relations"):
                if self.memory_agent.forget(store, subarg):
                    self.memory_agent.save()
                    print(f"{COLOR_AGENT}Deleted {subarg} from {store}.{COLOR_RESET}")
                    return True
            print(f"{COLOR_DIM}Key not found.{COLOR_RESET}")

        else:
            print(f"{COLOR_DIM}Unknown: /memory {subcmd}. Options: stats, search, list, get, forget{COLOR_RESET}")

        return True

    # ══════════════════════════════════════════════════════
    # MAIN LOOP
    # ══════════════════════════════════════════════════════

    async def run_main_agent(self):
        base_prompt = self._system_prompt()
        self.logger.log_session_start(
            model_name=MODEL_NAME,
            provider=MODEL_PROVIDER,
            working_dir=self.working_dir,
            tools=self._tool_names,
            system_prompt=base_prompt,
        )

        self._print_banner()
        print(f"\n{COLOR_AGENT}Hi! I am slmm. How can I help you today?{COLOR_RESET}")
        print("(Type 'exit' or 'quit' to stop)\n")

        while True:
            try:
                user_query = await self._input.get_input()
                if user_query is None:
                    break

                # Handle slash commands
                if user_query.strip().startswith("/"):
                    handled = await self._handle_slash_command(user_query.strip())
                    if handled:
                        continue

                self.logger.log_user_query(user_query)

                # Refresh session time each query
                self.session_context.current_time = datetime.now().strftime("%H:%M:%S")

                # Update tool context
                self.tool_context.update(
                    user_query=user_query,
                    compressed_context=self.prev_compressed_context,
                )

                # Use swarm for all queries
                await self.run_turn(user_query)

            except KeyboardInterrupt:
                break
            except Exception as e:
                err = str(e)
                self.logger.log_error(message=err)

                if "does not support tools" in err:
                    print(f"\n{COLOR_ERROR}Error: model '{MODEL_NAME}' does not support tool calling.{COLOR_RESET}")
                    print(f"{COLOR_DIM}  Switch to a model that supports tools (e.g. qwen3.5:4b).{COLOR_RESET}")
                    print(f"{COLOR_DIM}  Update MODEL_NAME in slmm/constants.py and restart.{COLOR_RESET}")
                    break
                else:
                    print(f"\n{COLOR_ERROR}Error: {e}{COLOR_RESET}")
                    if "invalid message content" in err.lower() or "status_code: 400" in err:
                        print(f"{COLOR_DIM}  (cleared message history to recover){COLOR_RESET}")
                        self.message_history = []

        # Save memory on exit
        self.memory_agent.save()
        self.logger.log_system_event("Session ended")
        print(f"\n{COLOR_AGENT}Goodbye! Session logged to {self.logger.main_log_file}{COLOR_RESET}")

    async def run_headless(self, query: str, max_iterations: int = MAX_ITERATIONS):
        """Non-interactive mode for CI/scripted usage."""
        self.logger.log_session_start(
            model_name=MODEL_NAME,
            provider=MODEL_PROVIDER,
            working_dir=self.working_dir,
            tools=self._tool_names,
        )
        self.logger.log_user_query(query)

        await self.run_turn(query)

        self.memory_agent.save()
        self.logger.log_system_event("Headless session ended")


if __name__ == "__main__":
    orchestrator = Orchestrator()
    asyncio.run(orchestrator.run_main_agent())
