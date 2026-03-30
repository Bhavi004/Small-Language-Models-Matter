"""
Swarm progress display — shows what the swarm is doing in real-time.
"""

from __future__ import annotations

from typing import Any

# Colors
_DIM = "\033[2m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[91m"
_BOLD = "\033[1m"
_RESET = "\033[0m"

_SPINNER_CHARS = "◐◓◑◒"


class SwarmProgress:
    """Displays swarm execution progress in the terminal."""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self._task_count = 0
        self._current_task = 0

    def memory_start(self):
        if self.verbose:
            print(f"\n{_DIM}◐ Memory: retrieving relevant context...{_RESET}", flush=True)

    def memory_done(self, count: int, details: str = ""):
        if self.verbose:
            if count > 0:
                print(f"{_DIM}  Found {count} relevant memories{' (' + details + ')' if details else ''}{_RESET}", flush=True)
            else:
                print(f"{_DIM}  No relevant memories found{_RESET}", flush=True)

    def brain_start(self):
        if self.verbose:
            print(f"\n{_DIM}◐ Brain: planning tasks...{_RESET}", flush=True)

    def brain_plan(self, strategy: str, task_count: int, tasks: list[dict[str, Any]]):
        self._task_count = task_count
        self._current_task = 0
        if self.verbose:
            print(f"{_DIM}  Strategy: {_CYAN}{strategy}{_RESET}{_DIM} ({task_count} task{'s' if task_count != 1 else ''}){_RESET}", flush=True)
            for i, task in enumerate(tasks):
                prefix = "└──" if i == len(tasks) - 1 else "├──"
                instruction = task.get("instruction", str(task))[:80]
                print(f"{_DIM}  {prefix} {i+1}. {instruction}{_RESET}", flush=True)

    def task_start(self, task_num: int, total: int, instruction: str):
        self._current_task = task_num
        if self.verbose:
            print(f"\n{_DIM}◐ Executing task {task_num}/{total}: {instruction[:80]}{_RESET}", flush=True)

    def task_tool_call(self, tool_name: str, summary: str = ""):
        if self.verbose:
            detail = f"({summary})" if summary else ""
            print(f"{_DIM}  ├── {_CYAN}{tool_name}{_RESET}{_DIM}{detail}{_RESET}", flush=True)

    def task_done(self, task_num: int, success: bool, summary: str = ""):
        if self.verbose:
            icon = f"{_GREEN}✓{_RESET}" if success else f"{_RED}✗{_RESET}"
            print(f"{_DIM}  └── {icon} {_DIM}{summary[:100] if summary else 'done'}{_RESET}", flush=True)

    def brain_evaluate(self, action: str, detail: str = ""):
        if self.verbose:
            print(f"{_DIM}  Brain → {action}{': ' + detail if detail else ''}{_RESET}", flush=True)

    def ask_human(self, question: str):
        print(f"\n{_YELLOW}{_BOLD}? Brain needs clarification:{_RESET}")
        print(f"{_YELLOW}  {question}{_RESET}", flush=True)

    def all_done(self, files_modified: list[str] | None = None, memory_stats: dict | None = None):
        if self.verbose:
            print(f"\n{_GREEN}✓ All tasks complete.{_RESET}", flush=True)
            if files_modified:
                print(f"{_DIM}  Files modified: {', '.join(files_modified)}{_RESET}", flush=True)
            if memory_stats:
                created = memory_stats.get("created", 0)
                updated = memory_stats.get("updated", 0)
                if created or updated:
                    print(f"{_DIM}  Memory updated: {created} created, {updated} updated{_RESET}", flush=True)

    def error(self, message: str):
        print(f"\n{_RED}✗ {message}{_RESET}", flush=True)

    def info(self, message: str):
        if self.verbose:
            print(f"{_DIM}  {message}{_RESET}", flush=True)
