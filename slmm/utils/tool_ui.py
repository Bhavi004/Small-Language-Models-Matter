"""
Terminal UI for tool calls.
Shows tool start/progress/end with spinner animation for async operations.
"""

import sys
import asyncio

# Colors
_DIM = "\033[2m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_RED = "\033[91m"
_YELLOW = "\033[33m"
_RESET = "\033[0m"
_CLEAR_LINE = "\033[2K"

_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def tool_start(name: str, summary: str):
    """Print the opening line when a tool begins."""
    print(f"\n{_DIM}  ┌─ {_CYAN}{name}{_RESET}{_DIM}({summary}){_RESET}", flush=True)


def tool_end(result: str, error: bool = False):
    """Print the closing line when a tool finishes."""
    color = _RED if error else _GREEN
    icon = "✗" if error else "✓"
    print(f"{_DIM}  └─ {color}{icon}{_RESET} {_DIM}{result}{_RESET}", flush=True)


def tool_mid(text: str):
    """Print an intermediate status line inside a tool block."""
    print(f"{_DIM}  │  {text}{_RESET}", flush=True)


async def spin_while(coro, message: str):
    """
    Show an animated spinner on a single line while awaiting a coroutine.
    When done, clears the spinner line. Returns the coroutine's result.
    """
    task = asyncio.ensure_future(coro)
    i = 0
    try:
        while not task.done():
            frame = _SPINNER[i % len(_SPINNER)]
            sys.stdout.write(f"\r{_CLEAR_LINE}{_DIM}  │  {_YELLOW}{frame}{_RESET} {_DIM}{message}{_RESET}")
            sys.stdout.flush()
            i += 1
            await asyncio.sleep(0.08)
    finally:
        # Clear the spinner line regardless of success/failure
        sys.stdout.write(f"\r{_CLEAR_LINE}")
        sys.stdout.flush()
    return task.result()
