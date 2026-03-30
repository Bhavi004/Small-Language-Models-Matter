"""
Shared mutable runtime context that the orchestrator updates per-turn
and tools read during execution.
"""

from __future__ import annotations
import time
from typing import TYPE_CHECKING

from slmm.constants import MAX_TOOL_OUTPUT_TOKENS
from slmm.utils.tool_ui import tool_mid, spin_while

if TYPE_CHECKING:
    from slmm.agent.context.context_engine import ContextEngine
    from slmm.utils.logger import SessionLogger

# Colors
_DIM = "\033[2m"
_GREEN = "\033[32m"
_RED = "\033[91m"
_RESET = "\033[0m"


class CompressResult:
    """Returned by compress_if_large so tools know what happened."""
    __slots__ = ("text", "was_compressed", "before_chars", "after_chars")

    def __init__(self, text: str, was_compressed: bool, before_chars: int, after_chars: int):
        self.text = text
        self.was_compressed = was_compressed
        self.before_chars = before_chars
        self.after_chars = after_chars


class ToolRuntimeContext:
    def __init__(self, context_engine: ContextEngine, logger: SessionLogger | None = None):
        self.context_engine = context_engine
        self.logger = logger
        self.user_query: str = ""
        self.compressed_context: str = ""

    def update(self, user_query: str, compressed_context: str = ""):
        self.user_query = user_query
        self.compressed_context = compressed_context

    def log_tool_call(self, tool_name: str, args: dict):
        """Log tool invocation before execution."""
        if self.logger:
            self.logger.log_tool_call(tool_name, args)

    def log_tool_result(self, tool_name: str, raw_output: str, duration_ms: float, error: bool = False):
        """Log the raw tool output before any compression."""
        if self.logger:
            self.logger.log_tool_result(tool_name, raw_output, duration_ms, error=error)

    async def compress_if_large(self, tool_name: str, raw_output: str) -> CompressResult:
        """
        If output > MAX_TOOL_OUTPUT_TOKENS, compress with context-aware extraction.
        For marginal overages (<2x limit), smart-truncate instead of burning an LLM call.
        Logs every compression decision to the session logger.
        """
        estimated_tokens = len(raw_output) // 4
        before_chars = len(raw_output)

        # ── Pass through unchanged ──
        if estimated_tokens <= MAX_TOOL_OUTPUT_TOKENS:
            if self.logger:
                self.logger.log_tool_compression(
                    tool_name=tool_name,
                    strategy="pass_through",
                    before_chars=before_chars,
                    after_chars=before_chars,
                    before_tokens=estimated_tokens,
                    after_tokens=estimated_tokens,
                )
            return CompressResult(raw_output, False, before_chars, before_chars)

        # ── Smart truncate (marginally over, <2x limit) ──
        if estimated_tokens < MAX_TOOL_OUTPUT_TOKENS * 2:
            char_limit = MAX_TOOL_OUTPUT_TOKENS * 4
            truncated = raw_output[:char_limit] + f"\n... [{before_chars - char_limit} chars truncated]"
            tool_mid(f"{_DIM}truncated {before_chars} → {len(truncated)} chars (under 2x limit){_RESET}")
            if self.logger:
                self.logger.log_tool_compression(
                    tool_name=tool_name,
                    strategy="truncate",
                    before_chars=before_chars,
                    after_chars=len(truncated),
                    before_tokens=estimated_tokens,
                    after_tokens=len(truncated) // 4,
                    compressed_output=truncated,
                )
            return CompressResult(truncated, True, before_chars, len(truncated))

        # ── LLM compression ──
        t0 = time.perf_counter()
        try:
            compressed, compression_prompt = await spin_while(
                self.context_engine.compress_tool_output(
                    user_query=self.user_query,
                    reasoning_context=self.compressed_context,
                    tool_name=tool_name,
                    tool_output=raw_output,
                ),
                f"compressing {tool_name} output (~{estimated_tokens} tok)...",
            )
            compress_ms = (time.perf_counter() - t0) * 1000
            result_str = str(compressed)
            after_chars = len(result_str)
            tool_mid(f"{_GREEN}✓{_RESET} {_DIM}compressed {before_chars} → {after_chars} chars{_RESET}")

            if self.logger:
                self.logger.log_tool_compression(
                    tool_name=tool_name,
                    strategy="llm",
                    before_chars=before_chars,
                    after_chars=after_chars,
                    before_tokens=estimated_tokens,
                    after_tokens=after_chars // 4,
                    compressed_output=result_str,
                    compression_prompt=compression_prompt,
                    duration_ms=compress_ms,
                )
            return CompressResult(result_str, True, before_chars, after_chars)

        except Exception as e:
            compress_ms = (time.perf_counter() - t0) * 1000
            tool_mid(f"{_RED}✗{_RESET} {_DIM}compression failed: {e}, truncating{_RESET}")
            char_limit = MAX_TOOL_OUTPUT_TOKENS * 4
            truncated = raw_output[:char_limit] + f"\n\n... [truncated from {before_chars} chars]"
            if self.logger:
                self.logger.log_tool_compression(
                    tool_name=tool_name,
                    strategy="llm_failed_truncate",
                    before_chars=before_chars,
                    after_chars=len(truncated),
                    before_tokens=estimated_tokens,
                    after_tokens=len(truncated) // 4,
                    compressed_output=truncated,
                    duration_ms=compress_ms,
                )
            return CompressResult(truncated, True, before_chars, len(truncated))
