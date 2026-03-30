"""
Helpers to extract structured metrics from PydanticAI result objects.
Works with both AgentRunResult (from agent.run) and StreamedRunResult (from agent.run_stream).
"""

from __future__ import annotations
from typing import Any

from pydantic_ai.messages import ModelResponse, ToolCallPart


def _strip_zeros(d: dict[str, Any]) -> dict[str, Any]:
    """Remove zero-value entries from a dict to keep logs compact."""
    return {k: v for k, v in d.items() if v}


def extract_usage(result) -> dict[str, Any]:
    """Extract token usage from a PydanticAI result. Zero-value fields are omitted."""
    try:
        usage = result.usage()
        return _strip_zeros({
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "requests": usage.requests,
            "tool_calls": usage.tool_calls,
            "cache_read_tokens": usage.cache_read_tokens,
            "cache_write_tokens": usage.cache_write_tokens,
        })
    except Exception:
        return {}


def extract_model_info(result) -> dict[str, Any]:
    """Extract model name and provider from the last ModelResponse."""
    try:
        for msg in reversed(result.all_messages()):
            if isinstance(msg, ModelResponse):
                return _strip_zeros({
                    "model_name": msg.model_name,
                    "provider_name": msg.provider_name,
                })
    except Exception:
        pass
    return {}


def extract_tool_calls(result) -> list[dict[str, Any]]:
    """Extract tool calls from the CURRENT run only (new_messages, not full history)."""
    calls = []
    try:
        for msg in result.new_messages():
            if isinstance(msg, ModelResponse):
                for part in msg.parts:
                    if isinstance(part, ToolCallPart):
                        calls.append({
                            "tool": part.tool_name,
                            "id": part.tool_call_id,
                            "args": part.args_as_dict(),
                        })
    except Exception:
        pass
    return calls
