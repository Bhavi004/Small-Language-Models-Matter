import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

# All session logs go here
LOG_ROOT = Path(__file__).resolve().parent.parent.parent / "logs" / "sessions"


def _compact(d: dict[str, Any]) -> dict[str, Any]:
    """Drop None values and empty dicts/lists to keep JSON lean."""
    return {k: v for k, v in d.items() if v is not None and v != {} and v != []}


class SessionLogger:
    """
    Structured JSON logger — captures every moving part of an agent session.

    What's logged:
      session header  — model, provider, tools, system_prompt
      user_query      — the user's raw input
      agent_start     — signals start of agent loop, retry count
      llm_request     — every individual call to the LLM (prompt, response, tokens)
      tool_call       — when the agent invokes a tool (name + args)
      tool_result     — raw output from the tool before any compression
      tool_compression— what was compressed, strategy used, before/after
      agent_response  — final visible response + cumulative usage
      reasoning_compression — when in-stream thinking is compressed
      interruption    — when a stream is cut due to token limits
      error           — exceptions and recoverable failures
      system          — session lifecycle events
    """

    def __init__(self, session_id: str | None = None):
        now = datetime.now()
        self.session_id = session_id or str(uuid.uuid4())

        date_dir = now.strftime("%Y%m%d")
        time_prefix = now.strftime("%H-%M")
        self.session_dir = LOG_ROOT / date_dir
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.main_log_file = self.session_dir / f"{time_prefix}_{self.session_id}.json"

        self._session_data: dict[str, Any] = {
            "session_id": self.session_id,
            "created_at": now.isoformat(),
            "model": None,
            "provider": None,
            "working_dir": None,
            "tools_available": [],
            "system_prompt": None,
            "cumulative_usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "requests": 0,
                "tool_calls": 0,
                "compressions": 0,
            },
            "turns": [],
        }

        self._flush()

    # ── internal ──────────────────────────────────────────

    def _flush(self):
        with open(self.main_log_file, "w", encoding="utf-8") as f:
            json.dump(self._session_data, f, indent=2, ensure_ascii=False)

    def _add_turn(self, turn: dict[str, Any]):
        turn["turn"] = len(self._session_data["turns"]) + 1
        turn["ts"] = datetime.now().isoformat()
        self._session_data["turns"].append(_compact(turn))
        self._flush()

    def _accumulate_usage(self, usage: dict[str, Any]):
        cu = self._session_data["cumulative_usage"]
        cu["input_tokens"] += usage.get("input_tokens", 0)
        cu["output_tokens"] += usage.get("output_tokens", 0)
        cu["requests"] += usage.get("requests", 0)
        cu["tool_calls"] += usage.get("tool_calls", 0)

    # ── public API ────────────────────────────────────────

    def log_session_start(
        self,
        model_name: str,
        provider: str,
        working_dir: str,
        tools: list[str] | None = None,
        system_prompt: str | None = None,
    ):
        self._session_data["model"] = model_name
        self._session_data["provider"] = provider
        self._session_data["working_dir"] = working_dir
        self._session_data["tools_available"] = tools or []
        if system_prompt:
            self._session_data["system_prompt"] = system_prompt
        self._flush()

    def log_user_query(self, query: str):
        self._add_turn({"type": "user_query", "content": query})

    def log_agent_start(self, retry_number: int, prompt_changed: bool = False):
        turn: dict[str, Any] = {"type": "agent_start", "retry": retry_number}
        if prompt_changed:
            turn["prompt_changed"] = True
        self._add_turn(turn)

    def update_system_prompt(self, system_prompt: str):
        self._session_data["system_prompt"] = system_prompt
        self._flush()

    # ── Tool execution ─────────────────────────────────────

    def log_tool_call(self, tool_name: str, args: dict[str, Any]):
        """Log when the agent invokes a tool — before execution."""
        self._add_turn({
            "type": "tool_call",
            "tool": tool_name,
            "args": args,
        })
        self._session_data["cumulative_usage"]["tool_calls"] += 1
        self._flush()

    # ── Web research sub-agent events ──────────────────────

    def log_web_agent_start(self, task: str, queries: list[str] | None = None):
        """Log the start of a web research sub-agent run."""
        self._add_turn(_compact({
            "type": "web_agent_start",
            "task": task,
            "queries": queries or None,
        }))

    def log_web_agent_end(
        self,
        pages_visited: int,
        duration_ms: float,
        result_chars: int,
        error: str | None = None,
    ):
        """Log the end of a web research sub-agent run."""
        self._add_turn(_compact({
            "type": "web_agent_end",
            "pages_visited": pages_visited,
            "result_chars": result_chars,
            "duration_ms": round(duration_ms),
            "error": error,
        }))

    def log_web_agent_tool(
        self,
        event: str,          # "call" | "result"
        tool_name: str,      # "search" | "multi_search" | "visit_page" | "go_back"
        detail: dict[str, Any] | str,
        duration_ms: float = 0,
        error: bool = False,
    ):
        """Log a web research sub-agent internal tool call or result."""
        if event == "call":
            self._add_turn(_compact({
                "type": "web_agent_tool_call",
                "tool": tool_name,
                "args": detail if isinstance(detail, dict) else {"detail": detail},
            }))
        elif event == "result":
            output = detail if isinstance(detail, str) else str(detail)
            self._add_turn(_compact({
                "type": "web_agent_tool_result",
                "tool": tool_name,
                "raw_output": output[:2000],  # Cap at 2000 chars for log readability
                "chars": len(output) if isinstance(detail, str) else 0,
                "duration_ms": round(duration_ms) if duration_ms else None,
                "error": True if error else None,
            }))

    def log_tool_result(
        self,
        tool_name: str,
        raw_output: str,
        duration_ms: float,
        error: bool = False,
    ):
        """Log the raw output from a tool, before compression."""
        self._add_turn(_compact({
            "type": "tool_result",
            "tool": tool_name,
            "raw_output": raw_output,
            "chars": len(raw_output),
            "estimated_tokens": len(raw_output) // 4,
            "error": True if error else None,
            "duration_ms": round(duration_ms),
        }))

    def log_tool_compression(
        self,
        tool_name: str,
        strategy: str,          # "pass_through" | "truncate" | "llm" | "llm_failed_truncate"
        before_chars: int,
        after_chars: int,
        before_tokens: int,
        after_tokens: int,
        compressed_output: str | None = None,
        compression_prompt: str | None = None,
        duration_ms: float | None = None,
    ):
        """Log tool output compression — what went in, what came out, how."""
        self._session_data["cumulative_usage"]["compressions"] += 1
        self._add_turn(_compact({
            "type": "tool_compression",
            "tool": tool_name,
            "strategy": strategy,
            "before_chars": before_chars,
            "before_tokens": before_tokens,
            "after_chars": after_chars,
            "after_tokens": after_tokens,
            "ratio": round(after_chars / before_chars, 3) if before_chars else None,
            "compressed_output": compressed_output,
            "compression_prompt": compression_prompt,
            "duration_ms": round(duration_ms) if duration_ms else None,
        }))

    # ── LLM calls ─────────────────────────────────────────

    def log_llm_request(
        self,
        purpose: str,           # "compression_tool_output" | "compression_reasoning" | "main_agent"
        model: str,
        system_prompt: str | None,
        user_input: str,
        raw_response: str | None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        duration_ms: float | None = None,
    ):
        """Log a single LLM API call — prompt in, response out, tokens used."""
        self._add_turn(_compact({
            "type": "llm_request",
            "purpose": purpose,
            "model": model,
            "system_prompt": system_prompt,
            "user_input": user_input,
            "raw_response": raw_response,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "duration_ms": round(duration_ms) if duration_ms else None,
        }))

    # ── Compression events ─────────────────────────────────

    def log_reasoning_compression(
        self,
        user_query: str,
        raw_reasoning: str,
        compressed_output: Any,
        compression_prompt: str | None = None,
        duration_ms: float | None = None,
    ):
        """Log when mid-stream thinking is compressed due to token limit."""
        self._session_data["cumulative_usage"]["compressions"] += 1
        self._add_turn(_compact({
            "type": "reasoning_compression",
            "user_query": user_query,
            "raw_reasoning": raw_reasoning,
            "raw_reasoning_chars": len(raw_reasoning),
            "raw_reasoning_estimated_tokens": len(raw_reasoning) // 4,
            "compressed_output": (
                compressed_output.model_dump() if hasattr(compressed_output, "model_dump")
                else str(compressed_output)
            ),
            "compression_prompt": compression_prompt,
            "duration_ms": round(duration_ms) if duration_ms else None,
        }))

    # kept for compatibility with old log_compression callsite in orchestrator
    def log_compression(
        self,
        compressed_state: str,
        reasoning_length: int,
        usage: dict[str, Any] | None = None,
        duration_ms: float | None = None,
    ):
        usage = usage or {}
        self._accumulate_usage(usage)
        self._add_turn(_compact({
            "type": "compression",
            "reasoning_length": reasoning_length,
            "compressed_state": compressed_state,
            "usage": _compact(usage) or None,
            "duration_ms": round(duration_ms) if duration_ms else None,
        }))

    def log_agent_response(
        self,
        stage: str,
        output: str | dict,
        usage: dict[str, Any] | None = None,
        model_name: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        duration_ms: float | None = None,
    ):
        usage = usage or {}
        self._accumulate_usage(usage)
        self._add_turn(_compact({
            "type": "agent_response",
            "stage": stage,
            "output": output,
            "model": model_name,
            "usage": _compact(usage) or None,
            "tool_calls": tool_calls or None,
            "duration_ms": round(duration_ms) if duration_ms else None,
        }))

    def log_interruption(self, reason: str, estimated_tokens: int):
        self._add_turn({
            "type": "interruption",
            "reason": reason,
            "estimated_tokens": estimated_tokens,
        })

    def log_error(self, message: str, details: dict[str, Any] | None = None):
        self._add_turn(_compact({
            "type": "error",
            "message": message,
            "details": details or None,
        }))

    def log_system_event(self, message: str, details: dict[str, Any] | None = None):
        self._add_turn(_compact({
            "type": "system",
            "message": message,
            "details": details or None,
        }))

    # kept for backward compat
    def log_format_fallback(self, formatted_output=None, duration_ms=None):
        self._add_turn(_compact({
            "type": "format_fallback",
            "formatted_output": formatted_output,
            "duration_ms": round(duration_ms) if duration_ms else None,
        }))

    def log_llm_call(self, stage, system_prompt, user_input, output, full_prompt=None):
        self._add_turn({
            "type": "llm_call",
            "stage": stage,
            "system_prompt": system_prompt,
            "user_input": user_input,
            "full_prompt": full_prompt or f"{system_prompt}\n\n{user_input}",
            "output": output,
        })
