from __future__ import annotations
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai import FunctionToolset

from .schema import ExecuteCommand
from slmm.utils.tool_ui import tool_start, tool_end

if TYPE_CHECKING:
    from .tool_context import ToolRuntimeContext


class ShellTool:
    MAX_OUTPUT_CHARS = 8000

    def __init__(self, working_dir: str = ".", tool_context: ToolRuntimeContext | None = None):
        self.working_dir = Path(working_dir).resolve()
        self.tc = tool_context

    async def execute_command(self, input: ExecuteCommand) -> str:
        """
        Execute a shell command and return its output.

        Use this tool to run terminal commands such as: installing packages,
        running tests, git operations, build steps, linting, or any other CLI task.
        The command runs in the project's working directory.
        Returns both stdout and stderr. Long output is truncated.
        """
        tool_start("execute_command", input.command)
        if self.tc:
            self.tc.log_tool_call("execute_command", input.model_dump())

        t0 = time.perf_counter()
        try:
            result = subprocess.run(
                input.command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=input.timeout,
                cwd=str(self.working_dir),
            )

            output_parts = []
            if result.stdout:
                output_parts.append(result.stdout)
            if result.stderr:
                output_parts.append(f"[stderr]\n{result.stderr}")

            output = "\n".join(output_parts) if output_parts else "(no output)"

            if len(output) > self.MAX_OUTPUT_CHARS:
                half = self.MAX_OUTPUT_CHARS // 2
                output = (
                    output[:half]
                    + f"\n\n... [truncated {len(output) - self.MAX_OUTPUT_CHARS} chars] ...\n\n"
                    + output[-half:]
                )

            is_err = result.returncode != 0
            full_output = f"$ {input.command}\nexit code: {result.returncode}\n\n{output}"

            if self.tc:
                self.tc.log_tool_result("execute_command", full_output, (time.perf_counter() - t0) * 1000, error=is_err)
                cr = await self.tc.compress_if_large("execute_command", full_output)
                if cr.was_compressed:
                    status = f"exit {result.returncode} → compressed {cr.before_chars} → {cr.after_chars} chars"
                else:
                    status = f"exit {result.returncode} ({len(output)} chars)"
                tool_end(status, error=is_err)
                return cr.text

            tool_end(f"exit {result.returncode} ({len(output)} chars)", error=is_err)
            return full_output

        except subprocess.TimeoutExpired:
            err = f"Error: command timed out after {input.timeout}s: {input.command}"
            tool_end(f"timed out after {input.timeout}s", error=True)
            if self.tc:
                self.tc.log_tool_result("execute_command", err, (time.perf_counter() - t0) * 1000, error=True)
            return err
        except Exception as e:
            err = f"Error executing command: {e}"
            tool_end(str(e), error=True)
            if self.tc:
                self.tc.log_tool_result("execute_command", err, (time.perf_counter() - t0) * 1000, error=True)
            return err

    def return_tool_set(self) -> FunctionToolset:
        return FunctionToolset(
            tools=[self.execute_command],
            strict=True,
        )
