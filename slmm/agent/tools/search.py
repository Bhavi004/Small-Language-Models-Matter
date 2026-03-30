from __future__ import annotations
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai import FunctionToolset

from .schema import SearchFiles
from slmm.utils.tool_ui import tool_start, tool_end

if TYPE_CHECKING:
    from .tool_context import ToolRuntimeContext


class SearchTool:
    SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".tox", "dist", "build"}
    SKIP_EXTENSIONS = {".pyc", ".pyo", ".so", ".dylib", ".o", ".a", ".ico", ".png", ".jpg", ".jpeg", ".gif", ".woff", ".woff2", ".ttf", ".eot"}

    def __init__(self, working_dir: str = ".", tool_context: ToolRuntimeContext | None = None):
        self.working_dir = Path(working_dir).resolve()
        self.tc = tool_context

    async def search_files(self, input: SearchFiles) -> str:
        """
        Search for a regex pattern across files in the project.

        Use this tool to find function definitions, variable usages, imports,
        error messages, or any text pattern across the codebase.
        Returns matching lines with file paths and line numbers.
        """
        desc = f"'{input.pattern}'"
        if input.file_glob:
            desc += f" in {input.file_glob}"
        tool_start("search_files", desc)
        if self.tc:
            self.tc.log_tool_call("search_files", input.model_dump())

        t0 = time.perf_counter()

        d = Path(input.directory)
        if d.is_absolute():
            target = d.resolve() if d.resolve().is_relative_to(self.working_dir) else self.working_dir
        else:
            target = (self.working_dir / d).resolve()

        if not target.exists():
            err = f"Error: directory not found: {target}"
            tool_end("directory not found", error=True)
            if self.tc:
                self.tc.log_tool_result("search_files", err, (time.perf_counter() - t0) * 1000, error=True)
            return err

        try:
            compiled = re.compile(input.pattern)
        except re.error:
            compiled = re.compile(re.escape(input.pattern))

        matches = []
        files_searched = 0

        files = sorted(target.rglob(input.file_glob) if input.file_glob else target.rglob("*"))

        for fpath in files:
            if not fpath.is_file():
                continue
            parts = fpath.relative_to(target).parts
            if any(part in self.SKIP_DIRS for part in parts):
                continue
            if fpath.suffix in self.SKIP_EXTENSIONS:
                continue

            files_searched += 1
            try:
                text = fpath.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue

            for i, line in enumerate(text.splitlines(), start=1):
                if compiled.search(line):
                    rel = fpath.relative_to(self.working_dir) if fpath.is_relative_to(self.working_dir) else fpath
                    matches.append(f"  {rel}:{i} | {line.rstrip()}")
                    if len(matches) >= input.max_results:
                        break
            if len(matches) >= input.max_results:
                break

        if not matches:
            result = f"No matches for pattern '{input.pattern}' in {files_searched} files searched."
            tool_end(f"0 matches in {files_searched} files")
            if self.tc:
                self.tc.log_tool_result("search_files", result, (time.perf_counter() - t0) * 1000)
            return result

        header = f"── {len(matches)} match(es) for '{input.pattern}' ({files_searched} files searched) ──"
        if len(matches) >= input.max_results:
            header += f"\n  (limited to {input.max_results} results)"
        result = header + "\n" + "\n".join(matches)

        if self.tc:
            self.tc.log_tool_result("search_files", result, (time.perf_counter() - t0) * 1000)
            cr = await self.tc.compress_if_large("search_files", result)
            if cr.was_compressed:
                tool_end(f"{len(matches)} matches → compressed {cr.before_chars} → {cr.after_chars} chars")
            else:
                tool_end(f"{len(matches)} matches in {files_searched} files")
            return cr.text

        tool_end(f"{len(matches)} matches in {files_searched} files")
        return result

    def return_tool_set(self) -> FunctionToolset:
        return FunctionToolset(
            tools=[self.search_files],
            strict=True,
        )
