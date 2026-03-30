from __future__ import annotations
import time
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai import FunctionToolset

from .schema import ReadFile, WriteFile, EditFile, ListFiles
from slmm.utils.tool_ui import tool_start, tool_end

if TYPE_CHECKING:
    from .tool_context import ToolRuntimeContext


class FileSystemTool:
    def __init__(self, working_dir: str = ".", tool_context: ToolRuntimeContext | None = None):
        self.working_dir = Path(working_dir).resolve()
        self.tc = tool_context

    def _resolve(self, path: str) -> Path:
        """Resolve path relative to working_dir. Rejects paths outside the repo."""
        p = Path(path)
        if p.is_absolute():
            resolved = p.resolve()
            # If absolute path is inside repo, allow it
            if resolved.is_relative_to(self.working_dir):
                return resolved
            # Otherwise force it relative to repo root (small models get confused)
            return (self.working_dir / p.name).resolve()
        return (self.working_dir / p).resolve()

    def _rel(self, target: Path) -> str:
        if target.is_relative_to(self.working_dir):
            return str(target.relative_to(self.working_dir))
        return str(target)

    async def read_file(self, input: ReadFile) -> str:
        """
        Read the contents of a file.

        Use this tool to inspect source code, configuration files, or any text file
        in the project. Supports reading specific line ranges for large files.
        Returns the file content with line numbers prefixed.
        """
        target = self._resolve(input.file_path)
        range_str = ""
        if input.start_line or input.end_line:
            range_str = f" L{input.start_line or 1}-{input.end_line or 'end'}"
        tool_start("read_file", f"{self._rel(target)}{range_str}")

        if self.tc:
            self.tc.log_tool_call("read_file", input.model_dump())

        t0 = time.perf_counter()

        if not target.exists():
            err = f"Error: file not found: {target}"
            tool_end(f"not found: {self._rel(target)}", error=True)
            if self.tc:
                self.tc.log_tool_result("read_file", err, (time.perf_counter() - t0) * 1000, error=True)
            return err
        if not target.is_file():
            err = f"Error: not a file: {target}"
            tool_end(f"not a file: {self._rel(target)}", error=True)
            if self.tc:
                self.tc.log_tool_result("read_file", err, (time.perf_counter() - t0) * 1000, error=True)
            return err

        try:
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        except Exception as e:
            err = f"Error reading file: {e}"
            tool_end(str(e), error=True)
            if self.tc:
                self.tc.log_tool_result("read_file", err, (time.perf_counter() - t0) * 1000, error=True)
            return err

        start = (input.start_line or 1) - 1
        end = input.end_line or len(lines)
        selected = lines[start:end]

        numbered = [f"{i + start + 1:>4} | {line}" for i, line in enumerate(selected)]
        header = f"── {self._rel(target)} ({len(lines)} lines) ──"
        result = header + "\n" + "\n".join(numbered)

        if self.tc:
            self.tc.log_tool_result("read_file", result, (time.perf_counter() - t0) * 1000)
            cr = await self.tc.compress_if_large("read_file", result)
            if cr.was_compressed:
                tool_end(f"{len(selected)} lines → compressed {cr.before_chars} → {cr.after_chars} chars")
            else:
                tool_end(f"{len(selected)} lines")
            return cr.text

        tool_end(f"{len(selected)} lines")
        return result

    async def write_file(self, input: WriteFile) -> str:
        """
        Create or overwrite a file with the given content.

        Use this tool to create new files or completely replace the contents of
        existing files. Parent directories are created automatically.
        WARNING: This overwrites the entire file. For small changes, prefer edit_file.
        """
        target = self._resolve(input.file_path)
        tool_start("write_file", self._rel(target))
        if self.tc:
            self.tc.log_tool_call("write_file", input.model_dump(exclude={"content"}))

        t0 = time.perf_counter()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(input.content, encoding="utf-8")
            result = f"Successfully wrote {len(input.content)} bytes to {target}"
            tool_end(f"{len(input.content)} bytes written")
            if self.tc:
                self.tc.log_tool_result("write_file", result, (time.perf_counter() - t0) * 1000)
            return result
        except Exception as e:
            err = f"Error writing file: {e}"
            tool_end(str(e), error=True)
            if self.tc:
                self.tc.log_tool_result("write_file", err, (time.perf_counter() - t0) * 1000, error=True)
            return err

    async def edit_file(self, input: EditFile) -> str:
        """
        Edit a file by replacing an exact string match with new content.

        Use this tool for surgical edits to existing files — fixing bugs, updating
        functions, adding imports, etc. The old_string must match exactly (including
        whitespace and indentation). Fails if the old_string is not found or matches
        multiple locations.
        """
        target = self._resolve(input.file_path)
        tool_start("edit_file", self._rel(target))
        if self.tc:
            self.tc.log_tool_call("edit_file", input.model_dump())

        t0 = time.perf_counter()
        if not target.exists():
            err = f"Error: file not found: {target}"
            tool_end("file not found", error=True)
            if self.tc:
                self.tc.log_tool_result("edit_file", err, (time.perf_counter() - t0) * 1000, error=True)
            return err

        try:
            content = target.read_text(encoding="utf-8")
        except Exception as e:
            err = f"Error reading file: {e}"
            tool_end(str(e), error=True)
            if self.tc:
                self.tc.log_tool_result("edit_file", err, (time.perf_counter() - t0) * 1000, error=True)
            return err

        count = content.count(input.old_string)
        if count == 0:
            err = (f"Error: old_string not found in {target}. "
                   "Make sure it matches exactly, including whitespace and indentation.")
            tool_end("old_string not found", error=True)
            if self.tc:
                self.tc.log_tool_result("edit_file", err, (time.perf_counter() - t0) * 1000, error=True)
            return err
        if count > 1:
            err = (f"Error: old_string matches {count} locations in {target}. "
                   "Provide a larger, more unique string with surrounding context.")
            tool_end(f"ambiguous — {count} matches", error=True)
            if self.tc:
                self.tc.log_tool_result("edit_file", err, (time.perf_counter() - t0) * 1000, error=True)
            return err

        new_content = content.replace(input.old_string, input.new_string, 1)
        target.write_text(new_content, encoding="utf-8")
        result = f"Successfully edited {target} (replaced 1 occurrence)"
        tool_end("1 replacement applied")
        if self.tc:
            self.tc.log_tool_result("edit_file", result, (time.perf_counter() - t0) * 1000)
        return result

    async def list_files(self, input: ListFiles) -> str:
        """
        List files and directories.

        Use this tool to explore the project structure, find files by pattern,
        or understand the layout of a directory. Supports glob filtering and
        recursive listing.
        """
        target = self._resolve(input.directory)
        desc = self._rel(target)
        if input.pattern:
            desc += f" [{input.pattern}]"
        if input.recursive:
            desc += " recursive"
        tool_start("list_files", desc)
        if self.tc:
            self.tc.log_tool_call("list_files", input.model_dump())

        t0 = time.perf_counter()

        if not target.exists():
            err = f"Error: directory not found: {target}"
            tool_end("directory not found", error=True)
            if self.tc:
                self.tc.log_tool_result("list_files", err, (time.perf_counter() - t0) * 1000, error=True)
            return err
        if not target.is_dir():
            err = f"Error: not a directory: {target}"
            tool_end("not a directory", error=True)
            if self.tc:
                self.tc.log_tool_result("list_files", err, (time.perf_counter() - t0) * 1000, error=True)
            return err

        try:
            if input.pattern:
                entries = sorted(target.rglob(input.pattern) if input.recursive else target.glob(input.pattern))
            else:
                entries = sorted(target.rglob("*") if input.recursive else target.iterdir())

            skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache"}
            filtered = []
            for entry in entries:
                parts = entry.relative_to(target).parts
                if any(part in skip_dirs for part in parts):
                    continue
                filtered.append(entry)

            if not filtered:
                result = f"No files found in {target}" + (f" matching '{input.pattern}'" if input.pattern else "")
                tool_end("0 entries")
                if self.tc:
                    self.tc.log_tool_result("list_files", result, (time.perf_counter() - t0) * 1000)
                return result

            lines = []
            for entry in filtered[:200]:
                rel = entry.relative_to(target)
                suffix = "/" if entry.is_dir() else ""
                lines.append(f"  {rel}{suffix}")

            header = f"── {target} ({len(filtered)} entries) ──"
            if len(filtered) > 200:
                lines.append(f"  ... and {len(filtered) - 200} more")

            result = header + "\n" + "\n".join(lines)

            if self.tc:
                self.tc.log_tool_result("list_files", result, (time.perf_counter() - t0) * 1000)
                cr = await self.tc.compress_if_large("list_files", result)
                if cr.was_compressed:
                    tool_end(f"{len(filtered)} entries → compressed {cr.before_chars} → {cr.after_chars} chars")
                else:
                    tool_end(f"{len(filtered)} entries")
                return cr.text

            tool_end(f"{len(filtered)} entries")
            return result

        except Exception as e:
            err = f"Error listing directory: {e}"
            tool_end(str(e), error=True)
            if self.tc:
                self.tc.log_tool_result("list_files", err, (time.perf_counter() - t0) * 1000, error=True)
            return err

    def return_tool_set(self) -> FunctionToolset:
        return FunctionToolset(
            tools=[self.read_file, self.write_file, self.edit_file, self.list_files],
            strict=True,
        )
