from typing import List, Optional
from pydantic import BaseModel, Field
try:
    from enum import StrEnum
except ImportError:
    from enum import Enum
    class StrEnum(str, Enum): pass


# ──────────────── FILE SYSTEM SCHEMAS ────────────────


class ReadFile(BaseModel):
    file_path: str = Field(
        description=(
            "Relative path to the file to read (relative to the repo root). "
            "Examples: 'src/main.py', 'README.md', 'slmm/constants.py'. "
            "Always use relative paths, never absolute."
        )
    )
    start_line: Optional[int] = Field(
        default=None,
        description="Line number to start reading from (1-based). If omitted, reads from the beginning.",
    )
    end_line: Optional[int] = Field(
        default=None,
        description="Line number to stop reading at (inclusive). If omitted, reads to the end.",
    )


class WriteFile(BaseModel):
    file_path: str = Field(
        description=(
            "Relative path to the file to create or overwrite. "
            "Parent directories will be created if they don't exist. "
            "Always use relative paths."
        )
    )
    content: str = Field(
        description="The full content to write to the file."
    )


class EditFile(BaseModel):
    file_path: str = Field(
        description=(
            "Relative path to the file to edit. The file must already exist. "
            "Always use relative paths."
        )
    )
    old_string: str = Field(
        description=(
            "The exact text to find and replace. "
            "Must match an existing substring in the file exactly (whitespace-sensitive). "
            "Should be unique within the file to avoid ambiguous replacements."
        )
    )
    new_string: str = Field(
        description="The text to replace the old_string with. Can be empty to delete the matched text."
    )


class ListFiles(BaseModel):
    directory: str = Field(
        default=".",
        description=(
            "Directory to list, relative to the repo root. "
            "Defaults to '.' (the repo root). "
            "Examples: '.', 'src', 'slmm/agent'. Always use relative paths."
        ),
    )
    recursive: bool = Field(
        default=False,
        description="If true, list files recursively including subdirectories.",
    )
    pattern: Optional[str] = Field(
        default=None,
        description=(
            "Glob pattern to filter files. Examples: '*.py', '**/*.js', 'src/**/*.ts'. "
            "If omitted, lists all files."
        ),
    )


# ──────────────── SEARCH SCHEMA ────────────────


class SearchFiles(BaseModel):
    pattern: str = Field(
        description=(
            "Text or regex pattern to search for in file contents. "
            "For literal text search use plain words like 'def main' or 'import os'. "
            "For regex use syntax like 'class\\s+\\w+' or 'TODO|FIXME'. "
            "Do NOT use glob patterns like *.py here — use file_glob for that."
        )
    )
    directory: str = Field(
        default=".",
        description="Directory to search in, relative to repo root. Defaults to '.' (whole repo).",
    )
    file_glob: Optional[str] = Field(
        default=None,
        description=(
            "Glob pattern to filter which files to search. "
            "Examples: '*.py', '*.js', '**/*.tsx'. If omitted, searches all files."
        ),
    )
    max_results: int = Field(
        default=20,
        description="Maximum number of matching lines to return.",
        ge=1,
        le=100,
    )


# ──────────────── SHELL SCHEMA ────────────────


class ExecuteCommand(BaseModel):
    command: str = Field(
        description=(
            "The shell command to execute. "
            "Runs in the repo root directory. "
            "Use this for: installing packages, running tests, git operations, "
            "build commands, and other terminal tasks."
        )
    )
    timeout: int = Field(
        default=30,
        description="Maximum seconds to wait for the command to complete.",
        ge=1,
        le=300,
    )


# ──────────────── WEB RESEARCH SCHEMA ────────────────


class WebResearch(BaseModel):
    task: str = Field(
        description=(
            "A detailed research brief describing what to find on the web. "
            "Be dense and specific — include context, constraints, and what a good answer looks like. "
            "This is sent to an autonomous web research agent that will search, read pages, and return findings. "
            "Call this tool ONCE with a comprehensive brief rather than multiple times. "
            "Example: 'Find the next Formula 1 race after 2026-03-20. Check the official F1 2026 calendar. "
            "I need the race name, exact date, and circuit location.'"
        )
    )
    queries: Optional[List[str]] = Field(
        default=None,
        description=(
            "Optional list of 2-5 specific search queries to execute upfront. "
            "The research agent will run these first via multi_search, then explore further as needed. "
            "Example: ['F1 2026 race calendar schedule', 'next Formula 1 race March 2026 date']. "
            "If omitted, the agent will generate its own queries from the task description."
        ),
    )
