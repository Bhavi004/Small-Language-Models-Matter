"""
Dynamic tool loader — loads only the tool families needed for a given task.
Tool definitions are stored as YAML files in data/tool_definitions/.
"""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any

from pydantic_ai import CombinedToolset

from slmm.constants import TOOL_DEFINITIONS_DIR

from .filesystem import FileSystemTool
from .shell import ShellTool
from .search import SearchTool
from .web import WebResearchTool
from .tool_context import ToolRuntimeContext


# Map tool family names to their classes
_TOOL_FAMILIES = {
    "filesystem": FileSystemTool,
    "shell": ShellTool,
    "search": SearchTool,
    "web": WebResearchTool,
    "web_research": WebResearchTool,
}


def load_tool_definitions() -> dict[str, dict[str, Any]]:
    """Load all YAML tool definitions from disk."""
    definitions = {}
    if not TOOL_DEFINITIONS_DIR.exists():
        return definitions

    for yaml_file in TOOL_DEFINITIONS_DIR.glob("*.yaml"):
        try:
            with open(yaml_file, "r") as f:
                data = yaml.safe_load(f)
            if isinstance(data, dict) and "name" in data:
                definitions[data["name"]] = data
        except Exception:
            continue
    return definitions


def get_tool_token_costs() -> dict[str, int]:
    """Get estimated token cost per tool family."""
    defs = load_tool_definitions()
    return {name: d.get("estimated_tokens", 100) for name, d in defs.items()}


def get_tools_for_task(
    tools_needed: list[str],
    working_dir: str,
    tool_context: ToolRuntimeContext,
) -> CombinedToolset:
    """
    Build a CombinedToolset with only the tool families needed for a task.
    If tools_needed is empty or contains 'all', load everything.
    """
    if not tools_needed or "all" in tools_needed:
        tools_needed = list(_TOOL_FAMILIES.keys())

    toolsets = []
    seen = set()

    for family in tools_needed:
        # Normalize names
        normalized = family.lower().strip()
        if normalized in seen:
            continue

        cls = _TOOL_FAMILIES.get(normalized)
        if cls:
            instance = cls(working_dir=working_dir, tool_context=tool_context)
            toolsets.append(instance.return_tool_set())
            seen.add(normalized)

    if not toolsets:
        # Fallback: load all
        for name, cls in _TOOL_FAMILIES.items():
            instance = cls(working_dir=working_dir, tool_context=tool_context)
            toolsets.append(instance.return_tool_set())

    return CombinedToolset(toolsets)


def get_loaded_tool_names(tools_needed: list[str]) -> list[str]:
    """Get the actual tool function names that would be loaded."""
    tool_names = {
        "filesystem": ["read_file", "write_file", "edit_file", "list_files"],
        "shell": ["execute_command"],
        "search": ["search_files"],
        "web": ["web_research"],
        "web_research": ["web_research"],
    }
    if not tools_needed or "all" in tools_needed:
        tools_needed = list(tool_names.keys())

    names = []
    for family in tools_needed:
        names.extend(tool_names.get(family.lower().strip(), []))
    return list(dict.fromkeys(names))  # Dedup preserving order
