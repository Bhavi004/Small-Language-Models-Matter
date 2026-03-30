from pydantic_ai import CombinedToolset

from .filesystem import FileSystemTool
from .shell import ShellTool
from .search import SearchTool
from .web import WebResearchTool
from .tool_context import ToolRuntimeContext


def get_agent_tools(working_dir: str, tool_context: ToolRuntimeContext) -> CombinedToolset:
    """
    Build and return the combined toolset for the agent.
    All tool families share the same working directory and runtime context.
    """
    fs_tool = FileSystemTool(working_dir=working_dir, tool_context=tool_context)
    shell_tool = ShellTool(working_dir=working_dir, tool_context=tool_context)
    search_tool = SearchTool(working_dir=working_dir, tool_context=tool_context)
    web_tool = WebResearchTool(working_dir=working_dir, tool_context=tool_context)

    return CombinedToolset(
        [
            fs_tool.return_tool_set(),
            shell_tool.return_tool_set(),
            search_tool.return_tool_set(),
            web_tool.return_tool_set(),
        ]
    )
