"""Tests for dynamic tool loader."""

import pytest
from slmm.agent.tools.loader import (
    load_tool_definitions,
    get_tool_token_costs,
    get_loaded_tool_names,
)


class TestToolDefinitions:
    def test_load_definitions(self):
        defs = load_tool_definitions()
        assert isinstance(defs, dict)
        assert "filesystem" in defs
        assert "shell" in defs
        assert "search" in defs
        assert "web_research" in defs

    def test_definition_structure(self):
        defs = load_tool_definitions()
        for name, d in defs.items():
            assert "name" in d
            assert "tools" in d
            assert "estimated_tokens" in d
            assert isinstance(d["tools"], list)

    def test_token_costs(self):
        costs = get_tool_token_costs()
        assert costs["filesystem"] == 120
        assert costs["shell"] == 60
        assert costs["search"] == 80
        assert costs["web_research"] == 80

    def test_total_token_cost(self):
        costs = get_tool_token_costs()
        total = sum(costs.values())
        assert total == 340  # 120 + 60 + 80 + 80


class TestGetLoadedToolNames:
    def test_all_tools(self):
        names = get_loaded_tool_names(["all"])
        assert "read_file" in names
        assert "execute_command" in names
        assert "search_files" in names
        assert "web_research" in names

    def test_filesystem_only(self):
        names = get_loaded_tool_names(["filesystem"])
        assert "read_file" in names
        assert "write_file" in names
        assert "execute_command" not in names

    def test_multiple_families(self):
        names = get_loaded_tool_names(["filesystem", "shell"])
        assert "read_file" in names
        assert "execute_command" in names
        assert "search_files" not in names

    def test_empty_means_all(self):
        names = get_loaded_tool_names([])
        assert len(names) >= 7  # All tools

    def test_dedup(self):
        names = get_loaded_tool_names(["filesystem", "filesystem"])
        assert names.count("read_file") == 1
