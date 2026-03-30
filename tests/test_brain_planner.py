"""Tests for Brain planner — YAML parsing of plans and decisions."""

import pytest
from slmm.agent.brain.planner import parse_plan_yaml, parse_decision_yaml, _extract_yaml, _ensure_list


class TestExtractYaml:
    def test_fenced_block(self):
        text = "Here is the plan:\n```yaml\ncomplexity: 3.0\nstrategy: sequential\n```\nDone."
        result = _extract_yaml(text)
        assert "complexity: 3.0" in result

    def test_unfenced_yaml(self):
        text = "complexity: 3.0\nstrategy: sequential\ntasks:\n  - id: t1"
        result = _extract_yaml(text)
        assert "complexity" in result

    def test_no_yaml(self):
        text = "This is just plain text with no structure."
        result = _extract_yaml(text)
        # Should return None or the text itself
        assert result is None or isinstance(result, str)


class TestEnsureList:
    def test_list_input(self):
        assert _ensure_list(["a", "b"]) == ["a", "b"]

    def test_string_input(self):
        assert _ensure_list("filesystem, shell") == ["filesystem", "shell"]

    def test_none_input(self):
        assert _ensure_list(None) == []

    def test_empty_list(self):
        assert _ensure_list([]) == []


class TestParsePlanYaml:
    def test_valid_yaml(self):
        raw = """```yaml
complexity: 3.0
strategy: sequential
reasoning: Need to read then edit
tasks:
  - id: t1
    instruction: Read the file
    tools_needed: [filesystem]
    depends_on: []
    expected_outcome: Get file contents
  - id: t2
    instruction: Edit the file
    tools_needed: [filesystem]
    depends_on: [t1]
    expected_outcome: File updated
```"""
        plan = parse_plan_yaml(raw)
        assert plan.complexity == 3.0
        assert plan.strategy == "sequential"
        assert len(plan.tasks) == 2
        assert plan.tasks[0].id == "t1"
        assert plan.tasks[1].depends_on == ["t1"]

    def test_single_task_fallback(self):
        raw = "Just do this simple thing"
        plan = parse_plan_yaml(raw)
        assert plan.strategy == "single"
        assert len(plan.tasks) == 1
        assert "Just do this simple thing" in plan.tasks[0].instruction

    def test_malformed_yaml(self):
        raw = "```yaml\n{{{bad yaml{{{\n```"
        plan = parse_plan_yaml(raw)
        assert plan.strategy == "single"
        assert len(plan.tasks) == 1

    def test_parallel_strategy(self):
        raw = """```yaml
complexity: 2.0
strategy: parallel
tasks:
  - id: s1
    instruction: Search library A
    tools_needed: [web]
  - id: s2
    instruction: Search library B
    tools_needed: [web]
  - id: s3
    instruction: Search library C
    tools_needed: [web]
```"""
        plan = parse_plan_yaml(raw)
        assert plan.strategy == "parallel"
        assert len(plan.tasks) == 3

    def test_string_tasks(self):
        raw = """```yaml
complexity: 2.0
strategy: sequential
tasks:
  - Read the config file
  - Update the database URL
```"""
        plan = parse_plan_yaml(raw)
        assert len(plan.tasks) == 2
        assert plan.tasks[0].instruction == "Read the config file"

    def test_invalid_strategy_correction(self):
        raw = """```yaml
complexity: 2.0
strategy: invalid_strategy
tasks:
  - id: t1
    instruction: Do something
  - id: t2
    instruction: Do another thing
```"""
        plan = parse_plan_yaml(raw)
        assert plan.strategy == "sequential"  # Auto-corrected for >1 task


class TestParseDecisionYaml:
    def test_next_decision(self):
        raw = """```yaml
action: next
reasoning: Task completed successfully
```"""
        decision = parse_decision_yaml(raw)
        assert decision.action == "next"
        assert "successfully" in decision.reasoning

    def test_complete_decision(self):
        raw = """```yaml
action: complete
reasoning: All tasks done
final_summary: Successfully refactored the auth module
```"""
        decision = parse_decision_yaml(raw)
        assert decision.action == "complete"
        assert "refactored" in decision.final_summary

    def test_ask_human_decision(self):
        raw = """```yaml
action: ask_human
question: Which database should we use, PostgreSQL or MySQL?
```"""
        decision = parse_decision_yaml(raw)
        assert decision.action == "ask_human"
        assert "database" in decision.question

    def test_adjust_decision(self):
        raw = """```yaml
action: adjust
reasoning: Found additional files that need updating
adjusted_tasks:
  - id: t3_new
    instruction: Update the config file too
    tools_needed: [filesystem]
```"""
        decision = parse_decision_yaml(raw)
        assert decision.action == "adjust"
        assert len(decision.adjusted_tasks) == 1

    def test_fallback_complete(self):
        raw = "Everything is complete and done."
        decision = parse_decision_yaml(raw)
        assert decision.action == "complete"

    def test_fallback_next(self):
        raw = "Proceeding with the next step"
        decision = parse_decision_yaml(raw)
        # Should detect no YAML and fall back
        assert decision.action in ("next", "complete")
