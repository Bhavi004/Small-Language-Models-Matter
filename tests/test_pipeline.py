"""
Pipeline integration tests — exercises all agent layers with mocked LLM.

Covers:
  1. Orchestrator initialization and session state
  2. Brain planning + YAML parsing → TodoList
  3. Execution agent dispatch + tool invocation
  4. Memory retrieval → consolidation round-trip
  5. Context engine compression (passthrough + LLM)
  6. Response formatting
  7. Strategy dispatch: single, sequential, parallel, hierarchical
  8. _needs_planning heuristic
  9. Tool loading and filesystem/shell/search tool execution
 10. End-to-end run_turn (mocked)
"""

import asyncio
import os
import tempfile
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from slmm.agent.brain.planner import parse_plan_yaml, parse_decision_yaml
from slmm.agent.brain.todo import (
    BrainPlan, BrainDecision, TodoItem, TodoList, TaskStatus,
)
from slmm.agent.context.schema import SessionContext, WorkingDirectoryContext
from slmm.agent.memory.store import MemoryStore
from slmm.agent.memory.retrieval import RetrievalEngine
from slmm.agent.memory.embeddings import (
    EmbeddingsCache, compute_embedding, cosine_similarity,
)
from slmm.agent.memory.types import MemoryEntry, EpisodeEntry, ProcedureEntry
from slmm.agent.memory.persistence import save_store, load_store
from slmm.agent.tools.tool_context import ToolRuntimeContext
from slmm.agent.tools.loader import load_tool_definitions, get_loaded_tool_names
from slmm.agent.tools.schema import ReadFile, WriteFile, EditFile, ListFiles, SearchFiles, ExecuteCommand
from slmm.agent.tools.filesystem import FileSystemTool
from slmm.agent.tools.shell import ShellTool
from slmm.agent.tools.search import SearchTool
from slmm.agent.ui.progress import SwarmProgress
from slmm.utils.logger import SessionLogger
from slmm.agent.orchestrator import _needs_planning, _build_session_context, SessionState


# ─── Fixtures ────────────────────────────────────────────

@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def tool_context():
    """Tool context with no compression — returns raw output."""
    ctx = ToolRuntimeContext(context_engine=None, logger=None)
    return ctx


@pytest.fixture
def logger():
    return SessionLogger()


# ─── 1. Orchestrator initialization & session state ──────

class TestSessionState:
    def test_defaults(self):
        s = SessionState()
        assert s.turn_count == 0
        assert s.compressed_context == ""
        assert s.active_plan is None
        assert s.files_modified == []

    def test_increment_turn(self):
        s = SessionState()
        s.turn_count += 1
        assert s.turn_count == 1

    def test_session_id_unique(self):
        s1 = SessionState()
        s2 = SessionState()
        assert s1.session_id != s2.session_id


class TestBuildSessionContext:
    def test_returns_session_context(self, tmp_dir):
        ctx = _build_session_context(tmp_dir)
        assert isinstance(ctx, SessionContext)
        assert ctx.current_folder == str(Path(tmp_dir).resolve())

    def test_has_wkd_context(self, tmp_dir):
        ctx = _build_session_context(tmp_dir)
        assert ctx.wkd_context is not None
        assert ctx.wkd_context.repo_root == str(Path(tmp_dir).resolve())


# ─── 2. Brain planning + parse → TodoList ────────────────

class TestBrainPlanParsing:
    def test_sequential_plan(self):
        raw = """```yaml
complexity: 5.0
strategy: sequential
reasoning: Read the config, then update settings
tasks:
  - id: t1
    instruction: Read the config file
    tools_needed: [filesystem]
    depends_on: []
    expected_outcome: Get current settings
  - id: t2
    instruction: Update the timeout setting
    tools_needed: [filesystem]
    depends_on: [t1]
    expected_outcome: Config updated
```"""
        plan = parse_plan_yaml(raw)
        assert plan.strategy == "sequential"
        assert len(plan.tasks) == 2
        assert plan.tasks[1].depends_on == ["t1"]

    def test_parallel_plan(self):
        raw = """```yaml
complexity: 4.0
strategy: parallel
reasoning: Independent tasks
tasks:
  - id: t1
    instruction: List files in src
    tools_needed: [filesystem]
    depends_on: []
  - id: t2
    instruction: List files in tests
    tools_needed: [filesystem]
    depends_on: []
```"""
        plan = parse_plan_yaml(raw)
        assert plan.strategy == "parallel"
        assert len(plan.tasks) == 2

    def test_decision_parsing(self):
        raw = """```yaml
action: next
reasoning: Task completed successfully
adjusted_tasks: []
retry_instruction: ""
question: ""
final_summary: ""
```"""
        decision = parse_decision_yaml(raw)
        assert decision.action == "next"
        assert decision.reasoning == "Task completed successfully"


class TestTodoListWorkflow:
    """Full workflow: create plan → execute → complete → verify."""

    def test_sequential_workflow(self):
        tasks = [
            TodoItem(id="t1", instruction="Read file", tools_needed=["filesystem"]),
            TodoItem(id="t2", instruction="Edit file", tools_needed=["filesystem"], depends_on=["t1"]),
            TodoItem(id="t3", instruction="Run tests", tools_needed=["shell"], depends_on=["t2"]),
        ]
        plan = BrainPlan(strategy="sequential", complexity=5.0, tasks=tasks)
        todo = TodoList(plan)

        # Initially only t1 is ready (no deps)
        assert len(todo.next_ready) == 1
        assert todo.next_ready[0].id == "t1"
        assert not todo.all_done

        # Complete t1 → t2 becomes ready
        todo.complete_task("t1", "file contents here")
        assert todo.next_ready[0].id == "t2"

        # Complete t2 → t3 becomes ready
        todo.complete_task("t2", "file edited")
        assert todo.next_ready[0].id == "t3"

        # Complete t3 → all done
        todo.complete_task("t3", "tests passed")
        assert todo.all_done

    def test_parallel_workflow(self):
        tasks = [
            TodoItem(id="t1", instruction="Task A", tools_needed=["filesystem"]),
            TodoItem(id="t2", instruction="Task B", tools_needed=["shell"]),
            TodoItem(id="t3", instruction="Task C", tools_needed=["search"]),
        ]
        plan = BrainPlan(strategy="parallel", complexity=3.0, tasks=tasks)
        todo = TodoList(plan)

        # All tasks ready at once (no deps)
        assert len(todo.next_ready) == 3

    def test_replace_remaining(self):
        tasks = [
            TodoItem(id="t1", instruction="First"),
            TodoItem(id="t2", instruction="Second"),
        ]
        plan = BrainPlan(strategy="sequential", tasks=tasks)
        todo = TodoList(plan)
        todo.complete_task("t1", "done")

        # Replace remaining with adjusted tasks
        new_tasks = [TodoItem(id="t2_v2", instruction="Adjusted second")]
        todo.replace_remaining(new_tasks)
        assert len(todo.pending) == 1
        assert todo.pending[0].id == "t2_v2"


# ─── 3. Execution agent tools ────────────────────────────

class TestFileSystemTool:
    @pytest.mark.asyncio
    async def test_read_file(self, tmp_dir, tool_context):
        # Create a test file
        test_file = Path(tmp_dir) / "hello.txt"
        test_file.write_text("Hello, World!")

        fs = FileSystemTool(working_dir=tmp_dir, tool_context=tool_context)
        result = await fs.read_file(ReadFile(file_path="hello.txt"))
        assert "Hello, World!" in result

    @pytest.mark.asyncio
    async def test_write_file(self, tmp_dir, tool_context):
        fs = FileSystemTool(working_dir=tmp_dir, tool_context=tool_context)
        result = await fs.write_file(WriteFile(
            file_path="output.txt",
            content="test content",
        ))
        assert "output.txt" in result.lower() or "wrote" in result.lower() or "created" in result.lower()
        assert (Path(tmp_dir) / "output.txt").read_text() == "test content"

    @pytest.mark.asyncio
    async def test_edit_file(self, tmp_dir, tool_context):
        test_file = Path(tmp_dir) / "edit_me.txt"
        test_file.write_text("old value here")

        fs = FileSystemTool(working_dir=tmp_dir, tool_context=tool_context)
        result = await fs.edit_file(EditFile(
            file_path="edit_me.txt",
            old_string="old value",
            new_string="new value",
        ))
        content = test_file.read_text()
        assert "new value" in content
        assert "old value" not in content

    @pytest.mark.asyncio
    async def test_list_files(self, tmp_dir, tool_context):
        (Path(tmp_dir) / "a.py").touch()
        (Path(tmp_dir) / "b.txt").touch()
        sub = Path(tmp_dir) / "sub"
        sub.mkdir()
        (sub / "c.js").touch()

        fs = FileSystemTool(working_dir=tmp_dir, tool_context=tool_context)
        result = await fs.list_files(ListFiles())
        assert "a.py" in result
        assert "b.txt" in result

    @pytest.mark.asyncio
    async def test_read_file_outside_repo_rejected(self, tmp_dir, tool_context):
        fs = FileSystemTool(working_dir=tmp_dir, tool_context=tool_context)
        result = await fs.read_file(ReadFile(file_path="../../etc/passwd"))
        assert "error" in result.lower() or "outside" in result.lower() or "not found" in result.lower()


class TestShellTool:
    @pytest.mark.asyncio
    async def test_execute_command(self, tmp_dir, tool_context):
        shell = ShellTool(working_dir=tmp_dir, tool_context=tool_context)
        result = await shell.execute_command(ExecuteCommand(command="echo hello"))
        assert "hello" in result.lower()

    @pytest.mark.asyncio
    async def test_execute_with_timeout(self, tmp_dir, tool_context):
        shell = ShellTool(working_dir=tmp_dir, tool_context=tool_context)
        result = await shell.execute_command(ExecuteCommand(
            command="echo quick",
            timeout=10,
        ))
        assert "quick" in result.lower()


class TestSearchTool:
    @pytest.mark.asyncio
    async def test_search_files(self, tmp_dir, tool_context):
        # Create files with searchable content
        (Path(tmp_dir) / "code.py").write_text("def hello_world():\n    return 42\n")
        (Path(tmp_dir) / "other.py").write_text("# nothing here\n")

        search = SearchTool(working_dir=tmp_dir, tool_context=tool_context)
        result = await search.search_files(SearchFiles(pattern="hello_world"))
        assert "code.py" in result
        assert "hello_world" in result


# ─── 4. Memory retrieval → consolidation round-trip ──────

class TestMemoryRoundTrip:
    def test_store_and_retrieve(self, tmp_dir):
        store = MemoryStore(tmp_dir)
        store.put("facts", "python.version", {
            "key": "python.version",
            "value": "3.11",
            "confidence": 0.95,
            "tags": ["setup"],
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "access_count": 0,
        })

        entry = store.get("facts", "python.version")
        assert entry is not None
        assert entry["value"] == "3.11"
        assert entry["confidence"] == 0.95

    def test_save_reload_persistence(self, tmp_dir):
        store = MemoryStore(tmp_dir)
        store.put("facts", "test.key", {
            "key": "test.key",
            "value": "test_value",
            "confidence": 0.8,
            "tags": [],
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "access_count": 0,
        })
        store.save()

        # Reload from disk
        store2 = MemoryStore(tmp_dir)
        entry = store2.get("facts", "test.key")
        assert entry is not None
        assert entry["value"] == "test_value"

    def test_retrieval_engine(self, tmp_dir):
        store = MemoryStore(tmp_dir)
        embeddings = EmbeddingsCache(store.embeddings_cache)

        # Populate with test data
        for i, (key, value) in enumerate([
            ("project.language", "Python 3.11"),
            ("project.framework", "PydanticAI agentic framework"),
            ("project.test_command", "pytest -v"),
        ]):
            store.put("facts", key, {
                "key": key, "value": value, "confidence": 0.9,
                "tags": [], "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(), "access_count": 0,
            })
            embeddings.update(key, f"{key} {value}")

        engine = RetrievalEngine(store, embeddings)
        results = engine.retrieve("What language does this project use?")
        assert len(results) > 0
        # Should find the language-related entry (entry is a dict with 'key')
        keys = [r.entry.get("key", "") for r in results]
        assert any("language" in k for k in keys)

    def test_episode_and_procedure_storage(self, tmp_dir):
        store = MemoryStore(tmp_dir)
        store.put("episodes", "ep_refactor", {
            "key": "ep_refactor",
            "summary": "Refactored auth module",
            "files_touched": ["auth.py", "tests/test_auth.py"],
            "decisions": ["Split monolith into services"],
            "outcome": "completed",
            "confidence": 0.85,
            "created_at": datetime.now().isoformat(),
        })
        store.put("procedures", "proc.always_test", {
            "key": "proc.always_test",
            "description": "Always run tests after code changes",
            "trigger": "After file modifications",
            "steps": ["Run pytest", "Check coverage"],
            "confidence": 0.9,
            "created_at": datetime.now().isoformat(),
        })

        ep = store.get("episodes", "ep_refactor")
        assert ep["summary"] == "Refactored auth module"
        proc = store.get("procedures", "proc.always_test")
        assert "Always run tests" in proc["description"]


# ─── 5. Context engine compression ──────────────────────

class TestContextEnginePassthrough:
    """Test compression passthrough for small outputs (no LLM needed)."""

    @pytest.mark.asyncio
    async def test_small_result_passthrough(self):
        """Results under 300 tokens should pass through without LLM call."""
        from slmm.agent.context.context_engine import ContextEngine

        engine = ContextEngine.__new__(ContextEngine)
        engine.model = MagicMock()
        engine.tool_output_agent = MagicMock()
        engine.prev_compressed_output = None

        short_text = "File read successfully. Contains 3 functions."
        result, duration = await engine.compress_task_result("read file", short_text)
        assert result == short_text
        assert duration == 0.0


# ─── 6. Response formatting schema ──────────────────────

class TestResponseFormatting:
    def test_formatted_response_model(self):
        from slmm.agent.response_formatter import FormattedResponse

        resp = FormattedResponse(response="Hello", response_completed=True)
        assert resp.response == "Hello"
        assert resp.response_completed is True

    def test_formatted_response_defaults(self):
        from slmm.agent.response_formatter import FormattedResponse

        resp = FormattedResponse()
        assert resp.response == ""
        assert resp.response_completed is False


# ─── 7. Strategy dispatch: heuristic routing ────────────

class TestNeedsPlanning:
    def test_simple_questions_skip_planning(self):
        assert _needs_planning("What files are in this directory?") is False
        assert _needs_planning("How many lines are there?") is False
        assert _needs_planning("Show me the config") is False
        assert _needs_planning("List all functions") is False

    def test_complex_tasks_need_planning(self):
        assert _needs_planning("Refactor the authentication module") is True
        assert _needs_planning("Implement a new REST endpoint for users") is True
        assert _needs_planning("Debug the failing CI pipeline") is True
        assert _needs_planning("First read the config, then update it, finally test") is True

    def test_short_queries_skip_planning(self):
        assert _needs_planning("hi") is False
        assert _needs_planning("thanks") is False

    def test_edit_commands_need_planning(self):
        assert _needs_planning("Edit the main.py file to add logging") is True
        assert _needs_planning("Write a new test file for utils") is True
        assert _needs_planning("Delete the deprecated module") is True


# ─── 8. Tool loading and definitions ────────────────────

class TestToolLoading:
    def test_load_all_definitions(self):
        defs = load_tool_definitions()
        assert "filesystem" in defs
        assert "shell" in defs
        assert "search" in defs

    def test_tool_names_selection(self):
        names = get_loaded_tool_names(["filesystem"])
        assert "read_file" in names
        assert "write_file" in names

    def test_empty_means_all(self):
        all_names = get_loaded_tool_names([])
        assert len(all_names) > 0
        assert "read_file" in all_names
        assert "execute_command" in all_names


# ─── 9. Embeddings and similarity ───────────────────────

class TestEmbeddingsPipeline:
    def test_embedding_dimension(self):
        vec = compute_embedding("hello world")
        assert isinstance(vec, list)
        assert len(vec) > 0

    def test_similar_texts_high_similarity(self):
        v1 = compute_embedding("python programming language")
        v2 = compute_embedding("python coding language")
        sim = cosine_similarity(v1, v2)
        assert sim > 0.5  # Should be quite similar

    def test_dissimilar_texts_lower_similarity(self):
        v1 = compute_embedding("python programming")
        v2 = compute_embedding("cooking recipes for dinner")
        sim = cosine_similarity(v1, v2)
        # Even TF-IDF should show lower similarity for unrelated text
        assert sim < 0.8

    def test_cache_operations(self, tmp_dir):
        store = MemoryStore(tmp_dir)
        cache = EmbeddingsCache(store.embeddings_cache)

        cache.update("key1", "hello world python")
        cache.update("key2", "goodbye moon java")

        results = cache.search("hello python", top_k=2)
        assert len(results) > 0
        # key1 should rank higher for "hello python"
        keys = [k for k, _ in results]
        assert "key1" in keys


# ─── 10. Logging pipeline ───────────────────────────────

class TestLoggingPipeline:
    def test_logger_session_creation(self):
        logger = SessionLogger()
        assert logger.session_id is not None

    def test_log_events(self):
        logger = SessionLogger()
        logger.log_session_start(
            model_name="test-model",
            provider="test",
            working_dir="/tmp",
            tools=["read_file"],
            system_prompt="test prompt",
        )
        logger.log_user_query("test query")
        logger.log_tool_call("read_file", {"path": "test.txt"})
        logger.log_tool_result("read_file", "file contents", duration_ms=50.0)
        logger.log_system_event("test_event", {"key": "value"})
        logger.log_error("test error", {"detail": "something"})
        # Should not raise


# ─── 11. Progress UI ────────────────────────────────────

class TestProgressUI:
    def test_full_workflow(self, capsys):
        progress = SwarmProgress(verbose=True)
        progress.memory_start()
        progress.memory_done(3)
        progress.brain_start()
        progress.brain_plan("sequential", 2, [{"instruction": "test"}])
        progress.task_start(1, 2, "First task")
        progress.task_done(1, True, "done")
        progress.task_start(2, 2, "Second task")
        progress.task_done(2, True, "done")
        progress.all_done(files_modified=["test.py"], memory_stats={"created": 1})

        output = capsys.readouterr().out
        assert "memory" in output.lower() or "recall" in output.lower() or len(output) > 0


# ─── 12. End-to-end orchestrator with mocked LLM ────────

class TestOrchestratorE2E:
    """
    Integration test: Orchestrator.run_turn with all LLM calls mocked.
    Verifies the full pipeline wiring without needing a live model.
    """

    @pytest.mark.asyncio
    async def test_simple_direct_query(self, tmp_dir):
        """Simple query should skip Brain, go direct to execution."""
        (Path(tmp_dir) / "hello.txt").write_text("Hello from test!")

        # Build mocked Orchestrator manually instead of patching constructor
        from slmm.agent.orchestrator import Orchestrator

        orch = Orchestrator.__new__(Orchestrator)
        orch.working_dir = str(Path(tmp_dir).resolve())
        orch.headless = True
        orch.session_state = SessionState(working_dir=orch.working_dir)
        orch.session_context = _build_session_context(orch.working_dir)
        orch.logger = SessionLogger()
        orch.progress = SwarmProgress(verbose=False)
        orch._input = None
        orch._tool_names = ["read_file"]

        # Mock all agents
        orch.brain = MagicMock()
        orch.execution_agent = MagicMock()
        orch.execution_agent.execute = AsyncMock(return_value="Files: hello.txt")
        orch.memory_agent = MagicMock()
        orch.memory_agent.retrieve = AsyncMock(return_value="")
        orch.memory_agent.consolidate = AsyncMock(return_value={"created": 0, "updated": 0})
        orch.memory_agent.save = MagicMock()
        orch.context_engine = MagicMock()
        orch.context_engine.compress_task_result = AsyncMock(
            return_value=("Files: hello.txt", 0.0)
        )
        from slmm.agent.response_formatter import FormattedResponse
        orch.formatter = MagicMock()
        orch.formatter.format_response = AsyncMock(
            return_value=FormattedResponse(response="Files: hello.txt", response_completed=True)
        )

        await orch.run_turn("What files are here?")

        # Verify execution was called (Brain was skipped for simple query)
        orch.execution_agent.execute.assert_awaited_once()
        orch.memory_agent.retrieve.assert_awaited_once()
        orch.memory_agent.consolidate.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_complex_query_uses_brain(self, tmp_dir):
        """Complex query should route through Brain planning."""
        from slmm.agent.orchestrator import Orchestrator

        orch = Orchestrator.__new__(Orchestrator)
        orch.working_dir = str(Path(tmp_dir).resolve())
        orch.headless = True
        orch.session_state = SessionState(working_dir=orch.working_dir)
        orch.session_context = _build_session_context(orch.working_dir)
        orch.logger = SessionLogger()
        orch.progress = SwarmProgress(verbose=False)
        orch._input = None
        orch._tool_names = ["read_file"]

        # Mock Brain with a plan
        plan = BrainPlan(
            complexity=4.0,
            strategy="sequential",
            tasks=[
                TodoItem(id="t1", instruction="Read the config", tools_needed=["filesystem"]),
                TodoItem(id="t2", instruction="Update settings", tools_needed=["filesystem"], depends_on=["t1"]),
            ],
        )
        orch.brain = MagicMock()
        orch.brain.plan = AsyncMock(return_value=plan)
        orch.brain.evaluate = AsyncMock(return_value=BrainDecision(
            action="next", reasoning="Task completed",
        ))
        orch.brain.synthesize = AsyncMock(return_value="Config updated successfully.")

        # Mock agents
        orch.execution_agent = MagicMock()
        orch.execution_agent.execute = AsyncMock(return_value="Done")
        orch.memory_agent = MagicMock()
        orch.memory_agent.retrieve = AsyncMock(return_value="")
        orch.memory_agent.consolidate = AsyncMock(return_value={"created": 1})
        orch.memory_agent.save = MagicMock()
        orch.context_engine = MagicMock()
        orch.context_engine.compress_task_result = AsyncMock(return_value=("Done", 0.0))

        from slmm.agent.response_formatter import FormattedResponse
        orch.formatter = MagicMock()
        orch.formatter.format_response = AsyncMock(
            return_value=FormattedResponse(response="Config updated.", response_completed=True)
        )

        await orch.run_turn("Refactor the config module and update settings")

        # Brain planning should have been called
        orch.brain.plan.assert_awaited_once()
        # Execution should have been called for each task
        assert orch.execution_agent.execute.await_count == 2


# ─── 13. Tool context pipeline ──────────────────────────

class TestToolContext:
    def test_update(self):
        ctx = ToolRuntimeContext(context_engine=None, logger=None)
        ctx.update(user_query="test query", compressed_context="compressed")
        assert ctx.user_query == "test query"
        assert ctx.compressed_context == "compressed"

    def test_tool_call_logging(self):
        logger = SessionLogger()
        ctx = ToolRuntimeContext(context_engine=None, logger=logger)
        ctx.log_tool_call("read_file", {"path": "test.txt"})
        ctx.log_tool_result("read_file", "contents", 50.0)
        # Should not raise


# ─── 14. Memory types validation ────────────────────────

class TestMemoryTypes:
    def test_memory_entry(self):
        e = MemoryEntry(key="test.key", value="test_value", confidence=0.9, tags=["test"])
        assert e.key == "test.key"
        assert e.confidence == 0.9
        d = e.to_dict()
        assert d["key"] == "test.key"

    def test_episode_entry(self):
        e = EpisodeEntry(
            key="ep_test",
            summary="Test episode",
            files_touched=["a.py"],
            decisions=["Used approach X"],
            outcome="success",
            confidence=0.85,
        )
        assert e.summary == "Test episode"
        assert len(e.files_touched) == 1

    def test_procedure_entry(self):
        p = ProcedureEntry(
            key="proc.test",
            description="Run tests first",
            trigger="Before commit",
            steps=["pytest", "lint"],
            confidence=0.9,
        )
        assert len(p.steps) == 2


# ─── 15. Template loading ───────────────────────────────

class TestTemplates:
    def test_all_templates_exist(self):
        from slmm.constants import TEMPLATE_DIR
        templates = [
            "orchestrator.j2",
            "context-compression.j2",
            "tool-output-compression.j2",
            "loop-compression.j2",
            "response-formatter.j2",
        ]
        for t in templates:
            path = TEMPLATE_DIR / t
            assert path.exists(), f"Template {t} not found at {path}"

    def test_brain_templates_exist(self):
        brain_dir = Path(__file__).resolve().parent.parent / "slmm" / "agent" / "brain" / "templates"
        assert brain_dir.exists()
        templates = ["brain-plan.j2", "brain-evaluate.j2", "brain-synthesize.j2"]
        for t in templates:
            assert (brain_dir / t).exists(), f"Brain template {t} not found"

    def test_execution_templates_exist(self):
        exec_dir = Path(__file__).resolve().parent.parent / "slmm" / "agent" / "execution" / "templates"
        assert exec_dir.exists()
        assert (exec_dir / "execution-task.j2").exists()


# ─── 16. Full memory lifecycle ───────────────────────────

class TestMemoryLifecycle:
    """Simulates: store → embed → retrieve → update → verify."""

    def test_full_lifecycle(self, tmp_dir):
        store = MemoryStore(tmp_dir)
        cache = EmbeddingsCache(store.embeddings_cache)
        engine = RetrievalEngine(store, cache)

        # 1. Store initial facts
        facts = {
            "project.name": "SLMM",
            "project.language": "Python",
            "project.test_command": "pytest -v",
        }
        for key, value in facts.items():
            store.put("facts", key, {
                "key": key, "value": value, "confidence": 0.9,
                "tags": [], "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(), "access_count": 0,
            })
            cache.update(key, f"{key} {value}")

        # 2. Retrieve
        results = engine.retrieve("What is the project name?")
        assert len(results) > 0

        # 3. Update a fact
        entry = store.get("facts", "project.language")
        entry["value"] = "Python 3.11"
        entry["confidence"] = 0.95
        store.put("facts", "project.language", entry)
        cache.update("project.language", "project.language Python 3.11")

        # 4. Verify update
        updated = store.get("facts", "project.language")
        assert updated["value"] == "Python 3.11"
        assert updated["confidence"] == 0.95

        # 5. Save and verify persistence
        store.save()
        store2 = MemoryStore(tmp_dir)
        assert store2.get("facts", "project.language")["value"] == "Python 3.11"

        # 6. Stats
        stats = store.stats()
        assert stats["stores"]["facts"] == 3
