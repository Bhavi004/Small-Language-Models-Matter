"""Tests for Brain TodoList, TodoItem, and BrainPlan."""

import pytest
from slmm.agent.brain.todo import (
    TodoItem,
    BrainPlan,
    TodoList,
    TaskStatus,
    BrainDecision,
)


class TestTodoItem:
    def test_create_default(self):
        item = TodoItem(id="t1", instruction="Read the file")
        assert item.id == "t1"
        assert item.status == TaskStatus.PENDING
        assert item.result == ""
        assert item.error == ""

    def test_mark_done(self):
        item = TodoItem(id="t1", instruction="Read the file")
        item.mark_done("File contents: hello world")
        assert item.status == TaskStatus.COMPLETED
        assert item.result == "File contents: hello world"

    def test_mark_failed(self):
        item = TodoItem(id="t1", instruction="Read the file")
        item.mark_failed("File not found")
        assert item.status == TaskStatus.FAILED
        assert item.error == "File not found"

    def test_to_compact(self):
        item = TodoItem(
            id="t1",
            instruction="Read the file",
            tools_needed=["filesystem"],
            expected_outcome="Get file contents",
        )
        compact = item.to_compact()
        assert compact["id"] == "t1"
        assert compact["instruction"] == "Read the file"
        assert compact["tools"] == ["filesystem"]
        assert compact["expected"] == "Get file contents"
        assert "status" not in compact  # PENDING is default, not shown

    def test_to_compact_with_status(self):
        item = TodoItem(id="t1", instruction="Read the file")
        item.mark_done("done")
        compact = item.to_compact()
        assert compact["status"] == "completed"
        assert compact["result"] == "done"


class TestBrainPlan:
    def test_create_default(self):
        plan = BrainPlan()
        assert plan.complexity == 1.0
        assert plan.strategy == "single"
        assert plan.tasks == []

    def test_create_with_tasks(self):
        tasks = [
            TodoItem(id="t1", instruction="Read file"),
            TodoItem(id="t2", instruction="Edit file", depends_on=["t1"]),
        ]
        plan = BrainPlan(strategy="sequential", tasks=tasks, complexity=3.0)
        assert len(plan.tasks) == 2
        assert plan.strategy == "sequential"


class TestTodoList:
    def _make_plan(self):
        tasks = [
            TodoItem(id="t1", instruction="Read file", tools_needed=["filesystem"]),
            TodoItem(id="t2", instruction="Edit file", depends_on=["t1"]),
            TodoItem(id="t3", instruction="Run tests", depends_on=["t2"]),
        ]
        return BrainPlan(strategy="sequential", tasks=tasks, complexity=4.0)

    def test_pending(self):
        todo = TodoList(self._make_plan())
        assert len(todo.pending) == 3
        assert not todo.all_done

    def test_next_ready(self):
        todo = TodoList(self._make_plan())
        ready = todo.next_ready
        assert len(ready) == 1
        assert ready[0].id == "t1"

    def test_complete_task(self):
        todo = TodoList(self._make_plan())
        todo.complete_task("t1", "Read successfully")
        assert len(todo.completed) == 1
        assert len(todo.pending) == 2
        # Now t2 should be ready
        ready = todo.next_ready
        assert len(ready) == 1
        assert ready[0].id == "t2"

    def test_all_done(self):
        todo = TodoList(self._make_plan())
        todo.complete_task("t1", "done")
        todo.complete_task("t2", "done")
        todo.complete_task("t3", "done")
        assert todo.all_done

    def test_fail_task(self):
        todo = TodoList(self._make_plan())
        todo.fail_task("t1", "file not found")
        assert todo.plan.tasks[0].status == TaskStatus.FAILED

    def test_replace_remaining(self):
        todo = TodoList(self._make_plan())
        todo.complete_task("t1", "done")
        new_tasks = [
            TodoItem(id="t2_new", instruction="New edit approach"),
        ]
        todo.replace_remaining(new_tasks)
        assert len(todo.pending) == 1
        assert todo.pending[0].id == "t2_new"

    def test_get_compact_state(self):
        todo = TodoList(self._make_plan())
        todo.complete_task("t1", "done")
        state = todo.get_compact_state()
        assert state["strategy"] == "sequential"
        assert len(state["completed"]) == 1
        assert len(state["remaining"]) == 2

    def test_complete_nonexistent_task_raises(self):
        todo = TodoList(self._make_plan())
        with pytest.raises(KeyError):
            todo.complete_task("nonexistent", "done")

    def test_parallel_ready(self):
        """Independent tasks should all be ready at once."""
        tasks = [
            TodoItem(id="t1", instruction="Search A"),
            TodoItem(id="t2", instruction="Search B"),
            TodoItem(id="t3", instruction="Search C"),
        ]
        plan = BrainPlan(strategy="parallel", tasks=tasks)
        todo = TodoList(plan)
        ready = todo.next_ready
        assert len(ready) == 3


class TestBrainDecision:
    def test_create(self):
        d = BrainDecision(action="next", reasoning="Task succeeded")
        assert d.action == "next"

    def test_complete_decision(self):
        d = BrainDecision(action="complete", final_summary="All done")
        assert d.final_summary == "All done"
