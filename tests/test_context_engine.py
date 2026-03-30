"""Tests for the Context Engine — schema and compression structures."""

from slmm.agent.context.schema import (
    SessionContext,
    WorkingDirectoryContext,
    UserPreferences,
    ConversationContext,
    AgentContext,
)
from slmm.agent.context.context_engine import ReasoningCompressionOutput


class TestSessionContext:
    def test_create(self):
        ctx = SessionContext(
            current_date="2026-03-24",
            current_time="10:30:00",
            current_folder="/test/project",
            wkd_context=WorkingDirectoryContext(
                repo_root="/test/project",
                repo_name="project",
                has_git=True,
            ),
        )
        assert ctx.current_date == "2026-03-24"
        assert ctx.wkd_context.has_git

    def test_model_dump(self):
        ctx = SessionContext(
            current_date="2026-03-24",
            current_time="10:30:00",
            current_folder="/test",
            wkd_context=WorkingDirectoryContext(
                repo_root="/test",
                repo_name="test",
            ),
        )
        d = ctx.model_dump()
        assert d["current_date"] == "2026-03-24"
        assert d["wkd_context"]["repo_name"] == "test"


class TestUserPreferences:
    def test_defaults(self):
        prefs = UserPreferences()
        assert prefs.preferred_style == "concise"
        assert prefs.preferred_test_runner == ""

    def test_custom(self):
        prefs = UserPreferences(preferred_test_runner="pytest", preferred_package_manager="pnpm")
        assert prefs.preferred_test_runner == "pytest"


class TestConversationContext:
    def test_defaults(self):
        ctx = ConversationContext()
        assert ctx.turn_count == 0
        assert ctx.files_discussed == []


class TestAgentContext:
    def test_with_all(self):
        ctx = AgentContext(
            session_context=SessionContext(
                current_date="2026-03-24",
                current_time="10:00:00",
                current_folder="/test",
                wkd_context=WorkingDirectoryContext(repo_root="/test", repo_name="test"),
            ),
            user_preferences=UserPreferences(),
            conversation_context=ConversationContext(turn_count=3),
        )
        assert ctx.conversation_context.turn_count == 3


class TestReasoningCompressionOutput:
    def test_defaults(self):
        output = ReasoningCompressionOutput()
        assert output.thoughts == ""
        assert output.next_actionable_step == ""
        assert output.course_corrections == ""

    def test_with_values(self):
        output = ReasoningCompressionOutput(
            thoughts="Found the bug in auth.py line 42",
            next_actionable_step="Fix the JWT validation",
            course_corrections="Initial approach was wrong",
        )
        assert "auth.py" in output.thoughts
