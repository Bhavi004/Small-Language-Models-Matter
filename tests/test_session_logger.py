"""Tests for session logger — verify swarm events are logged."""

import json
import pytest
from slmm.utils.logger import SessionLogger


class TestSessionLogger:
    @pytest.fixture
    def logger(self, tmp_path, monkeypatch):
        # Redirect log root to tmp
        import slmm.utils.logger as logger_mod
        monkeypatch.setattr(logger_mod, "LOG_ROOT", tmp_path / "logs")
        return SessionLogger()

    def test_session_created(self, logger):
        assert logger.session_id
        assert logger.main_log_file.exists()

    def test_log_session_start(self, logger):
        logger.log_session_start(
            model_name="test-model",
            provider="test-provider",
            working_dir="/test",
            tools=["read_file", "write_file"],
        )
        data = json.loads(logger.main_log_file.read_text())
        assert data["model"] == "test-model"
        assert data["provider"] == "test-provider"

    def test_log_user_query(self, logger):
        logger.log_user_query("hello world")
        data = json.loads(logger.main_log_file.read_text())
        assert any(t["type"] == "user_query" for t in data["turns"])

    def test_log_tool_call(self, logger):
        logger.log_tool_call("read_file", {"file_path": "test.py"})
        data = json.loads(logger.main_log_file.read_text())
        turns = [t for t in data["turns"] if t["type"] == "tool_call"]
        assert len(turns) == 1
        assert turns[0]["tool"] == "read_file"

    def test_log_system_event(self, logger):
        logger.log_system_event("swarm_turn_start", details={"turn": 1})
        data = json.loads(logger.main_log_file.read_text())
        turns = [t for t in data["turns"] if t["type"] == "system"]
        assert len(turns) == 1
        assert turns[0]["message"] == "swarm_turn_start"

    def test_log_error(self, logger):
        logger.log_error("something broke", details={"code": 500})
        data = json.loads(logger.main_log_file.read_text())
        turns = [t for t in data["turns"] if t["type"] == "error"]
        assert len(turns) == 1

    def test_cumulative_usage(self, logger):
        logger.log_agent_response(
            stage="completed",
            output="test",
            usage={"input_tokens": 100, "output_tokens": 50, "requests": 1},
        )
        data = json.loads(logger.main_log_file.read_text())
        cu = data["cumulative_usage"]
        assert cu["input_tokens"] == 100
        assert cu["output_tokens"] == 50

    def test_turn_numbering(self, logger):
        logger.log_user_query("q1")
        logger.log_user_query("q2")
        logger.log_user_query("q3")
        data = json.loads(logger.main_log_file.read_text())
        turns = [t["turn"] for t in data["turns"]]
        assert turns == [1, 2, 3]

    def test_tool_compression_logging(self, logger):
        logger.log_tool_compression(
            tool_name="read_file",
            strategy="llm",
            before_chars=5000,
            after_chars=500,
            before_tokens=1250,
            after_tokens=125,
            compressed_output="compressed...",
            duration_ms=200,
        )
        data = json.loads(logger.main_log_file.read_text())
        turns = [t for t in data["turns"] if t["type"] == "tool_compression"]
        assert len(turns) == 1
        assert turns[0]["strategy"] == "llm"
        assert turns[0]["ratio"] == 0.1
