"""Tests for SwarmProgress display."""

from slmm.agent.ui.progress import SwarmProgress


class TestSwarmProgress:
    def test_create_verbose(self):
        p = SwarmProgress(verbose=True)
        assert p.verbose

    def test_create_silent(self):
        p = SwarmProgress(verbose=False)
        assert not p.verbose

    def test_memory_start(self, capsys):
        p = SwarmProgress(verbose=True)
        p.memory_start()
        captured = capsys.readouterr()
        assert "Memory" in captured.out

    def test_memory_done_with_results(self, capsys):
        p = SwarmProgress(verbose=True)
        p.memory_done(3, "auth, test, db")
        captured = capsys.readouterr()
        assert "3 relevant" in captured.out

    def test_memory_done_no_results(self, capsys):
        p = SwarmProgress(verbose=True)
        p.memory_done(0)
        captured = capsys.readouterr()
        assert "No relevant" in captured.out

    def test_brain_start(self, capsys):
        p = SwarmProgress(verbose=True)
        p.brain_start()
        captured = capsys.readouterr()
        assert "Brain" in captured.out

    def test_brain_plan(self, capsys):
        p = SwarmProgress(verbose=True)
        p.brain_plan(
            strategy="sequential",
            task_count=3,
            tasks=[
                {"instruction": "Read file"},
                {"instruction": "Edit file"},
                {"instruction": "Run tests"},
            ],
        )
        captured = capsys.readouterr()
        assert "sequential" in captured.out
        assert "3 tasks" in captured.out

    def test_task_start(self, capsys):
        p = SwarmProgress(verbose=True)
        p.task_start(1, 3, "Read the config file")
        captured = capsys.readouterr()
        assert "1/3" in captured.out

    def test_task_done_success(self, capsys):
        p = SwarmProgress(verbose=True)
        p.task_done(1, True, "File read successfully")
        captured = capsys.readouterr()
        assert "✓" in captured.out

    def test_task_done_failure(self, capsys):
        p = SwarmProgress(verbose=True)
        p.task_done(1, False, "File not found")
        captured = capsys.readouterr()
        assert "✗" in captured.out

    def test_all_done(self, capsys):
        p = SwarmProgress(verbose=True)
        p.all_done(
            files_modified=["src/auth.py"],
            memory_stats={"created": 2, "updated": 1},
        )
        captured = capsys.readouterr()
        assert "All tasks complete" in captured.out
        assert "auth.py" in captured.out
        assert "2 created" in captured.out

    def test_silent_mode_no_output(self, capsys):
        p = SwarmProgress(verbose=False)
        p.memory_start()
        p.brain_start()
        p.task_start(1, 1, "test")
        p.task_done(1, True)
        captured = capsys.readouterr()
        assert captured.out == ""

    def test_ask_human_always_shows(self, capsys):
        p = SwarmProgress(verbose=False)
        p.ask_human("Which database?")
        captured = capsys.readouterr()
        assert "Which database?" in captured.out

    def test_error_always_shows(self, capsys):
        p = SwarmProgress(verbose=False)
        p.error("Something went wrong")
        captured = capsys.readouterr()
        assert "Something went wrong" in captured.out
