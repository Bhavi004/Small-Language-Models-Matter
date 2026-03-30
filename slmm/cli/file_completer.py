"""
@ file autocomplete for the slmm CLI.

Typing @ in the prompt triggers fuzzy file search with a 0.3s debounce.
Up to 10 closest matches are shown; navigate with arrow keys, select with Tab/Enter.
"""

from __future__ import annotations

import time
from pathlib import Path

from prompt_toolkit.completion import Completer, Completion

_SKIP = {".git", "__pycache__", "node_modules", ".venv", "venv",
         ".mypy_cache", "dist", "build", "logs", ".tox"}


def _fuzzy_score(query: str, candidate: str) -> float:
    """
    Score how well `query` matches `candidate`. Returns 0-100.

    Priority (highest first):
      1. exact substring match
      2. all query chars appear as a subsequence, preferring tight clusters
      3. no match → 0
    """
    if not query:
        return 50.0

    q = query.lower()
    c = candidate.lower()

    # 1. exact substring
    if q in c:
        # bonus for matching near the filename (not deep in the path)
        name = Path(candidate).name.lower()
        bonus = 20.0 if q in name else 0.0
        return 100.0 - (len(c) - len(q)) * 0.2 + bonus

    # 2. subsequence match — penalise gaps
    idx = 0
    gaps = 0
    prev = -1
    for ch in q:
        pos = c.find(ch, idx)
        if pos == -1:
            return 0.0
        if prev != -1:
            gaps += pos - prev - 1
        prev = pos
        idx = pos + 1

    return max(1.0, 60.0 - gaps * 1.5)


class FileCompleter(Completer):
    """
    Triggers on @ — fuzzy-matches the text after @ against all repo files.
    Results are debounced: completions are withheld until the user pauses
    for 0.3 s (or explicitly requests them with Tab).
    """

    def __init__(self, working_dir: str):
        self.working_dir = Path(working_dir).resolve()
        self._cache: list[str] = []
        self._cache_ts: float = 0.0
        self._last_keystroke: float = 0.0

    def _refresh_cache(self) -> list[str]:
        now = time.monotonic()
        if self._cache and now - self._cache_ts < 30.0:
            return self._cache

        files: list[str] = []
        for p in self.working_dir.rglob("*"):
            if not p.is_file():
                continue
            parts = p.relative_to(self.working_dir).parts
            if any(part in _SKIP for part in parts):
                continue
            files.append(str(p.relative_to(self.working_dir)))

        self._cache = sorted(files)
        self._cache_ts = now
        return self._cache

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        at_pos = text.rfind("@")
        if at_pos == -1:
            return

        query = text[at_pos + 1:]

        # 0.3s debounce: skip unless Tab was pressed or the user paused
        now = time.monotonic()
        if not complete_event.completion_requested:
            if now - self._last_keystroke < 0.3:
                self._last_keystroke = now
                return
        self._last_keystroke = now

        files = self._refresh_cache()

        scored = [(s, f) for f in files if (s := _fuzzy_score(query, f)) > 0]
        scored.sort(key=lambda x: -x[0])

        for _score, path in scored[:10]:
            # Show just the filename in the completion menu, full path as meta
            name = Path(path).name
            yield Completion(
                path,
                start_position=-len(query),
                display=path,
                display_meta=name,
            )
