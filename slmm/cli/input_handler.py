"""
CLI input handler with @ file autocomplete.

Wraps prompt_toolkit's PromptSession so the orchestrator stays focused
on agent logic and has no UI concerns.
"""

from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.styles import Style

from slmm.cli.file_completer import FileCompleter

_USER_COLOR = "\033[1;34m"
_RESET = "\033[0m"

_STYLE = Style.from_dict({
    "completion-menu": "bg:#1e1e1e #888888",
    "completion-menu.completion": "bg:#1e1e1e #888888",
    "completion-menu.completion.current": "bg:#3a3a3a #ffffff bold",
    "scrollbar.background": "bg:#1e1e1e",
    "scrollbar.button": "bg:#555555",
})


class InputHandler:
    """
    Async CLI prompt with @ file autocomplete.

    Usage:
        handler = InputHandler(working_dir="/path/to/repo")
        text = await handler.get_input()   # returns None on Ctrl-C / exit
    """

    EXIT_COMMANDS = {"exit", "quit"}

    def __init__(self, working_dir: str):
        self._session: PromptSession = PromptSession(
            completer=FileCompleter(working_dir=working_dir),
            complete_while_typing=True,
            style=_STYLE,
        )

    async def get_input(self) -> str | None:
        """
        Show the prompt and return the user's input.
        Returns None if the user typed an exit command or hit Ctrl-C/Ctrl-D.
        """
        try:
            text = await self._session.prompt_async(
                ANSI(f"{_USER_COLOR}You: {_RESET}")
            )
        except (KeyboardInterrupt, EOFError):
            return None

        if text.strip().lower() in self.EXIT_COMMANDS:
            return None

        return text
