import json
import glob
import time
from pathlib import Path
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.markdown import Markdown
from rich.live import Live
from rich.text import Text
from rich.panel import Panel
from rich.console import Group
import functools

from slmm.utils.repo_map import RepoMap
from slmm.cli import COMMANDS
from slmm.utils.prompt_utils import get_system_prompt
from slmm.constants import TEMPLATE_DIR, MAX_TOKENS, MAX_RETRIES, MAX_EVENTS
from slmm.agent.context.context_engine import ContextCompressionAgent


class SLMMCompleter(Completer):
    def __init__(self, shell):
        self.shell = shell

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if text.startswith("/"):
            parts = text[1:].split(" ", 1)
            cmd_part = parts[0]
            if len(parts) == 1:
                for cmd in self.shell.commands:
                    if cmd.startswith(cmd_part):
                        yield Completion(f"/{cmd}", start_position=-len(text))
            else:
                arg_part = parts[1]
                matches = glob.glob(str(self.shell.target_dir / (arg_part + "*")))
                for match in matches:
                    rel_path = Path(match).relative_to(self.shell.target_dir)
                    yield Completion(str(rel_path), start_position=-len(arg_part))
        else:
            words = text.split()
            if words:
                last_word = words[-1]
                matches = glob.glob(str(self.shell.target_dir / (last_word + "*")))
                for match in matches:
                    rel_path = Path(match).relative_to(self.shell.target_dir)
                    yield Completion(str(rel_path), start_position=-len(last_word))


def _extract_json_response(raw_text: str) -> str | None:
    """Try to extract a {"response": "..."} JSON object from the raw model output."""
    for line in reversed(raw_text.strip().splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            if "response" in obj:
                return obj["response"]
        except json.JSONDecodeError:
            continue
    import re
    match = re.search(r'\{"response"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}', raw_text)
    if match:
        return match.group(1).encode().decode("unicode_escape")
    return None


def _fallback_extract(raw_text: str) -> str:
    """Fallback heuristic: strip reasoning markers and return the substantive text.
    Treats everything after the last reasoning block as the actual response."""
    text = raw_text
    for marker in ["[reasoning]", "[/reasoning]", "[text]"]:
        text = text.replace(marker, "")

    parts = text.split("[/reasoning]")
    candidate = parts[-1].strip() if len(parts) > 1 else text.strip()

    lines = [l for l in candidate.splitlines() if l.strip()]
    if not lines:
        return text.strip()
    return "\n".join(lines)


class SLMMShell:
    def __init__(self, runner, target_dir, logger):
        self.runner = runner
        self.target_dir = Path(target_dir)
        self.logger = logger
        self.console = Console()
        self.in_chat_files = set()
        self.history_file = Path.home() / ".slmm_history"
        self.repo_map_util = RepoMap(self.target_dir)
        self.compression_agent = ContextCompressionAgent(runner=self.runner)
        self.previous_compressed_context = ""
        self.conversation_events: list[str] = []

        self.commands = {}
        for cmd_name, cmd_func in COMMANDS.items():
            bound_cmd = functools.partial(cmd_func, self)
            bound_cmd.__doc__ = cmd_func.__doc__
            self.commands[cmd_name] = bound_cmd

    def get_context_content(self):
        context = ""
        for f in self.in_chat_files:
            try:
                content = f.read_text()
                try:
                    rel_path = f.relative_to(self.target_dir)
                except ValueError:
                    rel_path = f
                context += f"\nFile: {rel_path}\n```\n{content}\n```\n"
            except Exception as e:
                context += f"\nFile: {f} (Error: {e})\n"
        return context

    def run(self):
        session = PromptSession(
            history=FileHistory(str(self.history_file)),
            completer=SLMMCompleter(self),
            style=Style.from_dict({
                'prompt': '#00ffff bold',
                'completion-menu.completion': 'bg:#008888 #ffffff',
                'completion-menu.completion.current': 'bg:#00aaaa #000000',
            })
        )

        while True:
            try:
                user_input = session.prompt(
                    "slmm ❯ ",
                    style=Style.from_dict({'prompt': 'ansicyan bold'})
                ).strip()
                if not user_input:
                    continue

                if user_input.startswith("/"):
                    parts = user_input[1:].split(" ", 1)
                    cmd = parts[0]
                    args = parts[1] if len(parts) > 1 else ""
                    if cmd in self.commands:
                        self.commands[cmd](args)
                    else:
                        self.console.print(f"[red]Unknown command: /{cmd}[/red]")
                    continue

                self.process_query(user_input)

            except (KeyboardInterrupt, EOFError):
                self.cmd_exit("")

    def _build_system_prompt(self):
        context = self.get_context_content()
        repo_map = self.repo_map_util.get_repo_map(self.in_chat_files)
        events_text = "\n".join(self.conversation_events[-MAX_EVENTS:])
        return get_system_prompt(
            template_dir=TEMPLATE_DIR,
            template_path="orchestrator.j2",
            prompt_args={
                "target_dir": self.target_dir,
                "repo_map": repo_map,
                "context": context,
                "previous_compressed_context": self.previous_compressed_context,
                "relevant_conversation_events": events_text,
                "session_context": {
                    "current_date": "",
                    "current_time": "",
                    "current_day": ""
                }
            }
        )

    def process_query(self, query):
        self.console.print()
        attempt = 0
        final_response = ""
        all_reasoning = ""

        while attempt < MAX_RETRIES:
            attempt += 1
            system_prompt = self._build_system_prompt()

            # Show attempt info for retries
            if attempt > 1:
                self.console.print(
                    f"[bold cyan]Retry {attempt}/{MAX_RETRIES} — generating with compressed context...[/bold cyan]"
                )

            # Stream the response with a live display
            with Live(
                Text("Thinking...", style="italic dim"),
                vertical_overflow="visible",
                console=self.console,
                auto_refresh=True,
            ) as live:
                raw_output = ""
                token_count = 0
                start_time = time.time()

                try:
                    for raw_chunk in self.runner.stream_response(system=system_prompt, user=query):
                        if time.time() - start_time > 60:
                            break
                        token_count += 1
                        raw_output += raw_chunk

                        # Clean markers for display
                        display_text = raw_output
                        for marker in ["[reasoning]", "[/reasoning]", "[text]"]:
                            display_text = display_text.replace(marker, "")

                        live.update(Markdown(display_text.strip() or "Thinking..."))
                except Exception as e:
                    self.console.print(f"[bold red]Error during response: {e}[/bold red]")
                    break

            # Clean markers from final output
            clean_output = raw_output
            for marker in ["[reasoning]", "[/reasoning]", "[text]"]:
                clean_output = clean_output.replace(marker, "")

            # Try to extract valid JSON response
            json_response = _extract_json_response(clean_output)

            if json_response:
                final_response = json_response
                self.console.print()
                self.console.print(Markdown(final_response))
                break

            # No valid JSON — try fallback heuristic before compressing
            all_reasoning += clean_output + "\n"

            if attempt >= MAX_RETRIES:
                final_response = _fallback_extract(clean_output)
                self.console.print()
                self.console.print(
                    "[dim]No JSON wrapper found — using fallback extraction.[/dim]"
                )
                self.console.print(Markdown(final_response))
                break

            with self.console.status(
                "[bold cyan]No valid response — compressing context...",
                spinner="dots",
            ):
                compressed = self.compression_agent.compress(all_reasoning)

            self.previous_compressed_context = (
                f"Previous thought: {compressed.previous_thought}\n"
                f"Next action: {compressed.next_action}"
            )

            self.console.print(
                Panel(
                    f"[dim italic]Previous thought:[/dim italic] {compressed.previous_thought}\n"
                    f"[bold]Next action:[/bold] {compressed.next_action}",
                    title="[cyan]Compressed Context[/cyan]",
                    border_style="cyan",
                )
            )

            if self.logger:
                self.logger.log_compression(all_reasoning, compressed.previous_thought)

        # Log the conversation event as a single line
        event = f"User: {query[:80]} | Agent: {final_response[:120]}"
        self.conversation_events.append(event)
        if len(self.conversation_events) > MAX_EVENTS:
            self.conversation_events = self.conversation_events[-MAX_EVENTS:]

        self.console.print()
        if self.logger:
            self.logger.log_llm_call(
                "Chat", system_prompt, query, final_response
            )
