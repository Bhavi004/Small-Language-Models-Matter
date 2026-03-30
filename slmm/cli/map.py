from rich.panel import Panel

def cmd_map(shell, args):
    """Show the current Repo Map (what the LLM sees as structure)."""
    repo_map = shell.repo_map_util.get_repo_map(shell.in_chat_files)
    shell.console.print(Panel(repo_map, title="Repository Map", border_style="magenta"))
