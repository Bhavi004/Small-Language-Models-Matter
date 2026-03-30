from rich.panel import Panel

def cmd_help(shell, args):
    """Show available commands."""
    shell.console.print(Panel("[bold cyan]Available Commands:[/bold cyan]", border_style="cyan"))
    for cmd, func in sorted(shell.commands.items()):
        shell.console.print(f"  [bold green]/{cmd}[/bold green] - [dim]{func.__doc__ or ''}[/dim]")
