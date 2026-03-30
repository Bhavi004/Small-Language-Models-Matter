def cmd_ls(shell, args):
    """List files currently in context."""
    if not shell.in_chat_files:
        shell.console.print("[dim]No files in context.[/dim]")
        return
    
    shell.console.print("[bold cyan]Files in context:[/bold cyan]")
    for f in sorted(list(shell.in_chat_files)):
        try:
            rel = f.relative_to(shell.target_dir)
            shell.console.print(f"  [green]•[/green] {rel}")
        except ValueError:
            shell.console.print(f"  [green]•[/green] {f}")
