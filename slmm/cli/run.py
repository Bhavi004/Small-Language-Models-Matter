import subprocess

def cmd_run(shell, args):
    """Run a shell command and optionally add output to chat."""
    if not args:
        shell.console.print("[red]Usage: /run <command>[/red]")
        return
    
    shell.console.print(f"[dim]Executing: {args}[/dim]")
    try:
        result = subprocess.run(args, shell=True, capture_output=True, text=True)
        if result.stdout:
            shell.console.print(result.stdout)
        if result.stderr:
            shell.console.print(f"[red]{result.stderr}[/red]")
    except Exception as e:
        shell.console.print(f"[red]Error: {e}[/red]")
