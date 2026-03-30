import os
import glob
from pathlib import Path

def cmd_add(shell, args):
    """Add files to the chat context (glob supported)."""
    if not args:
        shell.console.print("[red]Usage: /add <file_pattern>[/red]")
        return
    
    matches = list(shell.target_dir.rglob(args)) if "**" in args else list(shell.target_dir.glob(args))
    if not matches and not os.path.isabs(args):
         # Try simple glob if rglob/glob fails
         matches = [Path(f) for f in glob.glob(str(shell.target_dir / args), recursive=True)]

    added = 0
    for path in matches:
        if path.is_file():
            shell.in_chat_files.add(path.resolve())
            added += 1
    
    shell.console.print(f"[bold green]✓[/bold green] Added {added} files to context.")
