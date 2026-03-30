def cmd_drop(shell, args):
    """Remove files from context."""
    if not args:
        shell.in_chat_files.clear()
        shell.console.print("[bold yellow]![/bold yellow] Cleared all files from context.")
        return
    
    matches = list(shell.target_dir.glob(args))
    dropped = 0
    for path in matches:
        abs_path = path.resolve()
        if abs_path in shell.in_chat_files:
            shell.in_chat_files.remove(abs_path)
            dropped += 1
    
    shell.console.print(f"[bold yellow]![/bold yellow] Dropped {dropped} files.")
